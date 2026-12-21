"""Validate SupportQA decompositions and structured annotation evidence."""

import json
import re

from ape_retrieval.supportqa import decomposition_directory, parse_decomposition, text_hash


QUALITY_AXES = ('faithfulness', 'atomicity', 'completeness', 'duplicates', 'qualifiers', 'references')


def read_decomposition(output, document):
    path = decomposition_directory(output) / (document['context_sha256'] + '.json')
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if (value['document_id'] != document['document_id'] or value['context_sha256'] != document['context_sha256']
            or text_hash(value['raw_output']) != value['output_sha256']):
        raise ValueError(f'Decomposition mismatch: {document["document_id"]}')
    parsed = parse_decomposition(value['raw_output'], value['eos_reached'], value['token_cap_hit'])
    if any(value[key] != parsed[key] for key in ('reference_propositions', 'format_valid', 'potentially_incomplete')):
        raise ValueError(f'Parsed propositions no longer match the preserved raw output: {document["document_id"]}')
    return value


def response_schema():
    string = {'type': 'string'}

    def record(properties):
        return {'type': 'object', 'properties': properties, 'required': list(properties),
                'additionalProperties': False}

    def array(items):
        return {'type': 'array', 'items': items}

    query = record({'query_id': string,
        'document_answerability': {'type': 'string', 'enum': ['answerable', 'insufficient_document', 'ambiguous']},
        'mapping_status': {'type': 'string', 'enum': ['supported', 'decomposition_error', 'ambiguous', 'not_applicable']},
        'answerability_rationale': string, 'support_rationale': string, 'minimality_notes': string,
        'support_sets': array(array(string))})
    context = record({'document_id': string, 'quality_assessment': record({axis: string for axis in QUALITY_AXES}),
                      'quality_issues': array(string), 'quality_notes': string, 'queries': array(query)})
    return record({'contexts': array(context)})


def normalize_response(value, batch):
    expected = {context['document_id']: context for context in batch}
    returned = {context['document_id']: context for context in value['contexts']}
    if expected.keys() != returned.keys() or len(value['contexts']) != len(returned):
        raise ValueError('Codex response did not cover exactly the requested context IDs')
    entries = []
    for identifier, source in expected.items():
        review = returned[identifier]
        axes = review['quality_assessment']
        if set(axes) != set(QUALITY_AXES) or not all(axes.values()):
            raise ValueError(f'Codex omitted quality assessment for {identifier}')
        originals = {q['query_id']: q for q in source['queries']}
        queries = {row['query_id']: row for row in review['queries']}
        if originals.keys() != queries.keys() or len(queries) != len(review['queries']):
            raise ValueError(f'Codex response did not cover the requested query IDs for {identifier}')
        entry = {k: source[k] for k in ('document_id', 'document_sha256', 'decomposition_version')}
        if source['previous_quality_review'] is None:
            entry['quality'] = {k: review[k] for k in ('quality_assessment', 'quality_issues', 'quality_notes')}
        known_ids = {p['id'] for p in source['propositions']}
        for qid, proposal in queries.items():
            if not all(proposal.get(key) for key in ('answerability_rationale', 'support_rationale', 'minimality_notes')):
                raise ValueError(f'Codex omitted a required semantic rationale for {qid}')
            derived = derive_support(proposal, known_ids)
            answerability, mapping = derived['document_answerability'], derived['mapping_status']
            if (answerability == 'insufficient_document' and mapping != 'not_applicable'
                    or answerability == 'ambiguous' and mapping != 'ambiguous'
                    or answerability == 'answerable' and mapping not in ('supported', 'decomposition_error', 'ambiguous')):
                raise ValueError(f'Codex used an inconsistent answerability/mapping pair for {qid}')
            if derived['support_sets'] and (not source['format_valid'] or not source['eos_reached'] or source['token_cap_hit']):
                raise ValueError(f'Codex mapped an unusable generated decomposition for {qid}')
            proposal.update(query=originals[qid]['query'], native_answers=originals[qid]['answers'])
            proposal.pop('query_id')
        entry['queries'] = queries
        entries.append(entry)
    return entries


def compact_prompt_batch(batch):
    evidence, aliases = [], {}
    for position, source in enumerate(batch, 1):
        document_alias = f'c{position:02d}'
        query_aliases = {f'q{i}': q['query_id'] for i, q in enumerate(source['queries'], 1)}
        aliases[document_alias] = (source['document_id'], query_aliases)
        context = {k: v for k, v in source.items() if k not in ('document_sha256', 'decomposition_version')}
        context['document_id'] = document_alias
        context['queries'] = [{**q, 'query_id': alias} for alias, q in zip(query_aliases, source['queries'])]
        evidence.append(context)
    return evidence, aliases


def restore_review_ids(response, aliases):
    for context in response['contexts']:
        if context['document_id'] not in aliases:
            raise ValueError('Codex returned an unrecognized context label')
        document_id, queries = aliases[context['document_id']]
        context['document_id'] = document_id
        for row in context['queries']:
            if row['query_id'] not in queries:
                raise ValueError('Codex returned an unrecognized query label for its context')
            row['query_id'] = queries[row['query_id']]
    return response


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_schema(value, schema):
    expected = {"object": dict, "array": list, "string": str}[schema["type"]]
    require(type(value) is expected, "Response field has an invalid JSON type")
    if expected is dict:
        require(value.keys() == set(schema["required"]), "Response object has missing or extra fields")
        for key, child in schema["properties"].items():
            validate_schema(value[key], child)
    elif expected is list:
        for item in value:
            validate_schema(item, schema["items"])
    if "enum" in schema:
        require(value in schema["enum"], "Response field has an invalid enum value")


def unique_object(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate keys in JSON response")
    return result


def validate_review_response(text, batch, aliases, schema):
    result = json.loads(text, object_pairs_hook=unique_object)
    validate_schema(result, schema)
    for context in result["contexts"]:
        require(all(value.strip() for value in context["quality_assessment"].values()),
                "Empty context quality assessment")
        for query in context["queries"]:
            require(all(query[key].strip() for key in
                        ("answerability_rationale", "support_rationale", "minimality_notes")),
                    "Empty query rationale")
            sets = query["support_sets"]
            require(len(sets) == len({frozenset(s) for s in sets}), "Duplicate support alternatives")
    rows = normalize_response(restore_review_ids(result, aliases), batch)
    ids = [qid for row in rows for qid in row["queries"]]
    require(sorted(ids) == sorted(q["query_id"] for context in batch for q in context["queries"]), "Inexact query coverage")
    return rows


def derive_support(proposal, known_ids):
    """Validate candidate sets; derive classification, never independent fact counts."""
    answerability = proposal.get('document_answerability', 'unreviewed')
    mapping = proposal.get('mapping_status', 'unreviewed')
    if answerability not in ('answerable', 'insufficient_document', 'ambiguous', 'unreviewed'):
        raise ValueError('Unknown document answerability')
    if mapping not in ('supported', 'decomposition_error', 'ambiguous', 'unreviewed', 'not_applicable'):
        raise ValueError('Unknown support mapping status')
    sets = proposal.get('support_sets', [])
    if any(not s or len(s) != len(set(s)) or not set(s) <= known_ids for s in sets):
        raise ValueError('Invalid or duplicate support proposition ID')
    sets = sorted({tuple(sorted(s)) for s in sets}, key=lambda s: (len(s), s))
    if any(set(a) < set(b) for a in sets for b in sets):
        raise ValueError('A proposed support set contains a sufficient proper subset')
    if sets and (answerability != 'answerable' or mapping != 'supported'):
        raise ValueError('Supports contradict answerability/mapping status')
    if mapping == 'supported' and not sets:
        raise ValueError('Supported mapping requires a candidate support set')
    if mapping == 'decomposition_error' and answerability != 'answerable':
        raise ValueError('Decomposition error requires an answerable document')
    sizes = [len(s) for s in sets]
    if sizes:
        label = 'single_support' if min(sizes) == 1 else 'multi_support'
    elif answerability == 'insufficient_document':
        label = 'insufficient_document'
    elif mapping == 'decomposition_error':
        label = 'decomposition_error'
    elif answerability == 'unreviewed' or mapping == 'unreviewed':
        label = 'unreviewed'
    else:
        label = 'ambiguous'
    return {'document_answerability': answerability, 'mapping_status': mapping,
            'support_sets': [list(s) for s in sets], 'support_cardinalities': sizes,
            'minimum_support_cardinality': min(sizes) if sizes else None,
            'support_type': label,
            'classification_rule': 'smallest candidate proposition-ID set; unrelated quality issues do not change cardinality'}
