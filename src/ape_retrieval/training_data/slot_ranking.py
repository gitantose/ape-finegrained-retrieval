"""Schedule and score the shared APE ranking objectives."""

from collections import Counter

def supervision_slots(alternatives, reliable_mapping, reviewed_irrelevant, excluded_slots=()):
    """Build masks from already validated assignments and independent irrelevance evidence."""
    protected = {reliable_mapping[p] for alternative in alternatives
                 for p in alternative if p in reliable_mapping}
    positives = [tuple(reliable_mapping[p] for p in alternative)
                 for alternative in alternatives if alternative and all(p in reliable_mapping for p in alternative)]
    negatives = {reliable_mapping[p] for p in reviewed_irrelevant if p in reliable_mapping}
    return positives, protected, negatives - protected - set(excluded_slots)


def ranking_queries(split, validation_reason):
    return [(qid, q) for qid, q in sorted(split.queries.items())
            if validation_reason(q, split.contexts[q.context_id]) == "eligible"]


def comparison_batches(documents, queries, config, epoch):
    """Match document updates while distributing one query pass over those updates."""
    import math
    import random

    docs, questions = documents.copy(), queries.copy()
    random.Random(config["seed"] + 2 * epoch).shuffle(docs)
    random.Random(config["seed"] + 2 * epoch + 1).shuffle(questions)
    width = config["document_batch_size"]
    steps = math.ceil(len(docs) / width)
    for i in range(steps):
        yield docs[i * width:(i + 1) * width], questions[i * len(questions) // steps:(i + 1) * len(questions) // steps]


def weak_masks(alternatives, mapping, seed, epoch, query_id, limit):
    import random

    eligible_ids = sorted(mapping.keys() - set().union(*alternatives))
    positives, _, survivors = supervision_slots(alternatives, mapping, eligible_ids)
    candidates = [p for p in eligible_ids if mapping[p] in survivors]
    generator = random.Random(f"{seed}/{epoch}/{query_id}")
    negative_ids = generator.sample(candidates, min(limit, len(candidates)))
    return positives, [mapping[p] for p in negative_ids]


def alternative_loss(scores, positives, negatives, arm, settings, *, components=None, scale=1.0):
    import torch
    from torch.nn import functional as F

    if not positives or not negatives:
        return None
    negative = scores[negatives]
    losses, mixture_terms = [], []
    for group in positives:
        positive = scores[list(group)]
        if arm in ("hinge", "hinge_listwise"):
            hinge = (settings["hinge_margin"] + negative[None, :] - positive[:, None]).relu().mean()
        if arm in ("listwise", "hinge_listwise"):
            logits = torch.cat((positive.min(dim=0).values.reshape(1), negative)) / settings["listwise_temperature"]
            listwise = -F.log_softmax(logits, dim=0)[0]
        if arm == "hinge":
            loss = hinge
        elif arm == "listwise":
            loss = listwise
        elif arm == "hinge_listwise":
            loss = 0.5 * hinge + 0.5 * listwise
            mixture_terms.append((hinge, listwise))
        elif arm == "slot_bce":
            logit_scale = settings["bce_logit_scale"]
            loss = (F.softplus(-logit_scale * positive).mean() + F.softplus(logit_scale * negative).mean()) / 2
        else:
            raise ValueError(f"Unknown ranking arm: {arm}")
        losses.append(loss)
    value, selected = torch.stack(losses).min(dim=0)
    if components is not None and arm == "hinge_listwise":
        hinge, listwise = mixture_terms[int(selected)]
        components["hinge"] += hinge.detach().item() * scale
        components["listwise"] += listwise.detach().item() * scale
    return value


def ranking_batch(model, batch, contexts, means, tokenizer, config, device, epoch):
    """Encode local query/context pairs and freeze their matching for this microbatch."""
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    from ape_retrieval.supportqa.diagnostics import assignment
    from ape_retrieval.training_data.finetuning import read_query, tokenize

    docs = list(dict.fromkeys(q.context_id for _, q in batch))
    positions = {key: i for i, key in enumerate(docs)}
    context_ids, context_mask = tokenize([contexts[key].text for key in docs], tokenizer, config["ape_token_limit"], device)
    raw, activity = model(context_ids, context_mask)
    slots = normalize(raw, dim=-1)
    mappings = {}
    threshold = config["reference_resolved"]["activity_threshold"]
    with torch.no_grad():
        for i, key in enumerate(docs):
            best = activity[i].sigmoid()
            active = (best > threshold).nonzero().flatten().tolist() or [int(best.argmax())]
            propositions = contexts[key].propositions
            teacher = normalize(torch.from_numpy(np.stack([means[text] for _, text in propositions])), dim=-1)
            similarities = (teacher @ slots[i, active].detach().cpu().T).numpy()
            # The pinned natural development scorer uses the full finite assignment.
            mappings[key] = {propositions[p][0]: active[j] for p, j in assignment(similarities)}
    ids, mask = tokenize([q.text for _, q in batch], tokenizer, config["ape_token_limit"], device)
    query_vectors = read_query(model, ids, mask, config["query_slot_index"])
    queries = normalize(query_vectors, dim=-1)
    scores = (slots[[positions[q.context_id] for _, q in batch]] * queries[:, None, :]).sum(-1)
    settings = config["slot_comparison"]
    masks = [weak_masks(q.alternatives, mappings[q.context_id], config["seed"], epoch, qid,
                        settings["negative_limit"]) for qid, q in batch]
    return scores, masks, query_vectors


def ranking_step(model, batch, contexts, means, tokenizer, config, device, epoch, *, components=None,
                 cls_targets=None, joint_losses=None, probe=None):
    """Accumulate bounded microbatches on a fixed scheduled-query denominator."""
    import torch

    from ape_retrieval.training_data.finetuning import batches, query_cls_loss

    settings = config["slot_comparison"]
    totals = Counter()
    loss_sum = cls_sum = 0.0
    for chunk in batches(batch, config["query_batch_size"]):
        scores, masks, query_vectors = ranking_batch(model, chunk, contexts, means, tokenizer, config, device, epoch)
        values = []
        for row, (positive, negative) in zip(scores, masks, strict=True):
            totals["scheduled"] += 1
            if not positive:
                totals["no_complete_mapping"] += 1
            elif not negative:
                totals["no_negative"] += 1
            else:
                totals["used"] += 1
                totals["sampled_negatives"] += len(negative)
                values.append(alternative_loss(row, positive, negative, settings["arm"], settings,
                                               components=components, scale=1 / len(batch)))
        terms = {}
        if values:
            total = torch.stack(values).sum() / len(batch)
            if not bool(torch.isfinite(total)):
                raise RuntimeError("Nonfinite ranking loss")
            terms["hinge"] = settings["ranking_weight"] * total
            loss_sum += total.detach().item()
        if cls_targets is not None:
            texts = [q.text for _, q in chunk]
            raw_cls = query_cls_loss(query_vectors, texts, cls_targets) * (len(chunk) / len(batch))
            if not bool(torch.isfinite(raw_cls)):
                raise RuntimeError("Nonfinite query CLS loss")
            terms["cls"] = config["query_weight"] * raw_cls
            cls_sum += raw_cls.detach().item()
            totals["cls_scheduled"] += len(chunk)
        if probe is not None:
            for name, term in terms.items():
                gradient, = torch.autograd.grad(term, model.slot_queries, retain_graph=True)
                norm = gradient.norm().item()
                if not bool(torch.isfinite(gradient).all()):
                    raise RuntimeError(f"Nonfinite {name} student slot-query gradient")
                probe[name] = max(probe.get(name, 0), norm)
        if terms:
            sum(terms.values()).backward()
    if joint_losses is not None and batch:
        joint_losses["query_cls"] = cls_sum
    return loss_sum if totals["used"] else None, totals
