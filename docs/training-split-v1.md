# Training split v1 policy

Frozen on 2026-11-28 before materializing assignments. This policy uses source
text and provenance. SupportQA answer/support fields, annotations and model
results are outside the matching and assignment inputs.

## Population and eligibility

Development rows come from the two train paths in `configs/benchmarks.json`.
Audit every native train row and context, including ineligible passages as
possible graph bridges, against every canonical SupportQA v1 document and
question. A development context node is the source and SHA-256 of its
original UTF-8 context. A test node is its canonical SupportQA document ID.
The native row table preserves file and zero-based index, SQuAD ID and exact
article title, source revision, raw context SHA-256 and graph node. NQ uses
the file and row index as a locator when no native ID exists.

Count tokens for the whole context with the locally pinned APE tokenizer
including specials, without padding or truncation. An eligible row has a
nonblank context of at most 128 tokens, a nonblank original question and at
least one nonempty answer at its exact native character offset. The inventory
reports each condition and all failures, including overlapping failures.

## Overlap and grouping

Normalization applies Unicode NFKC then casefold and takes the ordered
Unicode alphanumeric runs (Python regex `[^\W_]+`), with a single space
between runs. The original text and offsets remain authoritative. Link
identical raw context hashes, then identical nonempty normalized passages.
Also link all contexts carrying an identical nonempty native SQuAD title.
On canonical test documents use SQuAD validation occurrences for title links,
including any attached to documents selected under NQ provenance. Keep every
native occurrence of a development context and all its SQuAD titles.

For different normalized passages use sets of consecutive word trigrams.
Link pairs that share at least 10 distinct trigrams and meet either Jaccard
similarity of at least 0.80 (intersection over union) or containment of at
least 0.85 (intersection over the smaller set). The latter also detects a
substantial shorter passage inside a much longer one. It does not require
the shared trigrams to form one uninterrupted span. These lexical cutoffs
are chosen conservatively to catch copied or lightly edited passages without
requiring human judgments, test labels or model results. Numbers are retained
through normalization. Topic similarity and shared titles alone do not make
two passages duplicates.

Candidate retrieval covers every pair that can meet these thresholds. Order
unique normalized passages by increasing trigram-set size, then normalized
text. Order the grams of each passage by increasing document frequency,
then deterministic gram ID. Probe postings for every gram in the current
passage. Index only the first `n - ceil(0.80*n) + 1` grams of a passage with
`n` grams and at least 10 distinct trigrams. An accepted pair has to share
at least `ceil(0.80*n)` grams from its smaller set, so that overlap cannot
avoid the indexed prefix. Check actual intersections and integer thresholds.
Identical normalized texts are handled by their own link and share one
candidate index entry. Test-to-test links are included.

Audit repeated nonempty normalized questions using native or canonical
query IDs. A repeated question counts as a duplicate pair only with raw
exact, normalized exact or accepted trigram context evidence. Record other
repeated questions as question-only signals. Title alone does not support
a duplicate-pair decision. Question-only signals have no grouping or
exclusion effect.

Connected components use all context and article links. Group IDs hash the
lexically smallest node ID in the component. For any component touching
SupportQA exclude every development row in it. Record direct test links and
a deterministic shortest path through the saved graph for inherited
exclusions. Group and retain provenance before dropping duplicates or capping.

## Row selection and split

For eligible rows of a component clear of SupportQA, use normalized
passage and normalized question to deduplicate. When either normalization is
empty, fall back to that raw text. Prefer NQ then SQuAD, then source path,
then NQ numeric locator or SQuAD native ID, then numeric row index. Keep
at most two distinct eligible questions per normalized passage using that
same order. Keep the original context and answer offsets of the selected
native row. Two raw variants can survive under one normalized passage when
their selected questions differ. Near-duplicate passages are grouped and
their distinct questions remain eligible.

Target 10% validation by retained query count. For each source round the
target to the nearest whole query, with halves rounded up. Sort components
by descending retained query count, SHA-256 of `42|group_id`, then group ID.
In that order assign a whole group to validation only if it strictly decreases
the sum across available sources of absolute validation target error divided
by the source's retained query count. Use exact integer arithmetic and send
ties to train. Report achieved validation shares by query, exact raw
context and component overall and by source, plus the source query mix of
each split and the largest assigned group. A difference above two percentage
points from the target query share or from the overall source mix is material.

## Limits

The guarantee covers links detected by these rules. NQ Simplified lacks a
reliable article ID, so NQ article-level disjointness cannot be established.
Title aliases and article revisions may be missed. Lexical matching can
miss paraphrases, overlapping subspans below the containment threshold,
short edited passages and differently tokenized text. Shared templates
can produce conservative false positives, including through chains of
links. Unknown overlap with model pretraining is outside this audit.
