# SupportQA semantic annotation v1

The Codex reviewer sees the original context, all generated propositions with
stable IDs, and each selected original question and native answers. Review each
context once. Hide retrieval scores, model predictions and source titles.

1. Compare the decomposition with the entire source. Record an assessment of
   faithfulness, atomicity, completeness, duplication, preserved qualifiers and
   unresolved references. Identify affected proposition IDs and quote the
   relevant original span or record source offsets where feasible. Preserve the
   model output, including malformed, capped and incomplete output.
2. Determine whether the original context provides a complete answer to each
   question. Check identity, time, conditions, attribution, negation and list
   completeness. A native answer offset establishes only an occurrence. Record
   disagreement with native answers and handle fragments or damaged referents
   explicitly. Use only the supplied context to judge answerability.
3. Judge each support set from its generated text. The source verifies faithfulness
   and cannot supply a missing premise. Include identifying propositions needed
   to resolve generic entities. Treat all facts in one ID as one support unit.
   For each candidate set, explain how it answers every constraint and why
   removing any member makes it insufficient. Re-scan every other proposition
   for singleton, duplicate and compositional alternatives. Preserve every
   defensible inclusion-minimal set, including sets of different sizes. Mark
   genuine uncertainty as ambiguous and record the unresolved issue. An unrelated
   decomposition error can coexist with a sufficient faithful set.
4. Record source answerability as `answerable`, `insufficient_document`,
   `ambiguous` or `unreviewed`. Record support mapping as `supported`,
   `decomposition_error`, `ambiguous`, `not_applicable` or `unreviewed`. When
   a parsing or generation failure leaves an answerable source without usable
   evidence, record decomposition error and the operational failure separately.
   Preserve unreviewed cases. The validator derives single/multi from the smallest
   sufficient set and keeps each alternative's cardinality.

Each batch records reviewed IDs, source and raw-output hashes, reviewer identity,
annotation protocol hash, individual answerability and sufficiency rationales,
and the alternative-set assessment. Use versioned corrections that refer back to
the reviewed record. Reuse pilot-v3 silver labels with original provenance for
exactly compatible contexts and questions. Flag ambiguous pilot boundary choices
that require adjudication. All review remains automatic silver; human acceptance
is pending.
