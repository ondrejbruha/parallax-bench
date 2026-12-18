# Dataset v2 (draft, 2026-12-18)

## Corpus

The first 12 manifest entries preserve the v1 snapshots of GDPR, the AI Act,
NIS2 and DORA. The other 46 acts are directives outside both v1 and smoke.
The [selection](celex_ids.txt) includes related acts on digital services,
consumer rights, procurement, finance, employment, energy and the environment.
It uses original acts, so answers may differ from current law.

The build used the local v1 cache. EUR-Lex returned empty HTTP 202 responses
for direct requests during collection. A fresh fetch of the v1 entries
therefore depends on EUR-Lex availability.

For each new CELEX ID, request
`https://publications.europa.eu/resource/celex/{id}` with
`Accept-Language` set to `ces`, `eng` or `deu` and `Accept` set to
`application/xhtml+xml`, falling back to `text/html`. The manifest records
the resolved HTTPS CELLAR document URLs. Hash the raw bytes with SHA-256,
decode as UTF-8 and apply `parallax_bench.fetch.extract` (v1). The text hash
binds each snapshot. All 138 new URLs passed a second text hash check.
Use the manifest for replay. The standard manifest builder targets EUR-Lex
and does not perform this CELLAR lookup.

© European Union, [EUR-Lex](https://eur-lex.europa.eu/) and
[Publications Office](https://publications.europa.eu/), reused under
Commission Decision 2011/833/EU. Texts stay in the local corpus store.

## Queries and judgments

Each act contributes one English question and Czech and German translations.
For each v1 act, the first group in v1 file order retains its IDs, wording
and [model metadata](../v1/generation.md). Only the query set version changes.
Groups q00041 through q00086 follow the remaining CELEX list in order.

OpenAI Codex composed and translated the 46 new groups interactively on
2026-12-18. No separate generation API or reusable prompt was used.
The task was to ask about a specific rule in the original act without
naming it, then preserve its meaning in both translations. The JSONL file
is the fixed record of the wording. All groups have English as the pivot.

Each qrels row assigns relevance 1 to the source CELEX for that variant.
These are source-based labels. Independent reviewers have yet to check
translation equivalence and whether other acts also answer each question.
There is no native sample. With one group per act and mixed generators,
scores are exploratory and cannot be compared directly to v1 aggregates.
