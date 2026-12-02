# Correction-model behavior analysis

For new correction-model cohorts, use the versioned standard workflow documented
in `studies/correction_behavior/PROTOCOL.md`. Add model runs to a cohort manifest;
do not fork the old hardcoded correction_reproduction runners. Run the full
behavior modules together on the same natural generations. Preserve checkpoint
hashes, graph/query identities and per-seed results. Mark missing controls and
incomplete jobs explicitly; never substitute a historical shallower baseline.
Analysis runs use GPU0 unless the user gives a different assignment. Navigation
training, artificial-error intervention and probe training are separate studies.

Deprecated cohort: `dfs_depth_rate_20261031` (6/9 layers, 30/60/90%, seeds0/1)
and every derivative under `depth_rate_20261101` were withdrawn by the user on
2026-11-02. Do not use these checkpoints/results/figures as evidence, baselines,
donors or training initialization. Preserve them only for provenance. The shared
behavior workflow remains available for independently validated future cohorts.


## Final-answer reporting convention (user requirement, 2026-11-04)

All future reports of navigation/reachability **final answers** must include
TP, TN, FP, FN and support, precision, recall, F1, specificity, balanced accuracy,
and full-sample accuracy. Do not substitute MISTAKE detection or CoT legality
for final-answer classification. Positive = reachable (YES); negative =
unreachable (NO). Report separately by graph setting and model group/seed.

Only valid binary answers enter the conventional confusion matrix. Report invalid,
missing or truncated answers separately by true class; do not silently drop them
or recode them as NO. Full-sample accuracy counts them as failures; also report
answer coverage and all-positive-support recall TP/(TP+FN+invalid_positive).
Conventional recall remains TP/(TP+FN), over valid answers. Explicitly label each
metric's denominator. Zero denominators are N/A, never assumed 0 or 100%.
For positive-only tests, TN=FP=0 observed, negative support=0; specificity and
balanced accuracy are N/A, and precision/F1 cannot establish negative-class
performance. Label positive-only results prominently. Include mixed positive /
negative tests before claiming full binary classification performance; do not
launch new evaluation or change the frozen population merely to fill a table.


## Evaluation population default (user update, 2026-11-04)

The earlier user instruction to report reachable/positive examples only is revoked.
All NEW final-answer evaluations and result reports must include BOTH reachable
and unreachable queries. Report positive-only, negative-only and combined results
separately by graph setting and model/seed, using the final-answer confusion and
metric convention above. Record class counts and sampling ratio; never silently
filter label=1 or claim that a positive-only result covers the full task.
Use the complete predefined test population; if subsampling is needed, select a
fixed stratified subset from both classes and state the ratio. Do not cherry-pick
by model output. CoT behavior analyses should also retain the class split.

Existing positive-only frozen cohorts remain historical positive-only results;
do not relabel them as mixed evaluations or overwrite their manifests/caches.
Their legacy behavior runner (protocol v1/v2) hardcodes positive queries and
label=1; it is NOT a valid entry point for a new mixed-population evaluation.
Implement/use an explicitly mixed-population protocol and label-aware replay
before launching a new behavior cohort. This preference update does not itself
request launching new inference or training.


## Final-answer visualization convention (2026-11-05)

Use TP/TN/FP/FN four-quadrant confusion matrices as the primary navigation-answer
result figures. A scalar accuracy bar chart does not replace this visualization.
Show counts, clearly defined percentage denominators, and invalid answers outside
the matrix. Preserve graph-setting, depth, error-rate and seed comparisons; label
seed-exclusion summaries as sensitivity analyses and retain full-seed results.
