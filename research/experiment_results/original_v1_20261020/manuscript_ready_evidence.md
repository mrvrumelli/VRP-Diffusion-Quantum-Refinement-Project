# Verified numerical evidence for later manuscript review

This is an evidence index, not a manuscript. All statements below come from individual source rows.

- Fresh primary: 96 independent base graphs (32 per N20/N50/N100), five solver seeds,
  alpha 0.25 versus 0; paired mean gap difference -0.131230 percentage points,
  95% stratified graph-bootstrap CI [-0.320941, 0.032141]. Verdict: inconclusive.
  Sources: rob_07/recovered/graph_rows.jsonl, primary_paired_graph_rows.csv, primary_confidence_intervals.csv.
- Development: 24 graphs, 96 exchange subproblems; exact energy-argmin
  regret 0.06708266 versus 0.05338838;
  worsened 5,
  improved 9, unchanged 82.
  Sources: development/enumerations.jsonl, development/fidelity_results.csv, fidelity_paired.csv.
- Historical reserved baseline/T1/T3 gaps: 19.2154416551%, 9.6880227177%, 4.1369893669%;
  96 graphs. These are recovered archived results, not fresh measurements.
  Source: aud_00/historical_recomputed.csv and its per-row source paths.
- 36 exhaustive symbolic/implementation check configurations passed, including slack constants;
  108 existing tests passed, one skipped. Source: mat_01/checks.json, validation.json.

Definitions: reference gap=100*(feasible true Euclidean cost - fixed heuristic reference)/reference.
Positive minus zero negative favors diffusion bias. Enumeration optimum is only best assignment
under deterministic sorted-membership nearest-neighbor plus 2-opt reconstruction. P predicts
same-route
membership; decision variables are y assignments or x one-hot positions. SA and all new experiments
are classical CPU/GPU computations; no new quantum hardware or statevector measurements occurred.

Reviewable figures (PNG/SVG/PDF) and source CSVs: figures/fidelity_paired_regret,
figures/fidelity_rho, figures/energy_counterexample, figures/prior_reliability,
figures/repair_raw_feasibility, figures/primary_paired_ci, figures/quality_time_frontier.
Rebuild all with `.venv/Scripts/python.exe research/experiment_plan/scripts/build_reports.py`.
Tables: main_results.csv, fidelity_results.csv, ablation_results.csv, repair_results.csv,
timing_results.csv, prior_paired_contrasts.csv and secondary_contrasts.csv.
All claims beyond this measured protocol require separate evidence; no novelty or superiority
claim is approved merely by including a table here.

Logging recovery: the original run stopped on a missing raw energy (NaN). The original prefix is preserved. Missing measurements were serialized as null; complete graphs were retained and only incomplete graphs resumed with identical scientific settings. See rob_07/resume_01/recovery_manifest.json and rob_07/recovered/finished.json. No hyperparameter or model changed.

## Additional verified practical findings

Direct PyVRP at its 3s requested budget used mean 3.041559s per graph and achieved mean heuristic-reference gap 0.001124%. Guided positive-bias SA used mean 3.398259s including prior inference, construction and refinement, with mean gap 15.907877%. Direct PyVRP dominated this arm on both observed mean quality and time. The learned refinement pipeline is not practically competitive with this direct classical solver under these tested budgets.

On development fixed-read controls, actual diffusion minus geometry mean reconstructed cost difference was -0.000015977, 95% graph-paired CI [-0.004183353, 0.004496507]. This interval includes zero, so added learned information beyond this geometry control is not established.

Sources: timing_results.csv, prior_paired_contrasts.csv, and their linked raw rows. Pure model-loading latency and training amortization remain unmeasured; see research/experiment_plan/timing_and_schema_notes.md.
