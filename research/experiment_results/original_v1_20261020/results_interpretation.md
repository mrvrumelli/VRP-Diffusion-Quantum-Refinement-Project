# Results interpretation

Frozen primary fresh-panel result: **inconclusive**. Positive-alpha minus no-bias mean
heuristic-reference gap difference = -0.131230 percentage points,
graph-paired 95% CI [-0.320941, 0.032141], 96 fresh independent graphs, five solver seeds each.
Selected alpha=0.25; only the objective bias and its necessary penalty widening change
in the primary pair. No additional model training or quantum-device execution occurred.
CI containing zero is inconclusive, not equivalence. Per-size and absolute cost effects are
in primary_confidence_intervals.csv, seed effects in solver_seed_variation.csv.

Development fidelity used 24 graphs and 96 frozen exchange subproblems.
Mean subproblem regret at energy argmin: alpha0 0.06708266, positive
0.05338838.
Mean Spearman rho: alpha0 0.374422, positive 0.418439.
Bias worsened regret on 5, improved it on
9, and left it unchanged on
82.
The surrogate is imperfect even with exact minimization; inspect the counterexample and
fidelity_paired.csv. Bootstrap graph-mean regret difference:
-0.01369428,
95% CI [-0.032196874940931305, 0.0021461860737352306]. Selection on this development panel makes its effect estimates
exploratory and optimistic; the fresh protocol provides the independent check.

Learned-information evidence is conditional: actual versus shuffled/flat/geometry/no-bias and
penalty-only paired contrasts are in prior_paired_contrasts.csv. An oracle reference-membership
matrix is diagnostic only, excluded from alpha selection and deployment. No positive-alpha
effect alone establishes that neural diffusion adds information. Calibration is measured against
heuristic-reference membership, not unique true labels or certified optima. Alternative high-quality
route partitions are possible. No temperature recalibration was silently applied.

First-round common-pool factorial and full adaptive loops are separately reported. Actual prior
still influences the candidate pool in all arms; this tests ranking within a shared P-informed
eligible pool, not complete independence of neural selection. Full loops diverge after moves.
Repair/raw feasibility, lowest-energy candidate, best reconstructed candidate, top-4 energy states,
retained incumbent and repair times are in repair_results.csv and sample-level records. Missing
raw feasible candidate costs are null. Conditional raw-to-repaired gain cannot be interpreted as
a standalone randomized effect of repair. Energy decreases across differently biased objectives
are not comparable evidence of routing improvements.

Direct PyVRP and all six fresh arms appear in quality_time_frontier and timing_results.csv.
Compare cost and additional elapsed time together; the eight-read/32-sweep, three-round results
do not establish competitiveness for larger budgets. A same-sampling-time comparison excludes
repair from the stopping clock and is not equal end-to-end effort. SA fixed-count and timed
results are labeled separately; classical timed search includes reconstruction and may overrun.

Supported: implemented fixed-prior coefficient construction; correctness on tested states;
measured effects under this frozen low-budget protocol. Unproven: SOTA, global CVRP optima,
real quantum advantage, broad distributional generalization, superiority across training seeds,
or any proposed-v2 formulation. All secondary contrasts are exploratory with no multiplicity
correction; do not rebrand a favorable secondary result as confirmatory. Historical rows were
verified rather than re-measured. Training runtime/amortization and new OOD/CVRPLIB studies
remain unrun, explicitly recorded in the registry.

No publication manuscript was written. This evidence package is ready for user review, subject
to its recorded PARTIAL/NOT_RUN items; it must not be described as every requested matrix cell run.

Logging recovery: the original run stopped on a missing raw energy (NaN). The original prefix is preserved. Missing measurements were serialized as null; complete graphs were retained and only incomplete graphs resumed with identical scientific settings. See rob_07/resume_01/recovery_manifest.json and rob_07/recovered/finished.json. No hyperparameter or model changed.

## Additional verified practical findings

Direct PyVRP at its 3s requested budget used mean 3.041559s per graph and achieved mean heuristic-reference gap 0.001124%. Guided positive-bias SA used mean 3.398259s including prior inference, construction and refinement, with mean gap 15.907877%. Direct PyVRP dominated this arm on both observed mean quality and time. The learned refinement pipeline is not practically competitive with this direct classical solver under these tested budgets.

On development fixed-read controls, actual diffusion minus geometry mean reconstructed cost difference was -0.000015977, 95% graph-paired CI [-0.004183353, 0.004496507]. This interval includes zero, so added learned information beyond this geometry control is not established.

Sources: timing_results.csv, prior_paired_contrasts.csv, and their linked raw rows. Pure model-loading latency and training amortization remain unmeasured; see research/experiment_plan/timing_and_schema_notes.md.
