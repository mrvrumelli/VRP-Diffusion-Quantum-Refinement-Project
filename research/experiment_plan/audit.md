# Implementation and evidence audit

All new work is in research/. Original checkpoints, inputs, baseline freeze, archived rows,
protocols and production source were preserved. Commit `3c0cb684546ee5e048f6f7e273c556f31bf50c20`; exact final experiment
source hashes in protocol_frozen.json, and initial environment in environment.json.

Trace every function to its start/end line in code_traceability.csv. Exchange build_exchange_qubo
contains insertion, dispersion and capacity penalties; qubo_bias._exchange_bias_parts contains
affinity (empty fixed set: 0.5), positive-insertion mean scale, probability/confidence costs;
exchange_bias_terms expands the diagonal and upper-triangle coefficients with constants.
build_biased_exchange_qubo widens the capacity penalty by an absolute bias-span bound.
Reorder x[i,p] has k^2 variables; exchange y[i] plus active bounded slack. P is fixed input.

Cost: continuous Euclidean closed depot tours; no added vehicle cost; unlimited fleet; no split
deliveries. Every customer appears exactly once. Empty routes cost zero and are dropped between
rounds. PyVRP optimizes distances rounded after scaling by 1000; all reported costs and common
references are rescored using continuous Euclidean distances. No CVRPLIB convention is implied.

alpha=0 disables added QUBO bias and its penalty widening, while prior-guided construction and
selection remain available. SA returns one state per read, energy sorted, with duplicates.
_best_exchange repairs every state, deduplicates repaired assignments, then ranks by true cost;
it does not return the minimum-energy state. Repair minimizes geometric surrogate move cost,
independent of P and alpha. Reorder repair uses exact subset DP with Hamming-agreement priority
and path-cost tie-break, not a physical annealer. Acceptance independently validates the full
solution and requires true cost < incumbent - 1e-9. A stale exchange may be re-extracted after
earlier changes; adaptive full-loop neighborhoods are not identical across arms.

QAOA/RandomQUBOSampler use a separate retained-unique-energy rule and 16-qubit limit; see
quantum/qaoa_solver.py function map. Statevector expectation calls include optimizer effort;
physical finite-shot expectation timing was not measured. New QAOA/SQA runs are NOT_RUN.

Historical source rows recomputed: reserved baseline 19.2154416551%, T1 9.6880227177%,
T3 4.1369893669%, each 96 independent graph IDs. OOD has 72 graph IDs. These are archived
measurements, never new re-runs. historical_recomputed.csv distinguishes classical configurations
by source path even when solver names coincide. All per-graph final route costs and feasibility
were checked. Historical SA and QAOA retained alpha=0; positive objective effects were development
explorations. See original protocol and code defaults rather than interpreting its unused alpha
CLI value as an active bias. 89 archived file hashes checked;
0 mismatches. Checkpoint hashes match baseline freeze.

Original manuscript PDF not found. docs/article/main.tex exists; no new manuscript was written.
No new training. Fresh graphs were generated only after protocol freeze; old development,
validation, reserved and OOD coordinate-demand fingerprints were compared. This is not an
exhaustive content scan of every historical training file; independence derives from the new
seed stream. Known input file/prior SHA checks are in evidence_inventory.csv.

Timing measurements include observed machine load. Timed fixed-subproblem controls constrain
sampling time (at least one read; can overshoot), then retain at most eight states for repair.
Classical timed controls include reconstruction, so their solver-time clocks are not identical
to SA sampling clocks. End-to-end runtime and the quality/time frontier expose this difference;
no exact runtime equivalence claim is warranted. Full loops use effort-matched read/sweep caps,
not fixed wall-clock stopping. Two direct PyVRP budgets use one seed each; five seeds for SA/LS.
