# Quantum scope audit

| Path / panel | Actual evaluation | Logical resources / settings | Relevant reference | Boundary |
|---|---|---|---|---|
| Fresh independent panel | Classical SA, local classical search and polish; direct PyVRP | 96 graphs, five local seeds, exchange m<=6, 8 reads x 32 sweeps, alpha 0/0.25 | Same initialization for local arms; independent full-CVRP PyVRP reference | No new QAOA/SQA or device run |
| Historical reserved panel | NumPy statevector QAOA and QAOA plus classical polish | 96 graphs, seed 0, alpha 0, p=1, <=16 logical qubits, 4 COBYLA starts, exact expectation optimization, 1024 terminal samples, keep <=50 distinct low-energy states | Exact local reconstruction reference, classical restarts, uniform retained-state control | Historical repeated-use panel; terminal samples are not physical expectation-estimation shots |
| Historical SQA development | Classical path-integral Monte Carlo | 430 exchange subproblems from 72-graph archive, seed 0, alpha 0, nominal .25s solver cap | Timed SA and classical local search | Separate panel, conditional SQA excess excludes 36 failures; no hardware latency |
| Development resource audit | Matrix/bit counts of existing exchange QUBOs | 32 frozen exchanges per size, alpha .25, slack included | Hypothetical historical 16-bit cutoff | Coverage calculation, not new quantum execution |
| Future constrained quantum path | Literature-motivated proposal only | Compact constraints, feasible-state mixers, physical-device/noise/shot evaluation | Would need matched baseline and new protocol | Unimplemented and untested in this study |

Canonical sources: `outputs/phase6_20261001/final/reserved_t6_t9/rows.jsonl`,
`outputs/phase6_20261001/experiment_development_sqa/rows.jsonl`, their archived
summaries, `research/experiment_plan/protocol_frozen.json`, and ER logical resources.
Table captions and pipeline distinguish historical from fresh paths. Cross-panel
gap values are not pooled. Quantum-compatible means an explicit binary quadratic
model usable through a QUBO/Ising solver interface; it does not establish circuit
depth, embedding feasibility, hardware performance or future competitiveness.

Method-specific alpha check: the SQA archive summary records a shared alpha=0.5
CLI option. In `scripts/run_refinement_experiment.py`, this option is applied
only to the `sa_qubo_bias` replacement; SQA is constructed with its default
disabled `DiffusionBiasConfig`. Therefore the reported SQA row is effectively
alpha zero. QAOA's historical constructor is likewise unbiased. Shared options
are not treated as evidence that a backend actually used a coefficient bias.
