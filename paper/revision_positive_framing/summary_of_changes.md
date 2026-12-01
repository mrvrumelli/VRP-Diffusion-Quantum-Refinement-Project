# Narrative revision summary

New title: **Diffusion-Conditioned QUBO Refinement for Capacitated Vehicle Routing:
Formulation and Benchmark Evaluation**.

The earlier paper organized its opening around an unresolved routing gain and
classical dominance. The revised opening explains a concrete translation from
fixed learned membership to assignment coefficients and routes. Contributions now
cover (1) formulation/interface, (2) representation-to-objective analysis, and
(3) benchmark-oriented solver characterization. These claim actual method and
analysis, without inventing binary semantics or asserting priority.

The abstract uses graph-weighted development Spearman 0.367 to 0.410 and the
paired +0.043 CI[0.022,0.068], explicitly post-selection. Its independent contrast
remains -0.131 gap percentage points, CI[-0.321,0.032], unresolved. All prior,
random, classical and PyVRP outcomes remain accessible. Results give the practical
comparison clearly; the discussion explains each benchmark's different role.

A separate framework section distinguishes formulation from backend, adaptive
search from frozen controls, and fresh SA from historical simulated QAOA/SQA.
The pipeline uses a dashed historical branch. A structurally selected formation
example shows P, affinities, linear/pair changes, capacities and reconstruction.
A 24-graph fidelity distribution replaces the counterexample as the main
empirical illustration; the original selected disagreement remains in the
appendix. Historical QAOA wall time is newly tabulated from existing raw rows,
excluding neural inference; it is not a new run or a comparable fresh total.

The discussion follows four technical questions: influence on energy, transfer
through reconstruction, lessons from classical references, and next bounded
quantum-compatible experiments. Reconstruction-aligned coefficient learning,
compact constraints and feasible mixers are explicitly future work.

Three primary-source references and a compact mechanism-comparison table strengthen
attribution. A denominator presentation mismatch is resolved without changing
data. The SQA global alpha option is checked against backend construction and
documented in the citation/scope audits. No experimental conflict required changing
a result. Frozen research artifacts/checkpoints are not edited.

Baseline and source hashes, before/after claim matrix, result map, equation/table
invariant checks, unified source diff and modified-file list provide reviewability.
Static and figure checks do not substitute for compiling manuscript pages. No
compiler or manuscript PDF was found, so compiled-page QA remains outstanding.
