# Editorial revision plan

Scope: current original-v1 evidence only; 20 October 2026. This is an editorial
revision, with plots derived from existing enumerations. No model fitting,
solver evaluation, alpha selection or experimental protocol changes are authorized.

The complete pre-edit working-tree paper is copied into `baseline/` and hashed in
`baseline_manifest.json`. No manuscript `main.pdf` exists at baseline. No installed
LaTeX compiler was found; compilation and page inspection will be attempted again
and their actual status recorded, never inferred from static checks.

1. Check numerical claims against canonical recovered fresh outcomes, development
   fidelity/control rows, historical solver rows and the frozen protocol. Keep
   result-source and quantum-scope registers before rewriting.
2. Use the title *Diffusion-Conditioned QUBO Refinement for Capacitated Vehicle
   Routing: Formulation and Benchmark Evaluation*. Lead with coefficient mapping,
   representation-to-objective analysis, and benchmark-oriented solver characterization.
3. Make abstract and headline fidelity use the same graph-weighted denominator.
   Preserve the independent primary estimate and interval, every relevant control,
   and compact factual classical comparisons. Avoid repeated negative scorecards.
4. Separate the mathematical formulation, solver-independent interface and
   experimental protocol. Keep equations and parameter values unchanged. Explain
   the roles of exact local, LS/SA, direct PyVRP and historical simulated solvers.
5. Add a deterministic, outcome-independent formation example and a graph-paired
   fidelity distribution from frozen records. Preserve the selected counterexample
   as a supporting diagnostic, with explicit selection provenance.
6. Refresh primary-source literature verification and add a compact comparison
   table. Treat reconstruction-aware learning and feasible mixers as future work.
7. Rebuild manuscript assets only; check input hashes, numerical invariants,
   citations, dependencies and figure previews. Record compiler/page-review gaps.

Research source, raw/aggregated results, manifests, checkpoints and datasets remain
outside the edit scope. The separate reconstruction-aligned research prompt is
not executed. Final review records distinguish completed source/figure work from
unavailable compiled-page checks.
