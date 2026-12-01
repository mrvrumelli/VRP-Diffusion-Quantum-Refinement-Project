# Changes from the 7 October draft

The exact prior TeX and README are preserved in `paper/archive/`. The IDE entry
`docs/article/main.tex` includes the canonical revised manuscript.

- **Title/narrative:** changed to *A Controlled Study of Diffusion-Guided Local QUBO
  Optimization for Capacitated Vehicle Routing*, following weak/inconclusive
  guidance evidence rather than claiming a superior solver.
- **Promoted:** fixed-prior coefficient algebra, constant/slack semantics, span
  assumptions, exhaustive fidelity, neutral/geometric controls, independent primary
  contrast and direct classical competitor.
- **Downplayed:** standard neural internals and inherited CMD/POMO mechanisms,
  hybridization as novelty, favorable exploratory bias effects, quantum simulation
  as a principal contribution.
- **Variables:** y assigns customers and slack encodes capacity; x encodes positions;
  P remains fixed. No matrix-variable encoding or new formulation was introduced.
- **Old/new separation:** 96 old reserved and 72 old spatial graphs are historical.
  Fresh evidence uses 96 new graphs, 32 per N, five seeds and six arms; development
  fidelity uses 96 fixed exchanges from 24 graphs. Old larger-loop costs are not
  paired with fresh smaller-loop timings.
- **Primary result:** alpha .25 versus zero is inconclusive, −.131 gap pp with
  CI[−.321,.032]. Negative selector and direct PyVRP findings are included.
- **Math corrections:** positive-insertion mean scale, empty-set affinity .5,
  constant offsets, active zero-slack cases, capped coverage, penalty widening and
  a conditional ground-state proof. Fixed membership does not freeze visit order.
- **Statistics:** graph/seed/neighborhood units and graph/subproblem weights are
  explicit. Constant correlations stay missing. Local exact reconstruction
  references and global CVRP optima are distinct.
- **Figures/tables:** vector pipeline, actual worked exchange, energy/cost scatter,
  primary CIs, quality/time frontier, repair and calibration. Classical one/five
  starts are separately summarized instead of pooling their budgets.
- **Quantum:** new QAOA/SQA unrun; older alpha-zero simulations are secondary.
  Missing SQA excess denominators and absent physical shot timing are explicit.
- **References:** primary records verified for CMD/DIFUSCO, attention/POMO,
  NeuRewriter/delegation/NeuroLKH, HGS/SWAP*, PyVRP, QUBO modeling, warm-start
  QAOA and Holliday–Osaba–Luu hybrid CVRP. No guessed release or priority claim.
- **Method changes from writing:** none. Scientific code, checkpoints, protocols,
  raw files and ledgers are preserved. Paper-only scripts validate and summarize.
- **Missing evidence:** new OOD/CVRPLIB and quantum arms, model-seed/complete training
  cost studies, pure loading latency and a full new reorder solver matrix remain
  absent and disclosed.
- **Recovery:** original NaN-writer prefix retained; complete recovered paths and
  exact overlap checks documented. No retuning or method change occurred.
- **Build/metadata:** full TeX compilation and page layout remain unverified without
  a TeX installation. Existing short author names retained; full author metadata
  and target venue need author confirmation.

No commit, submission, public posting or external communication was performed.

## Subsequent editorial revision

The current title is *Diffusion-Conditioned QUBO Refinement for Capacitated
Vehicle Routing: Formulation and Benchmark Evaluation*. The pre-editorial v1
paper is preserved in `revision_positive_framing/baseline/`. Its replacement
contribution framing, new formation/distribution displays, graph-weighted headline,
explicit solver interface and historical quantum scope are documented there.
No scientific formula or existing result estimate changed. The QAOA table adds
recorded historical wall time; all fresh comparisons remain the original v1.
