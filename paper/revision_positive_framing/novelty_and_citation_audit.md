# Novelty and citation audit

The current 16-entry bibliography and its primary-source verification log were
read before edits. A focused search through the manuscript date (20 October 2026)
covered learned QUBO coefficients, routing-cost surrogates, learned local search,
delegation/cost transformation, hybrid quantum CVRP and constraint-aware mixers.
Search results were leads; retained mechanism claims use primary sources only.

| Retained / added mechanism | Primary verification | Editorial consequence |
|---|---|---|
| CMD membership-guided construction | [Author paper](https://arxiv.org/abs/2603.07568) | Credit membership prediction and construction; local coefficient interface is the object here. |
| DIFUSCO graph diffusion | [Author paper](https://arxiv.org/abs/2302.08224) | Credit existing diffusion optimization. |
| NeuroLKH / delegation | [NeuroLKH](https://arxiv.org/abs/2110.07983), [Delegate conference paper](https://papers.neurips.cc/paper/2021/file/dc9fa5f217a1e57b8a6adeb065560b38-Paper.pdf) | Learned selection and cost transformation are precedents. |
| Generic QUBO / warm starts | [Tutorial v6](https://arxiv.org/abs/1811.11538v6), [warm-start paper](https://arxiv.org/abs/2009.10095) | Standard binary encodings and initialization are distinguished from coefficient mapping. |
| Hybrid route-wise quantum tabu search | [Springer record and method](https://doi.org/10.1007/s42484-026-00375-8), [author preprint](https://arxiv.org/abs/2501.12652) | Existing route-wise TSP QUBO and reported D-Wave evaluation; no hybridization priority claim. |
| Learned reduced routing surrogate | [Xue/Gao publisher record](https://pubsonline.informs.org/doi/10.1287/ijoc.2024.0736) | Added; two authors, title/year/DOI and online date verified; Articles in Advance, no guessed volume/pages. Scope limited to publisher abstract, not uninspected detailed variable semantics. |
| Learned quadratic station objective | [Okada/Otaki/Yoshida publisher paper](https://www.nature.com/articles/s41598-026-55392-1) | Added; Scientific Reports 16:25090 (2026), DOI verified. BOCS learns a station-bit response; routing/battery evaluation is separate. Strong precedent against broad learned-QUBO novelty. |
| Constraint-preserving alternating operators | [Hadfield et al. primary preprint](https://arxiv.org/abs/1709.03489), [publisher DOI record](https://doi.org/10.3390/a12020034) | Added six verified authors in source order, Algorithms 12(2):34 (2019); future mixers only. Publisher search record verified metadata; direct automated full-page fetch failed. |

The remaining original references retain the already verified title/author/year/
venue records in `paper/reference_verification.md`. No external reported
performance is used as this project's experimental evidence. The compact main
table compares decisions, learned input, insertion point, feasibility and evidence
type; the expanded matrix is retained.

Specific contribution: explicit fixed-membership unary/pair preference mapping
for bounded exchange, a reconstruction/acceptance interface and controlled
representation-to-objective analysis. This is a mechanism claim, not proof of
priority or a claim that standard assignment/slack variables are new. The new
literature also narrows any future reconstruction-aligned learning claim.

Factual checks: no experimental numerical conflict was found. The old abstract
used subproblem-weighted correlations while the table used graph weights;
both were valid but headlines now consistently use graph weights. The historical
SQA summary's global `alpha=0.5` option applies to `sa_qubo_bias`, not SQA:
`scripts/run_refinement_experiment.py` constructs SQA with default disabled bias.
Thus effective SQA alpha is zero; this is not silently inferred from the global
option. QAOA similarly uses its unbiased constructor despite the shared CLI
alpha option. No fresh positive-alpha quantum evidence is introduced.
