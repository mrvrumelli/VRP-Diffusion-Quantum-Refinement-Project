# Internal claim audit

Detailed prose claims are C01–C36 in `evidence_map.md`; numerical table-row
claims are enumerated by `scripts/check_paper.py`. VERIFIED means supported
under recorded conditions, not an unrestricted statement about CVRP.

| Claim | Evidence pointer | Status | Risk if stated in abstract | Correction |
|---|---|---|---|---|
| Conventional assignment/slack variables; P fixed | C01, coefficient maps | VERIFIED | Confusing P and decision bits invents a formulation | Abstract explicitly distinguishes them |
| Tested coefficient mapping and constant | C04–C07, independent energy checks | VERIFIED | Preference mapping alone is not a novel encoding | Narrow mapping; no priority claim |
| Integral-capacity penalty dominance | C06, conditional proof | VERIFIED | Does not establish finite-sample feasibility | Default bound and assumptions stated |
| Improved development correlation | C13, raw paired fidelity | VERIFIED | Selected development result could sound confirmatory | Development and graph/subproblem weights identified |
| Resolved energy-minimum regret benefit | C14–C15 | UNSUPPORTED | CI contains zero | Called inconclusive |
| Alpha selected before fresh generation | C10–C12, frozen source/timestamps | VERIFIED | Test-set tuning would invalidate confirmation | Selection uses development only |
| Fresh primary cost improvement established | C21–C23 | UNSUPPORTED | Principal scientific overclaim | Abstract/conclusion report −.131 pp CI[−.321,.032], inconclusive |
| Bias and zero are equivalent | Same primary CI | UNSUPPORTED | Nonsignificance is not equivalence | No equivalence margin or claim |
| Actual diffusion beats shuffled/geometry | C17–C18 | UNSUPPORTED | Would falsely isolate learned information | All pooled fixed-read CIs cross zero |
| Oracle is deployable | C17 and control config | UNSUPPORTED | Reference-route leakage | Diagnostic only; excluded from selection/deployment |
| Guided ranking consistently helps | C19–C20 | UNSUPPORTED | Fresh adaptive arms favor matched random | Frozen first-round/adaptive comparisons separated |
| Energy ground state is routing optimum | C04/C14/C16 | UNSUPPORTED | Confuses surrogate/local/global objectives | Exact assignment counterexample and reconstruction-dependent reference |
| SA beats uniform fixed-count control | Appendix B fixed-solver raw rows | UNSUPPORTED | Hides negative control | Uniform 64.79% versus SA 51.04%/55.00% reported descriptively |
| Observed PyVRP practical dominance | C24–C25, costs and timings | VERIFIED | Could imply optimality or isolated speed benchmark | Absolute costs, means and tested budget/hardware scope stated |
| Hybrid gives reliable normalized gap benefit | C26 | UNSUPPORTED | Favorable absolute endpoint could be cherry-picked | Both endpoints discussed; exploratory gap CI crosses zero |
| Repair/rescoring causal shares identified | C27 | PARTIAL | Conditional means have different eligibility | Stage diagnostics, not additive causal effects |
| All raw samples feasible | C27 | UNSUPPORTED | Final incumbents can mask failed samples | Raw assignment/slack, repair and final feasibility separated |
| Every final fresh route feasible | C24, all 2,880 route checks | VERIFIED | Does not imply raw feasibility | Qualified by repair and incumbent retention |
| Small m means at most 16 QUBO bits | C28 | UNSUPPORTED | Omits slack and coverage | Actual bit/density/cutoff table included |
| Calibration labels are unique optimum partitions | C29 | UNSUPPORTED | References are heuristic and ambiguous | Reference-membership labels explicitly identified |
| New quantum hardware/performance measured | C30–C32 | UNSUPPORTED | Would fabricate unrun experiments | Historical alpha-zero simulations separated; no QPU claim |
| Old definitive tests confirm positive bias | C30–C33 | UNSUPPORTED | SA/QAOA were alpha zero | Zero stated despite unused CLI defaults |
| Historical classical improvement | C33 | VERIFIED | Could conflate old costs/new timings | Separate old panels, references, sizes and limits |
| Architecture components cause observed gains | C03/C34 | UNSUPPORTED | No matched retraining/component ablations | Baseline description, not architectural causal contribution |
| 500 training bases per size, multiple labels | C34, pool fingerprint inventory | VERIFIED | Label partitions inflate independence | 500/536/1268 partitions distinguished from base graphs |
| Recovery changed scientific comparison | C35, 25 overlap matches | UNSUPPORTED as an allegation | Hidden reruns threaten confirmation | Original prefix retained; null serialization only; source hashes unchanged |
| Full planned matrix completed | Registry/NOT_RUN inventory | UNSUPPORTED | Overstates coverage | SOLV-05/ROB-07 partial; absent studies disclosed |
| First-ever learned QUBO or SOTA routing | Related-work matrix | UNSUPPORTED | Search/data do not establish this | No positive priority/performance wording |
| Public code/data/checkpoint release | Local artifact records | UNSUPPORTED | Paths are not release URLs | Reproducibility scoped to supplied repository |
| Manuscript PDF compiled/layout inspected | Build tools unavailable | UNSUPPORTED | Source checks cannot certify pages | README/check report explicitly state uncompiled; figures checked separately |

Abstract, introduction and conclusion use the same inconclusive primary verdict.
There are three bounded contributions. No affiliation, full author name, grant,
funding or ethics declaration was invented. The main text presents the practical classical benchmark comparison once
clearly, alongside the mechanism analysis and limits of the independent test.
The editorial revision preserves those outcomes and foregrounds the coefficient
mapping, representation-to-objective analysis and benchmark framework.
