# Claim matrix before and after revision

ER = `research/experiment_results/original_v1_20261020/`. Rows describe editorial
changes, not new findings. Exact baseline sources are preserved under `baseline/`.

| Claim | Before | Revised placement / statement | Evidence | Scope / limitation | Kind |
|---|---|---|---|---|---|
| Formulation | Code-traced audit led contributions | Fixed membership-to-unary/pair coefficient mapping and reconstruction interface lead | Frozen `qubo_bias.py`, `qubo_exchange.py`; EP mathematical audit | Standard assignment/slack semantics; no priority claim | Methodological fact |
| Capacity bound | Correct proof with broad cautions | Same bound and proof, tied to feasible ground states | ER/mat_01/checks.json and source | Integral data, feasible assignment exists, default penalty; finite samples can violate | Methodological fact |
| Development ranking | Abstract 0.374 to 0.418 used subproblem weighting | Graph-weighted 0.367 to 0.410; +0.043 CI[0.022,0.068] in abstract and main table | ER/fidelity_paired.csv; tables/fidelity_source.json | 24 graphs, 96 neighborhoods, 84 defined correlations; selected-development effect | Existing result |
| Argmin regret | Repeatedly foregrounded inconclusive result | Mechanistic distinction from correlation; -0.0137 CI[-0.0322,0.0021] preserved | ER/fidelity_paired.csv | Exact enumeration under deterministic reconstruction, not global CVRP | Existing result |
| Fresh primary | Negative-study organizing theme | Independent transfer test: -0.131 pp CI[-0.321,0.032], inconclusive | ER/primary_confidence_intervals.csv; rob_07/recovered/graph_rows.jsonl | 96 graphs, five seeds averaged, heuristic reference; no equivalence | Existing result |
| Prior/selector controls | Repeated general failure framing | Information additivity and adaptive trajectory diagnostics | ER/prior_paired_contrasts.csv; factorial and fresh rows | No resolved prior advantage; guided ranking worse in fresh tested pool | Existing result |
| Classical references | Strongest objection/competitor rhetoric | Exact local formulation control, LS/SA operational control, PyVRP quality/compute yardstick | ER canonical fresh rows, direct_pyvrp.jsonl, local solver rows | PyVRP better observed cost/time retained explicitly; budgets have different scopes | Existing result |
| Quantum scope | No advantage repeated in framing | Historical resource-bounded solver characterization with visible outcomes | Archived reserved QAOA and development SQA rows | Alpha zero, different historical panels, no new positive-alpha quantum or hardware result | Existing historical result |
| Interpretation | Contribution framed as negative-result accounting | Interpretable representation-to-coefficients-to-routing chain | Audited algebra and stage diagnostics | Correlation, repair, acceptance are distinct; no additive causal attribution | Analysis |
| Reconstruction-aware surrogate / mixers | General future replacement caveat | Explicitly unimplemented, separately versioned testable directions | Discussion and primary-source literature only | No v2 implementation or evidence incorporated | Future direction |

No result sign, effect estimate, experiment status or scientific equation is to be
changed. Before/after source diffs and invariant checks accompany final review.
