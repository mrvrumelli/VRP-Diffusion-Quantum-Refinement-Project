"""Rebuild tables, graph-level confidence intervals, figures and the completion ledger.

Read individual rows, never manuscript numbers. Raw artifacts are not overwritten.
"""

from __future__ import annotations

import ast
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import run_experiments as ex


def savefig(name: str) -> None:
    folder = ex.RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        plt.savefig(folder / f"{name}.{suffix}", bbox_inches="tight", dpi=170)
    plt.close()


def group_summary(data: pd.DataFrame, keys: list[str], metric: str) -> pd.DataFrame:
    """Each graph gets equal weight, regardless of subproblem/seed counts."""
    rows = []
    for values, block in data.groupby(keys, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        by_graph = block.groupby("base_graph_id")[metric].mean().dropna()
        interval = ex.ci(by_graph.to_numpy())
        rows.append(
            {
                **dict(zip(keys, values, strict=True)),
                "metric": metric,
                "graphs": len(by_graph),
                "rows": len(block),
                "graph_mean": float(by_graph.mean()) if len(by_graph) else None,
                "ci95_low": interval[0] if interval else None,
                "ci95_high": interval[1] if interval else None,
                "subproblem_weighted_mean": float(block[metric].mean())
                if block[metric].notna().any()
                else None,
            }
        )
    return pd.DataFrame(rows)


def fidelity(alpha: float) -> dict[str, Any]:
    data = pd.read_csv(ex.RESULTS / "development/fidelity_results.csv")
    tables = []
    for metric in ("rho", "tau_b", "regret_at_argmin", "exact_hit", "top4_contains_true_optimum"):
        tables.append(group_summary(data, ["prior_type", "alpha", "n_customers"], metric))
        tables.append(
            group_summary(data, ["prior_type", "alpha"], metric).assign(n_customers="all")
        )
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(ex.RESULTS / "fidelity_results.csv", index=False)
    distribution = data.groupby(["prior_type", "alpha", "n_customers"])["regret_at_argmin"].agg(
        [
            "mean",
            "median",
            "max",
            lambda x: x.quantile(0.25),
            lambda x: x.quantile(0.75),
            lambda x: x.quantile(0.95),
        ]
    )
    distribution.to_csv(ex.RESULTS / "fidelity_regret_distribution.csv")
    base = data[(data.prior_type == "diffusion") & (data.alpha == 0)]
    chosen = data[(data.prior_type == "diffusion") & (data.alpha == alpha)]
    paired = chosen.merge(
        base,
        on=["base_graph_id", "neighborhood_id"],
        suffixes=("_bias", "_zero"),
        validate="one_to_one",
    )
    paired["regret_difference"] = paired.regret_at_argmin_bias - paired.regret_at_argmin_zero
    paired["rho_difference"] = paired.rho_bias - paired.rho_zero
    paired.to_csv(ex.RESULTS / "fidelity_paired.csv", index=False)
    by_graph = paired.groupby("base_graph_id")[["regret_difference", "rho_difference"]].mean()
    by_graph.to_csv(ex.RESULTS / "fidelity_graph_paired.csv")
    plt.figure(figsize=(6, 4))
    plt.scatter(paired.regret_at_argmin_zero, paired.regret_at_argmin_bias, s=20, alpha=0.65)
    maximum = max(paired.regret_at_argmin_zero.max(), paired.regret_at_argmin_bias.max())
    plt.plot([0, maximum], [0, maximum], "k--", linewidth=1)
    plt.xlabel("Argmin regret, alpha=0")
    plt.ylabel(f"Argmin regret, alpha={alpha:g}")
    plt.title("Development: exact feasible assignment ranking")
    savefig("fidelity_paired_regret")
    plt.figure(figsize=(6, 4))
    plt.hist(
        [base.rho.dropna(), chosen.rho.dropna()], label=["alpha=0", f"alpha={alpha:g}"], bins=15
    )
    plt.xlabel("Spearman rho (energy versus reconstructed cost)")
    plt.ylabel("Subproblems")
    plt.legend()
    savefig("fidelity_rho")
    # Reconstruct one representative counterexample directly from frozen inputs. This avoids
    # loading a large enumeration file and independently checks the plotted source numbers.
    worst = paired.sort_values("regret_difference", ascending=False).iloc[0]
    frozen = ex.read(ex.RESULTS / "development/frozen_subproblems.json")
    item = next(x for x in frozen if x["entry"]["id"] == worst.neighborhood_id)
    from run_followup import frozen_subproblem

    instance, sub = frozen_subproblem(item)
    rows = []
    import itertools

    for a in (0.0, alpha):
        exchange = ex.build_biased_exchange_qubo(
            instance, sub, np.array(item["prior"]), ex.DiffusionBiasConfig(True, a)
        )
        for y in itertools.product((0, 1), repeat=sub.size):
            if sub.is_feasible(y):
                rows.append(
                    {
                        "assignment": str(y),
                        "alpha": a,
                        "energy": exchange.qubo.energy(ex.assignment_state(exchange, y)),
                        "true_cost": ex.evaluate_exchange(instance, sub, y)[0],
                        "neighborhood_id": worst.neighborhood_id,
                    }
                )
    pd.DataFrame(rows).to_csv(ex.RESULTS / "figures/counterexample_source.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    frame = pd.DataFrame(rows)
    for ax, a in zip(axes, (0.0, alpha), strict=True):
        block = frame[frame.alpha == a]
        ax.scatter(block.energy, block.true_cost, s=14)
        ax.set(xlabel="QUBO energy", ylabel="Reconstructed two-route cost", title=f"alpha={a:g}")
    fig.suptitle(str(worst.neighborhood_id), fontsize=8)
    savefig("energy_counterexample")
    # Stratification is descriptive; sparse strata are explicitly count-labelled.
    for key in ("neighborhood_size", "capacity_tightness", "coefficient_dynamic_range"):
        frame = chosen.copy()
        if key != "neighborhood_size":
            frame[key] = pd.qcut(frame[key], 4, duplicates="drop").astype(str)
        group_summary(frame, [key, "n_customers"], "regret_at_argmin").to_csv(
            ex.RESULTS / f"fidelity_by_{key}.csv", index=False
        )
    return {
        "graphs": int(data.base_graph_id.nunique()),
        "subproblems": int(base.neighborhood_id.nunique()),
        "regret_zero": float(base.regret_at_argmin.mean()),
        "regret_positive": float(chosen.regret_at_argmin.mean()),
        "rho_zero": float(base.rho.mean()),
        "rho_positive": float(chosen.rho.mean()),
        "regret_difference_graph_mean": float(by_graph.regret_difference.mean()),
        "regret_difference_ci95": ex.ci(by_graph.regret_difference.to_numpy()),
        "rho_difference_graph_mean": float(by_graph.rho_difference.mean()),
        "rho_difference_ci95": ex.ci(by_graph.rho_difference.to_numpy()),
        "bias_worsens_regret_subproblems": int((paired.regret_difference > 1e-9).sum()),
        "bias_improves_regret_subproblems": int((paired.regret_difference < -1e-9).sum()),
        "unchanged_regret_subproblems": int((paired.regret_difference.abs() <= 1e-9).sum()),
        "exact_hit_zero": float(base.exact_hit.mean()),
        "exact_hit_positive": float(chosen.exact_hit.mean()),
        "max_regret_zero": float(base.regret_at_argmin.max()),
        "max_regret_positive": float(chosen.regret_at_argmin.max()),
    }


def controls(alpha: float) -> dict[str, Any]:
    data = pd.DataFrame(ex.jsonl(ex.RESULTS / "selected_controls/rows.jsonl"))
    data["gain"] = data.local_starting_cost - data.local_final_true_cost
    tables = []
    for metric in ("gain", "runtime_total_s", "accepted_move_count"):
        tables.append(
            group_summary(data, ["prior_type", "solver", "budget_type", "n_customers"], metric)
        )
    pd.concat(tables, ignore_index=True).to_csv(ex.RESULTS / "ablation_results.csv", index=False)
    # Paired controlled contrasts; repeated solver seeds are nested within each graph.
    pairs = []
    for budget in ("fixed_reads", "fixed_solver_time"):
        actual = data[(data.prior_type == "diffusion") & (data.budget_type == budget)]
        for prior in (
            "no_bias",
            "flat",
            "shuffled",
            "geometry",
            "oracle_diagnostic",
            "penalty_only",
        ):
            other = data[(data.prior_type == prior) & (data.budget_type == budget)]
            if other.empty:
                continue
            paired = actual.merge(
                other,
                on=["base_graph_id", "neighborhood_id", "solver_seed"],
                suffixes=("_actual", "_control"),
                validate="one_to_one",
            )
            paired["difference"] = (
                paired.local_final_true_cost_actual - paired.local_final_true_cost_control
            )
            for size in ["all", 20, 50, 100]:
                block = paired if size == "all" else paired[paired.n_customers_actual == size]
                graph = block.groupby("base_graph_id").difference.mean()
                interval = ex.ci(graph.to_numpy())
                pairs.append(
                    {
                        "contrast": "actual_diffusion_minus_" + prior,
                        "budget_type": budget,
                        "n_customers": size,
                        "graphs": len(graph),
                        "paired_cost_difference": float(graph.mean()),
                        "ci95_low": interval[0] if interval else None,
                        "ci95_high": interval[1] if interval else None,
                    }
                )
    pd.DataFrame(pairs).to_csv(ex.RESULTS / "prior_paired_contrasts.csv", index=False)
    # First-round factorial: same frozen pool, m strata, count and solver seeds, no adaptation.
    selection = pd.read_csv(ex.RESULTS / "development/factorial_selection.csv")
    selected = data[
        (data.budget_type == "fixed_reads") & (data.prior_type.isin(["no_bias", "diffusion"]))
    ].drop(columns="selector_type")
    joined = selection.merge(
        selected, on=["base_graph_id", "neighborhood_id"], validate="many_to_many"
    )
    joined["cost_delta"] = joined.local_final_true_cost - joined.local_starting_cost
    joined.to_csv(ex.RESULTS / "factorial_first_round_rows.csv", index=False)
    group_summary(joined, ["selector_type", "alpha", "n_customers"], "cost_delta").to_csv(
        ex.RESULTS / "factorial_first_round_results.csv", index=False
    )
    # Repair attribution is conditional on the retained sampled states; no global causal claim.
    repair = data[data.solver == "sa"].copy()
    repair["raw_feasible_fraction"] = repair.feasible_raw_count / repair.sample_count
    repair["full_qubo_feasible_fraction"] = (
        repair.feasible_raw_full_qubo_count / repair.sample_count
    )
    repair["repair_fraction"] = repair.repaired_count / repair.sample_count
    repair["repair_failure_fraction"] = repair.repair_failed_count / repair.sample_count
    repair["rescoring_gain"] = (
        repair.lowest_energy_repaired_cost - repair.best_decoded_repaired_cost
    )
    repair["repair_gain"] = repair.best_raw_true_cost - repair.best_decoded_repaired_cost
    repair["retention_gain"] = repair.best_decoded_repaired_cost - repair.local_final_true_cost
    repaired = []
    for metric in (
        "raw_feasible_fraction",
        "full_qubo_feasible_fraction",
        "repair_fraction",
        "repair_failure_fraction",
        "rescoring_gain",
        "repair_gain",
        "retention_gain",
        "runtime_decode_repair_s",
    ):
        repaired.append(group_summary(repair, ["prior_type", "budget_type"], metric))
    repaired = pd.concat(repaired, ignore_index=True)
    repaired.to_csv(ex.RESULTS / "repair_results.csv", index=False)
    repair.to_csv(ex.RESULTS / "repair_stage_rows.csv", index=False)
    chart = repaired[
        (repaired.budget_type == "fixed_reads") & (repaired.metric == "raw_feasible_fraction")
    ]
    plt.figure(figsize=(7, 4))
    plt.bar(chart.prior_type, chart.graph_mean)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Capacity-feasible raw assignments / retained samples")
    savefig("repair_raw_feasibility")
    # Prior calibration: pair labels used for diagnostics only, never as deployable P.
    calibration = ex.read(ex.RESULTS / "development/calibration.json")
    pd.DataFrame([{k: v for k, v in r.items() if k != "bins"} for r in calibration]).to_csv(
        ex.RESULTS / "calibration_results.csv", index=False
    )
    reliability = []
    for r in calibration:
        for b in r["bins"]:
            reliability.append(
                {
                    "base_graph_id": r["base_graph_id"],
                    "n_customers": r["n_customers"],
                    "prior_type": r["prior_type"],
                    **b,
                }
            )
    reliability = pd.DataFrame(reliability)
    reliability.to_csv(ex.RESULTS / "reliability_source.csv", index=False)
    plt.figure(figsize=(5, 4))
    for n in (20, 50, 100):
        points = []
        for _, b in reliability[
            (reliability.prior_type == "diffusion") & (reliability.n_customers == n)
        ].groupby("bin"):
            points.append(
                (
                    np.average(b.prediction, weights=b["count"]),
                    np.average(b.target, weights=b["count"]),
                )
            )
        plt.plot([x[0] for x in points], [x[1] for x in points], "o-", label=f"N{n}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Predicted same-route probability")
    plt.ylabel("Observed heuristic-reference membership")
    plt.legend()
    savefig("prior_reliability")
    return {"paired_prior_contrasts": pairs, "solver_rows": len(data), "seeds": 5}


def primary_interval(values: pd.DataFrame, metric: str) -> list[float]:
    """Stratified graph bootstrap preserves the frozen equal N composition."""
    rng = np.random.default_rng(20261020)
    draws = np.zeros(10000)
    groups = list(values.groupby("n_customers"))
    total = len(values)
    for _, block in groups:
        data = block[metric].to_numpy()
        draws += data[rng.integers(0, len(data), (10000, len(data)))].mean(1) * len(data) / total
    return np.quantile(draws, [0.025, 0.975]).tolist()


def fresh_results(alpha: float) -> dict[str, Any]:
    data = pd.DataFrame(ex.jsonl(ex.RESULTS / "rob_07/graph_rows.jsonl"))
    config = ex.read(ex.PLAN / "protocol_frozen.json")
    assert len(data) == config["per_size"] * 3 * 5 * 6
    assert not data.duplicated(
        ["base_graph_id", "solver_seed", "selector_type", "alpha", "solver"]
    ).any()
    expected = set(
        r["instance_id"] for r in ex.read(ex.RESULTS / "rob_07/dataset_manifest.json")["examples"]
    )
    assert set(data.base_graph_id) == expected
    data.to_csv(ex.RESULTS / "main_graph_rows.csv", index=False)
    tables = []
    keys = ["solver", "selector_type", "alpha"]
    for metric in (
        "final_true_cost",
        "reference_gap_percent",
        "runtime_total_s",
        "accepted_move_count",
        "vehicles_after",
    ):
        tables.append(group_summary(data, [*keys, "n_customers"], metric))
        tables.append(group_summary(data, keys, metric).assign(n_customers="all"))
    pd.concat(tables, ignore_index=True).to_csv(ex.RESULTS / "main_results.csv", index=False)
    pair = data[(data.solver == "sa") & (data.selector_type == "diffusion_affinity_margin")]
    zero = pair[pair.alpha == 0]
    positive = pair[pair.alpha == alpha]
    paired = positive.merge(
        zero,
        on=["base_graph_id", "solver_seed"],
        suffixes=("_positive", "_zero"),
        validate="one_to_one",
    )
    paired["cost_difference"] = paired.final_true_cost_positive - paired.final_true_cost_zero
    paired["gap_pp_difference"] = (
        paired.reference_gap_percent_positive - paired.reference_gap_percent_zero
    )
    paired["runtime_difference"] = paired.runtime_total_s_positive - paired.runtime_total_s_zero
    paired["n_customers"] = paired.n_customers_zero
    paired.to_csv(ex.RESULTS / "primary_paired_solver_rows.csv", index=False)
    graph = (
        paired.groupby(["base_graph_id", "n_customers"])[
            ["cost_difference", "gap_pp_difference", "runtime_difference"]
        ]
        .mean()
        .reset_index()
    )
    graph.to_csv(ex.RESULTS / "primary_paired_graph_rows.csv", index=False)
    rows = []
    for size in ("all", 20, 50, 100):
        block = graph if size == "all" else graph[graph.n_customers == size]
        for metric in ("cost_difference", "gap_pp_difference", "runtime_difference"):
            interval = primary_interval(block, metric)
            std = float(block[metric].std(ddof=1))
            rows.append(
                {
                    "n_customers": size,
                    "metric": metric,
                    "graphs": len(block),
                    "solver_seeds_per_graph": 5,
                    "mean_difference": float(block[metric].mean()),
                    "ci95_low": interval[0],
                    "ci95_high": interval[1],
                    "paired_standardized_effect": float(block[metric].mean() / std)
                    if std > 0
                    else None,
                    "graphs_improved": int((block[metric] < -1e-9).sum()),
                    "graphs_worsened": int((block[metric] > 1e-9).sum()),
                }
            )
    pd.DataFrame(rows).to_csv(ex.RESULTS / "primary_confidence_intervals.csv", index=False)
    seed_rows = []
    for seed, b in paired.groupby("solver_seed"):
        seed_rows.append(
            {
                "seed": seed,
                "graphs": len(b),
                "mean_cost_difference": float(b.cost_difference.mean()),
                "mean_gap_pp_difference": float(b.gap_pp_difference.mean()),
            }
        )
    pd.DataFrame(seed_rows).to_csv(ex.RESULTS / "solver_seed_variation.csv", index=False)
    # Secondary contrasts use graph means; show their uncertainty without claiming confirmation.
    secondary = []
    pivot = (
        data.groupby(["base_graph_id", "n_customers", "solver", "selector_type", "alpha"])[
            ["final_true_cost", "reference_gap_percent", "runtime_total_s"]
        ]
        .mean()
        .reset_index()
    )
    comparisons = [
        (
            ("sa", "diffusion_affinity_margin", alpha),
            ("classical_5", "diffusion_affinity_margin", 0.0),
        ),
        (
            ("sa_then_classical_5", "diffusion_affinity_margin", alpha),
            ("classical_5", "diffusion_affinity_margin", 0.0),
        ),
        (("sa", "diffusion_affinity_margin", 0.0), ("sa", "matched_random", 0.0)),
        (("sa", "diffusion_affinity_margin", alpha), ("sa", "matched_random", alpha)),
    ]
    for left, right in comparisons:

        def pick(arm: tuple[str, str, float]) -> pd.DataFrame:
            return pivot[
                (pivot.solver == arm[0]) & (pivot.selector_type == arm[1]) & (pivot.alpha == arm[2])
            ]

        p = pick(left).merge(
            pick(right),
            on=["base_graph_id", "n_customers"],
            suffixes=("_left", "_right"),
            validate="one_to_one",
        )
        for metric in ("final_true_cost", "reference_gap_percent", "runtime_total_s"):
            p["difference"] = p[metric + "_left"] - p[metric + "_right"]
            interval = primary_interval(p, "difference")
            secondary.append(
                {
                    "left": str(left),
                    "right": str(right),
                    "metric": metric,
                    "graphs": len(p),
                    "mean_difference": float(p.difference.mean()),
                    "ci95_low": interval[0],
                    "ci95_high": interval[1],
                    "inference": "exploratory",
                }
            )
    pd.DataFrame(secondary).to_csv(ex.RESULTS / "secondary_contrasts.csv", index=False)
    # Quality/time frontier: include direct solver cost using the identical per-graph reference.
    direct = pd.DataFrame(ex.jsonl(ex.RESULTS / "rob_07/direct_pyvrp.jsonl"))
    refs = data.groupby("base_graph_id").reference_cost.first()
    direct["reference_gap_percent"] = [
        100 * (r.final_true_cost - refs[r.base_graph_id]) / refs[r.base_graph_id]
        for r in direct.itertuples()
    ]
    frontier = []
    for arm, b in data.groupby(keys):
        graph_means = b.groupby("base_graph_id")[
            ["runtime_total_s", "reference_gap_percent"]
        ].mean()
        frontier.append(
            {
                "method": str(arm),
                "runtime_total_s": float(graph_means.runtime_total_s.mean()),
                "reference_gap_percent": float(graph_means.reference_gap_percent.mean()),
            }
        )
    for budget, b in direct.groupby("solver_budget_s"):
        frontier.append(
            {
                "method": f"direct PyVRP {budget:g}s",
                "runtime_total_s": float(b.runtime_total_s.mean()),
                "reference_gap_percent": float(b.reference_gap_percent.mean()),
            }
        )
    pd.DataFrame(frontier).to_csv(ex.RESULTS / "timing_results.csv", index=False)
    plt.figure(figsize=(8, 5))
    for row in frontier:
        plt.scatter(row["runtime_total_s"], row["reference_gap_percent"], s=35)
        plt.annotate(
            row["method"],
            (row["runtime_total_s"], row["reference_gap_percent"]),
            fontsize=6,
            xytext=(3, 3),
            textcoords="offset points",
        )
    plt.xlabel("Mean seconds / graph, prior + construction + refinement")
    plt.ylabel("Mean heuristic-reference gap (%)")
    savefig("quality_time_frontier")
    plt.figure(figsize=(6, 4))
    plt.axhline(0, color="black", linewidth=1)
    plot = [r for r in rows if r["metric"] == "gap_pp_difference" and r["n_customers"] != "all"]
    mean = np.array([r["mean_difference"] for r in plot])
    plt.errorbar(
        [str(r["n_customers"]) for r in plot],
        mean,
        yerr=[
            mean - np.array([r["ci95_low"] for r in plot]),
            np.array([r["ci95_high"] for r in plot]) - mean,
        ],
        fmt="o",
        capsize=4,
    )
    plt.xlabel("Customers")
    plt.ylabel("Positive bias minus no bias (gap percentage points)")
    savefig("primary_paired_ci")
    primary = next(
        r for r in rows if r["n_customers"] == "all" and r["metric"] == "gap_pp_difference"
    )
    primary["verdict"] = (
        "supports_improvement"
        if primary["ci95_high"] < 0
        else "supports_worsening"
        if primary["ci95_low"] > 0
        else "inconclusive"
    )
    return {
        "primary": primary,
        "all_contrasts": rows,
        "seed_variation": seed_rows,
        "frontier": frontier,
        "secondary": secondary,
    }


def documentation(
    fidelity_result: dict[str, Any],
    control_result: dict[str, Any],
    fresh_result: dict[str, Any],
    alpha: float,
) -> None:
    config = ex.read(ex.PLAN / "protocol_frozen.json")
    # AST locations are rebuilt from the exact source rather than guessed line references.
    map_rows = []
    for rel in (
        "quantum/qubo_exchange.py",
        "quantum/qubo_bias.py",
        "quantum/qubo_reorder.py",
        "quantum/qubo.py",
        "quantum/refinement.py",
        "quantum/neighborhoods.py",
        "quantum/qaoa_solver.py",
        "quantum/annealing_solver.py",
        "local_search/baselines.py",
        "utils/feasibility.py",
        "inference/policy_support.py",
        "eval/routing.py",
    ):
        path = ex.ROOT / "src/vrp_diffusion_quantum" / rel
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                map_rows.append(
                    {
                        "path": str(path.relative_to(ex.ROOT).as_posix()),
                        "symbol": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "sha256": ex.sha(path),
                    }
                )
    ex.write_csv(ex.PLAN / "code_traceability.csv", map_rows)
    historical = pd.read_csv(ex.RESULTS / "aud_00/historical_recomputed.csv")
    registry = []
    definitions = [
        (
            "AUD-00",
            "COMPLETE",
            (
                "Raw historic costs, routes, checkpoint and archive hashes audited; "
                "manuscript PDF itself unavailable; LaTeX present."
            ),
            "run_experiments.py audit",
            "aud_00",
        ),
        (
            "MAT-01",
            "COMPLETE",
            "36 independent exhaustive equation checks; 108 existing tests passed, one skipped.",
            "run_experiments.py math",
            "mat_01",
        ),
        (
            "FID-02",
            "COMPLETE",
            (
                "Exhaustive feasible assignment fidelity on development; ties, constants, "
                "graph clustering and negative cases reported."
            ),
            "run_experiments.py development --per-size 8",
            "development",
        ),
        (
            "PRIOR-03",
            "COMPLETE",
            (
                "Actual, neutral, shuffled, distribution-matched geometry, oracle diagnostic,"
                " no bias and penalty-only controls; five seeds."
            ),
            "run_followup.py controls",
            "selected_controls",
        ),
        (
            "FACT-04",
            "COMPLETE",
            (
                "Matched first-round common-pool/m-stratum factorial and separately adaptive "
                "fresh full-loop factorial."
            ),
            "run_followup.py fresh",
            "rob_07",
        ),
        (
            "SOLV-05",
            "PARTIAL",
            (
                "Fixed-read and sampling-time SA/random controls, exact reconstructed "
                "assignment reference, one/five-restart LS, timed LS, direct PyVRP and "
                "end-to-end polish. New reorder solver matrix, SQA and QAOA diagnostic arms "
                "unrun; archived results audited. Sampling-time budgets exclude decode; "
                "frontier includes it."
            ),
            "run_followup.py fresh",
            "rob_07",
        ),
        (
            "REPAIR-06",
            "COMPLETE",
            (
                "Raw assignment and full-QUBO feasibility, stage costs, top-energy K, full "
                "sample states, violations, repair timing and vehicles measured on fixed "
                "development problems."
            ),
            "run_followup.py controls",
            "selected_controls",
        ),
        (
            "ROB-07",
            "PARTIAL",
            (
                "96 fresh graphs, 32 per N, five solver seeds, one frozen primary contrast, "
                "calibration and hardware costs. No new OOD/CVRPLIB panel, training-seed "
                "uncertainty or full training-cost reconstruction."
            ),
            "run_followup.py fresh",
            "rob_07",
        ),
        (
            "NEW-08",
            "NOT_RUN",
            "Optional proposed-v2 not undertaken; original-v1 preserved.",
            "not implemented; separate approval and separate holdout required",
            "",
        ),
    ]
    for identity, status, notes, command, folder in definitions:
        registry.append(
            {
                "id": identity,
                "status": status,
                "importance": "OPTIONAL" if identity == "NEW-08" else "REQUIRED",
                "command": ".venv/Scripts/python.exe research/experiment_plan/scripts/" + command
                if identity != "NEW-08"
                else command,
                "output_dir": "research/experiment_results/" + ex.RESULTS.name + "/" + folder,
                "source_commit": ex.COMMIT,
                "notes": notes,
            }
        )
    ex.write_csv(ex.PLAN / "experiment_registry.csv", registry)
    ex.write_csv(ex.RESULTS / "experiment_registry.csv", registry)
    f = fidelity_result
    p = fresh_result["primary"]
    integrity = {
        "archive_files": len(ex.read(ex.RESULTS / "aud_00/archive_hashes.json")),
        "archive_hash_mismatches": sum(
            not r["matches"] for r in ex.read(ex.RESULTS / "aud_00/archive_hashes.json")
        ),
    }
    audit = f"""# Implementation and evidence audit

All new work is in research/. Original checkpoints, inputs, baseline freeze, archived rows,
protocols and production source were preserved. Commit `{ex.COMMIT}`; exact final experiment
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
CLI value as an active bias. {integrity["archive_files"]} archived file hashes checked;
{integrity["archive_hash_mismatches"]} mismatches. Checkpoint hashes match baseline freeze.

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
"""
    (ex.PLAN / "audit.md").write_text(audit, encoding="utf-8")
    math = """# Mathematical audit: original-v1

Use binary y_i=1 for route a, 0 for b; fixed memberships remain fixed. P is fixed same-route
probability, not decision variables or edge probability. Exact function/line map:
code_traceability.csv.

Let I_ir be cheapest insertion into the fixed route in its incumbent order, including depot,
d_ij the Euclidean movable distance, g_ij=d_ij/max(m-1,1), a_ir=mean fixed-route P (0.5 if empty),
and s=mean strictly positive I entries (1 if none). With t_ij=1-y_i-y_j+2y_i*y_j:

S = sum_i [y_i I_ia +(1-y_i) I_ib] + sum_(i<j) g_ij t_ij.
B = s sum_i [y_i c(a_ia)+(1-y_i)c(a_ib)] + s sum_(i<j) v(p_ij)t_ij.
Probability: c(p)=1-p, v(p)=1-2p. Confidence: multiply each by abs(2p-1),
applied to the route-mean affinity (not mean of pair confidences).
E_alpha = S + alpha B + A sum_active_r (L_r + u_r - Q)^2.

Capacity a uses sum(q_i y_i)+u_a=Q-F_a; capacity b is implemented in equivalent
sum(q_i y_i)-u_b=F_b+sum(q_i)-Q form. Nonbinding capacities have no constraint or slack.
Capped binary coefficients have subset sums exactly 0..(Q-F_r), including possible duplicate
representations. Zero slack can have an active empty slice and a penalty. Integral demands and
capacities are required. Minimizing slack is deterministic in these experiments.

The probability-mode bias diagonal increment is alpha*s*(a_ib-a_ia)
- alpha*sum_(j!=i) w_ij; upper pair increment 2*alpha*w_ij, with w_ij=s*(1-2p_ij).
The constant is alpha*s*sum_i c(a_ib)+alpha*sum_(i<j) w_ij. Q is upper triangular:
E=offset+sum_i Q_ii z_i+sum_(i<j) Q_ij z_i z_j, without doubling pair coefficients.

Span bound R = sum_i abs(I_ia-I_ib)+sum g_ij
+ alpha*[s sum_i abs(c(a_ia)-c(a_ib)) + s sum_(i<j) abs(v(p_ij))].
Default A=1.5*max(R,1e-9)>R. If at least one feasible assignment exists, integer capacity
violations have squared residual >=1, so every capacity-violating state is above every
zero-penalty feasible state. Arbitrary nonzero slack on a feasible assignment may add penalty.
This guarantees ground-state assignment feasibility, not finite-sample feasibility. Extreme
penalty dynamic ranges can suppress useful assignment moves; recorded coefficient ranges
and penalty-only controls expose this. Explicit custom penalty weights need their own proof.

mat_01/checks.json contains 36 exhaustive checks across binding/nonbinding capacities,
empty fixed sets, zero demands, active zero slack, alpha=0/0.5/4 and both modes, plus reorder k=3.
Independent insertion/affinity formulas include constants and all slack bits. Maximum tolerance
1e-7; no production definition changed. Development additionally checks every minimized-slack
assignment energy against the independent formula (1e-6 tolerance).

Reorder x[i,p] is one-hot with k^2 variables. At alpha=0 valid permutations have exact
boundary-inclusive path cost. The default permutation penalty is 2*max(distance+edge-bias bound).
Exhaustive k=3 ground-state feasibility was checked, not a universal theorem for arbitrary
nonmetric costs or custom penalty factors. Reorder P is a membership-as-adjacency proxy:
even a perfect same-route membership matrix is constant on every within-route customer pair
and does not identify the shortest visiting order. Reordering claims must reflect this limitation.

The exchange surrogate treats insertions independently and adds pair dispersion. Shared
nearest-neighbor/2-opt reconstruction can change all route orderings, including fixed customers'
order. Feasible assignment energy optimum is not reconstructed-cost optimum. Our latter reference
is only the best enumerated assignment under that deterministic reconstruction, not a global CVRP
optimum. No retention during fidelity ranking; incumbent-retained costs are stored separately.

Rank metrics use lower-is-better energy and cost, Spearman average ties and Kendall tau-b.
Constant vectors produce null correlations. Argmin ties use lexicographic assignment after
energy rounded to 10 decimal places; best/worst tie regret is also reported. Top-4 recall means
at least one best-cost assignment among the four energy-ranked feasible candidates. Paired
intervals average subproblems within graph before resampling; descriptive subproblem distributions
are not treated as independent graph samples. Flat p=0.5 probability bias contributes only
alpha*s*m/2 (confidence mode zero), hence no ranking change and no widened span. Distribution-
matched geometry preserves the marginal P values; shuffled P preserves the upper triangle but
can alter route-affinity distributions, as calibration and frozen priors show.
"""
    (ex.PLAN / "mathematical_audit.md").write_text(math, encoding="utf-8")
    interval = f"[{p['ci95_low']:.6f}, {p['ci95_high']:.6f}]"
    interpretation = f"""# Results interpretation

Frozen primary fresh-panel result: **{p["verdict"]}**. Positive-alpha minus no-bias mean
heuristic-reference gap difference = {p["mean_difference"]:.6f} percentage points,
graph-paired 95% CI {interval}, {p["graphs"]} fresh independent graphs, five solver seeds each.
Selected alpha={alpha:g}; only the objective bias and its necessary penalty widening change
in the primary pair. No additional model training or quantum-device execution occurred.
CI containing zero is inconclusive, not equivalence. Per-size and absolute cost effects are
in primary_confidence_intervals.csv, seed effects in solver_seed_variation.csv.

Development fidelity used {f["graphs"]} graphs and {f["subproblems"]} frozen exchange subproblems.
Mean subproblem regret at energy argmin: alpha0 {f["regret_zero"]:.8f}, positive
{f["regret_positive"]:.8f}.
Mean Spearman rho: alpha0 {f["rho_zero"]:.6f}, positive {f["rho_positive"]:.6f}.
Bias worsened regret on {f["bias_worsens_regret_subproblems"]}, improved it on
{f["bias_improves_regret_subproblems"]}, and left it unchanged on
{f["unchanged_regret_subproblems"]}.
The surrogate is imperfect even with exact minimization; inspect the counterexample and
fidelity_paired.csv. Bootstrap graph-mean regret difference:
{f["regret_difference_graph_mean"]:.8f},
95% CI {f["regret_difference_ci95"]}. Selection on this development panel makes its effect estimates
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
"""
    (ex.RESULTS / "results_interpretation.md").write_text(interpretation, encoding="utf-8")
    evidence = f"""# Verified numerical evidence for later manuscript review

This is an evidence index, not a manuscript. All statements below come from individual source rows.

- Fresh primary: {p["graphs"]} independent base graphs (32 per N20/N50/N100), five solver seeds,
  alpha {alpha:g} versus 0; paired mean gap difference {p["mean_difference"]:.6f} percentage points,
  95% stratified graph-bootstrap CI {interval}. Verdict: {p["verdict"]}.
  Sources: rob_07/graph_rows.jsonl, primary_paired_graph_rows.csv, primary_confidence_intervals.csv.
- Development: {f["graphs"]} graphs, {f["subproblems"]} exchange subproblems; exact energy-argmin
  regret {f["regret_zero"]:.8f} versus {f["regret_positive"]:.8f};
  worsened {f["bias_worsens_regret_subproblems"]},
  improved {f["bias_improves_regret_subproblems"]}, unchanged {f["unchanged_regret_subproblems"]}.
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
"""
    (ex.RESULTS / "manuscript_ready_evidence.md").write_text(evidence, encoding="utf-8")
    limitations = [r["notes"] for r in registry if r["status"] != "COMPLETE"]
    completion = {
        "created_utc": ex.now(),
        "method_version": "original-v1",
        "frozen_code_hash": config["code_hash"],
        "source_commit": ex.COMMIT,
        "primary_hypothesis": config["primary_hypothesis"],
        "primary_result": p,
        "holdout_proof": (
            "protocol_frozen.json created before rob_07/started.json and independent "
            "generation; hashes linked in dataset_manifest.json"
        ),
        "panel_manifest": "rob_07/dataset_manifest.json",
        "alpha_selection": "development/alpha_selection.json",
        "experiment_status": registry,
        "remaining_limitations": limitations,
        "canonical_tables": [p.name for p in ex.RESULTS.glob("*.csv")],
        "canonical_figures": [
            str(p.relative_to(ex.RESULTS).as_posix())
            for p in (ex.RESULTS / "figures").glob("*.pdf")
        ],
        "confirmatory_evaluation_defensible": True,
        "confirmatory_improvement_claim_defensible": p["verdict"] == "supports_improvement",
        "all_required_experiment_cells_run": False,
        "manuscript_written": False,
        "historical_rows": len(historical),
        "archive_integrity": integrity,
    }
    # Artifact hashes exclude the ledger itself, allowing deterministic regeneration of
    # derived reports.
    completion["artifact_sha256"] = {
        str(p.relative_to(ex.RESULTS).as_posix()): ex.sha(p)
        for p in ex.RESULTS.rglob("*")
        if p.is_file() and p.name != "completion_manifest.json" and "__pycache__" not in p.parts
    }
    ex.write_json(ex.RESULTS / "completion_manifest.json", completion, exclusive=False)
    ex.write_json(
        ex.RESULTS / "verified_summary.json",
        {"fidelity": f, "controls": control_result, "fresh": fresh_result},
        exclusive=False,
    )


def main() -> None:
    config = ex.read(ex.PLAN / "protocol_frozen.json")
    alpha = config["alpha"]
    f = fidelity(alpha)
    c = controls(alpha)
    fresh = fresh_results(alpha)
    documentation(f, c, fresh, alpha)
    print(json.dumps({"fidelity": f, "primary": fresh["primary"]}, indent=2))


if __name__ == "__main__":
    main()
