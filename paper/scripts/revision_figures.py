"""Editorial figures from frozen v1 records; no fitting or solver experiments."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from vrp_diffusion_quantum.data.types import CVRPInstance
from vrp_diffusion_quantum.quantum.neighborhoods import ExchangeSubproblem, evaluate_exchange
from vrp_diffusion_quantum.quantum.qubo_bias import (
    DiffusionBiasConfig,
    build_biased_exchange_qubo,
    exchange_bias_terms,
)
from vrp_diffusion_quantum.utils.feasibility import route_cost


def save(paper: Path, name: str) -> None:
    for suffix in ("pdf", "svg", "png"):
        plt.savefig(paper / "figures" / f"{name}.{suffix}", bbox_inches="tight", dpi=180)
    plt.close()


def architecture(paper: Path) -> None:
    _, ax = plt.subplots(figsize=(11, 6.2))
    ax.set(xlim=(-0.2, 12), ylim=(-0.3, 6.4))
    ax.axis("off")
    blue, amber = "#235789", "#9a5c12"
    boxes = {
        "prior": (0, 4.9, "Frozen CMD-inspired prior\nfixed same-route matrix P"),
        "construct": (4.1, 4.9, "Neural construction\ncache feasible incumbent"),
        "select": (8.2, 4.9, "Select two-route neighborhood\nfixed / movable customers"),
        "energy": (8.2, 2.8, "S + alpha B(P) + capacity penalty\noptimized: assignment y + slack"),
        "fresh": (4.1, 2.8, "FRESH: classical SA / local search\n96 graphs, 5 local seeds"),
        "history": (0, 2.8, "HISTORICAL: simulated QAOA / SQA\nseparate alpha-zero panels"),
        "decode": (4.1, 0.6, "Decode / repair / NN + 2-opt\nrerank by true route cost"),
        "accept": (8.2, 0.6, "Accept strict feasible cost gain\nupdate routes; keep P fixed"),
    }
    for key, (x, y, label) in boxes.items():
        historical = key == "history"
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                3.5,
                1.0,
                boxstyle="round,pad=.05",
                facecolor="#fff4df" if historical else "#eef4f9",
                edgecolor=amber if historical else blue,
                linestyle="--" if historical else "-",
                linewidth=1.4,
            )
        )
        ax.text(x + 1.75, y + 0.5, label, ha="center", va="center", fontsize=9)

    def arrow(start: tuple[float, float], end: tuple[float, float], old: bool = False) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.4,
                color=amber if old else blue,
                linestyle="--" if old else "-",
            )
        )

    arrow((3.55, 5.4), (4.0, 5.4))
    arrow((7.65, 5.4), (8.1, 5.4))
    arrow((9.95, 4.85), (9.95, 3.85))
    arrow((8.1, 3.3), (7.65, 3.3))
    arrow((9.95, 3.85), (9.95, 4.1), True)
    arrow((9.95, 4.1), (1.75, 4.1), True)
    arrow((1.75, 4.1), (1.75, 3.85), True)
    arrow((5.85, 2.75), (5.85, 1.65))
    arrow((1.75, 2.75), (4.05, 1.1), True)
    arrow((7.65, 1.1), (8.1, 1.1))
    ax.text(
        0.1,
        0.25,
        "Blue: newly evaluated paths\nDashed amber: archived simulations",
        fontsize=9,
        color=blue,
    )
    ax.text(
        0.1,
        6.1,
        "Fixed prior -> local coefficients -> sampled assignments -> accepted routes",
        fontsize=12,
        weight="bold",
    )
    save(paper, "architecture_flow")


def fidelity(paper: Path, pairs: pd.DataFrame) -> None:
    graph = pairs.groupby("base_graph_id")[["rho_difference", "regret_difference"]].mean()
    assert len(pairs) == 96 and len(graph) == 24
    assert pairs.rho_difference.notna().sum() == 84
    graph.to_csv(paper / "figures/fidelity_graph_deltas.csv")
    metrics = json.loads((paper / "tables/fidelity_source.json").read_text())
    _, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    for ax, field, title in zip(
        axes,
        ("rho_difference", "regret_difference"),
        ("Spearman change", "Argmin regret change (cost)"),
        strict=True,
    ):
        values = graph[field].dropna().to_numpy()
        metric = next(
            row
            for row in metrics
            if row["metric"] == ("rho" if field == "rho_difference" else "regret_at_argmin")
        )
        bounds = metric["ci95"]
        mean = float(values.mean())
        assert abs(mean - metric["difference"]) < 1e-10
        ax.scatter(
            np.linspace(-0.12, 0.12, len(values)),
            np.sort(values),
            c="#235789",
            s=25,
            alpha=0.85,
            label="One graph mean",
        )
        ax.errorbar(
            0.42,
            mean,
            yerr=[[mean - bounds[0]], [bounds[1] - mean]],
            fmt="D",
            color="#ba4a00",
            capsize=5,
            label="Mean and 95% CI",
        )
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set(xlim=(-0.3, 0.7), xticks=[], title=title, ylabel="Alpha 0.25 minus zero")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    save(paper, "fidelity_distribution")


def formation(paper: Path, results: Path, pairs: pd.DataFrame) -> None:
    frozen = json.loads((results / "development/frozen_subproblems.json").read_text())
    # Structural eligibility only; sorting/selection never examines outcome values.
    eligible = [
        x for x in frozen if len(x["subproblem"]["movable"]) >= 4 and all(x["subproblem"]["fixed"])
    ]
    item = min(eligible, key=lambda x: x["entry"]["id"])
    data, record = item["subproblem"], item["record"]
    instance = CVRPInstance(
        np.array(item["coords"]),
        np.array(item["demands"]),
        item["capacity"],
        0,
        record["instance_id"],
        record["n_customers"],
        None,
        {},
    )
    sub = ExchangeSubproblem(
        tuple(data["route_indices"]),
        tuple(data["movable"]),
        tuple(tuple(x) for x in data["fixed"]),
        tuple(data["initial_assignment"]),
        np.array(data["demands"]),
        tuple(data["fixed_loads"]),
        data["capacity"],
        tuple(tuple(x) for x in data["initial_routes"]),
        data["n_customers"],
    )
    prior = np.array(item["prior"])
    config = DiffusionBiasConfig(True, 0.25)
    base = build_biased_exchange_qubo(instance, sub, prior, DiffusionBiasConfig(True, 0))
    biased = build_biased_exchange_qubo(instance, sub, prior, config)
    bias = exchange_bias_terms(base, prior, config)
    m = sub.size
    affinity = np.array(
        [[prior[c, list(f)].mean() if f else 0.5 for f in sub.fixed] for c in sub.movable]
    )
    # Reuse deterministic reconstruction to validate already enumerated frozen records.
    rows = []
    orders = {}
    for y in itertools.product((0, 1), repeat=m):
        if not sub.is_feasible(y):
            continue
        cost, first, second = evaluate_exchange(instance, sub, y)
        yv = np.asarray(y)
        linear = np.where(yv, biased.insertion_costs[:, 0], biased.insertion_costs[:, 1]).sum()
        pair = sum(
            biased.pair_weights[i, j] for i in range(m) for j in range(i + 1, m) if y[i] == y[j]
        )
        energy = float(linear + pair + bias.energy([*y, *([0] * (bias.num_variables - m))]))
        rows.append({"assignment": str(y), "energy_zero_penalty": energy, "true_cost": cost})
        orders[str(y)] = (first, second)
    points = pd.DataFrame(rows)
    points["tie_energy"] = points.energy_zero_penalty.round(10)
    best = points.sort_values(["tie_energy", "assignment"]).iloc[0]
    expected = pairs[pairs.neighborhood_id == item["entry"]["id"]].iloc[0]
    assert abs(best.true_cost - expected.argmin_true_cost_bias) < 1e-8
    points.to_csv(paper / "figures/formation_assignments.csv", index=False)
    before = [list(x) for x in sub.initial_routes]
    after = [list(x) for x in orders[best.assignment]]
    original_cost = route_cost(instance, before)
    loads = [sum(instance.customer_demands()[r]) for r in after]
    figure, axes = plt.subplots(3, 2, figsize=(8.5, 10))

    def draw(ax: plt.Axes, routes: list[list[int]], title: str) -> None:
        xy = instance.customer_coords()
        for route, color in zip(routes, ("#235789", "#ba4a00"), strict=True):
            path = np.vstack([instance.coords[0], xy[route], instance.coords[0]])
            ax.plot(path[:, 0], path[:, 1], "o-", color=color, markersize=3, linewidth=1)
            for c in route:
                ax.annotate(str(c), xy[c], xytext=(3, 3), textcoords="offset points", fontsize=7)
        xy_m = xy[list(sub.movable)]
        ax.scatter(xy_m[:, 0], xy_m[:, 1], s=65, facecolors="none", edgecolors="black")
        ax.scatter(*instance.coords[0], marker="s", color="black", s=30)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")

    draw(axes[0, 0], before, f"Incumbent routes; cost {original_cost:.4f}")
    im = axes[0, 1].imshow(prior[np.ix_(sub.movable, sub.movable)], vmin=0, vmax=1)
    axes[0, 1].set_title("Fixed movable-pair P", fontsize=10)
    axes[0, 1].set_xticks(range(m), sub.movable, fontsize=8)
    axes[0, 1].set_yticks(range(m), sub.movable, fontsize=8)
    figure.colorbar(im, ax=axes[0, 1], fraction=0.05)
    x = np.arange(m)
    axes[1, 0].bar(x - 0.18, affinity[:, 0], width=0.36, label="Route a")
    axes[1, 0].bar(x + 0.18, affinity[:, 1], width=0.36, label="Route b")
    axes[1, 0].set(xticks=x, xticklabels=sub.movable, ylim=(0, 1), title="Fixed-route affinities")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].bar(x, np.diag(bias.matrix)[:m], color="#235789")
    axes[1, 1].axhline(0, color="black", linewidth=0.8)
    axes[1, 1].set(xticks=x, xticklabels=sub.movable, title="Bias-only linear increments delta h")
    matrix = np.triu(bias.matrix[:m, :m], 1)
    bound = max(float(np.abs(matrix).max()), 1e-9)
    im = axes[2, 0].imshow(matrix, cmap="coolwarm", vmin=-bound, vmax=bound)
    axes[2, 0].set_title("Bias-only pair increments delta J", fontsize=10)
    axes[2, 0].set_xticks(range(m), sub.movable, fontsize=8)
    axes[2, 0].set_yticks(range(m), sub.movable, fontsize=8)
    figure.colorbar(im, ax=axes[2, 0], fraction=0.05)
    draw(
        axes[2, 1],
        after,
        f"Energy-minimum candidate; cost {best.true_cost:.4f}\n"
        f"Loads {loads[0]:g}, {loads[1]:g} / Q={sub.capacity:g}",
    )
    figure.tight_layout()
    save(paper, "formation_example")
    manifest = {
        "neighborhood_id": item["entry"]["id"],
        "selection": (
            "lexicographically first ID with m>=4 and nonempty fixed sets; no outcome filter"
        ),
        "movable": list(sub.movable),
        "fixed": [list(x) for x in sub.fixed],
        "fixed_loads": list(sub.fixed_loads),
        "capacity": sub.capacity,
        "affinities": affinity.tolist(),
        "delta_h": np.diag(bias.matrix)[:m].tolist(),
        "delta_J": matrix.tolist(),
        "bias_constant": bias.offset,
        "capacity_penalty_zero": base.qubo.penalty_weights["capacity"],
        "capacity_penalty_bias": biased.qubo.penalty_weights["capacity"],
        "incumbent_affected_cost": original_cost,
        "candidate_cost": float(best.true_cost),
        "candidate_loads": [float(x) for x in loads],
        "strict_acceptance": bool(best.true_cost < original_cost - 1e-9),
        "before_routes": before,
        "candidate_routes": after,
        "feasible_assignments": len(points),
        "new_solver_runs": 0,
    }
    (paper / "figures/formation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build_revision_figures(paper: Path, results: Path, pairs: pd.DataFrame) -> None:
    architecture(paper)
    fidelity(paper, pairs)
    formation(paper, results, pairs)
