"""Exploratory diagnostics from existing rows; never selects a holdout method.

Run from the repository root with: python -m research.analysis.supplemental
This reporting supplement was added after protocol freeze; the frozen experiment
and its source hashes remain unchanged.
"""

from __future__ import annotations

import ast
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from research.experiment_plan.scripts import run_experiments as ex


def main() -> None:
    out = ex.RESULTS
    alpha = ex.read(out / "development/alpha_selection.json")["selected_positive_alpha"]
    dev = pd.DataFrame(ex.jsonl(out / "development/solver_rows.jsonl"))
    selected = pd.DataFrame(ex.jsonl(out / "selected_controls/rows.jsonl"))
    # The main development rows also contain uniform random and local search controls.
    dev = dev[
        (dev.solver != "sa") | ((dev.prior_type == "diffusion") & dev.alpha.isin([0.0, alpha]))
    ]
    selected = selected[
        (selected.prior_type.isin(["no_bias", "diffusion"]))
        | (selected.solver == "classical_relocate_swap")
    ]
    # Fixed-count SA already exists in the development stream; avoid duplicate measurement rows.
    selected = selected[selected.budget_type != "fixed_reads"]
    data = pd.concat([dev, selected], ignore_index=True)
    data["qubo_build_time_recorded"] = data.runtime_build_qubo_s.notna()
    exact = pd.read_csv(out / "development/fidelity_results.csv")
    exact = exact[(exact.prior_type == "diffusion") & (exact.alpha == 0)]
    lookup = exact.set_index("neighborhood_id").enumerated_best_true_cost
    data["reconstructed_reference"] = data.neighborhood_id.map(lookup)
    data["kept_excess_cost"] = (data.local_final_true_cost - data.reconstructed_reference).clip(
        lower=0
    )
    data["kept_exact_hit"] = data.kept_excess_cost <= 1e-9
    data["true_cost_gain"] = data.local_starting_cost - data.local_final_true_cost
    data.to_csv(out / "solver_benchmark_rows.csv", index=False)
    keys = ["solver", "prior_type", "alpha", "budget_type", "n_customers"]
    rows = []
    for setting, block in data.groupby(keys, dropna=False):
        record = dict(zip(keys, setting, strict=True))
        record.update(graphs=block.base_graph_id.nunique(), runs=len(block))
        for metric in (
            "kept_excess_cost",
            "kept_exact_hit",
            "true_cost_gain",
            "runtime_total_s",
            "sample_count",
            "objective_eval_count",
        ):
            graph = block.groupby("base_graph_id")[metric].mean().dropna()
            record[metric + "_mean"] = float(graph.mean()) if len(graph) else None
            interval = ex.ci(graph.to_numpy())
            record[metric + "_ci95_low"] = interval[0] if interval else None
            record[metric + "_ci95_high"] = interval[1] if interval else None
            record[metric + "_graphs_observed"] = len(graph)
        rows.append(record)
    pd.DataFrame(rows).to_csv(out / "solver_benchmark_results.csv", index=False)
    # Variable/penalty statistics are measured on frozen local problems, not QPU timing.
    resources = []
    all_fidelity = pd.read_csv(out / "development/fidelity_results.csv")
    for (a, n), block in all_fidelity[all_fidelity.prior_type == "diffusion"].groupby(
        ["alpha", "n_customers"]
    ):
        resources.append(
            {
                "alpha": a,
                "n_customers": n,
                "neighborhoods": len(block),
                "assignment_bits_mean": float(block.binary_assignment_bits.mean()),
                "slack_bits_mean": float(block.slack_bits.mean()),
                "variables_max": int(block.num_variables.max()),
                "quadratic_density_mean": float(block.quadratic_density.mean()),
                "coefficient_dynamic_range_max": float(block.coefficient_dynamic_range.max()),
                "capacity_penalty_mean": float(block.capacity_penalty.mean()),
                "statevector_complex128_bytes_max": int(block.statevector_complex128_bytes.max()),
                "fraction_over_16_qubits": float(block.qaoa_over_16_qubits.mean()),
                "new_qaoa_runs": 0,
            }
        )
    pd.DataFrame(resources).to_csv(out / "logical_resources.csv", index=False)
    # A perfect within-route membership oracle carries no adjacency information.
    xy = np.array([[0.0, 0.0], [0.1, 0.9], [0.8, 0.1], [0.2, 0.2], [0.9, 0.8]])
    # Reorder distances are start + k customers + end; construct those explicitly.
    coordinates = np.vstack([xy[0], xy[1:], xy[0]])
    sub = ex.ReorderSubproblem(
        0,
        (0, 4),
        (0, 1, 2, 3),
        None,
        None,
        np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1),
        4,
    )
    oracle = np.ones((4, 4)) - np.eye(4)
    reorder = ex.build_biased_reorder_qubo(sub, oracle, ex.DiffusionBiasConfig(True, 1.0))
    from vrp_diffusion_quantum.quantum.qubo_reorder import encode_reorder

    proxy_rows = []
    for order in itertools.permutations(sub.customers):
        true_cost = sub.path_cost(order)
        energy = reorder.qubo.energy(encode_reorder(reorder, order))
        proxy_rows.append(
            {
                "order": str(order),
                "true_cost": true_cost,
                "energy": energy,
                "bias": energy - true_cost,
            }
        )
    assert max(abs(r["bias"]) for r in proxy_rows) < 1e-9
    ex.write_csv(out / "mat_01/reorder_proxy_rows.csv", proxy_rows)
    ex.write_json(
        out / "mat_01/reorder_proxy_diagnostic.json",
        {
            "permutations": len(proxy_rows),
            "true_cost_min": min(r["true_cost"] for r in proxy_rows),
            "true_cost_max": max(r["true_cost"] for r in proxy_rows),
            "bias_range": max(r["bias"] for r in proxy_rows) - min(r["bias"] for r in proxy_rows),
            "interpretation": "Perfect within-route membership P contributes no ordering signal.",
        },
        exclusive=False,
    )
    # Pareto source is graph-weighted; fixed-time means sampling time, as explicitly labeled.
    plt.figure(figsize=(8, 5))
    frontier = (
        data.groupby(["solver", "prior_type", "alpha", "budget_type"])[
            ["runtime_total_s", "kept_excess_cost"]
        ]
        .mean()
        .reset_index()
    )
    for row in frontier.itertuples():
        plt.scatter(row.runtime_total_s, row.kept_excess_cost)
        plt.annotate(
            f"{row.solver}/{row.alpha:g}/{row.budget_type}",
            (row.runtime_total_s, row.kept_excess_cost),
            fontsize=6,
            xytext=(3, 3),
            textcoords="offset points",
        )
    plt.xlabel("Recorded sampling/search + reconstruction seconds / proposal")
    plt.ylabel("Retained cost excess over enumerated reconstructed reference")
    for suffix in ("png", "svg", "pdf"):
        plt.savefig(out / f"figures/fixed_problem_frontier.{suffix}", bbox_inches="tight")
    plt.close()
    frontier.to_csv(out / "fixed_problem_frontier_source.csv", index=False)
    (out / "supplemental_analysis_notes.md").write_text(
        "# Exploratory solver diagnostics\n\n"
        "This supplement was added after protocol freeze and uses development outputs only. "
        "It does not change alpha, algorithms, holdout selection or the primary analysis.\n\n"
        "Fixed-read uniform sampling uses eight states with the same assignment repair and "
        "reconstruction as SA. Fixed-time sampling can generate different counts; up to eight "
        "states are retained for reconstruction. This is a sampling-time match, not an exact "
        "end-to-end runtime match. Timed classical search includes reconstruction and may overrun. "
        "Every observed runtime and count is reported. Missing objective evaluation counts are "
        "null; recorded nominal SA bit flips are a distinct diagnostic.\n\n"
        "Development random/timed raw rows do not separately measure QUBO construction. "
        "Their runtime_total_s excludes that unmeasured build, and the explicit "
        "qubo_build_time_recorded flag prevents interpreting those points as fully equal "
        "end-to-end budgets. Fresh full-loop timings include selection and construction.\n\n"
        "Best-enumerated reconstructed assignment is a reference, not a practical solver or a "
        "global CVRP optimum. Incumbent retention can give a cost below this local reconstructed "
        "reference; excess is clipped at zero and the unmodified costs remain in raw rows. "
        "K=4 energy filtering and all-eight true-cost ranking are post-hoc comparisons on the "
        "same reconstructed samples. Reconstructing only four states would have a different "
        "practical cost. Repair and rescoring gains are conditional diagnostics.\n\n"
        "Reorder oracle diagnostic enumerates all 24 customer orders; a perfect membership "
        "prior has zero bias variation although true path cost varies. This quantifies the "
        "membership/adjacency distinction. No new reorder solver matrix or QAOA/SQA "
        "runs occurred.\n",
        encoding="utf-8",
    )
    trace = []
    folder = ex.ROOT / "src/vrp_diffusion_quantum/quantum"
    for path in sorted(folder.glob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for node in ast.walk(ast.parse("\n".join(lines))):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if any(
                    token in name
                    for token in (
                        "add_linear",
                        "add_constant",
                        "add_quadratic",
                        "add_squared_penalty",
                        "record_penalty",
                        "default_rng",
                        "Random",
                        "repair",
                        "validate_routes",
                    )
                ):
                    trace.append(
                        {
                            "path": str(path.relative_to(ex.ROOT).as_posix()),
                            "line": node.lineno,
                            "operation": name,
                            "source": " ".join(lines[node.lineno - 1 : node.end_lineno]),
                            "source_sha256": ex.sha(path),
                        }
                    )
    ex.write_csv(ex.PLAN / "coefficient_line_map.csv", trace)
    interpretation_path = out / "results_interpretation.md"
    if interpretation_path.exists():
        timing = pd.read_csv(out / "timing_results.csv")
        actual_rows = timing[
            timing.method.str.startswith("('sa',")
            & timing.method.str.contains("diffusion_affinity_margin", regex=False)
            & timing.method.str.contains(str(alpha), regex=False)
        ]
        assert len(actual_rows) == 1
        actual = actual_rows.iloc[0]
        direct = timing[timing.method == "direct PyVRP 3s"].iloc[0]
        # Redraw the clustered frontier with a shared legend and a local zoom.
        # Scientific source values stay exactly those in the frozen report's CSV.
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.3))
        colors = plt.get_cmap("tab10")
        neural = timing[~timing.method.str.startswith("direct")]
        for index, row in enumerate(timing.itertuples()):
            if row.method.startswith("direct"):
                label = row.method.replace("direct ", "")
            elif row.method.startswith("('classical_5'"):
                label = "LS guided, 5 restarts"
            elif row.method.startswith("('sa_then"):
                label = f"SA guided (alpha={alpha:g}) + LS"
            else:
                strategy = "guided" if "diffusion_affinity" in row.method else "random"
                value = alpha if str(alpha) in row.method else 0
                label = f"SA {strategy}, alpha={value:g}"
            for axis in axes:
                axis.scatter(
                    row.runtime_total_s,
                    row.reference_gap_percent,
                    color=colors(index),
                    label=label,
                    s=35,
                )
        axes[0].set_title("All measured methods")
        axes[1].set_title("Refinement arms: detail")
        axes[1].set_xlim(neural.runtime_total_s.min() - 0.04, neural.runtime_total_s.max() + 0.04)
        axes[1].set_ylim(
            neural.reference_gap_percent.min() - 0.15, neural.reference_gap_percent.max() + 0.15
        )
        for axis in axes:
            axis.set_xlabel("Mean measured seconds / graph")
            axis.grid(alpha=0.2)
        axes[0].set_ylabel("Mean heuristic-reference gap (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.29), fontsize=9
        )
        figure.suptitle("Fresh 96 graphs; neural timings include prior and construction")
        for suffix in ("png", "svg", "pdf"):
            figure.savefig(
                out / f"figures/quality_time_frontier.{suffix}", bbox_inches="tight", dpi=170
            )
        plt.close(figure)
        dominance = (
            direct.runtime_total_s <= actual.runtime_total_s
            and direct.reference_gap_percent <= actual.reference_gap_percent
        )
        prior_contrasts = pd.read_csv(out / "prior_paired_contrasts.csv")
        geometry = prior_contrasts[
            (prior_contrasts.contrast == "actual_diffusion_minus_geometry")
            & (prior_contrasts.n_customers == "all")
            & (prior_contrasts.budget_type == "fixed_reads")
        ].iloc[0]
        marker = "\n## Additional verified practical findings\n"
        findings = (
            f"\nDirect PyVRP at its 3s requested budget used mean "
            f"{direct.runtime_total_s:.6f}s per graph and achieved mean heuristic-reference "
            f"gap {direct.reference_gap_percent:.6f}%. Guided positive-bias SA used mean "
            f"{actual.runtime_total_s:.6f}s including prior inference, construction and "
            f"refinement, with mean gap {actual.reference_gap_percent:.6f}%. "
            + (
                "Direct PyVRP dominated this arm on both observed mean quality and time. "
                "The learned refinement pipeline is not practically competitive with this "
                "direct classical solver under these tested budgets.\n"
                if dominance
                else "These measured means show the time/quality tradeoff at the tested budgets; "
                "they do not establish general competitiveness or exact runtime matching.\n"
            )
            + f"\nOn development fixed-read controls, actual diffusion minus geometry "
            f"mean reconstructed cost difference was {geometry.paired_cost_difference:.9f}, "
            f"95% graph-paired CI [{geometry.ci95_low:.9f}, {geometry.ci95_high:.9f}]. "
            + (
                "This interval includes zero, so added learned information beyond this geometry "
                "control is not established.\n"
                if geometry.ci95_low <= 0 <= geometry.ci95_high
                else "This is a development exploratory comparison, "
                "not an independent confirmation.\n"
            )
            + "\nSources: timing_results.csv, prior_paired_contrasts.csv, and their linked raw "
            "rows. Pure model-loading latency and training amortization remain unmeasured; "
            "see research/experiment_plan/timing_and_schema_notes.md.\n"
        )
        text = interpretation_path.read_text(encoding="utf-8").split(marker)[0]
        interpretation_path.write_text(text + marker + findings, encoding="utf-8")
        evidence_path = out / "manuscript_ready_evidence.md"
        evidence = evidence_path.read_text(encoding="utf-8").split(marker)[0]
        evidence_path.write_text(evidence + marker + findings, encoding="utf-8")
        registry_path = ex.PLAN / "experiment_registry.csv"
        registry = pd.read_csv(registry_path).fillna("").to_dict("records")
        for row in registry:
            if row["id"] in ("FACT-04", "SOLV-05", "ROB-07") and (
                "Missing-energy logging failure recovered" not in row["notes"]
            ):
                row["notes"] += (
                    " Missing-energy logging failure recovered without scientific changes; "
                    "canonical rows are rob_07/recovered/graph_rows.jsonl."
                )
        registry += [
            {
                "id": "ROB-07-initial-writer",
                "status": "FAILED",
                "importance": "INSTRUMENTATION",
                "command": (
                    ".venv/Scripts/python.exe "
                    "research/experiment_plan/scripts/run_followup.py fresh"
                ),
                "output_dir": "research/experiment_results/" + out.name + "/rob_07",
                "source_commit": ex.COMMIT,
                "notes": "Stopped on strict JSON serialization of missing raw energy; original "
                "prefix retained. Recovered evaluation is authoritative.",
            },
            {
                "id": "LOG-RECOVERY",
                "status": "COMPLETE",
                "importance": "INSTRUMENTATION",
                "command": ".venv/Scripts/python.exe -m research.analysis.resume_and_report resume",
                "output_dir": "research/experiment_results/" + out.name + "/rob_07/recovered",
                "source_commit": ex.COMMIT,
                "notes": "Nonfinite optional measurements become null; original scientific "
                "source and protocol unchanged; incomplete graph overlap checked.",
            },
        ]
        # Repeated report rebuilds must not duplicate instrumentation entries.
        registry = list({r["id"]: r for r in registry}.values())
        ex.write_csv(registry_path, registry)
        ex.write_csv(out / "experiment_registry.csv", registry)
    ledger_path = out / "completion_manifest.json"
    if ledger_path.exists():
        ledger = ex.read(ledger_path)
        ledger["supplementary_reporting"] = {
            "path": "research/analysis/supplemental.py",
            "sha256": ex.sha(ex.ROOT / "research/analysis/supplemental.py"),
            "added_after_freeze": True,
            "changes_frozen_experiments": False,
            "command": ".venv/Scripts/python.exe -m research.analysis.supplemental",
            "reporting_unit_tests": "research/analysis/test_reporting.py",
            "reporting_tests_sha256": ex.sha(ex.ROOT / "research/analysis/test_reporting.py"),
        }
        ledger["timing_and_schema_qualifications"] = (
            "research/experiment_plan/timing_and_schema_notes.md"
        )
        ledger["experiment_status"] = (
            pd.read_csv(ex.PLAN / "experiment_registry.csv").fillna("").to_dict("records")
        )
        ledger["canonical_tables"] = [p.name for p in out.glob("*.csv")]
        ledger["canonical_figures"] = [
            str(p.relative_to(out).as_posix()) for p in (out / "figures").glob("*.pdf")
        ]
        ledger["artifact_sha256"] = {
            str(p.relative_to(out).as_posix()): ex.sha(p)
            for p in out.rglob("*")
            if p.is_file() and p.name != "completion_manifest.json"
        }
        ex.write_json(ledger_path, ledger, exclusive=False)
    print(json.dumps({"benchmark_rows": len(data), "resource_strata": len(resources)}))


if __name__ == "__main__":
    main()
