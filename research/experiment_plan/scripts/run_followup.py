"""Selected-prior controls, frozen fresh panel, and adaptive original-v1 evaluation.

Never generate a fresh graph until freeze() has written the protocol and code hashes.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import run_experiments as ex

from vrp_diffusion_quantum.quantum.refinement import NeighborhoodSelector, RefinementTrace


def frozen_subproblem(item: dict[str, Any]) -> tuple[ex.CVRPInstance, ex.ExchangeSubproblem]:
    r = item["record"]
    d = item["subproblem"]
    instance = ex.CVRPInstance(
        np.array(item["coords"]),
        np.array(item["demands"]),
        item["capacity"],
        0,
        r["instance_id"],
        r["n_customers"],
        None,
        {},
    )
    sub = ex.ExchangeSubproblem(
        tuple(d["route_indices"]),
        tuple(d["movable"]),
        tuple(tuple(f) for f in d["fixed"]),
        tuple(d["initial_assignment"]),
        np.array(d["demands"]),
        tuple(d["fixed_loads"]),
        d["capacity"],
        tuple(tuple(a) for a in d["initial_routes"]),
        d["n_customers"],
    )
    return instance, sub


def controls() -> None:
    alpha = ex.read(ex.RESULTS / "development/alpha_selection.json")["selected_positive_alpha"]
    out = ex.RESULTS / "selected_controls"
    out.mkdir(parents=True, exist_ok=True)
    ex.write_json(
        out / "config.json",
        {
            "alpha": alpha,
            "seeds": ex.SEEDS,
            "budget_s": 0.025,
            "timed_budget_scope": (
                "sampling only, then up to eight energy-ranked states reconstructed; "
                "classical budget includes reconstruction"
            ),
            "penalty_control": (
                "unbiased S with positive-alpha penalty; original-v1 geometry and "
                "reconstruction unchanged"
            ),
        },
    )
    with (
        (out / "rows.jsonl").open("x", encoding="utf-8") as handle,
        (out / "samples.jsonl").open("x", encoding="utf-8") as sample_handle,
    ):
        for index, item in enumerate(ex.read(ex.RESULTS / "development/frozen_subproblems.json")):
            instance, sub = frozen_subproblem(item)
            record = item["record"]
            entry = item["entry"]
            example = ex.load_example(ex.ROOT / record["file"])
            controls = ex.priors_for(instance, np.array(item["prior"]), example.constraint_matrix)
            biased = ex.build_biased_exchange_qubo(
                instance, sub, controls["diffusion"], ex.DiffusionBiasConfig(True, alpha)
            )
            # Same widened capacity penalty, without any bias terms.
            from vrp_diffusion_quantum.quantum.qubo_exchange import build_exchange_qubo

            penalty_only = build_exchange_qubo(
                instance, sub, penalty_weight=biased.qubo.penalty_weights["capacity"]
            )
            settings = [(kind, alpha, p) for kind, p in controls.items()] + [
                ("no_bias", 0.0, controls["diffusion"])
            ]
            for kind, a, prior in settings:
                build_start = time.perf_counter()
                exchange = ex.build_biased_exchange_qubo(
                    instance, sub, prior, ex.DiffusionBiasConfig(True, a)
                )
                build_s = time.perf_counter() - build_start
                for seed in ex.SEEDS:
                    for budget in (None, 0.025):
                        stats, samples = ex.sample_diagnostic(
                            instance, exchange, seed, "sa", budget=budget
                        )
                        row = {
                            **ex.base_row(record, entry, "development_selected_controls"),
                            **ex.coefficients(exchange),
                            **stats,
                            "prior_type": kind,
                            "alpha": a,
                            "runtime_build_qubo_s": build_s,
                            "budget_type": "fixed_solver_time" if budget else "fixed_reads",
                        }
                        row["runtime_total_s"] += build_s
                        row["final_true_cost"] = (
                            record["baseline_cost"]
                            - stats["local_starting_cost"]
                            + stats["local_final_true_cost"]
                        )
                        row["reference_gap_percent"] = (
                            100
                            * (row["final_true_cost"] - record["reference_cost"])
                            / record["reference_cost"]
                        )
                        ex.emit(handle, row)
                        for sample in samples:
                            ex.emit(
                                sample_handle,
                                {
                                    "neighborhood_id": entry["id"],
                                    "prior_type": kind,
                                    "alpha": a,
                                    "solver_seed": seed,
                                    "budget_type": row["budget_type"],
                                    **sample,
                                },
                            )
            for seed in ex.SEEDS:
                stats, samples = ex.sample_diagnostic(instance, penalty_only, seed, "sa")
                row = {
                    **ex.base_row(record, entry, "development_selected_controls"),
                    **ex.coefficients(penalty_only),
                    **stats,
                    "prior_type": "penalty_only",
                    "alpha": 0.0,
                    "budget_type": "fixed_reads",
                }
                row["final_true_cost"] = (
                    record["baseline_cost"]
                    - stats["local_starting_cost"]
                    + stats["local_final_true_cost"]
                )
                ex.emit(handle, row)
                # Classical repeated single-start searches, including reconstruction in the clock.
                start = time.perf_counter()
                best = float("inf")
                restarts = 0
                evaluations = 0
                while restarts == 0 or time.perf_counter() - start < 0.025:
                    result = ex.ClassicalSolver(restarts=1, seed=seed + restarts).solve_exchange(
                        instance, sub, prior
                    )
                    best = min(
                        best, result.candidate_cost if result.post_repair_feasible else float("inf")
                    )
                    evaluations += result.evaluations
                    restarts += 1
                    # One random restart is provided by the archived multi-start implementation.
                    # Subsequent calls must vary starts, not merely the solver's unused seed.
                    if time.perf_counter() - start < 0.025:
                        result = ex.ClassicalSolver(
                            restarts=2, seed=seed + restarts
                        ).solve_exchange(instance, sub, prior)
                        best = min(
                            best,
                            result.candidate_cost if result.post_repair_feasible else float("inf"),
                        )
                        evaluations += result.evaluations
                        restarts += 2
                initial = ex.route_cost(instance, [list(r) for r in sub.initial_routes if r])
                row = {
                    **ex.base_row(record, entry, "development_selected_controls"),
                    "solver": "classical_relocate_swap",
                    "solver_seed": seed,
                    "solver_budget_s": 0.025,
                    "budget_type": "wall_including_reconstruction",
                    "sample_count": restarts,
                    "objective_eval_count": evaluations,
                    "prior_type": "none",
                    "alpha": 0.0,
                    "local_starting_cost": initial,
                    "local_final_true_cost": min(initial, best),
                    "runtime_total_s": time.perf_counter() - start,
                    "accepted_move_count": int(best < initial - 1e-9),
                    "final_true_cost": record["baseline_cost"] - initial + min(initial, best),
                }
                ex.emit(handle, row)
            if index % 8 == 0:
                print("controls", index + 1, flush=True)


def code_hashes() -> dict[str, str]:
    paths = [
        *sorted((ex.ROOT / "src").rglob("*.py")),
        *sorted((ex.PLAN / "scripts").glob("*.py")),
        ex.ROOT / "scripts/solve_with_baseline.py",
        ex.ROOT / "pyproject.toml",
    ]
    return {str(p.relative_to(ex.ROOT).as_posix()): ex.sha(p) for p in paths}


def freeze(per_size: int) -> None:
    alpha = ex.read(ex.RESULTS / "development/alpha_selection.json")["selected_positive_alpha"]
    hashes = code_hashes()
    environment = ex.read(ex.PLAN / "environment.json")
    checkpoints = ex.read(ex.RESULTS / "aud_00/checkpoints.json")
    config = {
        "created_utc": ex.now(),
        "method_version": "original-v1",
        "source_commit": ex.COMMIT,
        "code_hash": ex.digest(hashes),
        "source_hashes": hashes,
        "timing_hardware": {
            key: environment[key] for key in ("platform", "processor", "cpu_count", "gpu")
        },
        "software_versions": environment["packages"],
        "model_checkpoint_hash": {
            f"n{row['size']}_{row['kind']}": row["actual"] for row in checkpoints
        },
        "alpha": alpha,
        "bias_mode": "probability",
        "primary_hypothesis": (
            "positive-alpha diffusion-conditioned exchange QUBO decreases mean final "
            "feasible cost versus alpha=0 SA on fresh independent graphs"
        ),
        "primary_contrast": (
            "diffusion_affinity_margin positive alpha minus diffusion_affinity_margin alpha=0"
        ),
        "primary_outcomes": [
            "final_true_cost",
            "paired gap percentage points to common heuristic reference",
        ],
        "selection_provenance": (
            "development/alpha_selection.json; minimum graph-weighted argmin regret; "
            "oracle excluded"
        ),
        "panel_id": "fresh_uniform_20261020",
        "per_size": per_size,
        "sizes": [20, 50, 100],
        "generation_master_seed": 2026102017,
        "generation_child_rule": "SeedSequence([master,n,index]); default_rng",
        "capacity": {"20": 30, "50": 40, "100": 50},
        "spatial_regime": "random uniform unit square, random depot",
        "demands": "independent uniform integers 1..9",
        "prior_seed": 0,
        "starts": 16,
        "inference_steps": 50,
        "solver_seeds": ex.SEEDS,
        "sa_reads": 8,
        "sa_sweeps": 32,
        "max_rounds": 3,
        "max_exchange_size": 6,
        "proposals_per_round": 2,
        "neighborhood_pool_per_type": 8,
        "selector": (
            "common deduplicated uncertain_m + two_route_exchange pool; one per m stratum"
            " for the two largest m strata; ranked by mean absolute fixed-route affinity "
            "difference; alternate hash-ranked matched_random arm"
        ),
        "stopping": "stop at first no-improvement round or three rounds",
        "secondary_arms": [
            "matched_random alpha0",
            "matched_random positive alpha",
            "classical 5 restarts guided",
            "positive-alpha guided SA followed by classical 5 restarts",
        ],
        "direct_pyvrp": [{"seconds": 1.0, "seed": 2112}, {"seconds": 3.0, "seed": 2113}],
        "reference": (
            "minimum true Euclidean cost of two independent feasible direct PyVRP runs, "
            "1s seed2112 and 3s seed2113; heuristic, no optimum certification"
        ),
        "bootstrap": {
            "unit": "independent base graph; solver repeats averaged within graph",
            "draws": 10000,
            "seed": 20261020,
            "interval": "percentile 95%",
            "stratified_by_size": True,
        },
        "confirmatory_scope": "one frozen primary contrast; all other analyses exploratory",
        "power": (
            "No a priori power guarantee; CI containing zero is inconclusive, never equivalence"
        ),
        "training_uncertainty": "one archived checkpoint per size, not retrained; not estimated",
        "timing": (
            "single process CPU refinement; CUDA synchronized prior and construction; all"
            " end-to-end inference and refinement included; model loading reported "
            "separately and excluded from amortized per-instance time"
        ),
        "output_dir": str(ex.RESULTS.relative_to(ex.ROOT).as_posix()),
        "resource_estimate": ex.read(ex.RESULTS / "pilot/loop_resource_estimate.json"),
        "reconstruction_rule": (
            "evaluate_exchange: sorted memberships; deterministic nearest-neighbor + "
            "2-opt; capacity repair by archived geometric surrogate; strict true-cost "
            "feasible acceptance"
        ),
        "holdout_created": False,
        "required_not_run": [
            "new training or training-seed sweep",
            "physical quantum execution",
            "proposed-v2 formulation",
            "new CVRPLIB evaluation",
            "new OOD confirmatory panel",
        ],
    }
    ex.write_json(ex.PLAN / "protocol_frozen.json", config)
    text = f"""# Frozen original-v1 experiment protocol

Frozen at {config["created_utc"]}, before generating fresh instances. Source commit
`{ex.COMMIT}`; full source content hash `{config["code_hash"]}`. The machine-readable
protocol is authoritative: `protocol_frozen.json`.

Primary contrast: guided SA with alpha={alpha:g} minus guided SA with alpha=0, with
the same cached initial neural routes, P, solver seeds 0..4, eight reads, 32 sweeps,
exchange limit six, two proposals per round, and a three-round cap. The original-v1
builder widens capacity penalties for the added bias; the penalty-only development
control isolates this confound. Later accepted moves cause neighborhoods to diverge.

Generate {per_size} graphs each at N20, N50, N100 using master seed 2026102017 only
after this declaration. New graph identities and coordinates are generated directly,
never obtained by repartitioning old graphs. No training or tuning uses this panel.
The development alpha selection excludes the oracle. All other comparisons, including
the four-cell selector factorial and polishing, are exploratory.

Reference: best feasible true Euclidean cost from PyVRP 1s/seed2112 and 3s/seed2113.
This is a heuristic-reference gap, not an optimality gap. Report absolute costs and
paired gap differences, by size and pooled. Average solver repeats within graph;
bootstrap independent graphs 10,000 times with seed20261020. Report seed variation.
No equivalence claim for a CI containing zero, no quantum advantage, and no SOTA claim.

Pilot projects roughly {config["resource_estimate"]["projection_96_graph_2_arms_5_seeds_s"]:.0f}s
for the 96-graph primary loop pair, excluding model inference, direct references, and
secondary arms. Allow several times this for the complete matrix. Raw development
disk size is recorded separately. No proposed-v2 method is authorized by this protocol.

Re-run with `.venv/Scripts/python.exe research/experiment_plan/scripts/run_followup.py fresh`.
Raw-output existence and source hashes are checked before work. The freeze itself is
never overwritten; it must be versioned anew for any methodological change.
"""
    (ex.PLAN / "protocol_frozen.md").write_text(text, encoding="utf-8")
    print("FROZEN", config["code_hash"], "alpha", alpha, "graphs", 3 * per_size, flush=True)


def verify_freeze() -> dict[str, Any]:
    config = ex.read(ex.PLAN / "protocol_frozen.json")
    assert code_hashes() == config["source_hashes"], (
        "Source changed after freeze; do not run holdout."
    )
    return config


def selector(strategy: str, config: dict[str, Any]) -> NeighborhoodSelector:
    """Matched common-pool proposal ranking; P always remains fixed for each graph."""
    cfg = ex.NeighborhoodConfig(
        max_exchange_size=config["max_exchange_size"],
        max_per_type=config["neighborhood_pool_per_type"],
    )

    def select(
        instance: ex.CVRPInstance, routes: list[list[int]], prior: np.ndarray
    ) -> list[ex.Neighborhood]:
        pool = ex.select_neighborhoods(
            instance, routes, m_prob=prior, config=cfg, types=("uncertain_m", "two_route_exchange")
        )
        unique = {(n.route_indices, tuple(sorted(n.customers))): n for n in pool}
        by_size = {}
        for n in unique.values():
            by_size.setdefault(n.size, []).append(n)
        selected = []
        for m in sorted(by_size, reverse=True)[: config["proposals_per_round"]]:

            def score(n: ex.Neighborhood) -> str | tuple[float, tuple[int, ...], tuple[int, ...]]:
                if strategy == "matched_random":
                    return ex.digest(
                        [20261020, instance.instance_id, n.route_indices, sorted(n.customers)]
                    )
                sub = ex.extract_exchange_subproblem(instance, routes, n)
                margin = []
                for c in sub.movable:
                    a = float(prior[c, list(sub.fixed[0])].mean()) if sub.fixed[0] else 0.5
                    b = float(prior[c, list(sub.fixed[1])].mean()) if sub.fixed[1] else 0.5
                    margin.append(abs(a - b))
                return float(np.mean(margin)), n.route_indices, n.customers

            selected.append(min(by_size[m], key=score))
        # When all neighborhoods have one size, use up to two from that common stratum.
        if len(selected) == 1:
            m = selected[0].size
            remaining = [n for n in by_size[m] if n != selected[0]]
            if remaining:
                selected.append(min(remaining, key=score))
        return selected

    return select


def fresh() -> None:
    config = verify_freeze()
    out = ex.RESULTS / "rob_07"
    out.mkdir(parents=True, exist_ok=True)
    ex.write_json(
        out / "started.json",
        {
            "created_utc": ex.now(),
            "protocol_sha256": ex.sha(ex.PLAN / "protocol_frozen.json"),
            "status": "started",
        },
    )
    from vrp_diffusion_quantum.data.dataset import make_example, save_example
    from vrp_diffusion_quantum.data.generate_cvrp import generate_instance
    from vrp_diffusion_quantum.data.solve_cvrp import solve_instance
    from vrp_diffusion_quantum.data.types import LabeledSolution

    manifest = []
    direct = []
    # Fingerprint known prior evaluation graphs by coordinates and demands, not filenames.
    old_fingerprints = set()
    for folder in ("frozen_panel", "frozen_validation", "reserved_test_scored", "frozen_ood"):
        for p in (ex.ROOT / "outputs/baseline_freeze_20261001" / folder).glob("*.json"):
            record = ex.read(p)
            if "file" in record:
                instance = ex.load_example(ex.ROOT / record["file"]).instance
                old_fingerprints.add(
                    ex.digest(
                        [instance.coords.tolist(), instance.demands.tolist(), instance.capacity]
                    )
                )
    seen = set()
    with (out / "direct_pyvrp.jsonl").open("x", encoding="utf-8") as direct_file:
        for size in config["sizes"]:
            for index in range(config["per_size"]):
                seed_seq = np.random.SeedSequence([config["generation_master_seed"], size, index])
                generated = generate_instance(
                    size, np.random.default_rng(seed_seq), capacity=config["capacity"][str(size)]
                )
                identity = f"fresh20261020_n{size}_{index:04d}"
                instance = ex.CVRPInstance(
                    generated.coords,
                    generated.demands.astype(float),
                    generated.capacity,
                    0,
                    identity,
                    size,
                    int(seed_seq.generate_state(1)[0]),
                    {
                        "master_seed": config["generation_master_seed"],
                        "child": [size, index],
                        "customer_mode": "random",
                        "depot_mode": "random",
                        "demand_mode": "uniform",
                    },
                )
                fingerprint = ex.digest(
                    [instance.coords.tolist(), instance.demands.tolist(), instance.capacity]
                )
                assert fingerprint not in old_fingerprints and fingerprint not in seen
                seen.add(fingerprint)
                solutions = []
                for setting in config["direct_pyvrp"]:
                    solution = solve_instance(
                        generated, time_limit=setting["seconds"], seed=setting["seed"]
                    )
                    routes = [[c - 1 for c in r] for r in solution.routes]
                    assert ex.validate_routes(instance, routes).feasible
                    cost = ex.route_cost(instance, routes)
                    direct_row = {
                        "base_graph_id": identity,
                        "n_customers": size,
                        "solver": "direct_pyvrp",
                        "solver_seed": setting["seed"],
                        "solver_budget_s": setting["seconds"],
                        "final_true_cost": cost,
                        "runtime_total_s": solution.runtime_seconds,
                        "routes": routes,
                        "feasible": True,
                    }
                    ex.emit(direct_file, direct_row)
                    direct.append(direct_row)
                    solutions.append((cost, routes, solution))
                cost, routes, best = min(solutions, key=lambda r: r[0])
                label = LabeledSolution(
                    routes,
                    cost,
                    len(routes),
                    True,
                    "pyvrp_heuristic_reference",
                    best.time_budget,
                    best.seed,
                    best.runtime_seconds,
                )
                path = out / "examples" / (identity + ".json")
                assert not path.exists()
                save_example(make_example(instance, label), path)
                manifest.append(
                    {
                        "instance_id": identity,
                        "n_customers": size,
                        "file": str(path.relative_to(ex.ROOT).as_posix()),
                        "file_sha256": ex.sha(path),
                        "fingerprint": fingerprint,
                        "reference_cost": cost,
                        "seed": instance.seed,
                        "generated_utc": ex.now(),
                    }
                )
                print("fresh generated", identity, flush=True)
    ex.write_json(
        out / "dataset_manifest.json",
        {
            "created_utc": ex.now(),
            "protocol_sha256": ex.sha(ex.PLAN / "protocol_frozen.json"),
            "examples": manifest,
            "dataset_hash": ex.digest(manifest),
            "independence": {
                "new_seed_stream": True,
                "repartitioned_old_graphs": False,
                "known_old_fingerprints_compared": len(old_fingerprints),
                "exact_overlap": 0,
                "limitation": (
                    "Independence follows new random generation; not an exhaustive bytewise scan "
                    "of all historical training files."
                ),
            },
        },
    )
    # Invoke the archived CUDA baseline unchanged, with no reference-membership access in inference.
    command = [
        sys.executable,
        str(ex.ROOT / "scripts/solve_with_baseline.py"),
        "--examples",
        str(out / "dataset_manifest.json"),
        "--assignment",
        str(ex.ROOT / "outputs/baseline_freeze_20261001/frozen_assignment.json"),
        "--output",
        str(out / "initial"),
        "--starts",
        "16",
        "--steps",
        "50",
        "--seed",
        "0",
        "--warmup",
        "2",
        "--once",
    ]
    import subprocess

    start = time.perf_counter()
    with (out / "baseline_inference.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, cwd=ex.ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    ex.write_json(
        out / "inference_accounting.json",
        {
            "wall_including_model_loading_warmup_s": time.perf_counter() - start,
            "command": command,
            "per_instance_inference": (
                "initial/*.json; synchronized prior_seconds and policy_seconds"
            ),
        },
    )
    print("fresh baseline inference complete", flush=True)
    run_loops(config, out, manifest)


def run_loops(config: dict[str, Any], out: Path, manifest: list[dict[str, Any]]) -> None:
    with (
        (out / "graph_rows.jsonl").open("x", encoding="utf-8") as handle,
        (out / "loop_steps.jsonl").open("x", encoding="utf-8") as steps_handle,
    ):
        for rec in manifest:
            instance = ex.load_example(ex.ROOT / rec["file"]).instance
            baseline = ex.read(out / "initial" / (rec["instance_id"] + ".json"))
            prior = np.load(out / "initial" / (rec["instance_id"] + ".m_prob.npz"))[
                "m_prob"
            ].astype(float)
            prior = np.clip((prior + prior.T) / 2, 0, 1)
            np.fill_diagonal(prior, 0)
            reference = rec["reference_cost"]
            for seed in config["solver_seeds"]:
                # Interleave arm execution order deterministically to reduce
                # systematic timing drift.
                arms = [
                    (s, a)
                    for s in ("diffusion_affinity_margin", "matched_random")
                    for a in (0.0, config["alpha"])
                ]
                if seed % 2:
                    arms.reverse()
                guided_biased = None
                for strategy, alpha in arms:
                    started = time.perf_counter()
                    solver = ex.AnnealingQUBOSolver(
                        num_reads=config["sa_reads"],
                        num_sweeps=config["sa_sweeps"],
                        seed=seed,
                        bias=ex.DiffusionBiasConfig(True, alpha),
                    )
                    trace = ex.refine_solution(
                        instance,
                        baseline["routes"],
                        solver,
                        m_prob=prior,
                        max_rounds=config["max_rounds"],
                        selector=selector(strategy, config),
                    )
                    elapsed = time.perf_counter() - started
                    if strategy == "diffusion_affinity_margin" and alpha > 0:
                        guided_biased = (trace, elapsed)
                    record_loop(
                        handle,
                        steps_handle,
                        instance,
                        rec,
                        baseline,
                        trace,
                        elapsed,
                        reference,
                        seed,
                        strategy,
                        alpha,
                        "sa",
                        config,
                    )
                started = time.perf_counter()
                trace = ex.refine_solution(
                    instance,
                    baseline["routes"],
                    ex.ClassicalSolver(restarts=5, seed=seed),
                    m_prob=prior,
                    max_rounds=config["max_rounds"],
                    selector=selector("diffusion_affinity_margin", config),
                )
                record_loop(
                    handle,
                    steps_handle,
                    instance,
                    rec,
                    baseline,
                    trace,
                    time.perf_counter() - started,
                    reference,
                    seed,
                    "diffusion_affinity_margin",
                    0.0,
                    "classical_5",
                    config,
                )
                before, elapsed = guided_biased
                started = time.perf_counter()
                trace = ex.refine_solution(
                    instance,
                    before.routes,
                    ex.ClassicalSolver(restarts=5, seed=seed),
                    m_prob=prior,
                    max_rounds=config["max_rounds"],
                    selector=selector("diffusion_affinity_margin", config),
                )
                trace.initial_cost = before.initial_cost
                trace.steps = before.steps + trace.steps
                record_loop(
                    handle,
                    steps_handle,
                    instance,
                    rec,
                    baseline,
                    trace,
                    elapsed + time.perf_counter() - started,
                    reference,
                    seed,
                    "diffusion_affinity_margin",
                    config["alpha"],
                    "sa_then_classical_5",
                    config,
                )
            print("fresh evaluated", rec["instance_id"], flush=True)
    ex.write_json(
        out / "finished.json",
        {
            "completed_utc": ex.now(),
            "graphs": len(manifest),
            "seeds": config["solver_seeds"],
            "arms": 6,
        },
    )


def record_loop(
    handle: TextIO,
    steps_handle: TextIO,
    instance: ex.CVRPInstance,
    rec: dict[str, Any],
    baseline: dict[str, Any],
    trace: RefinementTrace,
    elapsed: float,
    reference: float,
    seed: int,
    strategy: str,
    alpha: float,
    solver: str,
    config: dict[str, Any],
) -> None:
    assert ex.validate_routes(instance, trace.routes).feasible
    assert abs(ex.route_cost(instance, trace.routes) - trace.final_cost) < 1e-7
    assert trace.final_cost <= baseline["cost"] + 1e-9
    row = dict.fromkeys(ex.SCHEMA)
    row.update(
        {
            "run_id": ex.RESULTS.name,
            "method_version": "original-v1",
            "source_commit": ex.COMMIT,
            "panel_id": config["panel_id"],
            "base_graph_id": instance.instance_id,
            "n_customers": instance.n_customers,
            "spatial_regime": "random",
            "demand_capacity_config": {"capacity": instance.capacity, "demand": "uniform1..9"},
            "reference_cost": reference,
            "starting_cost": baseline["cost"],
            "final_true_cost": trace.final_cost,
            "reference_gap_percent": 100 * (trace.final_cost - reference) / reference,
            "objective_mode": "probability",
            "alpha": alpha,
            "prior_type": "diffusion",
            "selector_type": strategy,
            "solver": solver,
            "solver_seed": seed,
            "sample_count": sum(s.num_samples for s in trace.steps),
            "objective_eval_count": None,
            "accepted_move_count": trace.accepted_steps,
            "runtime_prior_s": baseline["prior_seconds"],
            "runtime_construct_s": baseline["policy_seconds"],
            "runtime_solver_s": sum(s.runtime_seconds for s in trace.steps),
            "runtime_total_s": elapsed + baseline["total_seconds"],
            "runtime_refinement_s": elapsed,
            "config_hash": ex.sha(ex.PLAN / "protocol_frozen.json"),
            "dataset_hash": rec["file_sha256"],
            "routes": trace.routes,
            "vehicles_before": len(baseline["routes"]),
            "vehicles_after": len(trace.routes),
            "attempted_steps": len(trace.steps),
            "skipped_stale": trace.skipped_stale,
            "primary_arm": strategy == "diffusion_affinity_margin" and solver == "sa",
        }
    )
    ex.emit(handle, row)
    for index, step in enumerate(trace.steps):
        ex.emit(
            steps_handle,
            {
                "base_graph_id": instance.instance_id,
                "solver_seed": seed,
                "solver": solver,
                "selector_type": strategy,
                "alpha": alpha,
                "step_index": index,
                **asdict(step),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["controls", "freeze", "fresh"])
    parser.add_argument("--per-size", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "controls":
        controls()
    elif args.stage == "freeze":
        freeze(args.per_size)
    else:
        fresh()


if __name__ == "__main__":
    main()
