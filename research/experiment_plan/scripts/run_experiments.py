"""Evidence workflow for original-v1; run stages in the documented order.

Raw outputs use exclusive creation. Derived reports can be rebuilt. No production algorithm
is modified. JSON research records have heterogeneous schemas, hence explicit Any annotations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from scipy.stats import kendalltau, spearmanr

from vrp_diffusion_quantum.data.dataset import load_example
from vrp_diffusion_quantum.data.types import CVRPInstance
from vrp_diffusion_quantum.quantum.neighborhoods import (
    ExchangeSubproblem,
    Neighborhood,
    ReorderSubproblem,
    evaluate_exchange,
    extract_exchange_subproblem,
)
from vrp_diffusion_quantum.quantum.neighborhoods import (
    NeighborhoodConfig as NeighborhoodConfig,
)
from vrp_diffusion_quantum.quantum.neighborhoods import (
    select_neighborhoods as select_neighborhoods,
)
from vrp_diffusion_quantum.quantum.qubo import QUBOSample, solve_simulated_annealing
from vrp_diffusion_quantum.quantum.qubo_bias import (
    DiffusionBiasConfig,
    build_biased_exchange_qubo,
    build_biased_reorder_qubo,
)
from vrp_diffusion_quantum.quantum.qubo_exchange import (
    ExchangeQUBO,
    bounded_slack_coefficients,
    repair_exchange,
)
from vrp_diffusion_quantum.quantum.qubo_reorder import decode_reorder, encode_reorder
from vrp_diffusion_quantum.quantum.refinement import (
    AnnealingQUBOSolver as AnnealingQUBOSolver,
)
from vrp_diffusion_quantum.quantum.refinement import (
    ClassicalSolver,
)
from vrp_diffusion_quantum.quantum.refinement import (
    refine_solution as refine_solution,
)
from vrp_diffusion_quantum.utils.feasibility import route_cost, validate_routes

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "research/experiment_plan"
RESULTS = ROOT / "research/experiment_results/original_v1_20261020"
COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
SEEDS = list(range(5))
SCHEMA = (
    "run_id method_version source_commit panel_id base_graph_id n_customers spatial_regime "
    "demand_capacity_config reference_cost starting_cost final_true_cost reference_gap_percent "
    "objective_mode alpha prior_type selector_type neighborhood_id neighborhood_type "
    "neighborhood_size binary_assignment_bits slack_bits quadratic_terms coefficient_scale "
    "solver solver_seed solver_budget_s sample_count objective_eval_count energy_best "
    "feasible_raw_count repaired_count repair_failed_count accepted_move_count runtime_prior_s "
    "runtime_construct_s runtime_build_qubo_s runtime_solver_s runtime_decode_repair_s "
    "runtime_total_s config_hash dataset_hash"
).split()


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path: Path) -> dict[str, Any] | list[Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields or ["status"])
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def emit(handle: TextIO, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, allow_nan=False) + "\n")
    handle.flush()


def ci(values: list[float] | np.ndarray) -> list[float] | None:
    data = np.asarray(values, dtype=float)
    if len(data) < 2:
        return None
    rng = np.random.default_rng(20261020)
    draws = data[rng.integers(0, len(data), (10000, len(data)))].mean(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def coefficients(exchange: ExchangeQUBO) -> dict[str, Any]:
    matrix = exchange.qubo.matrix
    nonzero = np.abs(matrix[np.abs(matrix) > 1e-12])
    n = exchange.qubo.num_variables
    quadratic = int(np.count_nonzero(np.triu(matrix, 1)))
    return {
        "binary_assignment_bits": exchange.size,
        "slack_bits": n - exchange.size,
        "quadratic_terms": quadratic,
        "quadratic_density": quadratic / (n * (n - 1) / 2) if n > 1 else 0.0,
        "coefficient_scale": float(nonzero.max()) if len(nonzero) else 0.0,
        "coefficient_min_nonzero": float(nonzero.min()) if len(nonzero) else None,
        "coefficient_dynamic_range": float(nonzero.max() / nonzero.min()) if len(nonzero) else None,
        "capacity_penalty": exchange.qubo.penalty_weights["capacity"],
        "num_variables": n,
        "statevector_complex128_bytes": 16 * 2**n,
        "qaoa_over_16_qubits": n > 16,
    }


def independent_parts(
    instance: CVRPInstance, sub: ExchangeSubproblem, prior: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Literal formulas, independent of builder helpers and stored insertion arrays."""
    xy = instance.customer_coords()
    depot = instance.coords[instance.depot_index]
    insertion = np.zeros((sub.size, 2))
    for i, customer in enumerate(sub.movable):
        for r, fixed in enumerate(sub.fixed):
            path = [depot, *(xy[c] for c in fixed), depot]
            insertion[i, r] = min(
                np.linalg.norm(a - xy[customer])
                + np.linalg.norm(xy[customer] - b)
                - np.linalg.norm(a - b)
                for a, b in itertools.pairwise(path)
            )
    positive = insertion[insertion > 0]
    scale = float(positive.mean()) if len(positive) else 1.0
    affinity = np.asarray(
        [[float(prior[c, list(f)].mean()) if f else 0.5 for f in sub.fixed] for c in sub.movable]
    )
    linear_bias = (1 - affinity) * scale
    if mode == "confidence":
        linear_bias *= np.abs(2 * affinity - 1)
    geometry = np.zeros((sub.size, sub.size))
    pair_bias = geometry.copy()
    for i, j in itertools.combinations(range(sub.size), 2):
        geometry[i, j] = np.linalg.norm(xy[sub.movable[i]] - xy[sub.movable[j]]) / max(
            sub.size - 1, 1
        )
        p = prior[sub.movable[i], sub.movable[j]]
        pair_bias[i, j] = scale * (1 - 2 * p)
        if mode == "confidence":
            pair_bias[i, j] *= abs(2 * p - 1)
    return insertion, geometry, linear_bias, pair_bias


def literal_energy(
    exchange: ExchangeQUBO,
    state: tuple[int, ...],
    parts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    alpha: float,
) -> float:
    sub = exchange.subproblem
    insertion, geometry, linear_bias, pair_bias = parts
    y = np.asarray(state[: sub.size])
    same = np.equal.outer(y, y)
    energy = float(y @ insertion[:, 0] + (1 - y) @ insertion[:, 1] + (geometry * same).sum())
    energy += alpha * float(
        y @ linear_bias[:, 0] + (1 - y) @ linear_bias[:, 1] + (pair_bias * same).sum()
    )
    loads = sub.loads(y)
    penalty = exchange.qubo.penalty_weights["capacity"]
    for r, section in enumerate(exchange.slack_slices):
        if section is not None:
            weights = bounded_slack_coefficients(round(sub.capacity - sub.fixed_loads[r]))
            slack = sum(w * b for w, b in zip(weights, state[section], strict=True))
            energy += penalty * (loads[r] + slack - sub.capacity) ** 2
    return energy


def assignment_state(exchange: ExchangeQUBO, assignment: tuple[int, ...]) -> tuple[int, ...]:
    """Minimum-penalty slack for this assignment, including capacity-violating choices."""
    sub = exchange.subproblem
    state = [*assignment, *([0] * (exchange.qubo.num_variables - sub.size))]
    loads = sub.loads(assignment)
    for r, section in enumerate(exchange.slack_slices):
        if section is not None:
            weights = bounded_slack_coefficients(round(sub.capacity - sub.fixed_loads[r]))
            target = max(0, round(sub.capacity - loads[r]))
            bits = min(
                itertools.product((0, 1), repeat=len(weights)),
                key=lambda b: abs(sum(w * x for w, x in zip(weights, b, strict=True)) - target),
            )
            state[section] = bits
    return tuple(state)


def mathematical_checks() -> None:
    out = RESULTS / "mat_01"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(29031)
    rows = []
    cases = [
        ("both_binding", [2, 2, 2, 2], 5, ((4,), (5,)), (1, 1)),
        ("empty_fixed", [2, 2, 2, 2], 5, ((), ()), (0, 0)),
        ("zero_demand", [0, 0, 1, 1], 1, ((), ()), (0, 0)),
        ("nonbinding", [1, 1, 1, 1], 10, ((4,), (5,)), (1, 1)),
        ("zero_slack", [0, 0, 1, 1], 2, ((4,), (5,)), (2, 0)),
    ]
    for name, demands, capacity, fixed, loads in cases:
        coords = rng.random((7, 2))
        instance = CVRPInstance(
            coords, np.array([0, *demands, *loads], dtype=float), capacity, 0, name, 6, 29031, {}
        )
        sub = ExchangeSubproblem(
            (0, 1),
            (0, 1, 2, 3),
            fixed,
            (1, 0, 1, 0),
            np.array(demands, dtype=float),
            loads,
            capacity,
            n_customers=6,
        )
        prior = rng.random((6, 6))
        prior = (prior + prior.T) / 2
        np.fill_diagonal(prior, 0)
        for mode in ("probability", "confidence"):
            for alpha in (0.0, 0.5, 4.0):
                exchange = build_biased_exchange_qubo(
                    instance, sub, prior, DiffusionBiasConfig(True, alpha, mode)
                )
                states = list(itertools.product((0, 1), repeat=exchange.qubo.num_variables))
                parts = independent_parts(instance, sub, prior, mode)
                actual = exchange.qubo.energies(np.asarray(states))
                expected = np.array([literal_energy(exchange, x, parts, alpha) for x in states])
                error = float(np.max(np.abs(actual - expected)))
                assert error < 1e-7, (name, mode, alpha, error)
                feasible = np.array([sub.is_feasible(x[: sub.size]) for x in states])
                # Correct zero-slack states, not arbitrary slack on feasible assignments.
                exact = (
                    np.array(
                        [
                            sum(
                                (
                                    sub.loads(x[: sub.size])[r]
                                    + sum(
                                        w * b
                                        for w, b in zip(
                                            bounded_slack_coefficients(
                                                round(sub.capacity - sub.fixed_loads[r])
                                            ),
                                            x[s],
                                            strict=True,
                                        )
                                    )
                                    - sub.capacity
                                )
                                ** 2
                                for r, s in enumerate(exchange.slack_slices)
                                if s is not None
                            )
                            == 0
                            for x in states
                        ]
                    )
                    & feasible
                )
                assert exact.any(), name
                margin = (
                    float(actual[~feasible].min() - actual[exact].max())
                    if (~feasible).any()
                    else None
                )
                assert margin is None or margin > 0, (name, margin)
                insertion, geometry, bias_linear, bias_pair = parts
                bound = float(
                    np.abs(insertion[:, 0] - insertion[:, 1]).sum()
                    + geometry.sum()
                    + alpha
                    * (
                        np.abs(bias_linear[:, 0] - bias_linear[:, 1]).sum()
                        + np.abs(bias_pair).sum()
                    )
                )
                assert exchange.qubo.penalty_weights["capacity"] > bound
                rows.append(
                    {
                        "case": name,
                        "mode": mode,
                        "alpha": alpha,
                        "states": len(states),
                        "max_energy_error": error,
                        "dominance_margin": margin,
                        "span_bound": bound,
                        **coefficients(exchange),
                    }
                )
    # Reorder: independent path + one-hot formula on every bitstring, k=3.
    coords = rng.random((5, 2))
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    sub = ReorderSubproblem(0, (1, 4), (1, 2, 3), 0, 4, distances, n_customers=5)
    prior = rng.random((5, 5))
    prior = (prior + prior.T) / 2
    np.fill_diagonal(prior, 0)
    for mode in ("probability", "confidence"):
        for alpha in (0.0, 0.5, 4.0):
            reorder = build_biased_reorder_qubo(sub, prior, DiffusionBiasConfig(True, alpha, mode))
            scale = distances[distances > 0].mean()
            errors, feasible_energy, invalid_energy = [], [], []

            def transition(
                a: int, b: int, mode: str = mode, alpha: float = alpha, scale: float = scale
            ) -> float:
                p = prior[a, b]
                cost = (1 - p) * (abs(2 * p - 1) if mode == "confidence" else 1)
                return float(distances[a, b] + alpha * scale * cost)

            for state in itertools.product((0, 1), repeat=9):
                grid = np.array(state).reshape(3, 3)
                expected = sum(
                    transition(0, i + 1) * grid[i, 0] + transition(i + 1, 4) * grid[i, 2]
                    for i in range(3)
                )
                expected += sum(
                    transition(i + 1, j + 1) * grid[i, p] * grid[j, p + 1]
                    for i in range(3)
                    for j in range(3)
                    if i != j
                    for p in range(2)
                )
                expected += reorder.qubo.penalty_weights["permutation"] * float(
                    ((grid.sum(0) - 1) ** 2).sum() + ((grid.sum(1) - 1) ** 2).sum()
                )
                actual = reorder.qubo.energy(state)
                errors.append(abs(expected - actual))
                (feasible_energy if decode_reorder(reorder, state) else invalid_energy).append(
                    actual
                )
            assert max(errors) < 1e-7
            assert min(feasible_energy) < min(invalid_energy)
            for order in itertools.permutations(sub.customers):
                if alpha == 0:
                    assert (
                        abs(
                            reorder.qubo.energy(encode_reorder(reorder, order))
                            - sub.path_cost(order)
                        )
                        < 1e-7
                    )
            rows.append(
                {
                    "case": "reorder_k3",
                    "mode": mode,
                    "alpha": alpha,
                    "states": 512,
                    "max_energy_error": max(errors),
                    "dominance_margin": min(invalid_energy) - min(feasible_energy),
                }
            )
    write_json(out / "checks.json", {"created_utc": now(), "checks": rows, "passed": True})
    write_csv(out / "checks.csv", rows)
    print("MAT-01", len(rows), "exhaustive checks passed", flush=True)


def audit() -> None:
    import torch

    environment = {
        "created_utc": now(),
        "source_commit": COMMIT,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "git_status_before": subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True
        ),
    }
    sources = [*sorted((ROOT / "src").rglob("*.py")), Path(__file__), ROOT / "pyproject.toml"]
    environment["source_hashes"] = {str(p.relative_to(ROOT).as_posix()): sha(p) for p in sources}
    environment["code_hash"] = digest(environment["source_hashes"])
    write_json(PLAN / "environment.json", environment)
    inventory = []
    for panel in ("development", "validation"):
        path = ROOT / f"outputs/phase6_20261001/neighborhoods_{panel}.json"
        d = read(path)
        for rec in d["instances"]:
            for key, hashed in (("file", "file_sha256"), ("m_prob", "m_prob_sha256")):
                p = ROOT / rec[key]
                inventory.append(
                    {
                        "claim_id": "frozen_inputs",
                        "artifact_path": rec[key],
                        "config_path": str(path.relative_to(ROOT)),
                        "seed": None,
                        "graph_set": panel,
                        "method": "baseline-v1.0",
                        "metric": "sha256",
                        "verified_status": "VERIFIED"
                        if p.exists() and sha(p) == rec[hashed]
                        else "FAILED",
                        "notes": rec["instance_id"],
                    }
                )
    # Verify every copied archive hash. This does not establish the statistical
    # correctness of prose.
    manifest = read(ROOT / "docs/evidence/phase6_20261001/manifest.json")
    archive_hashes = []
    for rel, expected in manifest["files"].items():
        path = ROOT / "docs/evidence/phase6_20261001" / rel
        archive_hashes.append(
            {
                "path": str(path.relative_to(ROOT).as_posix()),
                "expected_sha256": expected,
                "actual_sha256": sha(path) if path.exists() else None,
                "matches": path.exists() and sha(path) == expected,
            }
        )
    write_json(RESULTS / "aud_00/archive_hashes.json", archive_hashes)
    # Recompute historical headline numbers from all individual rows, without re-running methods.
    historical = []
    frozen = ROOT / "outputs/baseline_freeze_20261001"
    for panel, source in (("reserved", "reserved_test_scored"), ("ood", "frozen_ood")):
        baseline = [
            read(p) for p in sorted((frozen / source).glob("*.json")) if p.name != "summary.json"
        ]
        baseline = [r for r in baseline if "instance_id" in r and "cost" in r]
        lookup = {r["instance_id"]: r for r in baseline}
        assert len(lookup) == len(baseline)
        historical.append(
            {
                "panel": panel,
                "method": "baseline",
                "graphs": len(baseline),
                "mean_gap_percent": float(
                    np.mean(
                        [
                            100 * (r["cost"] - r["reference_cost"]) / r["reference_cost"]
                            for r in baseline
                        ]
                    )
                ),
                "source": str((frozen / source).relative_to(ROOT)),
            }
        )
        for folder in sorted((ROOT / "outputs/phase6_20261001/final").glob(panel + "_*")):
            path = folder / "rows.jsonl"
            if not path.exists():
                continue
            data = jsonl(path)
            methods = sorted({r["solver"] for r in data})
            for method in methods:
                selected = [r for r in data if r["solver"] == method]
                keys = [r["instance_id"] for r in selected]
                assert len(keys) == len(set(keys)) and set(keys) == set(lookup)
                errors = []
                for r in selected:
                    b = lookup[r["instance_id"]]
                    errors += [
                        abs(b["cost"] - r["initial_cost"]),
                        abs(b["reference_cost"] - r["reference_cost"]),
                    ]
                    example = load_example(ROOT / b["file"])
                    assert validate_routes(example.instance, r["routes"]).feasible
                    errors.append(abs(route_cost(example.instance, r["routes"]) - r["final_cost"]))
                assert max(errors) < 1e-6
                historical.append(
                    {
                        "panel": panel,
                        "method": method,
                        "graphs": len(selected),
                        "mean_gap_percent": float(
                            np.mean(
                                [
                                    100
                                    * (r["final_cost"] - r["reference_cost"])
                                    / r["reference_cost"]
                                    for r in selected
                                ]
                            )
                        ),
                        "source": str(path.relative_to(ROOT).as_posix()),
                        "max_cost_error": max(errors),
                    }
                )
    write_csv(RESULTS / "aud_00/historical_recomputed.csv", historical)
    for row in historical:
        inventory.append(
            {
                "claim_id": "historical_gap",
                "artifact_path": row["source"],
                "config_path": "docs/phase6_final_test_protocol_2026-10-02.md",
                "seed": 0,
                "graph_set": row["panel"],
                "method": row["method"],
                "metric": "mean_gap_percent",
                "verified_status": "VERIFIED_FROM_ARCHIVED_ROWS",
                "notes": json.dumps(row),
            }
        )
    freeze = read(frozen / "freeze_manifest.json")
    checkpoints = []
    for size, artifacts in freeze["artifacts"].items():
        for kind, spec in artifacts.items():
            p = ROOT / spec["checkpoint"]
            checkpoints.append(
                {
                    "size": size,
                    "kind": kind,
                    "path": spec["checkpoint"],
                    "expected": spec["checkpoint_sha256"],
                    "actual": sha(p) if p.exists() else None,
                }
            )
    write_json(RESULTS / "aud_00/checkpoints.json", checkpoints)
    assert all(r["expected"] == r["actual"] for r in checkpoints)
    assert all(r["verified_status"] != "FAILED" for r in inventory)
    write_csv(PLAN / "evidence_inventory.csv", inventory)
    print(
        "AUD-00",
        len(inventory),
        "inventory entries; historical headlines",
        historical[:4],
        flush=True,
    )


def graph_inputs(per_size: int) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    archived = read(ROOT / "outputs/phase6_20261001/neighborhoods_development.json")
    records = []
    for size in (20, 50, 100):
        records += sorted(
            [r for r in archived["instances"] if r["n_customers"] == size],
            key=lambda r: r["instance_id"],
        )[:per_size]
    entries = defaultdict(list)
    for e in archived["neighborhoods"]:
        if e["kind"] == "exchange" and len(e["customers"]) <= 8:
            entries[e["instance_id"]].append(e)
    return records, entries


def priors_for(
    instance: CVRPInstance, prior: np.ndarray, oracle: np.ndarray
) -> dict[str, np.ndarray]:
    tri = np.triu_indices(instance.n_customers, 1)
    shuffled = np.zeros_like(prior)
    shuffled[tri] = np.random.default_rng(20261020).permutation(prior[tri])
    shuffled += shuffled.T
    xy = instance.customer_coords()
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    # Distribution-matched distance ranking: no labels or fitted calibration parameters.
    geometry = np.zeros_like(prior)
    indices = np.argsort(distances[tri], kind="stable")
    values = np.empty(len(indices))
    values[indices] = np.sort(prior[tri])[::-1]
    geometry[tri] = values
    geometry += geometry.T
    flat = np.full_like(prior, 0.5)
    np.fill_diagonal(flat, 0)
    return {
        "diffusion": prior,
        "flat": flat,
        "shuffled": shuffled,
        "geometry": geometry,
        "oracle_diagnostic": oracle.astype(float),
    }


def calibration(prior: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    tri = np.triu_indices(len(prior), 1)
    p = prior[tri]
    y = target[tri]
    bins = []
    ece = 0.0
    for i in range(10):
        mask = (p >= i / 10) & ((p < (i + 1) / 10) if i < 9 else p <= 1)
        if not mask.any():
            continue
        pred = float(p[mask].mean())
        actual = float(y[mask].mean())
        ece += int(mask.sum()) / len(p) * abs(pred - actual)
        bins.append({"bin": i, "count": int(mask.sum()), "prediction": pred, "target": actual})
    positive = p >= 0.5
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece,
        "mean_probability": float(p.mean()),
        "prevalence": float(y.mean()),
        "confidence": float(np.abs(2 * p - 1).mean()),
        "precision": float(y[positive].mean()) if positive.any() else None,
        "recall": float((positive & (y == 1)).sum() / y.sum()) if y.sum() > 0 else None,
        "bins": bins,
    }


def base_row(record: dict[str, Any], entry: dict[str, Any], panel: str) -> dict[str, Any]:
    row = dict.fromkeys(SCHEMA)
    row.update(
        {
            "run_id": RESULTS.name,
            "method_version": "original-v1",
            "source_commit": COMMIT,
            "panel_id": panel,
            "base_graph_id": record["instance_id"],
            "n_customers": record["n_customers"],
            "spatial_regime": "random",
            "reference_cost": record["reference_cost"],
            "starting_cost": record.get("baseline_cost", record.get("cost")),
            "objective_mode": "probability",
            "selector_type": entry["neighborhood_type"],
            "neighborhood_id": entry["id"],
            "neighborhood_type": "exchange",
            "neighborhood_size": len(entry["customers"]),
            "dataset_hash": record.get("file_sha256"),
            "config_hash": digest({"reads": 8, "sweeps": 32, "seeds": SEEDS}),
        }
    )
    return row


def sample_diagnostic(
    instance: CVRPInstance,
    exchange: ExchangeQUBO,
    seed: int,
    solver: str,
    *,
    budget: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sub = exchange.subproblem
    start = time.perf_counter()
    if solver == "sa":
        if budget is None:
            samples = solve_simulated_annealing(
                exchange.qubo, num_reads=8, num_sweeps=32, seed=seed
            )
        else:
            samples = []
            i = 0
            while not samples or time.perf_counter() - start < budget:
                samples += solve_simulated_annealing(
                    exchange.qubo, num_reads=1, num_sweeps=32, seed=seed + i
                )
                i += 1
    else:
        rng = np.random.default_rng(seed)
        samples = []
        while True:
            state = tuple(int(b) for b in rng.integers(0, 2, exchange.qubo.num_variables))
            samples.append(QUBOSample(state, exchange.qubo.energy(state)))
            if budget is None and len(samples) >= 8:
                break
            if budget is not None and time.perf_counter() - start >= budget:
                break
    solver_s = time.perf_counter() - start
    generated_count = len(samples)
    samples.sort(key=lambda s: (s.energy, s.x))
    # A timed uniform sampler can generate many more states than SA. Freeze the retained
    # reconstruction count at eight; report generated and retained counts separately.
    if budget is not None:
        samples = samples[:8]
    start = time.perf_counter()
    stages = []
    raw_costs = []
    repaired_costs = []
    raw_full = 0
    raw_assignment = 0
    changed = 0
    failed = 0
    initial = route_cost(instance, [list(r) for r in sub.initial_routes if r])
    for rank, sample in enumerate(samples):
        y = tuple(sample.x[: sub.size])
        feasible = sub.is_feasible(y)
        full_ok = (
            all(
                abs(
                    sub.loads(y)[r]
                    + sum(
                        w * b
                        for w, b in zip(
                            bounded_slack_coefficients(round(sub.capacity - sub.fixed_loads[r])),
                            sample.x[section],
                            strict=True,
                        )
                    )
                    - sub.capacity
                )
                < 1e-8
                for r, section in enumerate(exchange.slack_slices)
                if section is not None
            )
            and feasible
        )
        raw_full += full_ok
        raw_assignment += feasible
        raw = evaluate_exchange(instance, sub, y)[0] if feasible else None
        if raw is not None:
            raw_costs.append(raw)
        repair_start = time.perf_counter()
        repaired = repair_exchange(exchange, y)
        repair_s = time.perf_counter() - repair_start
        violation = max(0, sub.loads(y)[0] - sub.capacity) + max(0, sub.loads(y)[1] - sub.capacity)
        cost = None
        vehicles = None
        if repaired is not None:
            assert sub.is_feasible(repaired)
            cost, first, second = evaluate_exchange(instance, sub, repaired)
            vehicles = int(bool(first)) + int(bool(second))
            repaired_costs.append(cost)
            changed += repaired != y
        else:
            failed += 1
        stages.append(
            {
                "sample_rank_energy": rank,
                "state": list(sample.x),
                "assignment": list(y),
                "energy": sample.energy,
                "feasible_raw_assignment": feasible,
                "feasible_raw_full_qubo": full_ok,
                "raw_true_cost": raw,
                "raw_violation": violation,
                "repaired_assignment": list(repaired) if repaired is not None else None,
                "repaired_true_cost": cost,
                "repair_s": repair_s,
                "repaired_vehicle_count": vehicles,
            }
        )
    decode_s = time.perf_counter() - start
    best = min(repaired_costs) if repaired_costs else initial
    lowest = stages[0]["repaired_true_cost"]
    top4 = [s["repaired_true_cost"] for s in stages[:4] if s["repaired_true_cost"] is not None]
    return {
        "solver": solver,
        "solver_seed": seed,
        "solver_budget_s": budget,
        "sample_count": len(samples),
        "generated_sample_count": generated_count,
        "objective_eval_count": None,
        "energy_best": samples[0].energy,
        "feasible_raw_count": raw_assignment,
        "feasible_raw_full_qubo_count": raw_full,
        "repaired_count": changed,
        "repair_failed_count": failed,
        "best_raw_true_cost": min(raw_costs) if raw_costs else None,
        "lowest_energy_repaired_cost": lowest,
        "best_top4_energy_repaired_cost": min(top4) if top4 else None,
        "best_decoded_repaired_cost": best,
        "accepted_move_count": int(best < initial - 1e-9),
        "rejected_candidate": best >= initial - 1e-9,
        "local_starting_cost": initial,
        "local_final_true_cost": min(initial, best),
        "runtime_solver_s": solver_s,
        "runtime_decode_repair_s": decode_s,
        "runtime_total_s": solver_s + decode_s,
        "nominal_proposed_bit_flips": len(samples) * 32 * exchange.qubo.num_variables
        if solver == "sa"
        else None,
    }, stages


def development(per_size: int, *, pilot: bool) -> None:
    stage = "pilot" if pilot else "development"
    out = RESULTS / stage
    out.mkdir(parents=True, exist_ok=True)
    records, entries = graph_inputs(per_size)
    write_json(
        out / "config.json",
        {
            "created_utc": now(),
            "per_size": per_size,
            "alphas": ALPHAS,
            "seeds": SEEDS,
            "reads": 8,
            "sweeps": 32,
            "source_commit": COMMIT,
            "max_m": 8,
            "max_candidates_per_graph": 4,
            "status": "exploratory",
            "oracle_used_for_selection": False,
            "selection_rule": (
                "minimum graph-mean feasible argmin regret of actual diffusion P; ties "
                "smaller positive alpha"
            ),
        },
    )
    metrics = []
    diagnostics = []
    calrows = []
    frozen = []
    factorial = []
    durations = []
    with (
        (out / "enumerations.jsonl").open("x", encoding="utf-8") as enum_file,
        (out / "solver_rows.jsonl").open("x", encoding="utf-8") as solver_file,
        (out / "sample_stages.jsonl").open("x", encoding="utf-8") as sample_file,
    ):
        for record in records:
            started = time.perf_counter()
            example = load_example(ROOT / record["file"])
            instance = example.instance
            assert sha(ROOT / record["file"]) == record["file_sha256"]
            assert sha(ROOT / record["m_prob"]) == record["m_prob_sha256"]
            prior = np.load(ROOT / record["m_prob"])["m_prob"].astype(float)
            prior = np.clip((prior + prior.T) / 2, 0, 1)
            np.fill_diagonal(prior, 0)
            controls = priors_for(instance, prior, example.constraint_matrix)
            for kind, p in controls.items():
                calrows.append(
                    {
                        "base_graph_id": record["instance_id"],
                        "n_customers": instance.n_customers,
                        "prior_type": kind,
                        **calibration(p, example.constraint_matrix),
                    }
                )
            chosen = entries[record["instance_id"]][:4]
            # All candidates frozen before outcomes. Selection arms share
            # candidate pool and m strata.
            pools = defaultdict(list)
            for entry in chosen:
                hood = Neighborhood(
                    entry["neighborhood_type"],
                    "exchange",
                    tuple(entry["route_indices"]),
                    tuple(entry["customers"]),
                    entry["score"],
                )
                sub = extract_exchange_subproblem(instance, record["routes"], hood)
                frozen.append(
                    {
                        "record": record,
                        "entry": entry,
                        "subproblem": asdict(sub) | {"demands": sub.demands.tolist()},
                        "coords": instance.coords.tolist(),
                        "demands": instance.demands.tolist(),
                        "capacity": instance.capacity,
                        "prior": prior.tolist(),
                        "reconstruction": (
                            "sorted members; deterministic nearest neighbor + 2-opt; "
                            "no retention during enumeration"
                        ),
                    }
                )
                choices = list(itertools.product((0, 1), repeat=sub.size))
                feasible = np.array([sub.is_feasible(y) for y in choices])
                costs = np.array(
                    [
                        evaluate_exchange(instance, sub, y)[0] if ok else np.nan
                        for y, ok in zip(choices, feasible, strict=True)
                    ]
                )
                true_best = float(costs[feasible].min())
                local_start = route_cost(instance, [list(r) for r in sub.initial_routes if r])
                rowbase = base_row(record, entry, stage)
                rowbase["demand_capacity_config"] = {
                    "capacity": sub.capacity,
                    "movable_demands": sub.demands.tolist(),
                    "fixed_loads": sub.fixed_loads,
                }
                uncertainty = float(
                    np.mean(
                        [
                            abs(
                                (np.mean(prior[c, list(sub.fixed[0])]) if sub.fixed[0] else 0.5)
                                - (np.mean(prior[c, list(sub.fixed[1])]) if sub.fixed[1] else 0.5)
                            )
                            for c in sub.movable
                        ]
                    )
                )
                pools[sub.size].append((entry["id"], uncertainty))
                settings = [("diffusion", a) for a in ALPHAS]
                settings += [
                    (kind, a)
                    for kind in controls
                    if kind != "diffusion"
                    for a in ([0.5] if pilot else ALPHAS[1:])
                ]
                for kind, alpha in settings:
                    p = controls[kind]
                    cfg = DiffusionBiasConfig(True, alpha)
                    build_start = time.perf_counter()
                    exchange = build_biased_exchange_qubo(instance, sub, p, cfg)
                    build_s = time.perf_counter() - build_start
                    states = [assignment_state(exchange, y) for y in choices]
                    energies = exchange.qubo.energies(np.asarray(states))
                    parts = independent_parts(instance, sub, p, "probability")
                    # Full builder + slack versus independently expanded
                    # objective on every assignment.
                    errors = [
                        abs(energies[i] - literal_energy(exchange, state, parts, alpha))
                        for i, state in enumerate(states)
                    ]
                    assert max(errors) < 1e-6
                    ids = np.flatnonzero(feasible)
                    ordering = sorted(
                        ids, key=lambda i: (round(float(energies[i]), 10), choices[i])
                    )
                    pick = ordering[0]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rho = (
                            float(spearmanr(energies[feasible], costs[feasible]).statistic)
                            if feasible.sum() > 1
                            else float("nan")
                        )
                        tau = (
                            float(
                                kendalltau(
                                    energies[feasible], costs[feasible], variant="b"
                                ).statistic
                            )
                            if feasible.sum() > 1
                            else float("nan")
                        )
                    ties = [i for i in ids if abs(energies[i] - energies[pick]) < 1e-9]
                    metric = {
                        **rowbase,
                        **coefficients(exchange),
                        "prior_type": kind,
                        "alpha": alpha,
                        "feasible_assignments": int(feasible.sum()),
                        "all_assignments": len(choices),
                        "rho": rho if np.isfinite(rho) else None,
                        "tau_b": tau if np.isfinite(tau) else None,
                        "regret_at_argmin": float(costs[pick] - true_best),
                        "exact_hit": bool(costs[pick] <= true_best + 1e-9),
                        "argmin_ties": len(ties),
                        "argmin_tie_regret_best": float(costs[ties].min() - true_best),
                        "argmin_tie_regret_worst": float(costs[ties].max() - true_best),
                        "top4_contains_true_optimum": bool(
                            min(costs[ordering[:4]]) <= true_best + 1e-9
                        ),
                        "enumerated_best_true_cost": true_best,
                        "argmin_true_cost": float(costs[pick]),
                        "local_starting_cost": local_start,
                        "kept_argmin_true_cost": min(local_start, float(costs[pick])),
                        "capacity_tightness": sum(sub.fixed_loads + tuple(sub.demands))
                        / (2 * sub.capacity),
                        "runtime_build_qubo_s": build_s,
                        "max_formula_error": max(errors),
                    }
                    metrics.append(metric)
                    for i, y in enumerate(choices):
                        insertion, geometry, linear_bias, pair_bias = parts
                        vec = np.array(y)
                        same = np.equal.outer(vec, vec)
                        geom = float(
                            vec @ insertion[:, 0]
                            + (1 - vec) @ insertion[:, 1]
                            + (geometry * same).sum()
                        )
                        bias = float(
                            vec @ linear_bias[:, 0]
                            + (1 - vec) @ linear_bias[:, 1]
                            + (pair_bias * same).sum()
                        )
                        emit(
                            enum_file,
                            {
                                **rowbase,
                                "prior_type": kind,
                                "alpha": alpha,
                                "assignment": y,
                                "state_min_slack": states[i],
                                "feasible_assignment": bool(feasible[i]),
                                "geometric_surrogate": geom,
                                "bias_unweighted": bias,
                                "energy": float(energies[i]),
                                "local_true_cost": float(costs[i]) if feasible[i] else None,
                                "full_true_cost": record["baseline_cost"]
                                - local_start
                                + float(costs[i])
                                if feasible[i]
                                else None,
                                "retained_true_cost": min(
                                    record["baseline_cost"],
                                    record["baseline_cost"] - local_start + float(costs[i]),
                                )
                                if feasible[i]
                                else None,
                            },
                        )
                    # Common solver and seeds, fixed reads. All positive alphas for diffusion;
                    # controls at 0.5 initially; selected controls rerun
                    # in controls stage if needed.
                    if kind == "diffusion" or alpha == 0.5:
                        for seed in SEEDS[:1] if pilot else SEEDS:
                            stats, samples = sample_diagnostic(instance, exchange, seed, "sa")
                            stats = {
                                **rowbase,
                                **coefficients(exchange),
                                **stats,
                                "alpha": alpha,
                                "prior_type": kind,
                                "runtime_build_qubo_s": build_s,
                                "budget_type": "fixed_reads",
                            }
                            stats["runtime_total_s"] += build_s
                            stats["final_true_cost"] = (
                                record["baseline_cost"]
                                - local_start
                                + stats["local_final_true_cost"]
                            )
                            stats["reference_gap_percent"] = (
                                100
                                * (stats["final_true_cost"] - record["reference_cost"])
                                / record["reference_cost"]
                            )
                            emit(solver_file, stats)
                            diagnostics.append(stats)
                            for sample in samples:
                                emit(
                                    sample_file,
                                    {
                                        "neighborhood_id": entry["id"],
                                        "prior_type": kind,
                                        "alpha": alpha,
                                        "solver_seed": seed,
                                        "budget_type": "fixed_reads",
                                        **sample,
                                    },
                                )
                # Stochastic random samples and timed SA versus time-matched classical restarts.
                exchange = build_biased_exchange_qubo(instance, sub, prior, DiffusionBiasConfig())
                for seed in SEEDS[:1] if pilot else SEEDS:
                    for solver, budget in (("random", None), ("sa", 0.025), ("random", 0.025)):
                        stats, samples = sample_diagnostic(
                            instance, exchange, seed, solver, budget=budget
                        )
                        stats = {
                            **rowbase,
                            **coefficients(exchange),
                            **stats,
                            "alpha": 0.0,
                            "prior_type": "diffusion",
                            "budget_type": "fixed_solver_time" if budget else "fixed_reads",
                        }
                        stats["final_true_cost"] = (
                            record["baseline_cost"] - local_start + stats["local_final_true_cost"]
                        )
                        stats["reference_gap_percent"] = (
                            100
                            * (stats["final_true_cost"] - record["reference_cost"])
                            / record["reference_cost"]
                        )
                        emit(solver_file, stats)
                        diagnostics.append(stats)
                        for sample in samples:
                            emit(
                                sample_file,
                                {
                                    "neighborhood_id": entry["id"],
                                    "prior_type": "diffusion",
                                    "alpha": 0.0,
                                    "solver": solver,
                                    "solver_seed": seed,
                                    "budget_type": stats["budget_type"],
                                    **sample,
                                },
                            )
                    for restarts in (1, 5):
                        t = time.perf_counter()
                        result = ClassicalSolver(restarts=restarts, seed=seed).solve_exchange(
                            instance, sub, prior
                        )
                        elapsed = time.perf_counter() - t
                        stats = {
                            **rowbase,
                            "solver": "classical_relocate_swap",
                            "solver_seed": seed,
                            "sample_count": restarts,
                            "objective_eval_count": result.evaluations,
                            "alpha": 0.0,
                            "prior_type": "none",
                            "budget_type": "fixed_restarts",
                            "local_starting_cost": local_start,
                            "local_final_true_cost": min(local_start, result.candidate_cost),
                            "final_true_cost": record["baseline_cost"]
                            - local_start
                            + min(local_start, result.candidate_cost),
                            "runtime_total_s": elapsed,
                            "accepted_move_count": int(result.candidate_cost < local_start - 1e-9),
                        }
                        emit(solver_file, stats)
                        diagnostics.append(stats)
            for size, pool in pools.items():
                # One proposal per nonempty m stratum in each arm; same eligible pool and count.
                uniform = sorted(
                    pool, key=lambda x: digest([20261020, record["instance_id"], x[0]])
                )[0][0]
                guided = min(pool, key=lambda x: (x[1], x[0]))[0]
                factorial += [
                    {
                        "base_graph_id": record["instance_id"],
                        "m": size,
                        "selector_type": name,
                        "neighborhood_id": key,
                        "pool_size": len(pool),
                    }
                    for name, key in (
                        ("matched_random", uniform),
                        ("diffusion_affinity_margin", guided),
                    )
                ]
            durations.append(time.perf_counter() - started)
            print(stage, record["instance_id"], f"{durations[-1]:.2f}s", flush=True)
    write_json(out / "frozen_subproblems.json", frozen)
    write_json(out / "calibration.json", calrows)
    write_csv(out / "fidelity_results.csv", metrics)
    write_csv(out / "factorial_selection.csv", factorial)
    write_json(
        out / "resource_estimate.json",
        {
            "graphs": len(records),
            "neighborhoods": len(frozen),
            "wall_seconds": sum(durations),
            "mean_graph_seconds": float(np.mean(durations)),
            "raw_disk_bytes": sum(p.stat().st_size for p in out.iterdir() if p.is_file()),
            "fresh_96_graph_projection_note": (
                "Baseline inference and loop runtime require separate pilot; development "
                "timings exclude model inference."
            ),
        },
    )
    select = []
    for alpha in ALPHAS[1:]:
        by_graph = defaultdict(list)
        for r in metrics:
            if r["prior_type"] == "diffusion" and r["alpha"] == alpha:
                by_graph[r["base_graph_id"]].append(r["regret_at_argmin"])
        select.append(
            {
                "alpha": alpha,
                "graph_mean_argmin_regret": float(np.mean([np.mean(v) for v in by_graph.values()])),
            }
        )
    chosen_alpha = min(select, key=lambda r: (r["graph_mean_argmin_regret"], r["alpha"]))["alpha"]
    write_json(
        out / "alpha_selection.json",
        {
            "selected_positive_alpha": chosen_alpha,
            "rule": "graph-weighted mean regret; ties smaller alpha",
            "oracle_excluded": True,
            "development_only": True,
            "scores": select,
        },
    )
    print("selected", chosen_alpha, "from development only", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "math", "pilot", "development"])
    parser.add_argument("--per-size", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "audit":
        audit()
    elif args.stage == "math":
        mathematical_checks()
    else:
        development(1 if args.stage == "pilot" else args.per_size, pilot=args.stage == "pilot")


if __name__ == "__main__":
    main()
