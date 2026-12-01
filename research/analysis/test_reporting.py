"""Checks that scientific summaries preserve graph clustering and exact slack semantics."""

from __future__ import annotations

import importlib
import itertools
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from research.analysis.resume_and_report import clean


def test_missing_energy_serializes_as_null_without_changing_costs() -> None:
    row = {
        "raw_energy": float("nan"),
        "cost": 12.5,
        "routes": [[1, 2]],
        "nested": {"missing": float("inf"), "seed": 3},
    }
    actual = json.loads(json.dumps(clean(row), allow_nan=False))
    assert actual == {
        "raw_energy": None,
        "cost": 12.5,
        "routes": [[1, 2]],
        "nested": {"missing": None, "seed": 3},
    }


@pytest.fixture
def reporting(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    folder = Path(__file__).resolve().parents[1] / "experiment_plan/scripts"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("build_reports")


def test_graph_weighting_does_not_treat_repeats_as_independent(reporting: ModuleType) -> None:
    data = pd.DataFrame(
        [{"base_graph_id": "a", "method": "x", "cost": 1.0}] * 100
        + [{"base_graph_id": "b", "method": "x", "cost": 9.0}]
    )
    row = reporting.group_summary(data, ["method"], "cost").iloc[0]
    assert row.graphs == 2
    assert row.graph_mean == 5.0
    assert row.subproblem_weighted_mean < 2.0


def test_stratified_ci_is_deterministic_and_preserves_constant_effect(
    reporting: ModuleType,
) -> None:
    data = pd.DataFrame({"n_customers": [20, 20, 50, 50, 100, 100], "effect": [-0.5] * 6})
    first = reporting.primary_interval(data, "effect")
    assert first == reporting.primary_interval(data, "effect")
    assert np.allclose(first, [-0.5, -0.5])


def test_minimized_slack_matches_full_bit_enumeration(reporting: ModuleType) -> None:
    ex = reporting.ex
    instance = ex.CVRPInstance(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([0.0, 2.0, 2.0, 2.0]),
        4,
        0,
        "toy",
        3,
        1,
        {},
    )
    sub = ex.ExchangeSubproblem(
        (0, 1),
        (0, 1, 2),
        ((), ()),
        (1, 1, 0),
        np.array([2.0, 2.0, 2.0]),
        (0.0, 0.0),
        4,
        n_customers=3,
    )
    prior = np.full((3, 3), 0.5)
    np.fill_diagonal(prior, 0)
    exchange = ex.build_biased_exchange_qubo(
        instance, sub, prior, ex.DiffusionBiasConfig(True, 0.25)
    )
    for assignment in itertools.product((0, 1), repeat=3):
        state = ex.assignment_state(exchange, assignment)
        full = [
            exchange.qubo.energy((*assignment, *slack))
            for slack in itertools.product((0, 1), repeat=exchange.qubo.num_variables - 3)
        ]
        assert exchange.qubo.energy(state) == pytest.approx(min(full))


def test_flat_prior_changes_only_constant_energy(reporting: ModuleType) -> None:
    ex = reporting.ex
    instance = ex.CVRPInstance(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        np.array([0.0, 1.0, 1.0]),
        2,
        0,
        "flat",
        2,
        1,
        {},
    )
    sub = ex.ExchangeSubproblem(
        (0, 1),
        (0, 1),
        ((), ()),
        (1, 0),
        np.array([1.0, 1.0]),
        (0.0, 0.0),
        2,
        n_customers=2,
    )
    p = np.array([[0.0, 0.5], [0.5, 0.0]])
    zero = ex.build_biased_exchange_qubo(instance, sub, p, ex.DiffusionBiasConfig())
    flat = ex.build_biased_exchange_qubo(instance, sub, p, ex.DiffusionBiasConfig(True, 0.25))
    assert np.array_equal(zero.qubo.matrix, flat.qubo.matrix)
    assert zero.qubo.penalty_weights["capacity"] == flat.qubo.penalty_weights["capacity"]
    assert flat.qubo.offset > zero.qubo.offset
