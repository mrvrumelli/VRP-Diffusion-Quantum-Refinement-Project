"""Recover the frozen evaluation from a missing-energy JSON logging failure.

Only serialization changes: nonfinite optional measurements become null. The
scientific runner remains byte-for-byte frozen. Original partial files are retained.
"""

from __future__ import annotations

import argparse
import importlib
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, TextIO


def clean(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["resume", "report"])
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "research/experiment_plan/scripts"))
    ex = importlib.import_module("run_experiments")
    follow = importlib.import_module("run_followup")
    config = follow.verify_freeze()
    original = ex.RESULTS / "rob_07"
    recovery = original / "resume_01"
    canonical = original / "recovered"
    if args.stage == "resume":
        rows = ex.jsonl(original / "graph_rows.jsonl")
        counts = Counter(r["base_graph_id"] for r in rows)
        expected = 6 * len(config["solver_seeds"])
        completed = {key for key, count in counts.items() if count == expected}
        manifest = ex.read(original / "dataset_manifest.json")["examples"]
        remaining = [rec for rec in manifest if rec["instance_id"] not in completed]
        ex.write_json(
            recovery / "recovery_manifest.json",
            {
                "created_utc": ex.now(),
                "source_commit": ex.COMMIT,
                "protocol_sha256": ex.sha(ex.PLAN / "protocol_frozen.json"),
                "frozen_code_hash": config["code_hash"],
                "recovery_source_sha256": ex.sha(Path(__file__)),
                "incident": "record_loop step raw_energy=NaN when no sample was repairable; "
                "json.dumps(allow_nan=False) raised ValueError after a graph row was written",
                "fix": "logging only: nonfinite optional floats become JSON null",
                "scientific_source_unchanged": True,
                "complete_graphs_preserved": sorted(completed),
                "partial_graphs_recomputed_with_identical_settings": sorted(
                    set(counts) - completed
                ),
                "original_graph_rows_sha256": ex.sha(original / "graph_rows.jsonl"),
                "original_steps_sha256": ex.sha(original / "loop_steps.jsonl"),
                "remaining_graphs": len(remaining),
                "no_training_generation_or_retuning": True,
            },
        )
        cache = recovery / "initial"
        cache.mkdir()
        for rec in remaining:
            identity = rec["instance_id"]
            for suffix in (".json", ".m_prob.npz"):
                src = original / "initial" / (identity + suffix)
                target = cache / src.name
                shutil.copy2(src, target)
                assert ex.sha(src) == ex.sha(target)
        original_emit = ex.emit

        def emit_null(handle: TextIO, row: dict[str, Any]) -> None:
            original_emit(handle, {key: clean(value) for key, value in row.items()})

        ex.emit = emit_null
        follow.run_loops(config, recovery, remaining)
        new = ex.jsonl(recovery / "graph_rows.jsonl")
        # Recomputed partial-arm outcomes must exactly preserve feasible costs and routes.
        keys = ("base_graph_id", "solver_seed", "solver", "selector_type", "alpha")
        lookup = {tuple(r[k] for k in keys): r for r in new}
        overlap = []
        for row in rows:
            key = tuple(row[k] for k in keys)
            if key in lookup:
                candidate = lookup[key]
                assert abs(row["final_true_cost"] - candidate["final_true_cost"]) < 1e-10
                assert row["routes"] == candidate["routes"]
                overlap.append({"key": list(key), "cost_and_routes_identical": True})
        canonical.mkdir()
        combined = [r for r in rows if r["base_graph_id"] in completed] + new
        assert len(combined) == len(manifest) * expected
        assert len({tuple(r[k] for k in keys) for r in combined}) == len(combined)
        with (canonical / "graph_rows.jsonl").open("x", encoding="utf-8") as handle:
            for row in combined:
                original_emit(handle, row)
        with (canonical / "loop_steps.jsonl").open("x", encoding="utf-8") as handle:
            for row in ex.jsonl(original / "loop_steps.jsonl"):
                if row["base_graph_id"] in completed:
                    original_emit(handle, row)
            for row in ex.jsonl(recovery / "loop_steps.jsonl"):
                original_emit(handle, row)
        ex.write_json(
            canonical / "finished.json",
            {
                "completed_utc": ex.now(),
                "graphs": len(manifest),
                "graph_rows": len(combined),
                "solver_seeds_per_graph": 5,
                "arms": 6,
                "partial_overlap_checks": overlap,
                "recovery_manifest": "rob_07/resume_01/recovery_manifest.json",
                "canonical_graph_rows_sha256": ex.sha(canonical / "graph_rows.jsonl"),
                "original_files_preserved": True,
            },
        )
        print("Frozen evaluation recovered:", len(combined), "graph/seed/arm rows", flush=True)
    else:
        ex.read(canonical / "finished.json")
        original_jsonl = ex.jsonl

        def read_canonical(path: Path) -> list[dict[str, Any]]:
            if path == original / "graph_rows.jsonl":
                return original_jsonl(canonical / "graph_rows.jsonl")
            return original_jsonl(path)

        ex.jsonl = read_canonical
        reports = importlib.import_module("build_reports")
        reports.main()
        # Correct the source links in derived prose; leave the original raw prefix untouched.
        for name in ("results_interpretation.md", "manuscript_ready_evidence.md"):
            path = ex.RESULTS / name
            text = path.read_text(encoding="utf-8").replace(
                "rob_07/graph_rows.jsonl", "rob_07/recovered/graph_rows.jsonl"
            )
            text += (
                "\nLogging recovery: the original run stopped on a missing raw energy (NaN). "
                "The original prefix is preserved. Missing measurements were serialized as null; "
                "complete graphs were retained and only incomplete graphs resumed with identical "
                "scientific settings. See rob_07/resume_01/recovery_manifest.json and "
                "rob_07/recovered/finished.json. No hyperparameter or model changed.\n"
            )
            path.write_text(text, encoding="utf-8")
        ledger = ex.read(ex.RESULTS / "completion_manifest.json")
        ledger["logging_recovery"] = {
            "manifest": "rob_07/resume_01/recovery_manifest.json",
            "canonical_graph_rows": "rob_07/recovered/graph_rows.jsonl",
            "canonical_steps": "rob_07/recovered/loop_steps.jsonl",
            "original_prefix_preserved": True,
            "scientific_source_unchanged": True,
            "resume_and_report_source_sha256": ex.sha(Path(__file__)),
            "report_command": (
                ".venv/Scripts/python.exe -m research.analysis.resume_and_report report"
            ),
        }
        ex.write_json(ex.RESULTS / "completion_manifest.json", ledger, exclusive=False)


if __name__ == "__main__":
    main()
