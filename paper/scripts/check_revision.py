"""Review editorial invariants against the preserved pre-edit working tree."""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
REVIEW = PAPER / "revision_positive_framing"
BASELINE = REVIEW / "baseline"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equations(folder: Path) -> Counter[str]:
    blocks = []
    for directory in ("sections", "appendix"):
        for path in (folder / directory).glob("*.tex"):
            blocks.extend(
                re.findall(
                    r"\\begin\{(?:equation|align)\}.*?\\end\{(?:equation|align)\}",
                    path.read_text(encoding="utf-8"),
                    flags=re.S,
                )
            )
    return Counter(re.sub(r"\s+", " ", block) for block in blocks)


def rows(path: Path) -> list[list[str]]:
    return [
        [x.strip() for x in line.removesuffix(r"\\").split("&")]
        for line in path.read_text(encoding="utf-8").splitlines()
        if "&" in line and line.endswith(r"\\")
    ]


def main() -> None:
    errors: list[str] = []
    snapshot = json.loads((REVIEW / "baseline_manifest.json").read_text())
    for rel, expected in snapshot["files"].items():
        if sha(BASELINE / rel) != expected:
            errors.append(f"Baseline changed: {rel}")
    sources = json.loads((BASELINE / "asset_provenance.json").read_text())["sources"]
    for rel, expected in sources.items():
        if sha(ROOT / rel) != expected:
            errors.append(f"Original input changed: {rel}")
    unchanged_tables = []
    for path in sorted((BASELINE / "tables").glob("*.tex")):
        current = PAPER / "tables" / path.name
        if path.stem == "archived_qaoa":
            old_rows, new_rows = rows(path), rows(current)
            # Added recorded wall-time column; existing labels/gaps/skips stay exact.
            if old_rows != [[row[0], row[1], row[3]] for row in new_rows]:
                errors.append("Archived QAOA original gap/skip entries changed")
        elif path.read_bytes() != current.read_bytes():
            errors.append(f"Existing table changed: {path.name}")
        else:
            unchanged_tables.append(path.name)
    if equations(BASELINE) != equations(PAPER):
        errors.append("Displayed scientific equation blocks changed")
    main_source = (PAPER / "main.tex").read_text(encoding="utf-8")
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_source, re.S)[1]
    abstract_words = len(re.findall(r"\S+", abstract))
    if not 170 <= abstract_words <= 230:
        errors.append(f"Abstract outside 170--230 words: {abstract_words}")
    for value in ("0.367", "0.410", "0.043", "0.022", "0.068", "-0.131", "-0.321", "0.032"):
        if value not in abstract:
            errors.append(f"Missing abstract target: {value}")
    required = [
        "revision_plan.md",
        "claim_matrix_before_after.md",
        "result_source_map.csv",
        "quantum_scope_audit.md",
        "novelty_and_citation_audit.md",
        "manuscript_review_checklist.md",
        "summary_of_changes.md",
    ]
    for name in required:
        if not (REVIEW / name).is_file():
            errors.append(f"Missing revision deliverable: {name}")
    modified, diff = [], []
    for rel in snapshot["files"]:
        current = PAPER / rel
        if not current.exists() or sha(current) != snapshot["files"][rel]:
            modified.append(rel)
            if current.suffix in (".tex", ".bib", ".md", ".py") and current.is_file():
                diff.extend(
                    difflib.unified_diff(
                        (BASELINE / rel).read_text(encoding="utf-8").splitlines(keepends=True),
                        current.read_text(encoding="utf-8").splitlines(keepends=True),
                        fromfile="baseline/" + rel,
                        tofile="revised/" + rel,
                    )
                )
    added = [
        path.relative_to(PAPER).as_posix()
        for path in PAPER.rglob("*")
        if path.is_file()
        and REVIEW not in path.parents
        and "__pycache__" not in path.parts
        and path.relative_to(PAPER).as_posix() not in snapshot["files"]
    ]
    (REVIEW / "source_changes.diff").write_text("".join(diff), encoding="utf-8")
    (REVIEW / "modified_files.md").write_text(
        "# Modified files relative to preserved baseline\n\n"
        + "\n".join("- `paper/" + name + "`" for name in sorted(modified))
        + "\n\nAdded manuscript assets/source:\n\n"
        + "\n".join("- `paper/" + name + "`" for name in sorted(added))
        + "\n",
        encoding="utf-8",
    )
    # Supplement the initial source map with new plots and the newly displayed old timing.
    mapping = REVIEW / "result_source_map.csv"
    with mapping.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        records = [row for row in reader if not row["id"].startswith("REV")]
    for index, (item, source, scope, units) in enumerate(
        [
            (
                "formation_example",
                "development/frozen_subproblems.json; fidelity_paired.csv",
                "one structurally selected development neighborhood, deterministic enumeration",
                "P; affinities; bias-only coefficients; capacity/load; local true cost",
            ),
            (
                "fidelity_distribution",
                "fidelity_paired.csv",
                "24 development graphs, 96 neighborhoods",
                "paired graph means, 95% graph CI; 84 defined correlations",
            ),
            (
                "archived_qaoa_time",
                "ARCHIVE: outputs/phase6_20261001/final/reserved_t6_t9/rows.jsonl",
                "96 historical graphs per method, one seed, alpha zero",
                "mean recorded wall_seconds, refinement only, neural inference excluded",
            ),
        ],
        1,
    ):
        records.append(
            dict(
                zip(
                    fields,
                    [
                        f"REV{index:02d}",
                        item,
                        "new display of existing records",
                        source
                        if source.startswith("ARCHIVE:")
                        else "research/experiment_results/original_v1_20261020/" + source,
                        scope,
                        units,
                        "existing v1; no new experiment",
                    ],
                    strict=True,
                )
            )
        )
    with mapping.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    report = {
        "passed": not errors,
        "errors": errors,
        "preserved_baseline_files": len(snapshot["files"]),
        "unchanged_original_input_hashes": len(sources),
        "unchanged_numerical_tables": unchanged_tables,
        "qaoa_original_entries_unchanged": "Archived QAOA original gap/skip entries changed"
        not in errors,
        "displayed_equation_blocks_preserved": equations(BASELINE) == equations(PAPER),
        "abstract_whitespace_word_count": abstract_words,
        "new_experimental_runs": 0,
        "main_pdf_exists": (PAPER / "main.pdf").is_file(),
        "compilation_performed": False,
        "page_layout_verified": False,
    }
    (REVIEW / "revision_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
