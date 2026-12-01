"""Check manuscript dependencies and traceability without claiming TeX compilation."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
RESULTS = "research/experiment_results/original_v1_20261020/"

# One source description per generated table. More detailed prose claims are in
# evidence_map.md; this register also preserves every printed numerical table row.
TABLES = {
    "fresh_main": (
        "main_tables",
        "6 / practical refinement",
        "rob_07/recovered/graph_rows.jsonl; rob_07/direct_pyvrp.jsonl",
        "96 graphs; 5 refinement seeds; 1 seed/direct budget",
        "Cost, heuristic-reference gap (%), elapsed seconds, improved graph count; "
        "model loading excluded, direct results help define reference",
    ),
    "primary": (
        "main_tables",
        "6 / primary comparison",
        "primary_confidence_intervals.csv; rob_07/recovered/graph_rows.jsonl",
        "96 graphs pooled, 32/size; 5 seeds averaged",
        "Gap percentage points and absolute cost, 95% graph-bootstrap intervals; "
        "all primary intervals include zero",
    ),
    "fidelity": (
        "fidelity_tables",
        "6 / objective fidelity",
        "fidelity_paired.csv; development/fidelity_results.csv",
        "96 neighborhoods in 24 graphs; exact enumeration",
        "Graph-weighted correlations, cost regret, hit/recall percentages; "
        "84 defined correlations, selected-development effects",
    ),
    "priors": (
        "fidelity_tables",
        "6 / prior controls",
        "prior_paired_contrasts.csv; selected_controls/rows.jsonl",
        "96 neighborhoods, 24 graphs, 5 seeds",
        "Actual-minus-control local retained cost and 95% graph-bootstrap CI; "
        "fixed 8 reads x 32 sweeps, alpha 0.25 except no-bias",
    ),
    "first_round": (
        "fidelity_tables",
        "6 / frozen selector factorial",
        "factorial_first_round_rows.csv",
        "24 graphs, 4 eligible neighborhoods/graph, 5 seeds",
        "Retained local cost change and graph-bootstrap CI; frozen first round, not full loops",
    ),
    "repair": (
        "repair_and_resources",
        "6 / repair diagnostics",
        "repair_results.csv; selected_controls/samples.jsonl",
        "96 neighborhoods, 24 graphs, 5 seeds, 3840 samples/arm",
        "Graph-mean sample percentages and conditional cost gains; "
        "different eligible subsets, not additive causal decomposition",
    ),
    "resources": (
        "repair_and_resources",
        "6 / resources",
        "logical_resources.csv",
        "96 neighborhoods, 32/size, alpha 0.25",
        "Bits, upper-triangle interaction density, fraction above 16 bits (%); "
        "hypothetical cutoff, no new QAOA execution",
    ),
    "calibration": (
        "repair_and_resources",
        "appendix / calibration",
        "calibration_results.csv",
        "24 development graphs, 8/size, actual frozen prior",
        "Score, reference membership prevalence, Brier score and ECE; "
        "reference partition not unique CVRP optimum",
    ),
    "fixed_solvers": (
        "fixed_solver_table",
        "appendix / local solver controls",
        "development/solver_rows.jsonl; selected_controls/rows.jsonl",
        "96 neighborhoods, 24 graphs, 5 seeds",
        "Reconstruction-reference hit (%), nonnegative excess cost, seconds, mean starts; "
        "one/five starts separated, timed stages differ",
    ),
    "archived_sqa": (
        "archived_and_model_tables",
        "appendix / historical SQA",
        "ARCHIVE: outputs/phase6_20261001/experiment_development_sqa/rows.jsonl",
        "430 exchange subproblems from 72 archived graphs, 1 seed",
        "Hit (%), excess (%), seconds, failures; SQA excess conditional on "
        "394 successes, 36 failures excluded from excess only",
    ),
    "archived_qaoa": (
        "archived_and_model_tables",
        "appendix / historical QAOA",
        "ARCHIVE: outputs/phase6_20261001/final/reserved_t6_t9/rows.jsonl",
        "96 archived reserved graphs/method, seed 0, alpha 0",
        "Gap (%), refinement seconds and skipped attempts; depth 1, at most 16 "
        "statevector qubits, not a new positive-alpha test",
    ),
    "model": (
        "archived_and_model_tables",
        "appendix / model configuration",
        "ARCHIVE: outputs/baseline_freeze_20261001/freeze_manifest.json and linked YAMLs",
        "3 size-specific archived checkpoint pairs",
        "Frozen configuration values, including training ceilings; "
        "not measured training duration or a component ablation",
    ),
}


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def uncomment(source: str) -> str:
    return re.sub(r"(?<!\\)%[^\n]*", "", source)


def table_claims() -> int:
    tree = ast.parse((PAPER / "scripts/build_assets.py").read_text(encoding="utf-8"))
    positions = {node.name: node.lineno for node in tree.body if isinstance(node, ast.FunctionDef)}
    lines = [
        "# Numerical table claim register",
        "",
        "Generated by `scripts/check_paper.py`. ER = `" + RESULTS + "`. "
        "Every printed table row is preserved below; table headers define column order. "
        "These supplement the prose/math claims in `evidence_map.md`. "
        "VERIFIED means traced to inputs checked by the asset builder, not scientific superiority.",
        "",
        "| ID | Section / table | Printed row | Code | Source | N / seeds | "
        "Units / caveat | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    count = 0
    for name, (function, section, source, panel, caveat) in TABLES.items():
        tex = (PAPER / f"tables/{name}.tex").read_text(encoding="utf-8")
        for line in tex.splitlines():
            if "&" not in line or not line.endswith(r"\\"):
                continue
            count += 1
            code = f"paper/scripts/build_assets.py:{positions[function]}"
            row = line.removesuffix(r"\\").replace("|", r"\|")
            source_text = source if source.startswith("ARCHIVE:") else "ER: " + source
            lines.append(
                f"| T{count:03d} | {section}: `{name}` | `{row}` | `{code}` | "
                f"{source_text} | {panel} | {caveat} | VERIFIED |"
            )
    (PAPER / "table_claims.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count


def main() -> None:
    errors: list[str] = []
    files = [PAPER / "main.tex"]
    files.extend(sorted((PAPER / "sections").glob("*.tex")))
    files.extend(sorted((PAPER / "appendix").glob("*.tex")))
    files.extend(sorted((PAPER / "tables").glob("*.tex")))
    labels: list[str] = []
    refs: set[str] = set()
    cites: set[str] = set()
    figures: set[str] = set()
    for path in files:
        source = uncomment(path.read_text(encoding="utf-8"))
        stack: list[str] = []
        for token in re.findall(r"(?<!\\)[{}]", source):
            if token == "{":
                stack.append(token)
            elif stack:
                stack.pop()
            else:
                errors.append(f"Unmatched closing brace: {path.name}")
        if stack:
            errors.append(f"Unclosed braces: {path.name}")
        envs: list[str] = []
        for action, env in re.findall(r"\\(begin|end)\{([^}]+)\}", source):
            if action == "begin":
                envs.append(env)
            elif not envs or envs.pop() != env:
                errors.append(f"Environment mismatch: {path.name} / {env}")
        if envs:
            errors.append(f"Unclosed environment: {path.name} / {envs}")
        labels.extend(re.findall(r"\\label\{([^}]+)\}", source))
        refs.update(re.findall(r"\\(?:eqref|ref|pageref)\{([^}]+)\}", source))
        for keys in re.findall(r"\\cite\w*\{([^}]+)\}", source):
            cites.update(key.strip() for key in keys.split(","))
        for target in re.findall(r"\\input\{([^}]+)\}", source):
            if "#" not in target:
                resolved = PAPER / target.replace(r"\paperroot ", "")
                if not resolved.is_file():
                    errors.append(f"Missing input: {target}")
        for target in re.findall(r"\\papertable\{([^}]+)\}", source):
            if not (PAPER / f"tables/{target}.tex").is_file():
                errors.append(f"Missing table: {target}")
        figures.update(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source))
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\s*\{([^,]+),", bib)
    for name, count in Counter(labels).items():
        if count > 1:
            errors.append(f"Duplicate label: {name}")
    for missing in sorted(refs - set(labels)):
        errors.append(f"Undefined reference: {missing}")
    for missing in sorted(cites - set(keys)):
        errors.append(f"Undefined citation: {missing}")
    for figure in sorted(figures):
        if not (PAPER / "figures" / figure).is_file():
            errors.append(f"Missing figure: {figure}")
    required = [
        "README.md",
        "evidence_map.md",
        "claim_audit.md",
        "related_work_matrix.md",
        "reviewer_risk_report.md",
        "change_log_from_october_draft.md",
        "reference_verification.md",
        "asset_provenance.json",
        "archive/october_07_main.tex",
    ]
    for target in required:
        if not (PAPER / target).is_file():
            errors.append(f"Missing deliverable: {target}")
    provenance = json.loads((PAPER / "asset_provenance.json").read_text(encoding="utf-8"))
    for source, expected in provenance["sources"].items():
        if sha(ROOT / source) != expected:
            errors.append(f"Changed asset input: {source}")
    if sha(ROOT / provenance["source_script"]) != provenance["source_script_sha256"]:
        errors.append("Asset builder changed since its last successful run")
    for target, expected in provenance["generated_asset_sha256"].items():
        if sha(PAPER / target) != expected:
            errors.append(f"Changed generated asset: {target}")
    table_rows = table_claims()
    report = {
        "static_checks_passed": not errors,
        "errors": errors,
        "tex_files_checked": len(files),
        "labels": len(labels),
        "resolved_citation_keys": len(cites),
        "bibliography_entries": len(keys),
        "unused_bibliography_entries": sorted(set(keys) - cites),
        "figure_dependencies": sorted(figures),
        "verified_asset_source_hashes": len(provenance["sources"]),
        "verified_generated_asset_hashes": len(provenance["generated_asset_sha256"]),
        "table_register_rows_including_headers": table_rows,
        "compiler_paths": {
            name: shutil.which(name) for name in ("pdflatex", "latexmk", "tectonic")
        },
        "pdf_compiled": False,
        "page_layout_verified": False,
        "visual_review_record": "paper/figure_review.md (PNG previews; pages uncompiled)",
        "limitation": "Static source checks do not replace TeX compilation or page inspection.",
    }
    (PAPER / "validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
