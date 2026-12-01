# Diffusion-conditioned QUBO manuscript

**Title:** Diffusion-Conditioned QUBO Refinement for Capacitated Vehicle Routing: Formulation and Benchmark Evaluation.

Canonical source: **[main.tex](main.tex)**. The IDE entry `docs/article/main.tex`
includes it. The original October draft and README are preserved in `archive/`.
Nine modular sections, appendices, BibTeX, generated tables/vector figures and
claim/reviewer audits are included.

The primary contrast on 96 fresh graphs and five solver seeds is inconclusive:
−0.131 gap percentage points, 95% CI [−0.321,+0.032]. No improvement or equivalence
is established. Direct PyVRP is the strongest measured practical competitor.
Development, fresh and historical quantum evidence are kept distinct.

## Regenerate and validate

From the repository root, using the existing environment and archived artifacts:

```powershell
.venv/Scripts/python.exe paper/scripts/build_assets.py
.venv/Scripts/python.exe paper/scripts/check_paper.py
```

The builder checks all 2,880 canonical fresh rows, hashes, training base counts and
table inputs before generating figures/tables. It does not rerun training, SA,
PyVRP or holdout experiments. Copied figure source scripts are recorded in
`asset_provenance.json`; experiment report regeneration uses the recovery-aware
`.venv/Scripts/python.exe -m research.analysis.resume_and_report report` command,
followed by `.venv/Scripts/python.exe -m research.analysis.supplemental`.
Figure-specific rows are in `figures/` and
table sources in `tables/`. The checker verifies TeX structure, labels, citations,
input paths and named deliverables; it does not certify page layout.

## Compile

**No LaTeX compiler was found in PATH or the checked standard installation paths.**
The full manuscript PDF has not been compiled and is not fabricated. Individual
vector figure PDFs were generated; their PNG previews were visually inspected
as recorded in `figure_review.md`. From `paper/`, with TeX Live or
MiKTeX installed:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Or use `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`.
Packages: geometry, fontenc/inputenc/lmodern, amsmath/amssymb/amsthm,
booktabs/array/tabularx/longtable, graphicx, microtype, natbib, hyperref/url, float.
Inspect compiled equations, tables, figures and references before submission.
Overleaf can compile the standalone `paper/` folder with `main.tex` as the root.
The `docs/article/` wrapper also compiles using the same command sequence while
it has access to the adjacent `paper/` directory.

## Editorial revision

`revision_positive_framing/` contains the preserved pre-edit baseline, source map,
claim comparison, quantum/citation audits, narrative change summary and review
checklist. The revised abstract uses graph-weighted fidelity consistently. New
formation/distribution plots reuse frozen development records; no experiments
were rerun. `scripts/revision_figures.py` regenerates these through the main builder.
Run `.venv/Scripts/python.exe paper/scripts/check_revision.py` after the source
checker for mathematical/table/input invariants and the original-versus-revised diff.

## Scientific and author review

- `evidence_map.md`, `table_claims.md`: prose and table-row traceability.
- `claim_audit.md`: verified/partial/unsupported claims and corrections.
- `related_work_matrix.md`, `reference_verification.md`: primary sources and overlap.
- `reviewer_risk_report.md`: principal objections and remaining work.
- `change_log_from_october_draft.md`: narrative/evidence changes.
- `validation_report.json`: actual static-check/compilation status.

Scientific source commit: `3c0cb684546ee5e048f6f7e273c556f31bf50c20`; extra
experimental scripts are identified by frozen content hashes. The null-energy
writer recovery preserves all scientific settings and original prefix files.
Canonical full outcomes are under
`research/experiment_results/original_v1_20261020/rob_07/recovered/`.

SOLV-05 and ROB-07 remain PARTIAL. New OOD/CVRPLIB and quantum arms, model-seed
replication, complete training amortization and isolated model loading are absent.
The paper states these limitations rather than claiming every planned cell ran.

Author names remain those supplied by the previous manuscript: Merve, Hassan,
Mustafa Mert. Full names, affiliations, correspondence, venue and any funding or
acknowledgements require author confirmation; none were invented. No public
artifact release, submission or publication is asserted.
