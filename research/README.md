# Original-v1 CVRP experiment record

Start with `experiment_results/original_v1_20261020/results_interpretation.md` and
`experiment_plan/experiment_registry.csv`. The registry distinguishes complete,
partial and unrun work. This directory contains experimental evidence, not a paper.

The production implementation and historical artifacts are unchanged. The new
workflow uses the frozen baseline checkpoints and archived development graphs, then
a separately generated 96-graph panel. Five solver seeds are nested within each
independent graph. `experiment_plan/protocol_frozen.json` records the protocol,
source hashes, hardware, versions, model hashes and alpha-selection provenance.

Run commands from the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe research/experiment_plan/scripts/run_experiments.py audit
.venv/Scripts/python.exe research/experiment_plan/scripts/run_experiments.py math
.venv/Scripts/python.exe research/experiment_plan/scripts/run_experiments.py pilot
.venv/Scripts/python.exe research/experiment_plan/scripts/run_experiments.py development --per-size 8
.venv/Scripts/python.exe research/experiment_plan/scripts/run_followup.py controls
.venv/Scripts/python.exe research/experiment_plan/scripts/run_followup.py freeze --per-size 32
.venv/Scripts/python.exe research/experiment_plan/scripts/run_followup.py fresh
.venv/Scripts/python.exe -m research.analysis.resume_and_report report
.venv/Scripts/python.exe -m research.analysis.supplemental
```

The original fresh run encountered an optional missing-energy logging error. Its
partial files are preserved. The scientific runner is still byte-for-byte frozen;
the recovery writer serializes nonfinite missing measurements as `null`. Only
incomplete graphs were recomputed under identical settings, and overlapping costs
and routes are checked for exact agreement. Recovery provenance is in
`rob_07/resume_01/recovery_manifest.json`; complete canonical graph rows and steps
are in `rob_07/recovered/`. To recover from the same original prefix, the command
used was `.venv/Scripts/python.exe -m research.analysis.resume_and_report resume`.

The report command above selects the complete canonical rows. Calling the frozen
`build_reports.py` directly would read the preserved incomplete prefix. The
supplemental command adds exploratory fixed-problem solver/resource tables and
a membership-versus-adjacency diagnostic; it does not change the frozen primary test.
Raw writers refuse to overwrite existing results. To reproduce experiments, use a
separate checkout/output version; do not delete or re-score this holdout to tune the
method. Reports and plots can be rebuilt in place using the two reporting commands.
The CUDA baseline requires the archived checkpoints and input files; their exact
paths and hashes are linked in the audit. Full-loop arms diverge after accepted
moves and must not be described as sharing later neighborhoods.

The large enumeration JSONL files are stored in Git as lossless `.jsonl.gz` copies;
the full files remain in the workspace. `compression_manifest.json` records SHA-256
and a decompression round-trip check. Plot rebuilding uses frozen subproblems and
the compact per-subproblem metrics, and does not require loading those large files.
The cached-prior subproblem snapshots include coordinates, demands, routes,
movable/fixed customers, capacities and P, allowing fidelity analysis without model
inference. Figure source rows and PDF/SVG/PNG exports are in the versioned results.

No checkpoint was trained or changed, no quantum hardware was run, and no new
formulation was substituted. See the completion manifest before reusing numbers.
