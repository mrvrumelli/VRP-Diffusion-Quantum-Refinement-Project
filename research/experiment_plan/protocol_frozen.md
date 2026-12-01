# Frozen original-v1 experiment protocol

Frozen at 2026-10-20T13:54:04.264656+00:00, before generating fresh instances. Source commit
`3c0cb684546ee5e048f6f7e273c556f31bf50c20`; full source content hash `a6a5f15460819de684ac14f0bedb68faa9f1c5df6c5e130b58b004f9103dc1de`. The machine-readable
protocol is authoritative: `protocol_frozen.json`.

Primary contrast: guided SA with alpha=0.25 minus guided SA with alpha=0, with
the same cached initial neural routes, P, solver seeds 0..4, eight reads, 32 sweeps,
exchange limit six, two proposals per round, and a three-round cap. The original-v1
builder widens capacity penalties for the added bias; the penalty-only development
control isolates this confound. Later accepted moves cause neighborhoods to diverge.

Generate 32 graphs each at N20, N50, N100 using master seed 2026102017 only
after this declaration. New graph identities and coordinates are generated directly,
never obtained by repartitioning old graphs. No training or tuning uses this panel.
The development alpha selection excludes the oracle. All other comparisons, including
the four-cell selector factorial and polishing, are exploratory.

Reference: best feasible true Euclidean cost from PyVRP 1s/seed2112 and 3s/seed2113.
This is a heuristic-reference gap, not an optimality gap. Report absolute costs and
paired gap differences, by size and pooled. Average solver repeats within graph;
bootstrap independent graphs 10,000 times with seed20261020. Report seed variation.
No equivalence claim for a CI containing zero, no quantum advantage, and no SOTA claim.

Pilot projects roughly 236s
for the 96-graph primary loop pair, excluding model inference, direct references, and
secondary arms. Allow several times this for the complete matrix. Raw development
disk size is recorded separately. No proposed-v2 method is authorized by this protocol.

Re-run with `.venv/Scripts/python.exe research/experiment_plan/scripts/run_followup.py fresh`.
Raw-output existence and source hashes are checked before work. The freeze itself is
never overwritten; it must be versioned anew for any methodological change.
