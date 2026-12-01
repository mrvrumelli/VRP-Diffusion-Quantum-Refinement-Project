# Timing and schema qualifications

Read these qualifications with the frozen protocol and numerical tables. They
describe measurements actually available; they do not amend any experimental arm.

- Fresh `runtime_total_s` is synchronized neural prior time plus neural policy
  construction time plus the full CPU refinement call, including neighborhood
  selection, QUBO construction, sampling, reconstruction, repair and acceptance.
  It excludes model loading, warm-up, result serialization and report generation.
- The fresh loop's `runtime_solver_s` is the sum of archived `SolverOutcome` elapsed
  times. Those encompass building, sampling and decoding the subproblem, so this
  field is **aggregate subproblem time**, not an isolated annealer clock. Fresh
  build/decode subtimings are null. Fixed-subproblem diagnostics measure sampling,
  build and decode separately where available.
- `inference_accounting.json` records wall time including model loading, warm-up,
  all inference and I/O. Subtracting per-graph inference gives combined overhead;
  it does not isolate pure model-loading latency. No isolated model-loading
  duration or complete amortized training-cost estimate was measured.
- Fixed-time controls stop the sampling clock after at least one read; one read
  can overrun. Reconstruction follows. Uniform sampling can generate more states;
  at most eight energy-ranked states are retained. Generated and retained counts
  are different fields. These are sampling-time comparisons, while end-to-end
  timings expose additional decoding effort. Classical timed controls include
  reconstruction inside their clock and may overrun by one search call.
- Development uniform/timed raw rows do not separately measure QUBO build time;
  their reported elapsed time excludes that unmeasured stage. The supplemental
  benchmark marks `qubo_build_time_recorded`. A missing value is not zero overhead.
  No exact practical runtime equivalence is claimed for these controls.
- `feasible_raw_count` counts capacity-feasible assignment prefixes, regardless of
  slack validity. `feasible_raw_full_qubo_count` also checks slack equalities.
  Decoding drops slack. `repaired_count` counts changed assignment prefixes;
  discarding invalid slack alone is not counted as an assignment repair.
- `objective_eval_count` is null for SA when no comparable count is instrumented.
  `nominal_proposed_bit_flips` is a separate workload diagnostic. LS evaluation
  counts represent its cached reconstructed-assignment evaluations. Neither is
  asserted to be equivalent to a quantum shot or statevector expectation call.
- Coefficient dynamic ranges exclude magnitudes at or below `1e-12`, avoiding
  division by numerical cancellation residuals. Quadratic term counts/densities
  count actual nonzero upper-triangle entries. Statevector memory is theoretical
  `16 * 2**n` bytes for complex128 amplitudes alone, excluding simulator overhead.
- The development `config_hash` identifies the common read/sweep/seed settings;
  alpha, prior, mode and neighborhoods are explicit row fields and linked stage
  configs. Fresh `config_hash` is the SHA-256 of the complete frozen protocol.
- There is one archived trained checkpoint and one generated prior per size/graph.
  Five solver seeds do not measure training-seed or prior-sampling uncertainty.
- Development control execution overlapped part of fresh reference generation.
  Fresh refinement itself ran serially after those controls finished. There is no
  dedicated-machine CPU-utilization record, so direct-solver budget results and
  the frontier describe observed wall time, not an isolated hardware benchmark.
  Reference routes remain fixed and common across all method comparisons.

Exploratory reporting supplements were added after the primary protocol freeze.
Their source hashes are recorded separately; they do not modify the frozen
experiment runner, alpha selection, graphs, methods or primary bootstrap.
