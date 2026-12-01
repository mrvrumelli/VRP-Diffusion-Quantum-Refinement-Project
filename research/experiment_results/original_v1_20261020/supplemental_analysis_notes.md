# Exploratory solver diagnostics

This supplement was added after protocol freeze and uses development outputs only. It does not change alpha, algorithms, holdout selection or the primary analysis.

Fixed-read uniform sampling uses eight states with the same assignment repair and reconstruction as SA. Fixed-time sampling can generate different counts; up to eight states are retained for reconstruction. This is a sampling-time match, not an exact end-to-end runtime match. Timed classical search includes reconstruction and may overrun. Every observed runtime and count is reported. Missing objective evaluation counts are null; recorded nominal SA bit flips are a distinct diagnostic.

Development random/timed raw rows do not separately measure QUBO construction. Their runtime_total_s excludes that unmeasured build, and the explicit qubo_build_time_recorded flag prevents interpreting those points as fully equal end-to-end budgets. Fresh full-loop timings include selection and construction.

Best-enumerated reconstructed assignment is a reference, not a practical solver or a global CVRP optimum. Incumbent retention can give a cost below this local reconstructed reference; excess is clipped at zero and the unmodified costs remain in raw rows. K=4 energy filtering and all-eight true-cost ranking are post-hoc comparisons on the same reconstructed samples. Reconstructing only four states would have a different practical cost. Repair and rescoring gains are conditional diagnostics.

Reorder oracle diagnostic enumerates all 24 customer orders; a perfect membership prior has zero bias variation although true path cost varies. This quantifies the membership/adjacency distinction. No new reorder solver matrix or QAOA/SQA runs occurred.
