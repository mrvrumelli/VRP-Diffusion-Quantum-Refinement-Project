# Mathematical audit: original-v1

Use binary y_i=1 for route a, 0 for b; fixed memberships remain fixed. P is fixed same-route
probability, not decision variables or edge probability. Exact function/line map:
code_traceability.csv.

Let I_ir be cheapest insertion into the fixed route in its incumbent order, including depot,
d_ij the Euclidean movable distance, g_ij=d_ij/max(m-1,1), a_ir=mean fixed-route P (0.5 if empty),
and s=mean strictly positive I entries (1 if none). With t_ij=1-y_i-y_j+2y_i*y_j:

S = sum_i [y_i I_ia +(1-y_i) I_ib] + sum_(i<j) g_ij t_ij.
B = s sum_i [y_i c(a_ia)+(1-y_i)c(a_ib)] + s sum_(i<j) v(p_ij)t_ij.
Probability: c(p)=1-p, v(p)=1-2p. Confidence: multiply each by abs(2p-1),
applied to the route-mean affinity (not mean of pair confidences).
E_alpha = S + alpha B + A sum_active_r (L_r + u_r - Q)^2.

Capacity a uses sum(q_i y_i)+u_a=Q-F_a; capacity b is implemented in equivalent
sum(q_i y_i)-u_b=F_b+sum(q_i)-Q form. Nonbinding capacities have no constraint or slack.
Capped binary coefficients have subset sums exactly 0..(Q-F_r), including possible duplicate
representations. Zero slack can have an active empty slice and a penalty. Integral demands and
capacities are required. Minimizing slack is deterministic in these experiments.

The probability-mode bias diagonal increment is alpha*s*(a_ib-a_ia)
- alpha*sum_(j!=i) w_ij; upper pair increment 2*alpha*w_ij, with w_ij=s*(1-2p_ij).
The constant is alpha*s*sum_i c(a_ib)+alpha*sum_(i<j) w_ij. Q is upper triangular:
E=offset+sum_i Q_ii z_i+sum_(i<j) Q_ij z_i z_j, without doubling pair coefficients.

Span bound R = sum_i abs(I_ia-I_ib)+sum g_ij
+ alpha*[s sum_i abs(c(a_ia)-c(a_ib)) + s sum_(i<j) abs(v(p_ij))].
Default A=1.5*max(R,1e-9)>R. If at least one feasible assignment exists, integer capacity
violations have squared residual >=1, so every capacity-violating state is above every
zero-penalty feasible state. Arbitrary nonzero slack on a feasible assignment may add penalty.
This guarantees ground-state assignment feasibility, not finite-sample feasibility. Extreme
penalty dynamic ranges can suppress useful assignment moves; recorded coefficient ranges
and penalty-only controls expose this. Explicit custom penalty weights need their own proof.

mat_01/checks.json contains 36 exhaustive checks across binding/nonbinding capacities,
empty fixed sets, zero demands, active zero slack, alpha=0/0.5/4 and both modes, plus reorder k=3.
Independent insertion/affinity formulas include constants and all slack bits. Maximum tolerance
1e-7; no production definition changed. Development additionally checks every minimized-slack
assignment energy against the independent formula (1e-6 tolerance).

Reorder x[i,p] is one-hot with k^2 variables. At alpha=0 valid permutations have exact
boundary-inclusive path cost. The default permutation penalty is 2*max(distance+edge-bias bound).
Exhaustive k=3 ground-state feasibility was checked, not a universal theorem for arbitrary
nonmetric costs or custom penalty factors. Reorder P is a membership-as-adjacency proxy:
even a perfect same-route membership matrix is constant on every within-route customer pair
and does not identify the shortest visiting order. Reordering claims must reflect this limitation.

The exchange surrogate treats insertions independently and adds pair dispersion. Shared
nearest-neighbor/2-opt reconstruction can change all route orderings, including fixed customers'
order. Feasible assignment energy optimum is not reconstructed-cost optimum. Our latter reference
is only the best enumerated assignment under that deterministic reconstruction, not a global CVRP
optimum. No retention during fidelity ranking; incumbent-retained costs are stored separately.

Rank metrics use lower-is-better energy and cost, Spearman average ties and Kendall tau-b.
Constant vectors produce null correlations. Argmin ties use lexicographic assignment after
energy rounded to 10 decimal places; best/worst tie regret is also reported. Top-4 recall means
at least one best-cost assignment among the four energy-ranked feasible candidates. Paired
intervals average subproblems within graph before resampling; descriptive subproblem distributions
are not treated as independent graph samples. Flat p=0.5 probability bias contributes only
alpha*s*m/2 (confidence mode zero), hence no ranking change and no widened span. Distribution-
matched geometry preserves the marginal P values; shuffled P preserves the upper triangle but
can alter route-affinity distributions, as calibration and frozen priors show.
