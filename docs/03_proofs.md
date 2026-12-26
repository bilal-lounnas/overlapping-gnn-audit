# FiT-OCD: statements, proofs and verification status

Written 2026-12-20 for an independent reader. Method context: [proposal, version 3](02_phase2_proposal_v3.md).

## Verification status

**No proof in this file has been checked by an independent person.** All were written by the AI assistant on this project. A numerical check on small cases can reveal an error; it cannot establish a general statement.

| Level | Meaning |
|---|---|
| D | Derivation written, not independently checked |
| N | D, and the statement was also compared with exact or numerical calculations on small cases |
| R | Reviewed by a qualified independent person. **Nothing has this level yet** |

| Statement | Level | Check performed | External theorem used |
|---|---|---|---|
| 1. Thinning | N | Enumeration (`tests/test_swap_test.py`) | None |
| 2. Uniform conditional law | N | Enumeration | None |
| 2b. Fixed-degree version | D | None | None |
| 3. Valid p-values | N | Exact p-value distribution in small fibers | Chebyshev's sum inequality |
| 4. Binomial and Poisson bounds | N | Binomial part only, 2,786 tail points | Borcea-Brändén-Liggett; Hoeffding 1956 |
| 5. FDR of the final list | D | Calibration runs | Benjamini-Yekutieli 2001 |
| 6. Membership audit (corrected) | D | Earlier version only, 20 graphs | Bernstein's inequality |
| 7. Refit under the global null | D | None | Statement 5 |
| 8. Non-identifiable sets | N | Complementary sets, dense regression | None |

The cited theorems are used from general knowledge; the original papers were verified as bibliographic records but not read in full. A reviewer should check that their conditions are met, above all for statement 4.

## 0. Setting

- Nodes 1, ..., N. Latent node variables and attributes X are held fixed throughout.
- **A1.** The edge indicators A_uv (u < v) are independent Bernoulli(p_uv), 0 < p_uv < 1.
- Each edge goes to C with probability ε and otherwise to B, independently of everything else.
- W is the randomness of the learner (initialisation, dropout), independent of (A, split).
- 𝒪 = set of pairs {u, v} that are not edges of B ("available pairs").
- The final candidate family S_1, ..., S_K is a function of (B, X, W). So are K, R and the order of the tests.
- T_k(G) = number of edges of G inside S_k; d(G) = degree vector of G.

All probabilities below are conditional on (B, W). C is independent of W given B, so conditioning on W changes nothing about C.

## 1. Thinning

**Statement.** Given B, the C_uv are independent, C_uv = 0 for pairs in B, and for available pairs C_uv is Bernoulli(q_uv) with q_uv / (1 − q_uv) = ε p_uv / (1 − p_uv).

**Proof.** For one pair, (B_uv, C_uv) equals (0,0), (1,0), (0,1) with probabilities 1 − p, (1 − ε)p, εp. Given B_uv = 0, the probability of C_uv = 1 is εp / (1 − p + εp), whose odds are εp / (1 − p). Different pairs are independent before conditioning, and B conditions each pair separately. ∎

## 2. The model given B, and the conditional law of C

**A2 (conditional form).** For the realised B and family, there are real numbers a_u and η_j with

  log( p_uv / (1 − p_uv) ) = a_u + a_v + Σ_j η_j 1{u, v ∈ S_j}  for every **available** pair {u, v}.

Four points about this form:

1. The numbers a_u = a_u(B, W) and η_j = η_j(B, W) are **random through B**, because the sets are. They are fixed once we condition. Nothing is assumed about pairs in B, which carry no information on C.
2. A2 is *not* implied by A1. It is a restriction saying that, on available pairs, the selected family together with degrees describes the edge probabilities. If the learner misses a real community, A2 is generally false.
3. **Null hypothesis.** H0,k(B, W): *some* representation of the form A2 has η_k ≤ 0. This is well defined even if the representation is not unique. It is a random hypothesis; the error statements are conditional on it and then averaged.
4. A2 could hold for one realisation of B and fail for another. The guarantee applies on the realisations where it holds. A statement averaged over all B needs A2 for almost every (B, W).

**Statement.** Under A1 and A2, if a representation has η_k = 0, then given (B, W), d(C) and T_j(C) for j ≠ k, C is uniform on

  F_k = { G ⊆ 𝒪 : d(G) = d(C), T_j(G) = T_j(C) for all j ≠ k }.

In general its probability on F_k is proportional to exp(η_k T_k(G)).

**Proof.** By statement 1, P(C = G | B, W) = Π(1 − q_uv) · Π_{uv ∈ G} q_uv / (1 − q_uv), where the first product runs over 𝒪 and does not depend on G. The second equals exp( |G| log ε + Σ_u a_u d_u(G) + Σ_j η_j T_j(G) ). On F_k, |G| = ½Σ d_u, d(G) and T_j(G), j ≠ k, are constant. Only exp(η_k T_k(G)) remains. ∎

**Statement 2b (no independence needed for degree-randomised graphs).** If A is uniform over simple graphs with a given degree vector, the conclusion of statement 2 holds for every k with η_k = 0.

**Proof.** P(B, C = G) = P(A = B ∪ G) ε^|G| (1 − ε)^|B|. Given B, this is constant over all G ⊆ 𝒪 with d(G) = d(A) − d(B). So C is uniform on that set, and remains uniform after conditioning further on the T_j. ∎

## 3. The Besag-Clifford procedure

Fix k and write F = F_k, T = T_k, m = |C|. If m < 2 no swap exists, all samples equal C and p = 1. Assume m ≥ 2.

**One step from G ∈ F.** Choose an unordered pair of distinct edges of G uniformly, {ab, cd}. Choose one of the two re-pairings, {ad, cb} or {ac, bd}, with probability ½. Let G′ be the result. Move to G′ if G′ is a simple graph in F, otherwise stay at G.

**Procedure.** Let C₀ = C. Run L steps from C₀ to reach H. From H run R independent chains of L steps each, ending at C₁, ..., C_R. Set

  p = #{ r ∈ {0, ..., R} : T(C_r) ≥ T(C₀) } / (R + 1).

L and R must not depend on C beyond quantities that are constant on F. We use L = 4m (m is constant on F) and R from K and α.

### 3.1 The step is symmetric

**Lemma.** P(G, G′) = P(G′, G) for all G, G′ ∈ F.

**Proof.** Let G ≠ G′ with P(G, G′) > 0. A successful move removes two edges and adds two edges. If the two chosen edges share an endpoint, one re-pairing creates a loop and the other returns the same graph, so such choices contribute only to staying. Hence the four endpoints are distinct, and the removed edges G \ G′ = {ab, cd} and added edges G′ \ G = {ad, cb} are determined by (G, G′). Exactly one choice of edge pair and one of the two re-pairings lead from G to G′, so P(G, G′) = ½ / (m choose 2). From G′, choosing {ad, cb} and the re-pairing {ab, cd} leads back to G, and it is again the only choice. Since |G′| = m, the probability is the same. ∎

The kernel is symmetric on F, hence so is every power P^L. Therefore uniform distribution on F is invariant. **Irreducibility is not used:** if F splits into classes that swaps cannot connect, P is block-diagonal and still symmetric.

*Implementation.* The code stores edges as an ordered, oriented list, takes the first edge as stored and flips the second with probability ½. Flipping selects between the two re-pairings whatever the stored orientations, so the next graph has the law above, whatever the storage order.

### 3.2 Exchangeability

**Lemma.** If C₀ is uniform on F, then (C₀, C₁, ..., C_R) is exchangeable, for every L ≥ 0.

**Proof.** For x₀, ..., x_R and h in F,

  P(C₀ = x₀, H = h, C₁ = x₁, ..., C_R = x_R) = |F|⁻¹ P^L(x₀, h) Π_{r ≥ 1} P^L(h, x_r) = |F|⁻¹ Π_{r ≥ 0} P^L(h, x_r),

using symmetry for the first factor. The right side does not change when x₀, ..., x_R are permuted. Sum over h. ∎

### 3.3 Ties

For numbers t₀, ..., t_R define p_i = #{ j : t_j ≥ t_i } / (R + 1). Note that p = p₀ for t_r = T(C_r).

**Lemma.** For every s ∈ [0, 1], #{ i : p_i ≤ s } ≤ s(R + 1).

**Proof.** If the set I = { i : p_i ≤ s } is empty there is nothing to show. Otherwise let i* ∈ I have the smallest t-value in I. Every i ∈ I has t_i ≥ t_{i*}, so |I| ≤ #{ j : t_j ≥ t_{i*} } = (R + 1) p_{i*} ≤ s(R + 1). ∎

Ties are counted against the observed graph, so they can only make p larger. No random tie-breaking is used.

### 3.4 Validity

**Statement.** Under A1, A2 and H0,k, P(p ≤ s | B, W) ≤ s for every s ∈ [0, 1], every L and every R, whether or not the chain is irreducible on F.

**Proof.** Condition also on d(C) and T_j(C), j ≠ k, which fixes F. Choose a representation with η = η_k ≤ 0 and let g(t) = exp(ηt), positive and **non-increasing**. Let Q be the law of (C₀, ..., C_R) when C₀ is uniform on F, and P_η the actual law. The steps after C₀ are the same under both, so by statement 2 the density of P_η with respect to Q is g(T(C₀)) / E_Q[g(T(C₀))].

Let t_i = T(C_i). Under Q the vector is exchangeable, and p_i is obtained from p₀ by swapping positions 0 and i. Hence

  E_Q[ g(t₀) 1{p₀ ≤ s} ] = E_Q[ (R + 1)⁻¹ Σ_i g(t_i) 1{p_i ≤ s} ].

Fix a realisation t₀, ..., t_R. Larger t_i gives smaller or equal p_i, so 1{p_i ≤ s} is a non-decreasing function of t_i, while g(t_i) is non-increasing. Chebyshev's sum inequality for oppositely ordered sequences gives

  (R + 1)⁻¹ Σ_i g(t_i) 1{p_i ≤ s} ≤ [ (R + 1)⁻¹ Σ_i g(t_i) ] · [ (R + 1)⁻¹ Σ_i 1{p_i ≤ s} ] ≤ s · (R + 1)⁻¹ Σ_i g(t_i),

with the last step from 3.3. Taking expectations and using exchangeability again,

  E_Q[ g(t₀) 1{p₀ ≤ s} ] ≤ s · E_Q[ g(t₀) ].

Dividing by E_Q[g(t₀)] gives P_η(p ≤ s | F, B, W) ≤ s. Average over F. The case η = 0 is included, with g = 1. ∎

**What L affects.** Only power. If chains barely move, the samples are nearly equal to C and p is near 1.

**Idealisation.** The proof assumes perfect random numbers; the code uses a pseudo-random generator.

### 3.5 What was checked numerically

On 7-node graphs the fiber was listed completely and the kernel was built from the definition, separately from the production code. For 52 fibers with a non-constant statistic, P(p ≤ m/(R+1)) was computed (no simulation) for L ∈ {1, 3, 20}, R ∈ {4, 19}, η ∈ {0, −0.5, −2} and every m. No value exceeded its bound. Four of these fibers were not connected by swaps. The production code's 3-step distribution was compared with the enumerated kernel on three instances by simulation.

## 4. Binomial and Poisson bounds

Let the odds be known and M = |C|, m_k = E[T_k | B, M], μ_k = E[T_k | B].

(a) For integers t ≥ m_k + 1: P(T_k ≥ t | B, M) ≤ P(Bin(M, m_k / M) ≥ t).
(b) For integers t ≥ μ_k + 1: P(T_k ≥ t | B) ≤ P(Poisson(μ_k) ≥ t).

**Derivation.** (a) Products of Bernoulli laws are strongly Rayleigh, and conditioning on the total keeps this property (Borcea, Brändén and Liggett). The count in a subset then has a generating function with only real zeros, so it is distributed as a sum of independent Bernoulli variables. T_k ≤ M, so at most M of them are not identically zero; pad with zeros to exactly M. Hoeffding (1956) states that among such sums with fixed mean, the upper tail at t ≥ mean + 1 is largest for equal probabilities. (b) Apply the same theorem with n padded trials and let n → ∞. ∎

Version 1 used estimated degree shares in place of m_k / M. That is not covered and failed in simulation.

## 5. FDR of the final list

**Statement.** Under A1 and A2 for (B, W), Benjamini-Yekutieli at level α applied to p_1, ..., p_K satisfies E[ V / max(Rej, 1) | B, W ] ≤ α, where V counts rejected k with H0,k(B, W) true.

**Proof.** Given (B, W), K and the hypotheses are fixed and, by 3.4, every true-null p-value is stochastically at least uniform. Benjamini and Yekutieli's theorem requires only this, under any joint dependence, and gives the bound α K₀ / K ≤ α. ∎

Removing candidates beforehand (section 8) is allowed because the removal depends on (B, X, W) only.

## 6. Membership audit

**Correction to version 2.** Version 2 evaluated the bound on *certified* communities. Certification depends on C, so the sums were not over a set fixed given B, and the proof did not apply. The version below covers all candidates at once.

Assumptions **M1** (μ_uk is at least the true mean for every false pair) and **M2** (δ_uk is at least the true excess for every true pair) are strong and cannot be verified from data. With G cut-offs and K tested candidates let Λ = log(2GK / δ₀). For community k and cut-off c, with Ŵ = Σ(T_uk − μ_uk), D = Σδ_uk > 0, and Ŵ + Σμ_uk = Σ_{e ∈ C} h_e, 0 ≤ h_e ≤ b:

  √V = b√(Λ/2) + √( Σ_{e ∈ C} h_e² + b²Λ/2 ),  U_kc = 1 − ( Ŵ − √(2VΛ) − bΛ/3 ) / D.

**Statement.** Under A1, M1 and M2, with probability at least 1 − δ₀ given (B, W), the weighted false share of every (k, c) is at most U_kc. For any selected set J of communities with a common cut-off c, the pooled share is at most Σ_{k ∈ J} D_kc U_kc / Σ_{k ∈ J} D_kc, however J was chosen.

**Proof.** For fixed (k, c), M1 and M2 give E[Ŵ] ≤ D(1 − wFDP). Let V* = Σ q_e h_e². Bernstein's inequality bounds Ŵ − E[Ŵ] by √(2V*Λ) + bΛ/3 except with probability e^(−Λ). For Y = Σ C_e h_e², non-negative with variance at most b²V*, the lower-tail bound gives V* − Y ≤ √(2b²V*Λ) except with probability e^(−Λ). Solving this quadratic in √V* gives V* ≤ V. Take a union over 2GK events. The pooled claim is a D-weighted average of simultaneous bounds. ∎

The *point* estimate 1 − Ŵ / D is conservative on average only for sets fixed before seeing C. On certified communities it is biased by selection.

## 7. Refit when there is nothing to find

**Statement.** Under A1 and A2 with all H0,k true, P(Refit reports any community | B, W) ≤ α.

**Proof.** Refit returns nothing unless Algorithm 1 rejects at least once. When all nulls are true, V / max(Rej, 1) = 1{Rej ≥ 1}, so statement 5 bounds this probability by α. ∎

No statement is made about refitted sets in any other situation.

## 8. Non-identifiable candidates

Let x_k ∈ {0,1}^𝒪 have entries 1{u, v ∈ S_k}, and let 𝒟 be the span of the N node vectors z_u, with z_u(vw) = 1{u ∈ {v, w}}. Define

  ρ_k = ‖ residual of x_k after least squares on 𝒟 and x_j, j ≠ k ‖² / ‖x_k‖² ∈ [0, 1].

**Statement.** (a) Under A2, η_k is uniquely determined if and only if ρ_k > 0. (b) If ρ_k = 0, then H0,k is true, T_k is constant on F_k, and p_k = 1.

**Proof.** (a) η_k is determined by the log-odds vector exactly when x_k is not in the span of the other columns. (b) If x_k = Σ_u c_u z_u + Σ_{j≠k} b_j x_j on 𝒪, any representation can be rewritten with η_k = 0. Summing over the edges of G ⊆ 𝒪 gives T_k(G) = Σ_u c_u d_u(G) + Σ_{j≠k} b_j T_j(G), which is constant on F_k. All samples tie, so p_k = 1. ∎

**Example (two blocks).** If S₂ is the complement of S₁, then 1{u,v ∈ S₁} − 1{u,v ∈ S₂} = ½(s_u + s_v) − ½(s′_u + s′_v), where s and s′ are the indicators of S₁ and S₂. The difference is a degree effect. The two excesses can never be separated, and testing each given the other always gives p = 1, however strong the communities are.

Dropping one of the two changes the model: S₁'s coefficient then absorbs both effects. Certifying S₁ means "S₁, its complement, or both are dense".

## Points a reviewer should examine first

1. Statement 3.4, the change of measure combined with exchangeability.
2. Statement 2, point 4: whether conditioning on (B, W) with B-dependent parameters is phrased adequately.
3. Statement 4, the use of Hoeffding's theorem with padded trials.
4. Statement 6, the constants in the two tail bounds.
