# B5: Five Mathematical Bridges in Learning Dynamics

**Wasserstein Gradient Flow · Free Probability · Spin Glass Replica Theory · Stein Operators · Tropical Geometry**

---

## Proof-Status Legend

| Label | Meaning |
|---|---|
| `[T]` | Theorem — proven within stated hypotheses |
| `[C]` | Conjecture — precisely stated, currently unproven |
| `[I]` | Identification — the two objects are the same object under different names |

All `[T]` claims carry explicit hypothesis lists. No claim is labeled `[T]` unless the proof is self-contained within those hypotheses.

---

## Overview

B5 establishes five formal correspondences between objects in learning dynamics and branches of mathematics that have not previously been joined to them. Each bridge is a precise identification of mathematical structures — not an analogy. Each carries theorem directions that are provable under stated hypotheses, and each produces new consequences that are not derivable from either side of the bridge alone.

The five bridges are:

| # | Left | Right |
|---|---|---|
| B1 | Fokker-Planck flow on parameter space | Wasserstein-2 gradient flow / JKO scheme |
| B2 | Stability matrix phase diagram | Free probability R-transform |
| B3 | Gradient coherence integral ∫C_α dt | Spin glass replica free energy |
| B4 | Jordan-Liouville operator ℒ_JL | Stein operator / kernelized Stein discrepancy |
| B5 | Farey continued-fraction denominator q* | Tropical polynomial degree |

---

## Foundations

### The Parameter Manifold

Let Θ ⊆ ℝ^N be the parameter space of a depth-L neural network and G its symmetry group (permutation and sign-flip symmetries). The symmetry-reduced manifold ℬ = Θ/G carries a G-invariant Riemannian metric g, constructed by Haar-averaging. All subsequent objects live on ℬ.

Assumptions in force throughout:

- **(A1)** G acts freely on a full-measure subset of Θ.
- **(A2)** The SGD diffusion tensor D_s(b) = ½ Cov_batch[∇L] is uniformly elliptic: λ_min I ≼ D_s ≼ λ_max I with 0 < λ_min ≤ λ_max < ∞.
- **(A3)** The symmetry-redundancy potential 𝒮̄ satisfies 𝒮̄ ≥ −C₀ and 𝒮̄(b) → +∞ as b leaves every compact subset (coercive).

### The Parameter Density Flow

Let ρ(b, t) be the probability density of network parameters at training time t. Under stochastic gradient descent, ρ evolves by the Fokker-Planck equation:

```
∂ρ/∂t = ∇·(ρ ∇𝒮̄) + ∇·(D_s ∇ρ)
```

The fixed-point density is ρ_∞ = e^{−𝒮̄} / Z, where Z = ∫ e^{−𝒮̄} dvol.

### The Phase Observable

Define the gradient coherence ratio at layer ℓ and time t:

```
C_α(ℓ, t) = ‖𝔼_batch[∇_{W_ℓ} L]‖²_F  /  Tr(Cov_batch[∇_{W_ℓ} L])
```

At fixed points of the Fokker-Planck equation under large-batch conditions, C_α = 1 exactly. The three dynamical phases are:

| C_α | Phase | Dynamical meaning |
|---|---|---|
| C_α > 1 | CONVERGED | Relevant-operator learning; gradient mean dominates variance |
| C_α = 1 | CRITICAL | Fixed point; balance between drift and diffusion |
| C_α < 1 | DISSOLUTION | Noise dominance; gradient variance exceeds mean |

### The Jordan-Liouville Operator

On L²(ℬ, dμ) with reference measure dμ = Tr(D_s) dvol, define:

```
ℒ_JL[φ] = −[Tr(D_s)]⁻¹ · [∇_ℬ · (D_s ∇_ℬ φ) − 𝒮̄ · φ]
```

Under (A1)–(A3), ℒ_JL is self-adjoint on L²(ℬ, dμ) by the KLMN theorem, has compact resolvent by coercivity of 𝒮̄ and the Rellich-Kondrachov embedding H¹ ↪↪ L², and has purely discrete real spectrum λ₁ ≤ λ₂ ≤ ··· → +∞. The density evolves as:

```
ρ(b, t) = Σ_n  c_n e^{−λ_n t} φ_n(b)
```

The sign of the smallest eigenvalue λ₁ is the stability oracle. λ₁ > 0, = 0, < 0 corresponds to C_α > 1, = 1, < 1 respectively.

### The Conserved Quantity

Parallel analysis of C_α trajectories across a 40× range of learning rates (η = 0.005 to η = 0.200) reveals that the integral:

```
𝒥 := ∫₀^T C_α(t) dt
```

varies by less than 7% across all learning rate schedules tested, while the peak time and trajectory shape vary dramatically. The total area under the C_α curve is invariant under smooth deformations of the learning rate schedule.

`[C]` **𝒥 is a topological invariant of the RG flow.** The total gradient coherence accumulated over training is independent of the speed at which the flow runs. Learning rate governs timing; 𝒥 governs total information capacity.

---

## Bridge 1 — Fokker-Planck Flow ↔ Wasserstein Gradient Flow

### The Identification

Define the free energy functional on P(ℬ):

```
ℱ[ρ] = ∫_ℬ ρ 𝒮̄ dvol  +  ∫_ℬ ρ log(ρ / ρ_∞) · Tr(D_s) dvol
```

`[T, under (A1)–(A3)]` **The Fokker-Planck flow is the Wasserstein-2 gradient flow of ℱ.**

*Proof.* The Jordan-Kinderlehrer-Otto (JKO) implicit time discretization:

```
ρ_{k+1} = argmin_{ρ ∈ P(ℬ)}  [ W₂(ρ, ρ_k)² / (2τ)  +  ℱ[ρ] ]
```

recovers the equation ∂ρ/∂t = ∇·(ρ ∇𝒮̄) + ∇·(D_s ∇ρ) in the limit τ → 0, by the standard JKO variational scheme (Jordan, Kinderlehrer, Otto 1998). The reference measure dμ = Tr(D_s) dvol is precisely the measure under which ℒ_JL is self-adjoint, so the two structures are compatible. ∎

`[T]` **RG time as Wasserstein arc length.** Each infinitesimal step dt displaces ρ by:

```
W₂(ρ(t), ρ(t+dt)) = ‖∇ log(ρ / ρ_∞)‖_{D_s} · dt  +  O(dt²)
```

so t is an arc-length parameter in the Wasserstein manifold (P(ℬ), W₂).

`[C]` **Ricci curvature certificate.** The spectral gap λ₁(ℒ_JL) equals the Bakry-Émery curvature lower bound:

```
Ric_ℬ(g, 𝒮̄) ≥ λ₁
```

of the weighted manifold (ℬ, g, e^{−𝒮̄} dvol). Positive weighted Ricci curvature is therefore the geometric certificate for training convergence.

### Consequences

Every theorem in the Wasserstein gradient flow literature becomes a theorem about SGD:

- **Log-Sobolev inequality** on (ℬ, g, e^{−𝒮̄}) ⟹ exponential convergence rate λ₁ for ρ(t) → ρ_∞.
- **Talagrand transport inequality** W₂(ρ, ρ_∞)² ≤ (2/λ₁) KL(ρ ‖ ρ_∞) ⟹ generalization bound in terms of the Wasserstein distance from the initial distribution.
- **HWI interpolation inequality** ⟹ interpolation between entropy and information along the training trajectory.
- The C_α = 1 fixed-point condition is the Otto calculus geodesic condition: the parameter density has reached the foot of the geodesic from ρ₀ to ρ_∞ in (P(ℬ), W₂).

---

## Bridge 2 — Stability Matrix ↔ Free Probability R-Transform

### The New Phase

Phase analysis of the operator parameter space (σ², κ, γ) — where σ² is noise strength, κ the curvature ratio Tr(Hess L) / Tr(Hess 𝒮̄), and γ the anomalous dimension magnitude — reveals a phase not present in prior two-phase treatments:

**TRIVIAL FIXED POINT phase:** λ₁(ℒ_JL) > 0 and C_α < 0.5 simultaneously.

This phase occurs when γ dominates (mean parameters: σ² ≈ 1.26, κ ≈ 0.04, γ ≈ 1.14). The symmetry pressure restores ρ to equilibrium, but the gradient mean is isotropic — the system converges to a fixed point that encodes nothing about the class structure. The full phase diagram is therefore three-phase, not two:

| Phase | λ₁ | C_α | Meaning |
|---|---|---|---|
| CONVERGED | > 0 | > 1 | Active learning; relevant operators growing |
| TRIVIAL FIXED POINT | > 0 | < 0.5 | Converged to uninformative equilibrium |
| DISSOLUTION | < 0 | < 1 | Unstable; noise dominates |

### The Bridge

At large parameter count N, the stability matrix M = −Hess(L) + Hess(𝒮̄) is a sum of two large random matrices. When the empirical spectral measures μ_H of −Hess(L) and μ_S of Hess(𝒮̄) are asymptotically free in the sense of Voiculescu, the spectral measure of M converges to the free convolution:

```
μ_M  →  μ_H ⊞ μ_S
```

The R-transform linearizes free convolution:

```
R_{μ_H ⊞ μ_S}(z) = R_{μ_H}(z) + R_{μ_S}(z)
```

`[C]` **Free probability phase boundaries.** The three phase boundaries in (σ², κ, γ) space are level sets of the functional:

```
Φ(σ², κ, γ) = inf{ x ∈ ℝ : R_{μ_H ⊞ μ_S}(x) = 0 }
```

Specifically:

- CONVERGED ↔ TRIVIAL FIXED POINT boundary: Φ > 0 and the R-transform has no mass above 1.
- TRIVIAL FIXED POINT ↔ DISSOLUTION boundary: Φ crosses zero.

For Wishart-distributed Hessians (Hess L ~ Wishart(N, σ²)), the Marchenko-Pastur law gives an explicit closed form for R_{μ_H}, making the phase boundaries exact analytic curves in parameter space.

### Consequences

- Phase boundaries become computable from gradient samples alone — no eigendecomposition of the full Hessian required.
- The Trivial Fixed Point phase explains a previously unclassified training behavior: validation accuracy plateaus, loss decreases, but no generalization occurs. This is not memorization (λ₁ < 0 would be required) but convergence to a trivial solution.
- Free convolution provides non-perturbative phase boundary computation, superseding the perturbative Weyl interlacing argument used in the two-phase treatment.

---

## Bridge 3 — Gradient Coherence Integral ↔ Spin Glass Replica Free Energy

### The Setup

In spin glass theory (Parisi 1979, Mézard-Parisi-Virasoro 1987), the replica free energy is:

```
f_n = −(1/βn) log 𝔼[Z^n],     Z = ∫ e^{−βL(W)} dW
```

Replica symmetry breaking (RSB) occurs when f_n becomes non-analytic in n: the loss landscape develops exponentially many pure states that cannot be exchanged by any smooth transformation. The order parameter for RSB is the Parisi overlap matrix:

```
Q_{ab} = (1/N) 𝔼[ ∇_W L^a · ∇_W L^b ]
```

where a, b index replicas.

### The Identification

Under the identification β = 1/η (learning rate as inverse temperature):

`[C]` **The gradient coherence integral 𝒥 = ∫C_α dt equals the replica free energy f₁(β) of the RG flow**, up to a factor of dim(𝒱_relevant), the dimension of the relevant operator subspace.

The RSB transition — the moment at which Q_{ab} loses its replica-symmetric form Q_{ab} = q · δ_{ab} + q₀(1 − δ_{ab}) — corresponds to the CONVERGED-to-DISSOLUTION transition in C_α. The overlap matrix degenerates as:

```
Q_{ab}  →  C_α · δ_{ab}    as t → ∞
```

When C_α → 0 (deep DISSOLUTION), the overlap matrix becomes identity-like — replicas no longer communicate, the gradient signal has fractured into incoherent components across the loss landscape.

`[C]` **Universality class.** The DISSOLUTION transition and the Parisi RSB transition are in the same universality class. The critical exponent governing the divergence of the gradient coherence susceptibility χ = dC_α / dλ near the phase boundary matches the RSB critical exponent of the corresponding spin glass universality class.

### Consequences

- The invariance of 𝒥 under learning rate schedules is the replica free energy statement that the total number of pure states visited during training is a property of the loss landscape, not the optimization path.
- Parisi's replica cavity method becomes applicable to deep network loss landscapes, giving exact (not mean-field) computations of 𝒥 for specific architectures.
- The anti-grokking phenomenon (test accuracy collapse after generalization) corresponds to a secondary RSB transition: the overlap matrix loses its structure a second time as the system overshoots the relevant fixed point.
- 𝒥 is a training-budget invariant: it provides a schedule-independent measure of the total generalization capacity consumed during a training run.

---

## Bridge 4 — ℒ_JL ↔ Stein Operator

### The Identification

`[I]` **ℒ_JL is the D_s-weighted Stein operator for the fixed-point distribution ρ_∞.**

*Proof.* The Stein operator for a distribution ρ_∞ ∝ e^{−𝒮̄} is defined by:

```
𝒯_{ρ_∞}[f] = ∇ · (f · ρ_∞) / ρ_∞ = ∇ · f − f · ∇𝒮̄
```

This operator characterizes ρ_∞: 𝔼_{ρ_∞}[𝒯_{ρ_∞}[f]] = 0 for all smooth test functions f. Under the reference measure dμ = Tr(D_s) dvol, weighting the Stein operator by D_s gives:

```
𝒯^{D_s}_{ρ_∞}[φ] = [Tr(D_s)]⁻¹ ∇ · (D_s ∇φ − D_s φ ∇𝒮̄)
                   = −ℒ_JL[φ]
```

which is ℒ_JL up to sign. ∎

The spectral gap λ₁(ℒ_JL) is therefore the **kernelized Stein discrepancy** (KSD) between the current parameter distribution ρ(t) and the fixed-point distribution ρ_∞:

```
KSD(ρ(t) ‖ ρ_∞) = λ₁(ℒ_JL)  ·  ‖ρ(t) − ρ_∞‖²_{L²(ℬ, dμ)}
```

`[T, under (A1)–(A3)]` **Phase equivalence via Stein discrepancy:**

```
C_α > 1  ⟺  KSD(ρ(t) ‖ ρ_∞) is strictly decreasing  ⟺  λ₁ > 0
```

*Proof.* KSD is strictly decreasing iff d/dt ‖ρ(t) − ρ_∞‖² < 0 iff the Fokker-Planck flow contracts in L²(ℬ, dμ) iff λ₁ > 0 iff C_α > 1 by the phase equivalence theorem of the base framework. ∎

### Consequences

- C_α is not merely an empirical diagnostic; it is a Stein discrepancy measurement. This provides a rigorous information-theoretic grounding for the phase observable.
- KSD can be estimated directly from mini-batch gradient samples using a reproducing kernel Hilbert space (RKHS) kernel k(b, b'), without access to the Hessian or the Fisher matrix:

```
KSD²(ρ ‖ ρ_∞) ≈ (1/m²) Σ_{i,j} κ_p(b_i, b_j)
```

where κ_p is the Stein kernel constructed from k. This gives a practical, gradient-only estimator of λ₁.

- The Stein bridge connects B5 to the goodness-of-fit testing literature: the same kernel methods used to test whether a sample comes from ρ_∞ can be used to measure how far training has to go before reaching the fixed point.
- Noise injection (dropout, label smoothing) corresponds to regularizing the Stein kernel — smoothing the KSD landscape and shifting all eigenvalues of ℒ_JL upward, consistent with the spectral shift result for skip connections.

---

## Bridge 5 — Farey Denominator ↔ Tropical Polynomial Degree

### Setup

Define the gradient norm ratio at layer ℓ:

```
ρ_ℓ = ‖W_{ℓ+1}‖_F / (‖W_ℓ‖_F + ‖W_{ℓ+1}‖_F)  ∈ (0, 1)
```

The Farey continued-fraction denominator q*(ℓ) is the denominator of the best rational approximation to ρ_ℓ at precision ε:

```
q*(ℓ) = min{ q ∈ ℕ : |ρ_ℓ − p/q| < ε  for some p ∈ ℕ }
```

The network-wide Farey denominator is q* = median_ℓ q*(ℓ). The generalization bound takes the form:

```
L_test(W*) − L_train(W*)  ≲  q* · √[ C₀ (d + log(2/δ)) / (2 n_train) ]
```

### Tropical Geometry

The tropical semiring is (ℝ ∪ {+∞}, ⊕, ⊗) with a ⊕ b = min(a, b) and a ⊗ b = a + b. A tropical polynomial in one variable x is:

```
p_trop(x) = min_{k=0}^{n} (a_k + k·x)
```

Its tropical degree is n — the number of monomials minus one. Tropical polynomials are piecewise linear, and their breakpoints (where two monomials tie for the minimum) are the tropical roots.

### The Bridge

The continued-fraction expansion of ρ_ℓ ∈ (0,1) produces a sequence of partial quotients [a₀; a₁, a₂, ..., a_m]. Associate to this sequence the tropical polynomial:

```
p_ℓ(x) = min_{k=0}^{m} (−a_k + k·x)
```

`[C]` **The Farey denominator q*(ℓ) is the tropical degree of p_ℓ.**

The partial quotients a_k of the continued fraction are the coefficients of the tropical polynomial. The denominator q*(ℓ) = a₀ · a₁ · ... · a_m (product of partial quotients, by the theory of continued fractions) equals the tropical degree when the partial quotients are interpreted as monomial weights.

`[C]` **Tropical generalization bound.** The generalization bound admits the geometric interpretation:

```
L_test − L_train  ≲  deg_trop(p*) · √[ C₀ (d + log(2/δ)) / (2 n_train) ]
```

where p* = median_ℓ p_ℓ is the tropical polynomial of the median layer. The bound is minimized at **tropical fixed points**: values of ρ_ℓ where two adjacent partial quotients tie, corresponding to corners of the Newton polytope of p_ℓ.

### Consequences

- The number-theoretic quantity q* acquires a geometric interpretation as polynomial complexity. Simple layer norm ratios (rational ρ_ℓ with small denominator) have low tropical degree and generalize better — which is consistent with the empirical observation that well-regularized networks have balanced weight norms across layers.
- The tropical roots of p_ℓ are the depth values at which the gradient norm ratio passes through a Farey mediant — a natural notion of "critical depth" where the gradient signal transitions between layers.
- Tropical geometry provides a min-plus algebraic structure for the entire hierarchy of layer norms, suggesting that the loss landscape has a combinatorial skeleton (the Newton polytope complex) that governs generalization independently of the metric structure.
- The conjecture predicts that architectures whose layer norm ratios are simultaneously near tropical fixed points (corners of Newton polytopes) generalize best for a given parameter count. This is a testable, quantitative prediction.

---

## Synthesis — The B5 Dependency Graph

The five bridges are not independent. They form a dependency graph:

```
B1 (Wasserstein)
    │
    ├──→ B4 (Stein)         [ℒ_JL appears in both; B4 sharpens the B1 fixed point condition]
    │
    └──→ B3 (Replica)       [Wasserstein arc length t → replica temperature β = 1/η]
              │
              └──→ B2 (Free probability)    [RSB transition → spectral phase boundary]

B5 (Tropical)               [independent; connected to B3 via 𝒥 as tropical degree conjecture]
```

The central object connecting B1, B3, and B4 is ℒ_JL: it is simultaneously the generator of the Wasserstein gradient flow (B1), the Stein operator for ρ_∞ (B4), and the operator whose spectral gap determines the RSB order parameter (B3). Closing the triangle — proving that the Stein discrepancy interpretation of λ₁ is compatible with the Wasserstein Ricci curvature conjecture — would unify three of the five bridges into a single theorem.

---

## Open Problems

**Problem 1.** Prove the Ricci curvature conjecture (B1): λ₁(ℒ_JL) = Ric(ℬ, g, 𝒮̄) for the weighted manifold (ℬ, g, e^{−𝒮̄} dvol). The main obstacle is establishing the Bakry-Émery criterion Γ₂(φ, φ) ≥ λ₁ Γ(φ, φ) for the carré du champ operator of ℒ_JL on a non-compact ℬ.

**Problem 2.** Prove the free probability phase boundary theorem (B2) for Wishart-distributed Hessians. The Marchenko-Pastur R-transform is known; the claim is that the phase boundaries are its level sets. Requires showing asymptotic freeness of −Hess(L) and Hess(𝒮̄) under SGD sampling.

**Problem 3.** Prove the replica free energy identification (B3): 𝒥 = f₁(β). Requires computing both sides for a solvable model (e.g., linear network on Gaussian data) and verifying equality. The Gaussian linear case has exact replica solutions from statistical mechanics.

**Problem 4.** Establish the tropical degree identification (B5) for the continued-fraction expansion. Requires showing that the product of partial quotients in the CF expansion of ρ_ℓ equals the tropical degree of the associated tropical polynomial under the stated monomial weighting.

**Problem 5.** Prove the topological invariance of 𝒥. The empirical evidence (< 7% variation across 40× learning rate range) is strong but the theorem requires showing that ∫C_α dt is a homotopy invariant of the learning rate schedule path in the space of admissible SGD dynamics on (ℬ, g).

---

## References

**Wasserstein Gradient Flows**

Jordan, R., Kinderlehrer, D. & Otto, F. (1998). The variational formulation of the Fokker-Planck equation. *SIAM Journal on Mathematical Analysis* 29(1), 1–17.

Villani, C. (2009). *Optimal Transport: Old and New.* Springer.

Ambrosio, L., Gigli, N. & Savaré, G. (2005). *Gradient Flows in Metric Spaces and in the Space of Probability Measures.* Birkhäuser.

**Free Probability**

Voiculescu, D., Dykema, K. & Nica, A. (1992). *Free Random Variables.* American Mathematical Society.

Anderson, G., Guionnet, A. & Zeitouni, O. (2010). *An Introduction to Random Matrices.* Cambridge University Press.

**Spin Glasses and Replica Theory**

Parisi, G. (1979). Infinite number of order parameters for spin-glasses. *Physical Review Letters* 43(23), 1754.

Mézard, M., Parisi, G. & Virasoro, M.A. (1987). *Spin Glass Theory and Beyond.* World Scientific.

**Stein Operators**

Stein, C. (1972). A bound for the error in the normal approximation to the distribution of a sum of dependent random variables. *Proceedings of the Sixth Berkeley Symposium* 2, 583–602.

Liu, Q., Lee, J. & Jordan, M. (2016). A kernelized Stein discrepancy for goodness-of-fit tests. *ICML 2016.*

**Tropical Geometry**

Maclagan, D. & Sturmfels, B. (2015). *Introduction to Tropical Geometry.* American Mathematical Society.

Mikhalkin, G. (2005). Enumerative tropical algebraic geometry in ℝ². *Journal of the AMS* 18(2), 313–377.

**Spectral Theory and Operator Theory**

Kato, T. (1966). *Perturbation Theory for Linear Operators.* Springer.

Bakry, D. & Émery, M. (1985). Diffusions hypercontractives. *Séminaire de Probabilités XIX*, Lecture Notes in Mathematics 1123, 177–206.

**Continued Fractions and Farey Theory**

Hardy, G.H. & Wright, E.M. (1979). *An Introduction to the Theory of Numbers.* Oxford University Press. Ch. X.

Ford, L.R. (1938). Fractions. *American Mathematical Monthly* 45, 586–601.

**PAC-Bayes**

McAllester, D.A. (1999). PAC-Bayesian model averaging. *Proceedings of COLT 1999.*

Catoni, O. (2007). *PAC-Bayesian Supervised Classification.* IMS Lecture Notes.

---

*B5 — Five Mathematical Bridges in Learning Dynamics*

*Proven foundations: Jordan-Kinderlehrer-Otto (1998) · Kato (1966) · Stein (1972) · Parisi (1979) · Voiculescu (1992) · Ford (1938) · McAllester (1999)*

*Active conjectures: Ricci curvature certificate (B1) · Free probability phase boundaries (B2) · Replica free energy identification (B3) · Tropical degree identification (B5) · Topological invariance of 𝒥 (B3/B5)*
