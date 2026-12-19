/-
Smoothness of degree-`k ≥ 2` KAN edges and the last clause of Proposition 2 of
the paper ("for `k ≥ 2` these are all `x ∈ X` with `B(x) = 0`").

`LieDischarge.lean` proves Proposition 2 up to its last clause
(`lie_discharge`), and `lie_discharge_of_differentiable` derives that clause
from the hypothesis that every edge is differentiable everywhere.  This file
supplies that hypothesis for the edges of equation (1) with `k ≥ 2`
(`BSpline.lean` defines the B-splines `bspline`, the spline part `splinePart`,
`silu` and the edge `edge a h G k w c = w · silu + ∑_i c_i B_{i,k}`):

* `bspline_hasDerivAt`: for `k ≥ 2`, `B_{i,k}` is differentiable at every `x`,
  with derivative `bsplineDeriv k i x = (B_{i,k−1}(x) − B_{i+1,k−1}(x)) / h`, which
  is de Boor's formula `B'_{i,k} = k/(t_{i+k} − t_i) B_{i,k−1} − k/(t_{i+k+1} − t_{i+1}) B_{i+1,k−1}`
  on the uniform knots (`t_{i+k} − t_i = k h`);
* `splinePart_differentiable`: the spline part is differentiable for `k ≥ 2`;
* `silu_differentiable`, `edge_differentiable`: the SiLU base branch and hence
  every edge `w · silu + φ` with `k ≥ 2` are differentiable everywhere;
* `lie_discharge_deg_ge_two`: **Proposition 2 for `k ≥ 2`**: for a two-layer KAN
  barrier `B(x) = ∑_q φ_q(z_q)`, `z_q = ∑_p ψ_{q,p}(x_p)`, whose edges `ψ_{q,p}` and
  `φ_q` are all edges of equation (1) of degree `k ≥ 2` (each with its own
  coefficients and base weight, on its layer's grid), the hypotheses of
  `lie_discharge` give `𝓛_f B(x) ≤ 0` for **every** `x ∈ X` with `B(x) = 0`,
  with no differentiability side condition.

Proof route for `bspline_hasDerivAt`.  Inside an open knot cell `(t_j, t_{j+1})`
the derivative formula holds for every degree by induction through the
Cox–de Boor recursion (product rule, then the recursion once more to identify
the derivative; `bspline_deriv_identity`).  At a knot it follows for `k ≥ 2`
because `B_{i,k}` is continuous and its derivative on the two adjacent open
cells, `bsplineDeriv`, is continuous there (the degree-`(k−1)` B-splines are
continuous for `k − 1 ≥ 1`, `BSpline.lean`): a continuous function whose
derivative extends continuously to an endpoint is one-sidedly differentiable
there (`hasDerivWithinAt_Ici_of_tendsto_deriv`, `hasDerivWithinAt_Iic_of_tendsto_deriv`).
-/
import KanVerify.BSpline
import KanVerify.LieDischarge
import Mathlib.Analysis.Calculus.FDeriv.Extend
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

open Set Filter Topology

namespace KanVerify

noncomputable section

variable {a h : ℝ}

/-! ### The derivative of a B-spline on uniform knots -/

/-- De Boor's derivative of `B_{i,k}` on uniform knots: `0` for `k = 0` and
`(B_{i,k−1} − B_{i+1,k−1}) / h` for `k ≥ 1`
(`k/(t_{i+k} − t_i) = k/(t_{i+k+1} − t_{i+1}) = 1/h` on the uniform grid). -/
def bsplineDeriv (a h : ℝ) : ℕ → ℤ → ℝ → ℝ
  | 0, _, _ => 0
  | k + 1, i, x => (bspline a h k i x - bspline a h k (i + 1) x) / h

/-- The Cox–de Boor recursion on uniform knots, with the common denominator `(k+1) h`. -/
theorem bspline_succ_uniform (k : ℕ) (i : ℤ) (x : ℝ) :
    bspline a h (k + 1) i x
      = ((x - knot a h i) * bspline a h k i x
          + (knot a h (i + k + 2) - x) * bspline a h k (i + 1) x) / ((k + 1) * h) := by
  have d1 : knot a h (i + k + 1) - knot a h i = (k + 1) * h := by
    simp only [knot]; push_cast; ring
  have d2 : knot a h (i + k + 2) - knot a h (i + 1) = (k + 1) * h := by
    simp only [knot]; push_cast; ring
  simp only [bspline]
  rw [d1, d2]
  ring

/-- The algebraic core of the derivative formula: the product-rule derivative of the
Cox–de Boor recursion for `B_{i,k+1}`, with `B'_{·,k} = bsplineDeriv k`, equals
`bsplineDeriv (k+1) i`. -/
theorem bspline_deriv_identity (hh : 0 < h) (k : ℕ) (i : ℤ) (x : ℝ) :
    (1 * bspline a h k i x + (x - knot a h i) * bsplineDeriv a h k i x
      + (-1 * bspline a h k (i + 1) x + (knot a h (i + k + 2) - x) * bsplineDeriv a h k (i + 1) x))
        / ((k + 1) * h)
      = bsplineDeriv a h (k + 1) i x := by
  have hh' : h ≠ 0 := hh.ne'
  cases k with
  | zero =>
    simp only [bsplineDeriv, Nat.cast_zero, zero_add]
    ring
  | succ k =>
    simp only [bsplineDeriv]
    rw [bspline_succ_uniform k i x, bspline_succ_uniform k (i + 1) x]
    simp only [knot]
    push_cast
    have hk1 : (k : ℝ) + 1 ≠ 0 := by positivity
    have hk2 : (k : ℝ) + 1 + 1 ≠ 0 := by positivity
    field_simp
    ring

/-- The index `j = ⌊(x − a)/h⌋` of the half-open knot cell `[t_j, t_{j+1})` containing `x`. -/
def cellIndex (a h : ℝ) (x : ℝ) : ℤ := ⌊(x - a) / h⌋

theorem knot_cellIndex_le (hh : 0 < h) (x : ℝ) : knot a h (cellIndex a h x) ≤ x := by
  have := Int.floor_le ((x - a) / h)
  rw [le_div_iff₀ hh] at this
  simp only [knot, cellIndex]
  linarith

theorem lt_knot_cellIndex_succ (hh : 0 < h) (x : ℝ) : x < knot a h (cellIndex a h x + 1) := by
  have := Int.lt_floor_add_one ((x - a) / h)
  rw [div_lt_iff₀ hh] at this
  simp only [knot, cellIndex]
  push_cast
  linarith

/-- Inside the open knot cell `(t_j, t_{j+1})`, `B_{i,k}` has derivative `bsplineDeriv k i`
(for every degree `k`). -/
theorem bspline_hasDerivAt_of_mem_Ioo (hh : 0 < h) (k : ℕ) (i j : ℤ) {x : ℝ}
    (hx : x ∈ Ioo (knot a h j) (knot a h (j + 1))) :
    HasDerivAt (bspline a h k i) (bsplineDeriv a h k i x) x := by
  induction k generalizing i with
  | zero =>
    obtain ⟨p, hp, hpx⟩ := bspline_eq_poly_on_Ico (a := a) hh 0 i j
    have hpC : p = Polynomial.C (p.coeff 0) := Polynomial.eq_C_of_natDegree_le_zero hp
    have hev : EqOn (bspline a h 0 i) (fun _ => p.coeff 0) (Ioo (knot a h j) (knot a h (j + 1))) := by
      intro y hy
      show bspline a h 0 i y = p.coeff 0
      rw [hpx y ⟨hy.1.le, hy.2⟩]
      conv_lhs => rw [hpC]
      exact Polynomial.eval_C
    have hmem : Ioo (knot a h j) (knot a h (j + 1)) ∈ 𝓝 x := Ioo_mem_nhds hx.1 hx.2
    have hconst : HasDerivAt (fun _ : ℝ => p.coeff 0) 0 x := hasDerivAt_const x _
    have := hconst.congr_of_eventuallyEq (eventuallyEq_of_mem hmem hev)
    simpa [bsplineDeriv] using this
  | succ k ih =>
    have h1 := ih i
    have h2 := ih (i + 1)
    have hfun : bspline a h (k + 1) i = fun y =>
        ((y - knot a h i) * bspline a h k i y + (knot a h (i + k + 2) - y) * bspline a h k (i + 1) y)
          / ((k + 1) * h) :=
      funext fun y => bspline_succ_uniform k i y
    rw [hfun, ← bspline_deriv_identity hh k i x]
    refine HasDerivAt.div_const ?_ _
    refine HasDerivAt.add (HasDerivAt.mul ?_ h1) (HasDerivAt.mul ?_ h2)
    · exact (hasDerivAt_id' x).sub_const (knot a h i)
    · exact HasDerivAt.const_sub (knot a h (i + k + 2)) (hasDerivAt_id' x)

/-- For `k ≥ 1`, `bsplineDeriv (k+1) i = (B_{i,k} − B_{i+1,k}) / h` is continuous. -/
theorem bsplineDeriv_continuous (hh : 0 < h) (k : ℕ) (hk : 1 ≤ k) (i : ℤ) :
    Continuous (bsplineDeriv a h (k + 1) i) := by
  have : bsplineDeriv a h (k + 1) i = fun y => (bspline a h k i y - bspline a h k (i + 1) y) / h := by
    funext y; simp only [bsplineDeriv]
  rw [this]
  exact ((bspline_continuous hh k hk i).sub (bspline_continuous hh k hk (i + 1))).div_const h

/-- **B-splines of degree `k ≥ 2` are differentiable everywhere**, with derivative
`bsplineDeriv k i x = (B_{i,k−1}(x) − B_{i+1,k−1}(x)) / h` (de Boor's derivative formula on
the uniform knots). -/
theorem bspline_hasDerivAt (hh : 0 < h) (k : ℕ) (hk : 2 ≤ k) (i : ℤ) (x : ℝ) :
    HasDerivAt (bspline a h k i) (bsplineDeriv a h k i x) x := by
  obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  have hk' : 1 ≤ k := by omega
  have hf : Continuous (bspline a h (k + 1) i) := bspline_continuous hh (k + 1) (by omega) i
  have hg : Continuous (bsplineDeriv a h (k + 1) i) := bsplineDeriv_continuous hh k hk' i
  obtain ⟨j, hj1, hj2⟩ : ∃ j : ℤ, knot a h j ≤ x ∧ x < knot a h (j + 1) :=
    ⟨cellIndex a h x, knot_cellIndex_le hh x, lt_knot_cellIndex_succ hh x⟩
  rcases hj1.lt_or_eq with hlt | heq
  · exact bspline_hasDerivAt_of_mem_Ioo hh (k + 1) i j ⟨hlt, hj2⟩
  · -- `x = t_j` is a knot: one-sided derivatives from the two adjacent open cells
    subst heq
    have hcell : ∀ j' : ℤ, ∀ y ∈ Ioo (knot a h j') (knot a h (j' + 1)),
        HasDerivAt (bspline a h (k + 1) i) (bsplineDeriv a h (k + 1) i y) y :=
      fun j' y hy => bspline_hasDerivAt_of_mem_Ioo hh (k + 1) i j' hy
    have hjm : knot a h (j - 1) < knot a h j := knot_lt_knot hh (by omega)
    have hR : HasDerivWithinAt (bspline a h (k + 1) i) (bsplineDeriv a h (k + 1) i (knot a h j))
        (Ici (knot a h j)) (knot a h j) := by
      have hs : Ioo (knot a h j) (knot a h (j + 1)) ∈ 𝓝[>] knot a h j := Ioo_mem_nhdsGT hj2
      refine hasDerivWithinAt_Ici_of_tendsto_deriv
        (fun y hy => (hcell j y hy).differentiableAt.differentiableWithinAt)
        hf.continuousAt.continuousWithinAt hs ?_
      have hev : (fun y => deriv (bspline a h (k + 1) i) y)
          =ᶠ[𝓝[>] knot a h j] bsplineDeriv a h (k + 1) i :=
        eventuallyEq_of_mem hs fun y hy => (hcell j y hy).deriv
      exact (hg.continuousAt.tendsto.mono_left nhdsWithin_le_nhds).congr' hev.symm
    have hL : HasDerivWithinAt (bspline a h (k + 1) i) (bsplineDeriv a h (k + 1) i (knot a h j))
        (Iic (knot a h j)) (knot a h j) := by
      have hs : Ioo (knot a h (j - 1)) (knot a h j) ∈ 𝓝[<] knot a h j := Ioo_mem_nhdsLT hjm
      have hcell' : ∀ y ∈ Ioo (knot a h (j - 1)) (knot a h j),
          HasDerivAt (bspline a h (k + 1) i) (bsplineDeriv a h (k + 1) i y) y := by
        intro y hy
        apply hcell (j - 1) y
        rwa [sub_add_cancel]
      refine hasDerivWithinAt_Iic_of_tendsto_deriv
        (fun y hy => (hcell' y hy).differentiableAt.differentiableWithinAt)
        hf.continuousAt.continuousWithinAt hs ?_
      have hev : (fun y => deriv (bspline a h (k + 1) i) y)
          =ᶠ[𝓝[<] knot a h j] bsplineDeriv a h (k + 1) i :=
        eventuallyEq_of_mem hs fun y hy => (hcell' y hy).deriv
      exact (hg.continuousAt.tendsto.mono_left nhdsWithin_le_nhds).congr' hev.symm
    have := hL.union hR
    rw [Set.Iic_union_Ici] at this
    exact hasDerivWithinAt_univ.1 this

theorem bspline_differentiable (hh : 0 < h) (k : ℕ) (hk : 2 ≤ k) (i : ℤ) :
    Differentiable ℝ (bspline a h k i) :=
  fun x => (bspline_hasDerivAt hh k hk i x).differentiableAt

/-! ### Differentiable edges -/

/-- **The spline part of degree `k ≥ 2` is differentiable everywhere.** -/
theorem splinePart_differentiable (hh : 0 < h) (G k : ℕ) (hk : 2 ≤ k) (c : ℤ → ℝ) :
    Differentiable ℝ (splinePart a h G k c) := by
  unfold splinePart
  exact Differentiable.fun_sum fun i _ => (bspline_differentiable hh k hk i).const_mul (c i)

/-- **The SiLU base branch `x ↦ x / (1 + e^{−x})` is differentiable everywhere.** -/
theorem silu_differentiable : Differentiable ℝ silu := by
  unfold silu
  refine Differentiable.div differentiable_fun_id ?_ fun x => ?_
  · exact (differentiable_const 1).add (Real.differentiable_exp.comp differentiable_neg)
  · positivity

/-- **Every edge `w · silu + ∑_i c_i B_{i,k}` with `k ≥ 2` is differentiable everywhere.** -/
theorem edge_differentiable (hh : 0 < h) (G k : ℕ) (hk : 2 ≤ k) (w : ℝ) (c : ℤ → ℝ) :
    Differentiable ℝ (edge a h G k w c) := by
  unfold edge
  exact (silu_differentiable.const_mul w).add (splinePart_differentiable hh G k hk c)

/-! ### Proposition 2 for degree `k ≥ 2` -/

/-- The hidden-layer edges `ψ_{q,p} = w q p · silu + ∑_i c q p i · B_{i,k}` of a KAN layer
`ℝⁿ → ℝᵐ` on the grid `(a, h, G)` (equation (1)). -/
def hiddenEdges {m n : Type*} (a h : ℝ) (G k : ℕ) (w : m → n → ℝ) (c : m → n → ℤ → ℝ)
    (q : m) (p : n) : ℝ → ℝ :=
  edge a h G k (w q p) (c q p)

/-- The output-layer edges `φ_q = w q · silu + ∑_i c q i · B_{i,k}` of a KAN layer
`ℝᵐ → ℝ` on the grid `(a, h, G)` (equation (1)). -/
def outputEdges {m : Type*} (a h : ℝ) (G k : ℕ) (w : m → ℝ) (c : m → ℤ → ℝ) (q : m) : ℝ → ℝ :=
  edge a h G k (w q) (c q)

/-- **Proposition 2 (sound Lie-derivative discharge), last clause: degree `k ≥ 2`.**
Let `B(x) = ∑_q φ_q(z_q)`, `z_q = ∑_p ψ_{q,p}(x_p)` be a two-layer KAN of degree `k ≥ 2`:
the hidden edges are `ψ_{q,p} = w₁ q p · silu + ∑_i c₁ q p i · B_{i,k}` on the first layer's
grid `(a₁, h₁, G₁)` and the output edges are `φ_q = w₂ q · silu + ∑_i c₂ q i · B_{i,k}` on the
second layer's grid `(a₂, h₂, G₂)`.  Under the hypotheses of `lie_discharge` (Proposition 2:
a vector field `f`, a cover of `X` by finitely many boxes, enclosures of `B`, of the hidden
nodes `z_q` and of `f`, intervals containing the edge derivatives where they exist, and
`sup Γ_i ≤ 0` whenever `0 ∈ [B̲_i, B̄_i]`), the Lie derivative satisfies `𝓛_f B(x) ≤ 0` for
**every** `x ∈ X` with `B(x) = 0`: all edges are differentiable everywhere
(`edge_differentiable`), so no differentiability side condition remains. -/
theorem lie_discharge_deg_ge_two {m n : Type*} [Fintype m] [Fintype n]
    (k : ℕ) (hk : 2 ≤ k)
    (a₁ h₁ : ℝ) (hh₁ : 0 < h₁) (G₁ : ℕ) (w₁ : m → n → ℝ) (c₁ : m → n → ℤ → ℝ)
    (a₂ h₂ : ℝ) (hh₂ : 0 < h₂) (G₂ : ℕ) (w₂ : m → ℝ) (c₂ : m → ℤ → ℝ)
    (f : (n → ℝ) → (n → ℝ)) (X : Set (n → ℝ)) {ι : Type*} [Finite ι] (lo hi : ι → n → ℝ)
    (hcover : X ⊆ ⋃ i, box (lo i) (hi i))
    (Bint : ι → Interval) (zint : ι → m → Interval) (F : ι → n → Interval)
    (Ψ : ι → m → n → Interval) (Φ : ι → m → Interval)
    (hB : ∀ i, ∀ x ∈ box (lo i) (hi i),
      barrier (outputEdges a₂ h₂ G₂ k w₂ c₂) (hiddenEdges a₁ h₁ G₁ k w₁ c₁) x ∈ Bint i)
    (hz : ∀ i q, ∀ x ∈ box (lo i) (hi i),
      kanLayer (hiddenEdges a₁ h₁ G₁ k w₁ c₁) x q ∈ zint i q)
    (hF : ∀ i p, ∀ x ∈ box (lo i) (hi i), f x p ∈ F i p)
    (hΨ : ∀ i q p, ∀ t ∈ Set.Icc (lo i p) (hi i p),
      DifferentiableAt ℝ (hiddenEdges a₁ h₁ G₁ k w₁ c₁ q p) t →
        deriv (hiddenEdges a₁ h₁ G₁ k w₁ c₁ q p) t ∈ Ψ i q p)
    (hΦ : ∀ i q, ∀ z ∈ zint i q,
      DifferentiableAt ℝ (outputEdges a₂ h₂ G₂ k w₂ c₂ q) z →
        deriv (outputEdges a₂ h₂ G₂ k w₂ c₂ q) z ∈ Φ i q)
    (hΓ : ∀ i, (0 : ℝ) ∈ Bint i → (lieBound (Φ i) (Ψ i) (F i)).sup ≤ 0) :
    ∀ x ∈ X, barrier (outputEdges a₂ h₂ G₂ k w₂ c₂) (hiddenEdges a₁ h₁ G₁ k w₁ c₁) x = 0 →
      lieDeriv f (barrier (outputEdges a₂ h₂ G₂ k w₂ c₂) (hiddenEdges a₁ h₁ G₁ k w₁ c₁)) x ≤ 0 :=
  lie_discharge_of_differentiable _ _ f X lo hi hcover Bint zint F Ψ Φ hB hz hF hΨ hΦ hΓ
    (fun q p => edge_differentiable hh₁ G₁ k hk (w₁ q p) (c₁ q p))
    (fun q => edge_differentiable hh₂ G₂ k hk (w₂ q) (c₂ q))

end

end KanVerify

#print axioms KanVerify.bspline_hasDerivAt
#print axioms KanVerify.splinePart_differentiable
#print axioms KanVerify.silu_differentiable
#print axioms KanVerify.edge_differentiable
#print axioms KanVerify.lie_discharge_deg_ge_two
