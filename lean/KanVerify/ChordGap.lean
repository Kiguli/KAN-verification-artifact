/-
Chord interpolation error: the chord residual of a C² function is
quadratically small in the interval width (Lemma 4 of the paper).

`chord_residual_eq` is the classical linear-interpolation error formula: for
`x` interior to `[l, u]` there is `ξ ∈ (l, u)` with

    φ x − chord x = φ''(ξ)/2 · (x − l)(x − u),

obtained by three applications of Rolle's theorem.  `chord_residual_bound`
confines the residual to `± M₂ (u − l)² / 8` (the sharp pointwise
envelope), and `chord_gap_bound` bounds the max−min gap of the residual by
`M₂ (u − l)² / 4` — a corollary of the envelope, WEAKER than the paper's
Lemma (quadratic gap), whose sharp `M₂ (u − l)² / 8` gap constant is
proved in the paper only (zero-crossing decomposition; not yet
formalized).  Either constant gives the quadratic law after Lemma 4: hybrid
mode's per-cell relaxation gap is `O(M₂ h²)`.
-/
import Mathlib.Analysis.Calculus.LocalExtr.Rolle
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

open Set

namespace KanVerify

/-- The chord (secant line) of `φ` over `[l, u]`. -/
noncomputable def chord (φ : ℝ → ℝ) (l u x : ℝ) : ℝ :=
  φ l + (φ u - φ l) / (u - l) * (x - l)

/-- The chord matches `φ` at the left endpoint. -/
theorem chord_left (φ : ℝ → ℝ) (l u : ℝ) : chord φ l u l = φ l := by
  simp [chord]

/-- The chord matches `φ` at the right endpoint. -/
theorem chord_right (φ : ℝ → ℝ) {l u : ℝ} (hlu : l < u) : chord φ l u u = φ u := by
  rw [chord, div_mul_cancel₀ _ (sub_ne_zero.2 hlu.ne')]
  ring

/-- The chord is affine, with constant derivative equal to its slope. -/
theorem chord_hasDerivAt (φ : ℝ → ℝ) (l u y : ℝ) :
    HasDerivAt (chord φ l u) ((φ u - φ l) / (u - l)) y := by
  have h1 : HasDerivAt (fun z : ℝ => (φ u - φ l) / (u - l) * (z - l))
      ((φ u - φ l) / (u - l) * 1) y :=
    ((hasDerivAt_id' y).sub_const l).const_mul _
  have h2 := h1.const_add (φ l)
  rw [mul_one] at h2
  exact h2

/-- **Linear-interpolation error, mean-value form.**  For `x` interior to
`[l, u]` there is `ξ ∈ (l, u)` with
`φ x − chord x = φ''(ξ)/2 · (x − l)(x − u)`; three applications of Rolle's
theorem to `y ↦ φ y − chord y − K (y − l)(y − u)`. -/
theorem chord_residual_eq (φ φ' φ'' : ℝ → ℝ) (l u : ℝ) (hlu : l < u)
    (hd1 : ∀ y ∈ Icc l u, HasDerivAt φ (φ' y) y)
    (hd2 : ∀ y ∈ Icc l u, HasDerivAt φ' (φ'' y) y)
    {x : ℝ} (hx : x ∈ Ioo l u) :
    ∃ ξ ∈ Ioo l u, φ x - chord φ l u x = φ'' ξ / 2 * ((x - l) * (x - u)) := by
  obtain ⟨hlx, hxu⟩ := hx
  have hxl0 : x - l ≠ 0 := sub_ne_zero.2 hlx.ne'
  have hxu0 : x - u ≠ 0 := sub_ne_zero.2 hxu.ne
  set K : ℝ := (φ x - chord φ l u x) / ((x - l) * (x - u)) with hKdef
  have hKmul : φ x - chord φ l u x = K * ((x - l) * (x - u)) := by
    rw [hKdef, div_mul_cancel₀ _ (mul_ne_zero hxl0 hxu0)]
  set g : ℝ → ℝ := fun y => φ y - chord φ l u y - K * ((y - l) * (y - u)) with hgdef
  set g' : ℝ → ℝ :=
    fun y => φ' y - (φ u - φ l) / (u - l) - K * (2 * y - l - u) with hg'def
  -- first derivative of the auxiliary function
  have hgd : ∀ y ∈ Icc l u, HasDerivAt g (g' y) y := by
    intro y hy
    have hq : HasDerivAt (fun z : ℝ => K * ((z - l) * (z - u)))
        (K * (2 * y - l - u)) y := by
      have h1 : HasDerivAt (fun z : ℝ => (z - l) * (z - u))
          (1 * (y - u) + (y - l) * 1) y :=
        ((hasDerivAt_id' y).sub_const l).fun_mul ((hasDerivAt_id' y).sub_const u)
      have h2 := h1.const_mul K
      have he : K * (1 * (y - u) + (y - l) * 1) = K * (2 * y - l - u) := by ring
      rwa [he] at h2
    exact ((hd1 y hy).fun_sub (chord_hasDerivAt φ l u y)).fun_sub hq
  -- the auxiliary function vanishes at l, x, u
  have hgl : g l = 0 := by
    rw [hgdef]; simp [chord_left]
  have hgu : g u = 0 := by
    rw [hgdef]; simp [chord_right φ hlu]
  have hgx : g x = 0 := by
    have hg_x : g x = φ x - chord φ l u x - K * ((x - l) * (x - u)) := by
      rw [hgdef]
    rw [hg_x, hKmul]; ring
  have hgc : ContinuousOn g (Icc l u) := fun y hy =>
    (hgd y hy).continuousAt.continuousWithinAt
  -- Rolle on [l, x] and [x, u]
  obtain ⟨c₁, hc₁, hg'c₁⟩ :=
    exists_hasDerivAt_eq_zero hlx (hgc.mono (Icc_subset_Icc le_rfl hxu.le))
      (hgl.trans hgx.symm)
      (fun y hy => hgd y ⟨hy.1.le, hy.2.le.trans hxu.le⟩)
  obtain ⟨c₂, hc₂, hg'c₂⟩ :=
    exists_hasDerivAt_eq_zero hxu (hgc.mono (Icc_subset_Icc hlx.le le_rfl))
      (hgx.trans hgu.symm)
      (fun y hy => hgd y ⟨hlx.le.trans hy.1.le, hy.2.le⟩)
  -- second derivative of the auxiliary function
  have hg'd : ∀ y ∈ Icc l u, HasDerivAt g' (φ'' y - 2 * K) y := by
    intro y hy
    have hlin : HasDerivAt (fun z : ℝ => K * (2 * z - l - u)) (2 * K) y := by
      have h1 : HasDerivAt (fun z : ℝ => 2 * z) (2 * 1) y :=
        (hasDerivAt_id' y).const_mul 2
      have h2 := ((h1.sub_const l).sub_const u).const_mul K
      have he : K * (2 * 1) = 2 * K := by ring
      rwa [he] at h2
    exact ((hd2 y hy).sub_const ((φ u - φ l) / (u - l))).fun_sub hlin
  -- Rolle on [c₁, c₂] for the first derivative
  have hc₁c₂ : c₁ < c₂ := hc₁.2.trans hc₂.1
  have hsub : Icc c₁ c₂ ⊆ Icc l u := Icc_subset_Icc hc₁.1.le hc₂.2.le
  obtain ⟨ξ, hξ, hξ0⟩ :=
    exists_hasDerivAt_eq_zero hc₁c₂
      (fun y hy => (hg'd y (hsub hy)).continuousAt.continuousWithinAt)
      (hg'c₁.trans hg'c₂.symm)
      (fun y hy => hg'd y (hsub (Ioo_subset_Icc_self hy)))
  refine ⟨ξ, ⟨hc₁.1.trans hξ.1, hξ.2.trans hc₂.2⟩, ?_⟩
  have hKval : K = φ'' ξ / 2 := by linarith
  rw [hKmul, hKval]

/-- **Lemma 4, pointwise envelope in its proof (chord residual bound).**  If `|φ''| ≤ M₂` on
`[l, u]`, the chord residual is confined to `± M₂ (u − l)² / 8`. -/
theorem chord_residual_bound (φ φ' φ'' : ℝ → ℝ) (l u M₂ : ℝ) (hlu : l < u)
    (hd1 : ∀ y ∈ Icc l u, HasDerivAt φ (φ' y) y)
    (hd2 : ∀ y ∈ Icc l u, HasDerivAt φ' (φ'' y) y)
    (hM : ∀ y ∈ Icc l u, |φ'' y| ≤ M₂) :
    ∀ x ∈ Icc l u, |φ x - chord φ l u x| ≤ M₂ * (u - l) ^ 2 / 8 := by
  have hM₀ : 0 ≤ M₂ := (abs_nonneg _).trans (hM l ⟨le_rfl, hlu.le⟩)
  have hrhs : 0 ≤ M₂ * (u - l) ^ 2 / 8 :=
    div_nonneg (mul_nonneg hM₀ (sq_nonneg _)) (by norm_num)
  intro x hx
  rcases eq_or_lt_of_le hx.1 with rfl | hlx
  · rw [chord_left, sub_self, abs_zero]; exact hrhs
  rcases eq_or_lt_of_le hx.2 with rfl | hxu
  · rw [chord_right φ hlu, sub_self, abs_zero]; exact hrhs
  obtain ⟨ξ, hξ, heq⟩ := chord_residual_eq φ φ' φ'' l u hlu hd1 hd2 ⟨hlx, hxu⟩
  have hξM : |φ'' ξ| ≤ M₂ := hM ξ (Ioo_subset_Icc_self hξ)
  have habs : |(x - l) * (x - u)| = (x - l) * (u - x) := by
    rw [abs_mul, abs_of_pos (by linarith : (0 : ℝ) < x - l),
      abs_of_neg (by linarith : x - u < 0)]
    ring
  have hquad : (x - l) * (u - x) ≤ (u - l) ^ 2 / 4 := by
    nlinarith [sq_nonneg (l + u - 2 * x)]
  rw [heq]
  calc |φ'' ξ / 2 * ((x - l) * (x - u))|
      = |φ'' ξ| / 2 * ((x - l) * (u - x)) := by
        rw [abs_mul, abs_div, abs_two, habs]
    _ ≤ M₂ / 2 * ((u - l) ^ 2 / 4) :=
        mul_le_mul (by linarith) hquad
          (mul_nonneg (by linarith) (by linarith)) (by linarith)
    _ = M₂ * (u - l) ^ 2 / 8 := by ring

/-- **Lemma 4, weaker constant (chord gap is quadratic in the width).**  With the chord slope,
any two residual values over `[l, u]` differ by at most `M₂ (u − l)² / 4` —
in particular `max (φ − chord) − min (φ − chord) ≤ M₂ (u − l)² / 4`.  This
is the constant behind the quadratic law after Lemma 4 (splitting pays quadratically). -/
theorem chord_gap_bound (φ φ' φ'' : ℝ → ℝ) (l u M₂ : ℝ) (hlu : l < u)
    (hd1 : ∀ y ∈ Icc l u, HasDerivAt φ (φ' y) y)
    (hd2 : ∀ y ∈ Icc l u, HasDerivAt φ' (φ'' y) y)
    (hM : ∀ y ∈ Icc l u, |φ'' y| ≤ M₂) :
    ∀ x ∈ Icc l u, ∀ y ∈ Icc l u,
      (φ x - chord φ l u x) - (φ y - chord φ l u y) ≤ M₂ * (u - l) ^ 2 / 4 := by
  intro x hx y hy
  have h₁ := abs_le.1 (chord_residual_bound φ φ' φ'' l u M₂ hlu hd1 hd2 hM x hx)
  have h₂ := abs_le.1 (chord_residual_bound φ φ' φ'' l u M₂ hlu hd1 hd2 hM y hy)
  linarith [h₁.2, h₂.1]

end KanVerify
