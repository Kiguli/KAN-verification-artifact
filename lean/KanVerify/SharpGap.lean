/-
The quadratic relaxation gap with the sharp constant — Lemma 4 of the paper
("Quadratic relaxation gap"):

  Let `φ` be continuously differentiable on `[l, u]`, with an absolutely
  continuous derivative and `|φ''| ≤ M₂` almost everywhere on `[l, u]`, and let
  `u − l ≤ h`.  Then `gap(s_c) ≤ M₂ h² / 8`, with equality for
  `φ(x) = M₂ x² / 2` on `[l, u] = [−h/2, h/2]`.

Formal model of the hypothesis.  The paper's regularity hypothesis is modelled
as

  * `φ` is differentiable on `[l, u]` with derivative `φ'`
    (`HasDerivWithinAt φ (φ' y) (Icc l u) y` for every `y ∈ Icc l u`; one-sided
    at the endpoints), and
  * `φ'` is `M₂`-Lipschitz on `[l, u]` (`LipBoundOn φ' M₂ (Icc l u)`, i.e.
    `|φ' x − φ' y| ≤ M₂ |x − y|` for `x, y ∈ [l, u]`).

Why this is equivalent to the paper's hypothesis.  A function `g` on a compact
interval is absolutely continuous with `|g'| ≤ M` almost everywhere iff it is
`M`-Lipschitz: (⇒) by the fundamental theorem of calculus for absolutely
continuous functions, `|g(y) − g(x)| = |∫ₓʸ g'| ≤ M |y − x|`; (⇐) a Lipschitz
function is absolutely continuous, is differentiable almost everywhere
(Lebesgue/Rademacher), and wherever its derivative exists it is bounded by the
Lipschitz constant.  Applied to `g = φ'`, "absolutely continuous derivative
with `|φ''| ≤ M₂` a.e." is "`φ'` is `M₂`-Lipschitz"; and a differentiable
function with a Lipschitz (hence continuous) derivative is continuously
differentiable, so the `C¹` part of the paper's hypothesis is implied as well.
Mathlib has no theory of absolutely continuous functions, so the equivalence
is not formalized; the two elementary halves that are available are recorded:
`abs_deriv_le_of_lipBoundOn` (a Lipschitz `φ'` has `|φ''| ≤ M₂` wherever `φ''`
exists) and `lipBoundOn_of_hasDerivWithinAt_abs_le` (a derivative bound
`|φ''| ≤ M₂` everywhere on `[l, u]` makes `φ'` `M₂`-Lipschitz, by the mean
value theorem), which also shows that the `C²` hypotheses of
`KanVerify.ChordGap` imply the present ones (`gap_chordSlope_le_of_C2`).

Formal model of the conclusion.  `gap φ l u (chordSlope φ l u)` is the gap of
`KanVerify.Offsets` (`sSup − sInf` of the residual `φ x − s_c x` over `Icc l u`,
the paper's `max − min`); `chordSlope φ l u = (φ u − φ l)/(u − l)`; the width
hypothesis is `u − l ≤ h`.  The main theorem is `sharp_gap_bound`; the
equality case is `sharp_gap_eq` (and `sharp_gap_example_hyp` checks that the
extremal function satisfies the hypotheses with the same `M₂`).

Proof (the paper's).  With `e = φ − chord` one has `e(l) = e(u) = 0`, `e'` is
`M₂`-Lipschitz and `gap(s_c) = max e − min e`.
*Pointwise bound* (`abs_le_of_vanish_lipDeriv`): for `x ∈ (l, u)` put
`κ = e(x)/((x−l)(x−u))` and `ζ(y) = e(y) − κ(y−l)(y−u)`; `ζ` vanishes at
`l, x, u`, so by Rolle `ζ'(η₁) = ζ'(η₂) = 0` with `η₁ < x < η₂`, whence
`2κ(η₂ − η₁) = e'(η₂) − e'(η₁)` and, by the Lipschitz bound, `|κ| ≤ M₂/2`;
thus `|e(x)| ≤ (M₂/2)(x−l)(u−x) ≤ M₂(u−l)²/8`.  (The paper writes this step as
`∫_{η₁}^{η₂} (φ'' − 2κ) = 0`; under the Lipschitz formulation it is the
Lipschitz inequality itself.)
*Gap bound* (`gap_chordSlope_le_lip`): `min e ≤ 0 ≤ max e`; if one of them is
`0` the gap is `max |e|`; otherwise `e` has a zero `x⁰` strictly between a
maximizer and a minimizer, `e` vanishes at both ends of `[l, x⁰]` and
`[x⁰, u]`, the pointwise bound on each gives
`gap ≤ M₂(d₁² + d₂²)/8 ≤ M₂(d₁ + d₂)²/8 = M₂(u−l)²/8 ≤ M₂h²/8`.
-/
import KanVerify.Offsets
import KanVerify.ChordGap
import KanVerify.Sampling
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Analysis.Calculus.Deriv.Pow

open Set

namespace KanVerify

/-- A Lipschitz bound restricts to subsets. -/
theorem lipBoundOn_mono {g : ℝ → ℝ} {M : ℝ} {S T : Set ℝ} (h : LipBoundOn g M T) (hST : S ⊆ T) :
    LipBoundOn g M S :=
  fun _ hx _ hy => h (hST hx) (hST hy)

/-- A Lipschitz constant on a nondegenerate interval is nonnegative. -/
theorem lipBoundOn_nonneg {g : ℝ → ℝ} {M a b : ℝ} (hab : a < b)
    (h : LipBoundOn g M (Icc a b)) : 0 ≤ M := by
  have h1 := h (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le)
  have hpos : 0 < |a - b| := abs_pos.2 (sub_ne_zero.2 hab.ne)
  exact nonneg_of_mul_nonneg_left ((abs_nonneg _).trans h1) hpos

/-! ### The two available halves of the hypothesis equivalence -/

/-- If `g` is `M`-Lipschitz on `[l, u]`, then at every interior point where `g`
has a derivative, that derivative is bounded by `M` in absolute value.  (For
`g = φ'` this is the "`|φ''| ≤ M₂` wherever `φ''` exists" direction.) -/
theorem abs_deriv_le_of_lipBoundOn {g : ℝ → ℝ} {l u M : ℝ} (hM : 0 ≤ M)
    (hlip : LipBoundOn g M (Icc l u)) {y : ℝ} (hy : y ∈ Ioo l u) {d : ℝ}
    (hd : HasDerivAt g d y) : |d| ≤ M := by
  have hev : ∀ᶠ x in nhds y, ‖g x - g y‖ ≤ M * ‖x - y‖ := by
    filter_upwards [Icc_mem_nhds hy.1 hy.2] with x hx
    simpa only [Real.norm_eq_abs] using hlip hx (Ioo_subset_Icc_self hy)
  simpa only [Real.norm_eq_abs] using hd.le_of_lip' hM hev

/-- **Mean value theorem.**  If `g` is differentiable on `[l, u]` with
`|g'| ≤ M` there, then `g` is `M`-Lipschitz on `[l, u]`.  (For `g = φ'` this
is the "`|φ''| ≤ M₂` everywhere ⟹ `φ'` is `M₂`-Lipschitz" direction, which
in particular covers the `C²` hypotheses of `KanVerify.ChordGap`.) -/
theorem lipBoundOn_of_hasDerivWithinAt_abs_le (g g' : ℝ → ℝ) (l u M : ℝ)
    (hd : ∀ y ∈ Icc l u, HasDerivWithinAt g (g' y) (Icc l u) y)
    (hM : ∀ y ∈ Icc l u, |g' y| ≤ M) : LipBoundOn g M (Icc l u) := by
  intro x hx y hy
  have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hd
    (fun z hz => by rw [Real.norm_eq_abs]; exact hM z hz) (convex_Icc l u) hy hx
  simpa only [Real.norm_eq_abs] using this

/-! ### Pointwise bound for a function vanishing at both endpoints -/

/-- **Pointwise bound (the paper's proof of Lemma 4, first step).**  If `g` is
differentiable on `[a, b]`, `a < b`, with `M`-Lipschitz derivative, and
`g a = g b = 0`, then `|g x| ≤ M (b − a)² / 8` on `[a, b]`.  Proof: two
applications of Rolle's theorem to `ζ(y) = g(y) − κ (y − a)(y − b)`, where
`κ = g(x)/((x − a)(x − b))`, give `η₁ < x < η₂` with `ζ'(η₁) = ζ'(η₂) = 0`, so
`2 κ (η₂ − η₁) = g'(η₂) − g'(η₁)`, and the Lipschitz bound yields
`|κ| ≤ M/2`. -/
theorem abs_le_of_vanish_lipDeriv (g g' : ℝ → ℝ) (a b M : ℝ) (hab : a < b)
    (hd : ∀ y ∈ Icc a b, HasDerivWithinAt g (g' y) (Icc a b) y)
    (hlip : LipBoundOn g' M (Icc a b)) (ha : g a = 0) (hb : g b = 0) :
    ∀ x ∈ Icc a b, |g x| ≤ M * (b - a) ^ 2 / 8 := by
  have hM : 0 ≤ M := lipBoundOn_nonneg hab hlip
  have hrhs : 0 ≤ M * (b - a) ^ 2 / 8 := by positivity
  intro x hx
  rcases eq_or_lt_of_le hx.1 with rfl | hax
  · rw [ha, abs_zero]; exact hrhs
  rcases eq_or_lt_of_le hx.2 with rfl | hxb
  · rw [hb, abs_zero]; exact hrhs
  -- `x` is interior
  have hxa0 : x - a ≠ 0 := sub_ne_zero.2 hax.ne'
  have hxb0 : x - b ≠ 0 := sub_ne_zero.2 hxb.ne
  set K : ℝ := g x / ((x - a) * (x - b)) with hKdef
  have hKmul : g x = K * ((x - a) * (x - b)) := by
    rw [hKdef, div_mul_cancel₀ _ (mul_ne_zero hxa0 hxb0)]
  set ζ : ℝ → ℝ := fun y => g y - K * ((y - a) * (y - b)) with hζdef
  set ζ' : ℝ → ℝ := fun y => g' y - K * (2 * y - a - b) with hζ'def
  -- derivative of the auxiliary function at interior points
  have hζd : ∀ y ∈ Ioo a b, HasDerivAt ζ (ζ' y) y := by
    intro y hy
    have hg : HasDerivAt g (g' y) y :=
      (hd y (Ioo_subset_Icc_self hy)).hasDerivAt (Icc_mem_nhds hy.1 hy.2)
    have hq : HasDerivAt (fun z : ℝ => K * ((z - a) * (z - b))) (K * (2 * y - a - b)) y := by
      have h1 : HasDerivAt (fun z : ℝ => (z - a) * (z - b))
          (1 * (y - b) + (y - a) * 1) y :=
        ((hasDerivAt_id' y).sub_const a).fun_mul ((hasDerivAt_id' y).sub_const b)
      have h2 := h1.const_mul K
      have he : K * (1 * (y - b) + (y - a) * 1) = K * (2 * y - a - b) := by ring
      rwa [he] at h2
    exact hg.fun_sub hq
  -- continuity of the auxiliary function on the closed interval
  have hζc : ContinuousOn ζ (Icc a b) := by
    have hgc : ContinuousOn g (Icc a b) := fun y hy => (hd y hy).continuousWithinAt
    have hqc : Continuous fun y : ℝ => K * ((y - a) * (y - b)) := by fun_prop
    exact hgc.sub hqc.continuousOn
  -- the auxiliary function vanishes at `a`, `x`, `b`
  have hζa : ζ a = 0 := by simp [hζdef, ha]
  have hζb : ζ b = 0 := by simp [hζdef, hb]
  have hζx : ζ x = 0 := by
    show g x - K * ((x - a) * (x - b)) = 0
    rw [hKmul]; ring
  -- Rolle on `[a, x]` and on `[x, b]`
  obtain ⟨η₁, hη₁, hζ'η₁⟩ :=
    exists_hasDerivAt_eq_zero hax (hζc.mono (Icc_subset_Icc le_rfl hxb.le))
      (hζa.trans hζx.symm) (fun y hy => hζd y ⟨hy.1, hy.2.trans hxb⟩)
  obtain ⟨η₂, hη₂, hζ'η₂⟩ :=
    exists_hasDerivAt_eq_zero hxb (hζc.mono (Icc_subset_Icc hax.le le_rfl))
      (hζx.trans hζb.symm) (fun y hy => hζd y ⟨hax.trans hy.1, hy.2⟩)
  have hη₁I : η₁ ∈ Icc a b := ⟨hη₁.1.le, (hη₁.2.trans hxb).le⟩
  have hη₂I : η₂ ∈ Icc a b := ⟨(hax.trans hη₂.1).le, hη₂.2.le⟩
  have hη : η₁ < η₂ := hη₁.2.trans hη₂.1
  -- the Lipschitz bound on `g'` between `η₁` and `η₂` controls `K`
  have hlipη : |g' η₂ - g' η₁| ≤ M * |η₂ - η₁| := hlip hη₂I hη₁I
  have hdiff : g' η₂ - g' η₁ = 2 * K * (η₂ - η₁) := by
    have e1 : g' η₁ - K * (2 * η₁ - a - b) = 0 := hζ'η₁
    have e2 : g' η₂ - K * (2 * η₂ - a - b) = 0 := hζ'η₂
    linear_combination e2 - e1
  rw [hdiff, abs_mul, abs_of_pos (sub_pos.2 hη), abs_mul, abs_two] at hlipη
  have hK : 2 * |K| ≤ M := le_of_mul_le_mul_right hlipη (sub_pos.2 hη)
  -- conclude
  have habs : |(x - a) * (x - b)| = (x - a) * (b - x) := by
    rw [abs_mul, abs_of_pos (by linarith : (0 : ℝ) < x - a),
      abs_of_neg (by linarith : x - b < 0)]
    ring
  have hquad : (x - a) * (b - x) ≤ (b - a) ^ 2 / 4 := by
    nlinarith [sq_nonneg (a + b - 2 * x)]
  rw [hKmul, abs_mul, habs]
  calc |K| * ((x - a) * (b - x)) ≤ M / 2 * ((b - a) ^ 2 / 4) :=
        mul_le_mul (by linarith) hquad (mul_nonneg (by linarith) (by linarith)) (by linarith)
    _ = M * (b - a) ^ 2 / 8 := by ring

/-- **Chord residual bound under the Lipschitz-derivative hypothesis.**  If `φ` is
differentiable on `[l, u]` with `M₂`-Lipschitz derivative, the chord residual
`φ − chord` is confined to `± M₂ (u − l)² / 8` on `[l, u]`. -/
theorem chord_residual_abs_le_lip (φ φ' : ℝ → ℝ) (l u M₂ : ℝ) (hlu : l < u)
    (hd : ∀ y ∈ Icc l u, HasDerivWithinAt φ (φ' y) (Icc l u) y)
    (hlip : LipBoundOn φ' M₂ (Icc l u)) :
    ∀ x ∈ Icc l u, |φ x - chord φ l u x| ≤ M₂ * (u - l) ^ 2 / 8 := by
  apply abs_le_of_vanish_lipDeriv (fun y => φ y - chord φ l u y)
    (fun y => φ' y - (φ u - φ l) / (u - l)) l u M₂ hlu
  · intro y hy
    exact (hd y hy).sub (chord_hasDerivAt φ l u y).hasDerivWithinAt
  · intro x hx y hy
    have := hlip hx hy
    simpa only [sub_sub_sub_cancel_right] using this
  · simp [chord_left]
  · simp [chord_right φ hlu]

/-- **Lemma 4, gap bound in terms of the width `u − l`.**  If `φ` is
differentiable on `[l, u]`, `l < u`, with `M₂`-Lipschitz derivative, then
`gap(s_c) ≤ M₂ (u − l)² / 8`.  This is the zero-crossing decomposition of the
paper's proof. -/
theorem gap_chordSlope_le_lip (φ φ' : ℝ → ℝ) (l u M₂ : ℝ) (hlu : l < u)
    (hd : ∀ y ∈ Icc l u, HasDerivWithinAt φ (φ' y) (Icc l u) y)
    (hlip : LipBoundOn φ' M₂ (Icc l u)) :
    gap φ l u (chordSlope φ l u) ≤ M₂ * (u - l) ^ 2 / 8 := by
  have hM : 0 ≤ M₂ := lipBoundOn_nonneg hlu hlip
  set sc := chordSlope φ l u with hsc
  set e : ℝ → ℝ := fun y => φ y - chord φ l u y with hedef
  set e' : ℝ → ℝ := fun y => φ' y - sc with he'def
  have hed : ∀ y ∈ Icc l u, HasDerivWithinAt e (e' y) (Icc l u) y := fun y hy =>
    (hd y hy).sub (chord_hasDerivAt φ l u y).hasDerivWithinAt
  have helip : LipBoundOn e' M₂ (Icc l u) := by
    intro x hx y hy
    have := hlip hx hy
    simpa only [he'def, sub_sub_sub_cancel_right] using this
  have hel : e l = 0 := by simp [hedef, chord_left]
  have heu : e u = 0 := by simp [hedef, chord_right φ hlu]
  have hφc : ContinuousOn φ (Icc l u) := fun y hy => (hd y hy).continuousWithinAt
  have hec : ContinuousOn e (Icc l u) := fun y hy => (hed y hy).continuousWithinAt
  -- the residual at the chord slope and `e` differ by a constant
  have hres : ∀ x, residual φ sc x = e x + (φ l - sc * l) := by
    intro x
    simp only [residual, hedef, chord, hsc, chordSlope]
    ring
  obtain ⟨xp, hxp, xm, hxm, hmax, hmin, hgap⟩ := gap_eq_of_extrema hφc hlu.le sc
  rw [hgap, hres xp, hres xm]
  have hmax' : ∀ x ∈ Icc l u, e x ≤ e xp := fun x hx => by
    have := hmax x hx; rw [hres, hres] at this; linarith
  have hmin' : ∀ x ∈ Icc l u, e xm ≤ e x := fun x hx => by
    have := hmin x hx; rw [hres, hres] at this; linarith
  have hl : l ∈ Icc l u := left_mem_Icc.2 hlu.le
  have hp0 : 0 ≤ e xp := hel ▸ hmax' l hl
  have hm0 : e xm ≤ 0 := hel ▸ hmin' l hl
  have hbound := abs_le_of_vanish_lipDeriv e e' l u M₂ hlu hed helip hel heu
  -- case: the maximum is `0`
  rcases eq_or_lt_of_le hp0 with hp | hp
  · have := hbound xm hxm
    rw [abs_of_nonpos hm0] at this
    linarith
  -- case: the minimum is `0`
  rcases eq_or_lt_of_le hm0 with hm | hm
  · have := hbound xp hxp
    rw [abs_of_nonneg hp0] at this
    linarith
  -- case: `e xm < 0 < e xp`; a zero `x0` lies strictly between `xm` and `xp`
  rcases lt_trichotomy xm xp with hlt | heq | hgt
  · obtain ⟨x0, hx0, hx0e⟩ :=
      intermediate_value_Ioo hlt.le (hec.mono (Icc_subset_Icc hxm.1 hxp.2)) ⟨hm, hp⟩
    have hlx0 : l < x0 := hxm.1.trans_lt hx0.1
    have hx0u : x0 < u := hx0.2.trans_le hxp.2
    have h1 := abs_le_of_vanish_lipDeriv e e' l x0 M₂ hlx0
      (fun y hy => (hed y ⟨hy.1, hy.2.trans hx0u.le⟩).mono (Icc_subset_Icc le_rfl hx0u.le))
      (lipBoundOn_mono helip (Icc_subset_Icc le_rfl hx0u.le)) hel hx0e xm ⟨hxm.1, hx0.1.le⟩
    have h2 := abs_le_of_vanish_lipDeriv e e' x0 u M₂ hx0u
      (fun y hy => (hed y ⟨hlx0.le.trans hy.1, hy.2⟩).mono (Icc_subset_Icc hlx0.le le_rfl))
      (lipBoundOn_mono helip (Icc_subset_Icc hlx0.le le_rfl)) hx0e heu xp ⟨hx0.2.le, hxp.2⟩
    rw [abs_of_nonpos hm0] at h1
    rw [abs_of_nonneg hp0] at h2
    have hd1d2 : 0 ≤ (x0 - l) * (u - x0) :=
      mul_nonneg (sub_nonneg.2 hlx0.le) (sub_nonneg.2 hx0u.le)
    have hsq : M₂ * ((x0 - l) ^ 2 + (u - x0) ^ 2) ≤ M₂ * (u - l) ^ 2 :=
      mul_le_mul_of_nonneg_left (by nlinarith [hd1d2]) hM
    linarith
  · rw [heq] at hm; linarith
  · obtain ⟨x0, hx0, hx0e⟩ :=
      intermediate_value_Ioo' hgt.le (hec.mono (Icc_subset_Icc hxp.1 hxm.2)) ⟨hm, hp⟩
    have hlx0 : l < x0 := hxp.1.trans_lt hx0.1
    have hx0u : x0 < u := hx0.2.trans_le hxm.2
    have h1 := abs_le_of_vanish_lipDeriv e e' l x0 M₂ hlx0
      (fun y hy => (hed y ⟨hy.1, hy.2.trans hx0u.le⟩).mono (Icc_subset_Icc le_rfl hx0u.le))
      (lipBoundOn_mono helip (Icc_subset_Icc le_rfl hx0u.le)) hel hx0e xp ⟨hxp.1, hx0.1.le⟩
    have h2 := abs_le_of_vanish_lipDeriv e e' x0 u M₂ hx0u
      (fun y hy => (hed y ⟨hlx0.le.trans hy.1, hy.2⟩).mono (Icc_subset_Icc hlx0.le le_rfl))
      (lipBoundOn_mono helip (Icc_subset_Icc hlx0.le le_rfl)) hx0e heu xm ⟨hx0.2.le, hxm.2⟩
    rw [abs_of_nonneg hp0] at h1
    rw [abs_of_nonpos hm0] at h2
    have hd1d2 : 0 ≤ (x0 - l) * (u - x0) :=
      mul_nonneg (sub_nonneg.2 hlx0.le) (sub_nonneg.2 hx0u.le)
    have hsq : M₂ * ((x0 - l) ^ 2 + (u - x0) ^ 2) ≤ M₂ * (u - l) ^ 2 :=
      mul_le_mul_of_nonneg_left (by nlinarith [hd1d2]) hM
    linarith

/-- **Lemma 4 (quadratic relaxation gap, sharp constant).**  Let `φ` be
differentiable on `[l, u]`, `l < u`, with an `M₂`-Lipschitz derivative `φ'`
(the formal model of "continuously differentiable with absolutely continuous
derivative and `|φ''| ≤ M₂` a.e.", see the module docstring), and let
`u − l ≤ h`.  Then the gap of the parallel relaxation at the chord slope
satisfies `gap(s_c) ≤ M₂ h² / 8`. -/
theorem sharp_gap_bound (φ φ' : ℝ → ℝ) (l u M₂ h : ℝ) (hlu : l < u) (hh : u - l ≤ h)
    (hd : ∀ y ∈ Icc l u, HasDerivWithinAt φ (φ' y) (Icc l u) y)
    (hlip : LipBoundOn φ' M₂ (Icc l u)) :
    gap φ l u (chordSlope φ l u) ≤ M₂ * h ^ 2 / 8 := by
  have h1 := gap_chordSlope_le_lip φ φ' l u M₂ hlu hd hlip
  have hM : 0 ≤ M₂ := lipBoundOn_nonneg hlu hlip
  have h2 : M₂ * (u - l) ^ 2 ≤ M₂ * h ^ 2 :=
    mul_le_mul_of_nonneg_left
      (by nlinarith [mul_nonneg (sub_nonneg.2 hh) (by linarith [hlu] : (0 : ℝ) ≤ h + (u - l))])
      hM
  linarith

/-- **Lemma 4, equality case.**  For `φ(x) = M₂ x² / 2` on `[−h/2, h/2]` the
chord slope is `0`, the residual is `φ` itself with minimum `0` and maximum
`M₂ h² / 8`, so `gap(s_c) = M₂ h² / 8`. -/
theorem sharp_gap_eq (M₂ h : ℝ) (hM : 0 ≤ M₂) (hh : 0 < h) :
    gap (fun x => M₂ * x ^ 2 / 2) (-(h / 2)) (h / 2)
        (chordSlope (fun x => M₂ * x ^ 2 / 2) (-(h / 2)) (h / 2)) = M₂ * h ^ 2 / 8 := by
  have hsc : chordSlope (fun x => M₂ * x ^ 2 / 2) (-(h / 2)) (h / 2) = 0 := by
    simp only [chordSlope, neg_sq, sub_self, zero_div]
  rw [hsc]
  have hres : residual (fun x => M₂ * x ^ 2 / 2) 0 = fun x => M₂ * x ^ 2 / 2 := by
    funext x; simp [residual]
  have hup : upperOffset (fun x => M₂ * x ^ 2 / 2) (-(h / 2)) (h / 2) 0 = M₂ * h ^ 2 / 8 := by
    unfold upperOffset
    rw [hres]
    apply IsGreatest.csSup_eq
    refine ⟨⟨h / 2, right_mem_Icc.2 (by linarith), ?_⟩, ?_⟩
    · show M₂ * (h / 2) ^ 2 / 2 = M₂ * h ^ 2 / 8
      ring
    · rintro _ ⟨x, hx, rfl⟩
      show M₂ * x ^ 2 / 2 ≤ M₂ * h ^ 2 / 8
      nlinarith [mul_nonneg hM (mul_nonneg (sub_nonneg.2 hx.2)
        (by linarith [hx.1] : (0 : ℝ) ≤ x + h / 2))]
  have hlow : lowerOffset (fun x => M₂ * x ^ 2 / 2) (-(h / 2)) (h / 2) 0 = 0 := by
    unfold lowerOffset
    rw [hres]
    apply IsLeast.csInf_eq
    refine ⟨⟨0, ⟨by linarith, by linarith⟩, ?_⟩, ?_⟩
    · show M₂ * (0 : ℝ) ^ 2 / 2 = 0
      ring
    · rintro _ ⟨x, _, rfl⟩
      show 0 ≤ M₂ * x ^ 2 / 2
      positivity
  unfold gap
  rw [hup, hlow, sub_zero]

/-- The extremal function `φ(x) = M₂ x² / 2` satisfies the hypotheses of
`sharp_gap_bound` on `[−h/2, h/2]` with the same constant `M₂`: its derivative
is `M₂ x`, which is `M₂`-Lipschitz.  Together with `sharp_gap_eq` this shows
that the constant `M₂ h² / 8` is attained. -/
theorem sharp_gap_example_hyp (M₂ h : ℝ) (hM : 0 ≤ M₂) :
    (∀ y ∈ Icc (-(h / 2)) (h / 2),
        HasDerivWithinAt (fun x => M₂ * x ^ 2 / 2) (M₂ * y) (Icc (-(h / 2)) (h / 2)) y) ∧
      LipBoundOn (fun y => M₂ * y) M₂ (Icc (-(h / 2)) (h / 2)) := by
  constructor
  · intro y _
    have h1 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * y) y := by
      simpa using hasDerivAt_pow 2 y
    have h2 : HasDerivAt (fun x : ℝ => M₂ * x ^ 2 / 2) (M₂ * (2 * y) / 2) y :=
      (h1.const_mul M₂).div_const 2
    have he : M₂ * (2 * y) / 2 = M₂ * y := by ring
    rw [he] at h2
    exact h2.hasDerivWithinAt
  · intro x _ y _
    rw [← mul_sub, abs_mul, abs_of_nonneg hM]

/-- **Corollary: the `C²` hypotheses of `KanVerify.ChordGap` give the sharp
constant.**  If `φ` is twice differentiable on `[l, u]` with `|φ''| ≤ M₂`
there, then `gap(s_c) ≤ M₂ (u − l)² / 8`, improving `chord_gap_bound`'s
`M₂ (u − l)² / 4`. -/
theorem gap_chordSlope_le_of_C2 (φ φ' φ'' : ℝ → ℝ) (l u M₂ : ℝ) (hlu : l < u)
    (hd1 : ∀ y ∈ Icc l u, HasDerivAt φ (φ' y) y)
    (hd2 : ∀ y ∈ Icc l u, HasDerivAt φ' (φ'' y) y)
    (hM : ∀ y ∈ Icc l u, |φ'' y| ≤ M₂) :
    gap φ l u (chordSlope φ l u) ≤ M₂ * (u - l) ^ 2 / 8 :=
  gap_chordSlope_le_lip φ φ' l u M₂ hlu (fun y hy => (hd1 y hy).hasDerivWithinAt)
    (lipBoundOn_of_hasDerivWithinAt_abs_le φ' φ'' l u M₂
      (fun y hy => (hd2 y hy).hasDerivWithinAt) hM)

#print axioms sharp_gap_bound
#print axioms sharp_gap_eq
#print axioms sharp_gap_example_hyp
#print axioms gap_chordSlope_le_of_C2

end KanVerify
