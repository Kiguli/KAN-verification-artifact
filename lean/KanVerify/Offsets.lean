/-
Offsets and gap of the parallel relaxation (Section 5.3 of the paper).

For `φ` continuous on `[l, u]` and a slope `s`, the paper defines the
*residual* `φ(x) − s x`, the *offsets*

    o̲(s) = min_{x ∈ [l,u]} (φ(x) − s x),   ō(s) = max_{x ∈ [l,u]} (φ(x) − s x),

the *gap* `gap(s) = ō(s) − o̲(s)` and the *chord slope*
`s_c = (φ(u) − φ(l)) / (u − l)`.

Formal model.  `residual φ s x = φ x − s * x`; the offsets are the `sInf` and
`sSup` of the image `residual φ s '' Icc l u`.  For `φ` continuous on
`Icc l u` and `l ≤ u` this image is compact and nonempty, so the `sInf`/`sSup`
are attained (`exists_lowerOffset_eq`, `exists_upperOffset_eq`) and coincide
with the paper's `min`/`max`.  The lemmas below are the elementary facts
about these quantities shared by `ChordOptimal.lean` (Lemma 3 (iii)),
`SharpGap.lean` (Lemma 4) and `Hinge.lean` (Proposition 3); they also restate
Lemma 3 (i) and (ii) directly in terms of the offsets
(`parallel_offsets_sound`, `parallel_offsets_tight`, `gap_eq_zero_of_affine`).
-/
import Mathlib.Topology.Order.Compact
import Mathlib.Topology.MetricSpace.Pseudo.Lemmas
import Mathlib.Data.Real.Archimedean
import Mathlib.Topology.Algebra.Ring.Real

open Set

namespace KanVerify

/-- The residual `φ(x) − s x` of `φ` at slope `s`. -/
def residual (φ : ℝ → ℝ) (s x : ℝ) : ℝ := φ x - s * x

/-- The upper offset `ō(s) = max_{x ∈ [l,u]} (φ(x) − s x)` (as a `sSup`). -/
noncomputable def upperOffset (φ : ℝ → ℝ) (l u s : ℝ) : ℝ :=
  sSup (residual φ s '' Icc l u)

/-- The lower offset `o̲(s) = min_{x ∈ [l,u]} (φ(x) − s x)` (as a `sInf`). -/
noncomputable def lowerOffset (φ : ℝ → ℝ) (l u s : ℝ) : ℝ :=
  sInf (residual φ s '' Icc l u)

/-- The gap `gap(s) = ō(s) − o̲(s)` of the parallel relaxation at slope `s`. -/
noncomputable def gap (φ : ℝ → ℝ) (l u s : ℝ) : ℝ :=
  upperOffset φ l u s - lowerOffset φ l u s

/-- The chord slope `s_c = (φ(u) − φ(l)) / (u − l)`. -/
noncomputable def chordSlope (φ : ℝ → ℝ) (l u : ℝ) : ℝ := (φ u - φ l) / (u - l)

variable {φ : ℝ → ℝ} {l u s : ℝ}

theorem residual_continuousOn {S : Set ℝ} (hφ : ContinuousOn φ S) (s : ℝ) :
    ContinuousOn (residual φ s) S :=
  hφ.sub (continuousOn_const.mul continuousOn_id)

theorem residual_image_isCompact (hφ : ContinuousOn φ (Icc l u)) (s : ℝ) :
    IsCompact (residual φ s '' Icc l u) :=
  isCompact_Icc.image_of_continuousOn (residual_continuousOn hφ s)

theorem residual_image_nonempty (hlu : l ≤ u) (s : ℝ) :
    (residual φ s '' Icc l u).Nonempty :=
  (nonempty_Icc.2 hlu).image _

/-- The residual never exceeds the upper offset. -/
theorem le_upperOffset (hφ : ContinuousOn φ (Icc l u)) {x : ℝ} (hx : x ∈ Icc l u) :
    residual φ s x ≤ upperOffset φ l u s :=
  le_csSup (residual_image_isCompact hφ s).bddAbove (mem_image_of_mem _ hx)

/-- The residual never falls below the lower offset. -/
theorem lowerOffset_le (hφ : ContinuousOn φ (Icc l u)) {x : ℝ} (hx : x ∈ Icc l u) :
    lowerOffset φ l u s ≤ residual φ s x :=
  csInf_le (residual_image_isCompact hφ s).bddBelow (mem_image_of_mem _ hx)

/-- Any upper bound of the residual on `[l, u]` bounds the upper offset. -/
theorem upperOffset_le (hlu : l ≤ u) {b : ℝ} (h : ∀ x ∈ Icc l u, residual φ s x ≤ b) :
    upperOffset φ l u s ≤ b :=
  csSup_le (residual_image_nonempty hlu s) (by rintro _ ⟨x, hx, rfl⟩; exact h x hx)

/-- Any lower bound of the residual on `[l, u]` bounds the lower offset. -/
theorem le_lowerOffset (hlu : l ≤ u) {b : ℝ} (h : ∀ x ∈ Icc l u, b ≤ residual φ s x) :
    b ≤ lowerOffset φ l u s :=
  le_csInf (residual_image_nonempty hlu s) (by rintro _ ⟨x, hx, rfl⟩; exact h x hx)

/-- The upper offset is attained: the `sSup` is the paper's `max`. -/
theorem exists_upperOffset_eq (hφ : ContinuousOn φ (Icc l u)) (hlu : l ≤ u) (s : ℝ) :
    ∃ x ∈ Icc l u, residual φ s x = upperOffset φ l u s :=
  (residual_image_isCompact hφ s).sSup_mem (residual_image_nonempty hlu s)

/-- The lower offset is attained: the `sInf` is the paper's `min`. -/
theorem exists_lowerOffset_eq (hφ : ContinuousOn φ (Icc l u)) (hlu : l ≤ u) (s : ℝ) :
    ∃ x ∈ Icc l u, residual φ s x = lowerOffset φ l u s :=
  (residual_image_isCompact hφ s).sInf_mem (residual_image_nonempty hlu s)

theorem gap_nonneg (hφ : ContinuousOn φ (Icc l u)) (hlu : l ≤ u) (s : ℝ) :
    0 ≤ gap φ l u s := by
  have h₁ := le_upperOffset (s := s) hφ (left_mem_Icc.2 hlu)
  have h₂ := lowerOffset_le (s := s) hφ (left_mem_Icc.2 hlu)
  unfold gap; linarith

/-- The gap is the difference of the residual at a maximizer and at a minimizer. -/
theorem gap_eq_of_extrema (hφ : ContinuousOn φ (Icc l u)) (hlu : l ≤ u) (s : ℝ) :
    ∃ xmax ∈ Icc l u, ∃ xmin ∈ Icc l u,
      (∀ x ∈ Icc l u, residual φ s x ≤ residual φ s xmax) ∧
      (∀ x ∈ Icc l u, residual φ s xmin ≤ residual φ s x) ∧
      gap φ l u s = residual φ s xmax - residual φ s xmin := by
  obtain ⟨xmax, hmax, hmaxeq⟩ := exists_upperOffset_eq hφ hlu s
  obtain ⟨xmin, hmin, hmineq⟩ := exists_lowerOffset_eq hφ hlu s
  refine ⟨xmax, hmax, xmin, hmin, fun x hx => ?_, fun x hx => ?_, ?_⟩
  · rw [hmaxeq]; exact le_upperOffset hφ hx
  · rw [hmineq]; exact lowerOffset_le hφ hx
  · rw [gap, hmaxeq, hmineq]

/-- **Lemma 3 (i), first half, with the actual offsets.**  The tightest
parallel pair `s x + o̲(s) ≤ φ(x) ≤ s x + ō(s)` is sound on `[l, u]`. -/
theorem parallel_offsets_sound (hφ : ContinuousOn φ (Icc l u)) (s : ℝ) :
    ∀ x ∈ Icc l u, s * x + lowerOffset φ l u s ≤ φ x ∧ φ x ≤ s * x + upperOffset φ l u s := by
  intro x hx
  have h₁ := le_upperOffset (s := s) hφ hx
  have h₂ := lowerOffset_le (s := s) hφ hx
  unfold residual at h₁ h₂
  constructor <;> linarith

/-- **Lemma 3 (i), second half (tightness).**  Any sound parallel pair with
slope `s` has `o₁ ≤ o̲(s)` and `ō(s) ≤ o₂`. -/
theorem parallel_offsets_tight (hlu : l ≤ u) {o₁ o₂ : ℝ}
    (h : ∀ x ∈ Icc l u, s * x + o₁ ≤ φ x ∧ φ x ≤ s * x + o₂) :
    o₁ ≤ lowerOffset φ l u s ∧ upperOffset φ l u s ≤ o₂ :=
  ⟨le_lowerOffset hlu fun x hx => by have := (h x hx).1; unfold residual; linarith,
   upperOffset_le hlu fun x hx => by have := (h x hx).2; unfold residual; linarith⟩

/-- **Lemma 3 (ii), with the actual gap.**  If `φ` is affine with slope `s` on
`[l, u]`, then `gap(s) = 0`. -/
theorem gap_eq_zero_of_affine (hlu : l ≤ u) {c : ℝ} (h : ∀ x ∈ Icc l u, φ x = s * x + c) :
    gap φ l u s = 0 := by
  have himg : residual φ s '' Icc l u = {c} := by
    ext y
    constructor
    · rintro ⟨x, hx, rfl⟩
      simp [residual, h x hx]
    · intro hy
      rw [mem_singleton_iff] at hy
      subst hy
      exact ⟨l, left_mem_Icc.2 hlu, by simp [residual, h l (left_mem_Icc.2 hlu)]⟩
  unfold gap upperOffset lowerOffset
  rw [himg, csSup_singleton, csInf_singleton, sub_self]

/-! ### Negation: reduces the concave case to the convex one -/

theorem residual_neg (φ : ℝ → ℝ) (s x : ℝ) :
    residual (-φ) (-s) x = -residual φ s x := by
  simp only [residual, Pi.neg_apply]; ring

theorem residual_neg_image (φ : ℝ → ℝ) (l u s : ℝ) :
    residual (-φ) (-s) '' Icc l u = -(residual φ s '' Icc l u) := by
  rw [← Set.image_neg_eq_neg, ← Set.image_comp]
  exact Set.image_congr fun x _ => by simp [residual_neg]

theorem upperOffset_neg (φ : ℝ → ℝ) (l u s : ℝ) :
    upperOffset (-φ) l u (-s) = -lowerOffset φ l u s := by
  unfold upperOffset lowerOffset
  rw [residual_neg_image, Real.sSup_neg]

theorem lowerOffset_neg (φ : ℝ → ℝ) (l u s : ℝ) :
    lowerOffset (-φ) l u (-s) = -upperOffset φ l u s := by
  unfold upperOffset lowerOffset
  rw [residual_neg_image, Real.sInf_neg]

/-- The gap of `−φ` at slope `−s` is the gap of `φ` at slope `s`. -/
theorem gap_neg (φ : ℝ → ℝ) (l u s : ℝ) : gap (-φ) l u (-s) = gap φ l u s := by
  unfold gap
  rw [upperOffset_neg, lowerOffset_neg]; ring

theorem chordSlope_neg (φ : ℝ → ℝ) (l u : ℝ) : chordSlope (-φ) l u = -chordSlope φ l u := by
  unfold chordSlope
  simp only [Pi.neg_apply]; ring

/-- The chord slope times the width is the increment of `φ`. -/
theorem chordSlope_mul_sub (φ : ℝ → ℝ) {l u : ℝ} (hlu : l < u) :
    chordSlope φ l u * (u - l) = φ u - φ l := by
  unfold chordSlope
  exact div_mul_cancel₀ _ (sub_ne_zero.2 hlu.ne')

/-- At the chord slope the residual takes the same value at both endpoints. -/
theorem residual_chordSlope_right (φ : ℝ → ℝ) {l u : ℝ} (hlu : l < u) :
    residual φ (chordSlope φ l u) u = residual φ (chordSlope φ l u) l := by
  have := chordSlope_mul_sub φ hlu
  unfold residual; linarith

end KanVerify
