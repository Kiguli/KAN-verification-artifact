/-
Optimality of the chord slope for convex or concave edges — Lemma 3 (iii) of
the paper ("Tightest parallel bounds"):

  if `φ` is continuous and convex or concave on `[l, u]`, `l < u`, then
  `gap(s_c) = min_{s ∈ ℝ} gap(s)`,

where `gap(s) = ō(s) − o̲(s)` is the gap of the parallel relaxation at slope `s`
and `s_c = (φ(u) − φ(l)) / (u − l)` is the chord slope (`KanVerify.Offsets`).

Formal model.  `gap φ l u s` is `sSup − sInf` of the residual `φ x − s x` over
`Icc l u`, which for continuous `φ` are the paper's `max` and `min`
(`KanVerify.Offsets`).  Convexity/concavity on `[l, u]` is Mathlib's
`ConvexOn ℝ (Icc l u) φ` / `ConcaveOn ℝ (Icc l u) φ`.  The conclusion
`chordSlope_optimal` is stated as: `gap(s_c) ≤ gap(s)` for every real `s`,
together with `gap(s_c) = ⨅ s, gap(s)` (the minimum over `ℝ` is attained at
`s_c`).

Proof.  Instead of the paper's appeal to the Chebyshev equioscillation
theorem we give a direct argument.  Let `e = φ − s_c·id` be the chord
residual.  Convexity gives `e(x) ≤ e(l) = e(u)` on `[l, u]`, so
`ō(s_c) = e(l)`.  For any slope `s`, the residual at `s` is
`e(x) + (s_c − s) x`; if `s_c ≥ s` compare the points `u` and `x`, otherwise
`l` and `x`: in both cases `gap(s) ≥ e(l) − e(x)` for every `x ∈ [l, u]`,
hence `gap(s) ≥ e(l) − o̲(s_c) = gap(s_c)`.  The concave case follows by
applying the convex case to `−φ` (`gap_neg`, `chordSlope_neg`).
-/
import KanVerify.Offsets
import Mathlib.Analysis.Convex.Function

open Set

namespace KanVerify

variable {φ : ℝ → ℝ} {l u : ℝ}

/-- For convex `φ`, the chord residual `φ x − s_c x` is largest at the endpoints:
`e(x) ≤ e(l)` for all `x ∈ [l, u]` (and `e(u) = e(l)`). -/
theorem residual_chordSlope_le_left_of_convexOn (hlu : l < u)
    (hconv : ConvexOn ℝ (Icc l u) φ) :
    ∀ x ∈ Icc l u, residual φ (chordSlope φ l u) x ≤ residual φ (chordSlope φ l u) l := by
  intro x hx
  have hul : 0 < u - l := sub_pos.2 hlu
  set a : ℝ := (u - x) / (u - l) with ha_def
  set b : ℝ := (x - l) / (u - l) with hb_def
  have ha : 0 ≤ a := div_nonneg (by linarith [hx.2]) hul.le
  have hb : 0 ≤ b := div_nonneg (by linarith [hx.1]) hul.le
  have hab : a + b = 1 := by
    rw [ha_def, hb_def, ← add_div, div_eq_one_iff_eq hul.ne']; ring
  have hx' : a * l + b * u = x := by
    rw [ha_def, hb_def]; field_simp; ring
  have hφ := hconv.2 (left_mem_Icc.2 hlu.le) (right_mem_Icc.2 hlu.le) ha hb hab
  simp only [smul_eq_mul] at hφ
  rw [hx'] at hφ
  have hres_u := residual_chordSlope_right φ hlu
  unfold residual at hres_u ⊢
  have key : a * φ l + b * φ u - chordSlope φ l u * x = φ l - chordSlope φ l u * l := by
    linear_combination b * hres_u + chordSlope φ l u * hx' + (φ l - chordSlope φ l u * l) * hab
  linarith

/-- **Lemma 3 (iii), convex case.**  For `φ` continuous and convex on `[l, u]`,
the chord slope minimizes the gap: `gap(s_c) ≤ gap(s)` for every `s`. -/
theorem gap_chordSlope_le_of_convexOn (hlu : l < u) (hφ : ContinuousOn φ (Icc l u))
    (hconv : ConvexOn ℝ (Icc l u) φ) (s : ℝ) :
    gap φ l u (chordSlope φ l u) ≤ gap φ l u s := by
  set sc := chordSlope φ l u with hsc
  have hl : l ∈ Icc l u := left_mem_Icc.2 hlu.le
  have hu : u ∈ Icc l u := right_mem_Icc.2 hlu.le
  have hmax := residual_chordSlope_le_left_of_convexOn hlu hconv
  have hres_u := residual_chordSlope_right φ hlu
  -- at the chord slope the upper offset is the common endpoint value
  have hup : upperOffset φ l u sc = residual φ sc l :=
    le_antisymm (upperOffset_le hlu.le hmax) (le_upperOffset hφ hl)
  -- for every `x`, `gap(s) ≥ e(l) − e(x)`
  have hkey : ∀ x ∈ Icc l u, residual φ sc l - gap φ l u s ≤ residual φ sc x := by
    intro x hx
    have h1 := le_upperOffset (s := s) hφ hl
    have h2 := le_upperOffset (s := s) hφ hu
    have h3 := lowerOffset_le (s := s) hφ hx
    unfold gap
    rcases le_or_gt s sc with hs | hs
    · have hprod : 0 ≤ (sc - s) * (u - x) :=
        mul_nonneg (sub_nonneg.2 hs) (sub_nonneg.2 hx.2)
      unfold residual at h1 h2 h3 hres_u ⊢
      nlinarith
    · have hprod : 0 ≤ (sc - s) * (l - x) :=
        mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [hx.1])
      unfold residual at h1 h2 h3 hres_u ⊢
      nlinarith
  have hlow : residual φ sc l - gap φ l u s ≤ lowerOffset φ l u sc :=
    le_lowerOffset hlu.le hkey
  show upperOffset φ l u sc - lowerOffset φ l u sc ≤ gap φ l u s
  rw [hup]
  linarith

/-- **Lemma 3 (iii), concave case**, by applying the convex case to `−φ`. -/
theorem gap_chordSlope_le_of_concaveOn (hlu : l < u) (hφ : ContinuousOn φ (Icc l u))
    (hconc : ConcaveOn ℝ (Icc l u) φ) (s : ℝ) :
    gap φ l u (chordSlope φ l u) ≤ gap φ l u s := by
  have h := gap_chordSlope_le_of_convexOn (φ := -φ) hlu hφ.neg hconc.neg (-s)
  rwa [chordSlope_neg, gap_neg, gap_neg] at h

/-- **Lemma 3 (iii) (chord slope is optimal for convex or concave edges).**
Let `φ` be continuous on `[l, u]`, `l < u`, and convex or concave on `[l, u]`.
Then the chord slope `s_c` minimizes the gap of the parallel relaxation over all
slopes: `gap(s_c) ≤ gap(s)` for every `s ∈ ℝ`, and `gap(s_c) = min_{s ∈ ℝ} gap(s)`
(the infimum over `ℝ` is attained at `s_c`). -/
theorem chordSlope_optimal (hlu : l < u) (hφ : ContinuousOn φ (Icc l u))
    (hcc : ConvexOn ℝ (Icc l u) φ ∨ ConcaveOn ℝ (Icc l u) φ) :
    (∀ s : ℝ, gap φ l u (chordSlope φ l u) ≤ gap φ l u s) ∧
      gap φ l u (chordSlope φ l u) = ⨅ s : ℝ, gap φ l u s := by
  have h : ∀ s : ℝ, gap φ l u (chordSlope φ l u) ≤ gap φ l u s := by
    rcases hcc with hconv | hconc
    · exact gap_chordSlope_le_of_convexOn hlu hφ hconv
    · exact gap_chordSlope_le_of_concaveOn hlu hφ hconc
  refine ⟨h, ?_⟩
  have hleast : IsLeast (range fun s => gap φ l u s) (gap φ l u (chordSlope φ l u)) :=
    ⟨⟨chordSlope φ l u, rfl⟩, by rintro _ ⟨s, rfl⟩; exact h s⟩
  exact hleast.csInf_eq.symm

#print axioms chordSlope_optimal

end KanVerify
