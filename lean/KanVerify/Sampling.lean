/-
Certified extrema by Lipschitz sampling (Lemma 6 of the paper).

If `|f x − f y| ≤ L |x − y|` on `[l, u]` and `f` is sampled at the `N + 1`
uniform points `xᵢ = l + i (u − l) / N`, then

    min f  ≥  minᵢ f xᵢ − L (u − l) / (2 N)

and dually for the max.  This is the soundness argument behind
`kanverify.relax.certified_range`, which never root-finds: a Lipschitz margin
cannot silently drop an extremum the way a numeric root-finder can.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Data.Finset.Lattice.Fold

open Finset

namespace KanVerify

/-- A plain two-sided Lipschitz bound on a set. -/
def LipBoundOn (f : ℝ → ℝ) (L : ℝ) (s : Set ℝ) : Prop :=
  ∀ ⦃x⦄, x ∈ s → ∀ ⦃y⦄, y ∈ s → |f x - f y| ≤ L * |x - y|

/-- The `i`-th of the `N + 1` uniform sample points on `[l, u]`. -/
noncomputable def samplePt (l u : ℝ) (N : ℕ) (i : ℕ) : ℝ :=
  l + i * ((u - l) / N)

/-- Every point of `[l, u]` lies within `(u − l) / (2N)` of a sample point. -/
theorem exists_near_sample (l u : ℝ) (N : ℕ) (hN : 0 < N) (hlu : l ≤ u)
    {x : ℝ} (hx : x ∈ Set.Icc l u) :
    ∃ i : ℕ, i ≤ N ∧ |x - samplePt l u N i| ≤ (u - l) / (2 * N) := by
  rcases eq_or_lt_of_le hlu with rfl | hlt
  · exact ⟨0, Nat.zero_le _, by
      have hx' : x = l := le_antisymm hx.2 hx.1
      simp [samplePt, hx']⟩
  · set step : ℝ := (u - l) / N with hstep
    have hstep_pos : 0 < step := div_pos (by linarith) (by exact_mod_cast hN)
    set t : ℝ := (x - l) / step with ht
    have ht_nonneg : 0 ≤ t := div_nonneg (by linarith [hx.1]) hstep_pos.le
    have ht_le : t ≤ N := by
      rw [ht, div_le_iff₀ hstep_pos, hstep]
      have : (N : ℝ) * ((u - l) / N) = u - l := by
        field_simp
      rw [this]
      linarith [hx.2]
    refine ⟨⌊t + 1 / 2⌋₊, ?_, ?_⟩
    · have h1 : t + 1 / 2 < N + 1 := by linarith
      have h2 : ⌊t + 1 / 2⌋₊ < N + 1 :=
        (Nat.floor_lt (by linarith)).2 (by exact_mod_cast h1)
      omega
    · set i : ℕ := ⌊t + 1 / 2⌋₊ with hi
      have hle : (i : ℝ) ≤ t + 1 / 2 := Nat.floor_le (by linarith)
      have hgt : t + 1 / 2 < i + 1 := Nat.lt_floor_add_one _
      have habs : |t - i| ≤ 1 / 2 := abs_le.2 ⟨by linarith, by linarith⟩
      have hts : t * step = x - l := div_mul_cancel₀ _ hstep_pos.ne'
      have hsp : samplePt l u N i = l + i * step := by rw [samplePt, hstep]
      have hx_eq : x - samplePt l u N i = (t - i) * step := by
        rw [hsp, sub_mul, hts]; ring
      rw [hx_eq, abs_mul, abs_of_pos hstep_pos]
      calc |t - i| * step ≤ (1 / 2) * step :=
            mul_le_mul_of_nonneg_right habs hstep_pos.le
        _ = (u - l) / (2 * N) := by rw [hstep, div_mul_div_comm, one_mul]

/-- Sample points stay inside `[l, u]`. -/
theorem samplePt_mem (l u : ℝ) (N : ℕ) (hN : 0 < N) (hlu : l ≤ u)
    {i : ℕ} (hi : i ≤ N) : samplePt l u N i ∈ Set.Icc l u := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hstep : 0 ≤ (u - l) / N := div_nonneg (by linarith) hN'.le
  constructor
  · have : 0 ≤ (i : ℝ) * ((u - l) / N) := mul_nonneg (by positivity) hstep
    simp only [samplePt]; linarith
  · have hi' : (i : ℝ) ≤ N := by exact_mod_cast hi
    have : (i : ℝ) * ((u - l) / N) ≤ N * ((u - l) / N) :=
      mul_le_mul_of_nonneg_right hi' hstep
    have hNs : (N : ℝ) * ((u - l) / N) = u - l := by field_simp
    simp only [samplePt]; rw [hNs] at this; linarith

/-- **Lemma 6, lower half (certified minimum).**  The sampled minimum minus
the Lipschitz margin lower-bounds `f` on the whole interval. -/
theorem certified_min (f : ℝ → ℝ) (L l u : ℝ) (N : ℕ) (hN : 0 < N)
    (hlu : l ≤ u) (hL : 0 ≤ L) (hf : LipBoundOn f L (Set.Icc l u))
    {x : ℝ} (hx : x ∈ Set.Icc l u) :
    (range (N + 1)).inf' ⟨0, mem_range.2 (Nat.succ_pos N)⟩
        (fun i => f (samplePt l u N i)) - L * (u - l) / (2 * N) ≤ f x := by
  obtain ⟨i, hiN, hnear⟩ := exists_near_sample l u N hN hlu hx
  have hmem : samplePt l u N i ∈ Set.Icc l u := samplePt_mem l u N hN hlu hiN
  have hlip : |f x - f (samplePt l u N i)| ≤ L * |x - samplePt l u N i| :=
    hf hx hmem
  have h1 : L * |x - samplePt l u N i| ≤ L * ((u - l) / (2 * N)) :=
    mul_le_mul_of_nonneg_left hnear hL
  have h2 : f (samplePt l u N i) - f x ≤ L * ((u - l) / (2 * N)) := by
    have := abs_le.1 hlip
    linarith [this.1]
  have h3 : (range (N + 1)).inf' ⟨0, mem_range.2 (Nat.succ_pos N)⟩
      (fun j => f (samplePt l u N j)) ≤ f (samplePt l u N i) :=
    inf'_le (f := fun j => f (samplePt l u N j))
      (mem_range.2 (Nat.lt_succ_of_le hiN))
  have : L * (u - l) / (2 * N) = L * ((u - l) / (2 * N)) := by ring
  linarith

/-- **Lemma 6, upper half (certified maximum).** -/
theorem certified_max (f : ℝ → ℝ) (L l u : ℝ) (N : ℕ) (hN : 0 < N)
    (hlu : l ≤ u) (hL : 0 ≤ L) (hf : LipBoundOn f L (Set.Icc l u))
    {x : ℝ} (hx : x ∈ Set.Icc l u) :
    f x ≤ (range (N + 1)).sup' ⟨0, mem_range.2 (Nat.succ_pos N)⟩
        (fun i => f (samplePt l u N i)) + L * (u - l) / (2 * N) := by
  obtain ⟨i, hiN, hnear⟩ := exists_near_sample l u N hN hlu hx
  have hmem : samplePt l u N i ∈ Set.Icc l u := samplePt_mem l u N hN hlu hiN
  have hlip : |f x - f (samplePt l u N i)| ≤ L * |x - samplePt l u N i| :=
    hf hx hmem
  have h1 : L * |x - samplePt l u N i| ≤ L * ((u - l) / (2 * N)) :=
    mul_le_mul_of_nonneg_left hnear hL
  have h2 : f x - f (samplePt l u N i) ≤ L * ((u - l) / (2 * N)) := by
    have := abs_le.1 hlip
    linarith [this.2]
  have h3 : f (samplePt l u N i) ≤
      (range (N + 1)).sup' ⟨0, mem_range.2 (Nat.succ_pos N)⟩
        (fun j => f (samplePt l u N j)) :=
    le_sup' (f := fun j => f (samplePt l u N j))
      (mem_range.2 (Nat.lt_succ_of_le hiN))
  have : L * (u - l) / (2 * N) = L * ((u - l) / (2 * N)) := by ring
  linarith

end KanVerify
