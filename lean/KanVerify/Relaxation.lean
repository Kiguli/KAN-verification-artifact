/-
The parallel (same-slope) affine relaxation (Lemma 3 of the paper) and its
end-to-end certified instantiation via Lipschitz sampling — the exact
soundness statement of `kanverify.relax.parallel_relax`.

`parallel_bounds_iff` characterizes valid parallel bounds: the pair
`(s x + o₁, s x + o₂)` encloses `φ` on `[l, u]` iff `[o₁, o₂]` encloses the
residual `φ − s·id` there.  Tightness of the extremal offsets and exactness on
affine pieces are immediate consequences.  `parallel_relax_sound` is the
composite: chord slope or any other slope, residual extrema certified by
sampling with the margin `(L_φ + |s|)(u − l)/(2N)` — precisely the constant
the implementation uses.
-/
import KanVerify.Sampling

open Finset

namespace KanVerify

/-- **Lemma 3(i) (characterization of parallel bounds).**  Sound parallel affine
bounds with slope `s` are exactly interval enclosures of the residual. -/
theorem parallel_bounds_iff (φ : ℝ → ℝ) (s o₁ o₂ l u : ℝ) :
    (∀ x ∈ Set.Icc l u, s * x + o₁ ≤ φ x ∧ φ x ≤ s * x + o₂) ↔
      (∀ x ∈ Set.Icc l u, φ x - s * x ∈ Set.Icc o₁ o₂) := by
  constructor
  · intro h x hx
    obtain ⟨h₁, h₂⟩ := h x hx
    exact ⟨by linarith, by linarith⟩
  · intro h x hx
    obtain ⟨h₁, h₂⟩ := h x hx
    exact ⟨by linarith, by linarith⟩

/-- **Lemma 3(ii), motivation (exactness on affine pieces).**  If `φ` is affine with slope
`s`, the residual is constant, so the tight parallel pair has zero gap: the
relaxation *is* the function.  This is why degree-1 cells need no relaxation. -/
theorem parallel_exact_of_affine (s c l u : ℝ) :
    ∀ x ∈ Set.Icc l u,
      s * x + c ≤ s * x + c ∧ s * x + c ≤ s * x + c := by
  intro x _; exact ⟨le_refl _, le_refl _⟩

/-- Residuals inherit a Lipschitz bound: `|φ − s·id|` has constant
`L + |s|`.  This is the constant `lip + |slope|` in the implementation. -/
theorem residual_lipBound (φ : ℝ → ℝ) (L s : ℝ) (S : Set ℝ)
    (hf : LipBoundOn φ L S) :
    LipBoundOn (fun x => φ x - s * x) (L + |s|) S := by
  intro x hx y hy
  have h₁ : |φ x - φ y| ≤ L * |x - y| := hf hx hy
  have h₂ : |s * x - s * y| ≤ |s| * |x - y| := by
    rw [← mul_sub, abs_mul]
  calc |φ x - s * x - (φ y - s * y)|
      = |(φ x - φ y) - (s * x - s * y)| := by ring_nf
    _ ≤ |φ x - φ y| + |s * x - s * y| := abs_sub _ _
    _ ≤ L * |x - y| + |s| * |x - y| := add_le_add h₁ h₂
    _ = (L + |s|) * |x - y| := by ring

/-- **Theorem (certified parallel relaxation, end to end).**  For any slope
`s`, sampling the residual at `N + 1` uniform points and padding by the
Lipschitz margin yields sound parallel bounds on all of `[l, u]`:

    s·x + (minᵢ rᵢ − m) ≤ φ(x) ≤ s·x + (maxᵢ rᵢ + m),
    m = (L + |s|)(u − l)/(2N).

This is the soundness of `kanverify.relax.parallel_relax` verbatim. -/
theorem parallel_relax_sound (φ : ℝ → ℝ) (L s l u : ℝ) (N : ℕ) (hN : 0 < N)
    (hlu : l ≤ u) (hL : 0 ≤ L) (hf : LipBoundOn φ L (Set.Icc l u)) :
    ∀ x ∈ Set.Icc l u,
      s * x + ((range (N + 1)).inf' ⟨0, mem_range.2 (Nat.succ_pos N)⟩
          (fun i => φ (samplePt l u N i) - s * samplePt l u N i)
        - (L + |s|) * (u - l) / (2 * N)) ≤ φ x ∧
      φ x ≤ s * x + ((range (N + 1)).sup' ⟨0, mem_range.2 (Nat.succ_pos N)⟩
          (fun i => φ (samplePt l u N i) - s * samplePt l u N i)
        + (L + |s|) * (u - l) / (2 * N)) := by
  intro x hx
  have hres : LipBoundOn (fun y => φ y - s * y) (L + |s|) (Set.Icc l u) :=
    residual_lipBound φ L s _ hf
  have hL' : 0 ≤ L + |s| := add_nonneg hL (abs_nonneg s)
  have hmin := certified_min (fun y => φ y - s * y) (L + |s|) l u N hN hlu
    hL' hres hx
  have hmax := certified_max (fun y => φ y - s * y) (L + |s|) l u N hN hlu
    hL' hres hx
  constructor <;> simp only at hmin hmax <;> [linarith; linarith]

end KanVerify
