/-
Native vs. hinge-wise relaxation of a degree-1 edge — Proposition 3 of the
paper (Appendix B, "Hinge decomposition of a degree-1 edge"):

  Let `l < u`, `Z ≥ 1`, `t₁, …, t_Z` and `a₀, a₁, …, a_Z` real, `r_g(x) = max{x − t_g, 0}`
  and `φ(x) = a₀ + Σ_g a_g r_g(x)` on `[l, u]`.  Then
  (i)   `φ([l,u]) ⊆ a₀ + Σ_g a_g r_g([l,u])`  (Minkowski sum of intervals);
  (ii)  if `C₁, …, C_Z ⊆ ℝ²` are convex with `gr(r_g) ⊆ C_g`, then
        `conv gr(φ) ⊆ {(x, a₀ + Σ_g a_g y_g) : (x, y_g) ∈ C_g for all g, for some y}`;
  (iii) for all `s₁, …, s_Z`, `gap_φ(Σ_g a_g s_g) ≤ Σ_g |a_g| gap_{r_g}(s_g)`.

Formal model.  The hinge index set is an arbitrary finite type `ι` (the
paper's `{1, …, Z}`; `Z ≥ 1` is not needed — for `ι` empty `φ` is the constant
`a₀` and all three parts are trivial).  `hinge t x = max (x − t) 0` is `r_g` with
`t = t_g`; `hingeSum a₀ a t x = a₀ + ∑ g, a g * hinge (t g) x` is `φ`.
In (i), `f '' Icc l u` is `f([l,u])`, `a • S = {a y : y ∈ S}` is `aI`, `+` and
`∑` on `Set ℝ` are Minkowski sums (`open Pointwise`), and `{a₀}` is the
singleton; the right-hand side is exactly the paper's `a₀ + Σ_g a_g r_g([l,u])`.
In (ii), `graphOn f l u = {(x, f x) : x ∈ Icc l u}` is `gr(f)`, `Convex ℝ` is
convexity in `ℝ²`, and `convexHull ℝ` is `conv`.  In (iii), `gap f l u s` is
`gap_f(s) = max_{[l,u]}(f − s·id) − min_{[l,u]}(f − s·id)` of
`KanVerify.Offsets` (as `sSup − sInf`, attained since hinges are continuous).
Parts (i) and (ii) need no hypothesis on `l, u`; part (iii) needs only `l ≤ u`.
`hinge_native_vs_hingewise` bundles the three parts under the paper's `l < u`.

The remark following the proposition — with the per-hinge chord slopes
`Σ_g a_g s_g` is the chord slope of `φ`, so the native gap at the chord slope
is at most the hinge-wise (DeepZ) gap — is `chordSlope_hingeSum` and
`gap_hingeSum_chordSlope_le`.
-/
import KanVerify.Offsets
import Mathlib.Analysis.Convex.Hull
import Mathlib.Algebra.Group.Pointwise.Set.BigOperators
import Mathlib.Algebra.Group.Pointwise.Set.Scalar
import Mathlib.Topology.Algebra.Monoid

open Set
open scoped Pointwise

namespace KanVerify

variable {ι : Type*} [Fintype ι]

/-- The hinge `r_t(x) = max{x − t, 0}` with knot `t`. -/
def hinge (t x : ℝ) : ℝ := max (x - t) 0

/-- The hinge sum `φ(x) = a₀ + Σ_g a_g r_{t_g}(x)` — the form of a degree-1
no-base edge on an interval, and the form in which a ReLU network represents it. -/
def hingeSum (a₀ : ℝ) (a t : ι → ℝ) (x : ℝ) : ℝ := a₀ + ∑ g, a g * hinge (t g) x

/-- The graph `gr(f) = {(x, f x) : x ∈ [l, u]}` of `f` over `[l, u]`. -/
def graphOn (f : ℝ → ℝ) (l u : ℝ) : Set (ℝ × ℝ) := (fun x => (x, f x)) '' Icc l u

theorem hinge_continuous (t : ℝ) : Continuous (hinge t) :=
  (continuous_id.sub continuous_const).max continuous_const

theorem hingeSum_continuous (a₀ : ℝ) (a t : ι → ℝ) : Continuous (hingeSum a₀ a t) :=
  continuous_const.add
    (continuous_finset_sum _ fun g _ => continuous_const.mul (hinge_continuous (t g)))

/-- **Proposition 3 (i) (interval / Minkowski enclosure).**
`φ([l,u]) ⊆ a₀ + Σ_g a_g · r_g([l,u])`, the sum being a Minkowski sum of sets:
the interval bound a ReLU verifier computes on the converted network encloses
the native range. -/
theorem hingeSum_image_subset (a₀ : ℝ) (a t : ι → ℝ) (l u : ℝ) :
    hingeSum a₀ a t '' Icc l u ⊆ {a₀} + ∑ g, a g • (hinge (t g) '' Icc l u) := by
  rintro _ ⟨x, hx, rfl⟩
  rw [Set.mem_add]
  refine ⟨a₀, mem_singleton _, ∑ g, a g * hinge (t g) x, ?_, rfl⟩
  exact Set.finset_sum_mem_finset_sum _ _ _ fun g _ =>
    Set.smul_mem_smul_set (mem_image_of_mem _ hx)

/-- **Proposition 3 (ii) (hinge-wise convex relaxations contain the hull).**
If `C_g ⊆ ℝ²` is convex and contains `gr(r_g)` for every `g`, then
`conv gr(φ) ⊆ {(x, a₀ + Σ_g a_g y_g) : (x, y_g) ∈ C_g for every g}`. -/
theorem convexHull_graphOn_hingeSum_subset (a₀ : ℝ) (a t : ι → ℝ) (l u : ℝ)
    (C : ι → Set (ℝ × ℝ)) (hC : ∀ g, Convex ℝ (C g))
    (hgr : ∀ g, graphOn (hinge (t g)) l u ⊆ C g) :
    convexHull ℝ (graphOn (hingeSum a₀ a t) l u) ⊆
      {p : ℝ × ℝ | ∃ y : ι → ℝ, (∀ g, (p.1, y g) ∈ C g) ∧ p.2 = a₀ + ∑ g, a g * y g} := by
  apply convexHull_min
  · -- the graph of `φ` lies in the set, with `y_g = r_g(x)`
    rintro _ ⟨x, hx, rfl⟩
    exact ⟨fun g => hinge (t g) x, fun g => hgr g ⟨x, hx, rfl⟩, rfl⟩
  · -- the set is convex
    intro p hp q hq α β hα hβ hαβ
    obtain ⟨y, hy, hp2⟩ := hp
    obtain ⟨y', hy', hq2⟩ := hq
    refine ⟨fun g => α * y g + β * y' g, fun g => ?_, ?_⟩
    · have hmem := hC g (hy g) (hy' g) hα hβ hαβ
      have heq : ((α • p + β • q).1, α * y g + β * y' g) =
          α • (p.1, y g) + β • (q.1, y' g) := Prod.ext (by simp) (by simp)
      rw [heq]
      exact hmem
    · simp only [Prod.smul_snd, Prod.snd_add, smul_eq_mul, hp2, hq2]
      have hsum : ∑ g, a g * (α * y g + β * y' g) =
          α * ∑ g, a g * y g + β * ∑ g, a g * y' g := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun g _ => by ring
      rw [hsum]
      linear_combination a₀ * hαβ

/-- The residual of the hinge sum at the combined slope `Σ_g a_g s_g` is the
affine combination of the per-hinge residuals. -/
theorem residual_hingeSum (a₀ : ℝ) (a t s : ι → ℝ) (x : ℝ) :
    residual (hingeSum a₀ a t) (∑ g, a g * s g) x =
      a₀ + ∑ g, a g * residual (hinge (t g)) (s g) x := by
  have h : ∑ g, a g * residual (hinge (t g)) (s g) x =
      ∑ g, a g * hinge (t g) x - (∑ g, a g * s g) * x := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun g _ => by simp only [residual]; ring
  rw [h]
  simp only [residual, hingeSum]
  ring

/-- **Proposition 3 (iii) (native gap at the combined slope).**  For all slopes
`s₁, …, s_Z`, `gap_φ(Σ_g a_g s_g) ≤ Σ_g |a_g| gap_{r_g}(s_g)`. -/
theorem gap_hingeSum_le (a₀ : ℝ) (a t : ι → ℝ) (l u : ℝ) (hlu : l ≤ u) (s : ι → ℝ) :
    gap (hingeSum a₀ a t) l u (∑ g, a g * s g) ≤
      ∑ g, |a g| * gap (hinge (t g)) l u (s g) := by
  have hcont : ∀ g, ContinuousOn (hinge (t g)) (Icc l u) :=
    fun g => (hinge_continuous (t g)).continuousOn
  -- per-hinge upper and lower bounds of `a_g · (r_g − s_g·id)` on `[l, u]`
  set Mg : ι → ℝ := fun g =>
    if 0 ≤ a g then a g * upperOffset (hinge (t g)) l u (s g)
    else a g * lowerOffset (hinge (t g)) l u (s g) with hMg
  set mg : ι → ℝ := fun g =>
    if 0 ≤ a g then a g * lowerOffset (hinge (t g)) l u (s g)
    else a g * upperOffset (hinge (t g)) l u (s g) with hmg
  have hMm : ∀ g, Mg g - mg g = |a g| * gap (hinge (t g)) l u (s g) := by
    intro g
    simp only [hMg, hmg, gap]
    split_ifs with h
    · rw [abs_of_nonneg h]; ring
    · rw [abs_of_neg (not_le.1 h)]; ring
  have hle : ∀ x ∈ Icc l u, ∀ g, a g * residual (hinge (t g)) (s g) x ≤ Mg g := by
    intro x hx g
    have h1 := le_upperOffset (s := s g) (hcont g) hx
    have h2 := lowerOffset_le (s := s g) (hcont g) hx
    simp only [hMg]
    split_ifs with h
    · exact mul_le_mul_of_nonneg_left h1 h
    · exact mul_le_mul_of_nonpos_left h2 (not_le.1 h).le
  have hge : ∀ x ∈ Icc l u, ∀ g, mg g ≤ a g * residual (hinge (t g)) (s g) x := by
    intro x hx g
    have h1 := le_upperOffset (s := s g) (hcont g) hx
    have h2 := lowerOffset_le (s := s g) (hcont g) hx
    simp only [hmg]
    split_ifs with h
    · exact mul_le_mul_of_nonneg_left h2 h
    · exact mul_le_mul_of_nonpos_left h1 (not_le.1 h).le
  -- bound the offsets of `φ` term by term
  have hup : upperOffset (hingeSum a₀ a t) l u (∑ g, a g * s g) ≤ a₀ + ∑ g, Mg g :=
    upperOffset_le hlu fun x hx => by
      rw [residual_hingeSum]
      exact add_le_add le_rfl (Finset.sum_le_sum fun g _ => hle x hx g)
  have hlow : a₀ + ∑ g, mg g ≤ lowerOffset (hingeSum a₀ a t) l u (∑ g, a g * s g) :=
    le_lowerOffset hlu fun x hx => by
      rw [residual_hingeSum]
      exact add_le_add le_rfl (Finset.sum_le_sum fun g _ => hge x hx g)
  calc gap (hingeSum a₀ a t) l u (∑ g, a g * s g)
      ≤ (a₀ + ∑ g, Mg g) - (a₀ + ∑ g, mg g) := by unfold gap; linarith
    _ = ∑ g, (Mg g - mg g) := by rw [Finset.sum_sub_distrib]; ring
    _ = ∑ g, |a g| * gap (hinge (t g)) l u (s g) := Finset.sum_congr rfl fun g _ => hMm g

/-- **Proposition 3 (i)–(iii) bundled**, under the paper's hypothesis `l < u`. -/
theorem hinge_native_vs_hingewise (a₀ : ℝ) (a t : ι → ℝ) (l u : ℝ) (hlu : l < u) :
    (hingeSum a₀ a t '' Icc l u ⊆ {a₀} + ∑ g, a g • (hinge (t g) '' Icc l u)) ∧
    (∀ C : ι → Set (ℝ × ℝ), (∀ g, Convex ℝ (C g)) → (∀ g, graphOn (hinge (t g)) l u ⊆ C g) →
      convexHull ℝ (graphOn (hingeSum a₀ a t) l u) ⊆
        {p : ℝ × ℝ | ∃ y : ι → ℝ, (∀ g, (p.1, y g) ∈ C g) ∧ p.2 = a₀ + ∑ g, a g * y g}) ∧
    (∀ s : ι → ℝ, gap (hingeSum a₀ a t) l u (∑ g, a g * s g) ≤
      ∑ g, |a g| * gap (hinge (t g)) l u (s g)) :=
  ⟨hingeSum_image_subset a₀ a t l u,
   fun C hC hgr => convexHull_graphOn_hingeSum_subset a₀ a t l u C hC hgr,
   fun s => gap_hingeSum_le a₀ a t l u hlu.le s⟩

/-- With the per-hinge chord slopes, `Σ_g a_g s_g` is the chord slope of `φ`
(remark after Proposition 3). -/
theorem chordSlope_hingeSum (a₀ : ℝ) (a t : ι → ℝ) (l u : ℝ) :
    chordSlope (hingeSum a₀ a t) l u = ∑ g, a g * chordSlope (hinge (t g)) l u := by
  simp only [chordSlope, hingeSum]
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, div_eq_mul_inv, Finset.sum_mul]
  exact Finset.sum_congr rfl fun g _ => by ring

/-- **Remark after Proposition 3.**  The native gap at the chord slope is at most
the hinge-wise gap at the per-hinge chord slopes (the DeepZ slopes),
`Σ_g |a_g| gap_{r_g}(s_g)` with `s_g = (r_g(u) − r_g(l))/(u − l)`. -/
theorem gap_hingeSum_chordSlope_le (a₀ : ℝ) (a t : ι → ℝ) (l u : ℝ) (hlu : l ≤ u) :
    gap (hingeSum a₀ a t) l u (chordSlope (hingeSum a₀ a t) l u) ≤
      ∑ g, |a g| * gap (hinge (t g)) l u (chordSlope (hinge (t g)) l u) := by
  rw [chordSlope_hingeSum]
  exact gap_hingeSum_le a₀ a t l u hlu fun g => chordSlope (hinge (t g)) l u

#print axioms hingeSum_image_subset
#print axioms convexHull_graphOn_hingeSum_subset
#print axioms gap_hingeSum_le
#print axioms hinge_native_vs_hingewise
#print axioms gap_hingeSum_chordSlope_le

end KanVerify
