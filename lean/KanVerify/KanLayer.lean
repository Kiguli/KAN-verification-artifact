/-
The KAN layer and the soundness of its relaxed star rule
(Theorem 3 of the paper, single-layer inclusion), plus the exact-affine
degeneration that powers `exact` mode (Theorem 1's layer step in the form the
implementation uses).

A KAN layer is `L(x) q = ∑ p, φ q p (x p)` — a learned univariate function on
every edge, an unweighted sum at every node.  The relaxed rule replaces each
edge by parallel affine bounds `s·t + [olo, ohi]` valid on the reachable range
of its input coordinate; the output point then decomposes as
`A x + δ` with `δ` in the offset box — precisely the lifted star built by
`kanverify.reach._lift_relaxed` (whose `tighten` rows are the range constraint
`φ q p (x p) ∈ [elo, ehi]`, also proved sound here).
-/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KanVerify

variable {m n : Type*} [Fintype n]

/-- A KAN layer: sum the edge functions `φ q p` of the input coordinates. -/
def kanLayer (φ : m → n → ℝ → ℝ) (x : n → ℝ) (q : m) : ℝ :=
  ∑ p, φ q p (x p)

/-- **Theorem 3, single layer (soundness of the relaxed rule).**
If every edge admits parallel bounds with slope `s q p` and offsets
`[olo q p, ohi q p]` on the box `[l p, u p]`, and its values there lie in
`[elo q p, ehi q p]`, then for every input `x` in the box the layer output
decomposes as `(∑ p, s q p * x p) + (∑ p, δ q p)` with per-edge deviations
`δ q p ∈ [olo q p, ohi q p]` that also satisfy the tighten constraint
`s q p * x p + δ q p ∈ [elo q p, ehi q p]`.  Hence the true output lies in
the lifted star of the implementation. -/
theorem relaxed_layer_sound
    (φ : m → n → ℝ → ℝ) (s olo ohi elo ehi : m → n → ℝ) (l u : n → ℝ)
    (hoff : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p),
      φ q p t - s q p * t ∈ Set.Icc (olo q p) (ohi q p))
    (hrange : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p),
      φ q p t ∈ Set.Icc (elo q p) (ehi q p))
    (x : n → ℝ) (hx : ∀ p, x p ∈ Set.Icc (l p) (u p)) :
    ∃ δ : m → n → ℝ,
      (∀ q p, δ q p ∈ Set.Icc (olo q p) (ohi q p)) ∧
      (∀ q p, s q p * x p + δ q p ∈ Set.Icc (elo q p) (ehi q p)) ∧
      (∀ q, kanLayer φ x q = (∑ p, s q p * x p) + ∑ p, δ q p) := by
  refine ⟨fun q p => φ q p (x p) - s q p * x p, ?_, ?_, ?_⟩
  · intro q p
    exact hoff q p (x p) (hx p)
  · intro q p
    have h := hrange q p (x p) (hx p)
    constructor
    · have := h.1; linarith
    · have := h.2; linarith
  · intro q
    unfold kanLayer
    rw [← Finset.sum_add_distrib]
    congr 1
    funext p
    ring

/-- **Theorem 1, layer step (exact-affine degeneration).**  When every edge is
affine on the box — slope `s q p`, intercept `β q p`, zero relaxation gap —
the layer *equals* the affine map `x ↦ A x + b` with `A q p = s q p`,
`b q = ∑ p, β q p`.  Combined with `StarSet.set_affineMap`, the image of a
star under the layer is exactly a star: no relaxation, no lifting, sound and
complete. -/
theorem exact_layer_eq_affine
    (φ : m → n → ℝ → ℝ) (s β : m → n → ℝ) (l u : n → ℝ)
    (haff : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p), φ q p t = s q p * t + β q p)
    (x : n → ℝ) (hx : ∀ p, x p ∈ Set.Icc (l p) (u p)) :
    ∀ q, kanLayer φ x q = (∑ p, s q p * x p) + ∑ p, β q p := by
  intro q
  unfold kanLayer
  rw [← Finset.sum_add_distrib]
  congr 1
  funext p
  exact haff q p (x p) (hx p)

/-- Output interval of the relaxed decomposition: the concrete-range corollary
used when the verifier reports certified output boxes. -/
theorem relaxed_layer_output_bounds
    (φ : m → n → ℝ → ℝ) (elo ehi : m → n → ℝ) (l u : n → ℝ)
    (hrange : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p),
      φ q p t ∈ Set.Icc (elo q p) (ehi q p))
    (x : n → ℝ) (hx : ∀ p, x p ∈ Set.Icc (l p) (u p)) :
    ∀ q, kanLayer φ x q ∈ Set.Icc (∑ p, elo q p) (∑ p, ehi q p) := by
  intro q
  constructor
  · exact Finset.sum_le_sum fun p _ => (hrange q p (x p) (hx p)).1
  · exact Finset.sum_le_sum fun p _ => (hrange q p (x p) (hx p)).2

end KanVerify
