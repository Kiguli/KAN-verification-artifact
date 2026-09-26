/-
Star sets and their exact transformations (Lemma 5 of the paper).

A star is `{ c + V a : C a ≤ d }`.  The two facts a star-set verifier rests on:

* affine maps transform stars exactly, without touching the predicate
  (`StarSet.set_affineMap`);
* intersecting with halfspaces on the ambient variables is exactly a predicate
  refinement (`StarSet.set_refine`).

Index sets are arbitrary (fin)types, so predicate concatenation is a `Sum`
rather than `Fin (p + q)` arithmetic.  (`StarSet`, not `Star`: mathlib already
uses `Star` for the star-ring operation.)
-/
import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Abel

open Matrix

/-- A generalized star set: center `c`, generator matrix `V`, and predicate
polytope `{a : C a ≤ d}`.  `ι` indexes ambient dimensions, `κ` predicate
variables, `π` predicate constraints. -/
structure StarSet (ι κ π : Type*) where
  c : ι → ℝ
  V : Matrix ι κ ℝ
  C : Matrix π κ ℝ
  d : π → ℝ

namespace StarSet

variable {ι κ π ρ ο : Type*} [Fintype κ] [Fintype ι]

/-- The predicate polytope, in the space of predicate variables. -/
def pred (S : StarSet ι κ π) : Set (κ → ℝ) := {a | S.C *ᵥ a ≤ S.d}

/-- The set of points the star represents. -/
def set (S : StarSet ι κ π) : Set (ι → ℝ) := (fun a => S.c + S.V *ᵥ a) '' S.pred

/-- The image star under `x ↦ W x + b`: map the center, multiply the
generators, leave the predicate untouched. -/
def affineMap (W : Matrix ο ι ℝ) (b : ο → ℝ) (S : StarSet ι κ π) : StarSet ο κ π :=
  ⟨W *ᵥ S.c + b, W * S.V, S.C, S.d⟩

/-- **Lemma 5 (exact affine transformation).**  The star produced by
`affineMap` represents exactly the affine image of the original star. -/
theorem set_affineMap (W : Matrix ο ι ℝ) (b : ο → ℝ) (S : StarSet ι κ π) :
    (S.affineMap W b).set = (fun x => W *ᵥ x + b) '' S.set := by
  unfold set affineMap pred
  rw [Set.image_image]
  refine Set.image_congr fun a _ => ?_
  simp only
  rw [mulVec_add, ← mulVec_mulVec]
  abel

/-- Refine a star by the halfspaces `{x : H x ≤ g}` on the ambient variables:
append the rows `H V a ≤ g − H c` to the predicate. -/
def refine (H : Matrix ρ ι ℝ) (g : ρ → ℝ) (S : StarSet ι κ π) :
    StarSet ι κ (π ⊕ ρ) :=
  ⟨S.c, S.V, fromRows S.C (H * S.V), Sum.elim S.d (g - H *ᵥ S.c)⟩

/-- **Lemma 5 (exact halfspace refinement).**  Refinement represents exactly
the intersection of the star with the halfspaces. -/
theorem set_refine (H : Matrix ρ ι ℝ) (g : ρ → ℝ) (S : StarSet ι κ π) :
    (S.refine H g).set = S.set ∩ {x | H *ᵥ x ≤ g} := by
  unfold set refine pred
  ext x
  constructor
  · rintro ⟨a, ha, rfl⟩
    have h₁ : S.C *ᵥ a ≤ S.d := fun i => by
      have := ha (Sum.inl i)
      simpa [fromRows_mulVec] using this
    have h₂ : (H * S.V) *ᵥ a ≤ g - H *ᵥ S.c := fun i => by
      have := ha (Sum.inr i)
      simpa [fromRows_mulVec] using this
    refine ⟨⟨a, h₁, rfl⟩, ?_⟩
    intro i
    have := h₂ i
    simp only [mulVec_add, Pi.add_apply, Pi.sub_apply] at *
    rw [← mulVec_mulVec] at this
    linarith
  · rintro ⟨⟨a, ha, rfl⟩, hx⟩
    refine ⟨a, fun i => ?_, rfl⟩
    cases i with
    | inl i => simpa [fromRows_mulVec] using ha i
    | inr i =>
      have := hx i
      simp only [fromRows_mulVec, Sum.elim_inr, Pi.sub_apply]
      simp only [mulVec_add, Pi.add_apply] at this
      rw [← mulVec_mulVec]
      linarith

end StarSet
