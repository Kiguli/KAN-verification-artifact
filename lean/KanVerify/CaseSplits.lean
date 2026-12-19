/-
Knot-cell case splits (Lemma 2 of the paper, parts (i)–(iv)).

The paper's objects and their Lean counterparts:

* the knots `t_{-k} ≤ … ≤ t_{G+k}` of a layer and its *extended partition* `𝒫`
  of `ℝ` into the `G + 2k` knot cells `[t_j, t_{j+1}]` and the two tails
  `(-∞, t_{-k}]`, `[t_{G+k}, ∞)` — `KnotPartition` (knots reindexed
  `t 0 ≤ … ≤ t M`, `M = G + 2k`), its pieces `KnotPartition.piece` indexed by
  `Fin M ⊕ Bool` (`Sum.inl j` = knot cell `j`, `Sum.inr false` = lower tail,
  `Sum.inr true` = upper tail), and `KnotPartition.uniform` for the paper's
  grid `t_j = a + j h`;
* a *piece* (closed interval or half-line) — `KnotPiece`, whose set is the
  conjunction of its `rows ≤ 2` halfspace constraints `h x ≤ g`
  (`KnotPiece.set_eq_rows`);
* the pieces `R_p ⊆ 𝒫` meeting the range `[l_p, u_p]` — `KnotPartition.meeting`;
  the set of *piece assignments* `R_1 × ⋯ × R_n` — `KnotPartition.assignments`;
* the *region star* `Θ_J = Θ ∩ {x : x_p ∈ J_p ∀ p}` — `Θ.regionStar J`
  (`StarSet.regionStar`), built
  with `StarSet.refine` so that it is literally a star;
* the edge `φ = w·silu + (spline part)` — `kanEdge w spl`, and the conclusion
  of Lemma 1 for the spline part (polynomial of degree `≤ k` on every knot
  cell, zero on both tails) — `KnotPartition.PiecewisePolyZeroTails`, taken as
  an explicit hypothesis here (Lemma 1 itself is formalized separately).

Lemma 2 is then:

* (i)   `regionStars_cover`: `⋃_{J ∈ R_1×⋯×R_n} Θ_J = Θ`;
* (ii)  `regionStar_set` and `card_regionStar_extraRows`: `Θ_J` is a star
        representing exactly `Θ ∩ {x : x_p ∈ J_p ∀ p}`, with
        `∑_p rows(J_p) ≤ 2n` predicate rows appended to those of `Θ`;
* (iii) `regionStar_edge_poly`: on `Θ_J` every edge `φ_{q,p}` equals
        `w_{q,p}·silu + ρ_{q,p}` with `ρ_{q,p}` a polynomial of degree `≤ k`
        (zero polynomial on a tail);
* (iv)  `card_assignments`, `card_meeting_le`, `uniform_M`: the number of piece
        assignments is `∏_p r_p` with `r_p = |R_p| ≤ M + 2 = G + 2k + 2`; the
        definitions `meeting`/`assignments` take only `P`, `l`, `u` as
        arguments, so the count does not depend on the output width `m`.

The range `[l_p, u_p]` enters only through the hypothesis that it contains
`x_p` for every `x ∈ Θ`; the paper's exact range is one instance, and nothing
else about `Θ` (nonempty, bounded) is needed for (i), (ii), (iv).
`mem_assignments_of_nonempty` shows that any *nonempty* region star has its
assignment in `R_1 × ⋯ × R_n`, so enumerating all of `𝒫ⁿ` and dropping empty
region stars (as `ExactReach` does) yields the same nonempty region stars.
-/
import KanVerify.Star
import KanVerify.KanLayer
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Sum
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.Polynomial.Degree.SmallDegree
import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Analysis.Complex.Exponential

open Matrix

namespace KanVerify

/-! ### Pieces -/

/-- A closed piece of `ℝ`: a knot cell `[a, b]`, the lower tail `(-∞, b]`, or
the upper tail `[a, ∞)`. -/
inductive KnotPiece
  | cell (a b : ℝ)
  | lower (b : ℝ)
  | upper (a : ℝ)

namespace KnotPiece

/-- The set of points of a piece. -/
def set : KnotPiece → Set ℝ
  | cell a b => Set.Icc a b
  | lower b => Set.Iic b
  | upper a => Set.Ici a

/-- Number of halfspace constraints `h x ≤ g` describing the piece: two for a
knot cell, one for a tail. -/
def rows : KnotPiece → ℕ
  | cell _ _ => 2
  | lower _ => 1
  | upper _ => 1

/-- Left-hand coefficients of the halfspace constraints. -/
def h : (J : KnotPiece) → Fin J.rows → ℝ
  | cell _ _ => ![-1, 1]
  | lower _ => ![1]
  | upper _ => ![-1]

/-- Right-hand sides of the halfspace constraints. -/
def g : (J : KnotPiece) → Fin J.rows → ℝ
  | cell a b => ![-a, b]
  | lower b => ![b]
  | upper a => ![-a]

theorem rows_le_two (J : KnotPiece) : J.rows ≤ 2 := by
  cases J <;> simp [rows]

/-- A piece is the conjunction of its (at most two) halfspace constraints. -/
theorem set_eq_rows (J : KnotPiece) : J.set = {x | ∀ i, J.h i * x ≤ J.g i} := by
  ext x
  cases J with
  | cell a b =>
    simp only [set, rows, h, g, Set.mem_Icc, Set.mem_setOf_eq, Fin.forall_fin_two,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨by linarith, by linarith⟩
    · rintro ⟨h1, h2⟩; exact ⟨by linarith, by linarith⟩
  | lower b =>
    simp only [set, rows, h, g, Set.mem_Iic, Set.mem_setOf_eq, Fin.forall_fin_one,
      Matrix.cons_val_zero]
    constructor <;> intro h1 <;> linarith
  | upper a =>
    simp only [set, rows, h, g, Set.mem_Ici, Set.mem_setOf_eq, Fin.forall_fin_one,
      Matrix.cons_val_zero]
    constructor <;> intro h1 <;> linarith

end KnotPiece

/-! ### The extended partition of a layer -/

/-- The knots `t 0 ≤ t 1 ≤ ⋯ ≤ t M` of a layer, bounding `M` knot cells.  For a
KAN layer with grid `[a, b]` of `G` cells and degree `k` the paper has
`M = G + 2k` knots cells `[t_j, t_{j+1}]`, `j = -k, …, G+k-1`; here `t i`
is the paper's `t_{i-k}`. -/
structure KnotPartition where
  /-- Number of knot cells (`G + 2k` in the paper). -/
  M : ℕ
  /-- The knots. -/
  t : Fin (M + 1) → ℝ
  mono : Monotone t

namespace KnotPartition

/-- The paper's uniform knots `t_j = a + j h`, `j = -k, …, G+k`, `h = (b-a)/G`,
reindexed to `0, …, G + 2k`. -/
noncomputable def uniform (a b : ℝ) (hab : a ≤ b) (G k : ℕ) : KnotPartition where
  M := G + 2 * k
  t := fun j => a + (((j : ℕ) : ℝ) - k) * ((b - a) / G)
  mono := by
    intro i j hij
    have hh : 0 ≤ (b - a) / (G : ℝ) := div_nonneg (by linarith) (Nat.cast_nonneg G)
    have : ((i : ℕ) : ℝ) ≤ ((j : ℕ) : ℝ) := by exact_mod_cast hij
    nlinarith

/-- The uniform grid has `G + 2k` knot cells. -/
theorem uniform_M (a b : ℝ) (hab : a ≤ b) (G k : ℕ) :
    (uniform a b hab G k).M = G + 2 * k := rfl

/-- The pieces of the extended partition `𝒫`: `Sum.inl j` is the knot cell
`[t j, t (j+1)]`, `Sum.inr false` the lower tail `(-∞, t 0]`, `Sum.inr true`
the upper tail `[t M, ∞)`. -/
def piece (P : KnotPartition) : Fin P.M ⊕ Bool → KnotPiece
  | Sum.inl j => KnotPiece.cell (P.t j.castSucc) (P.t j.succ)
  | Sum.inr false => KnotPiece.lower (P.t 0)
  | Sum.inr true => KnotPiece.upper (P.t (Fin.last P.M))

/-- `𝒫` has `M + 2` pieces (`G + 2k + 2` in the paper). -/
theorem card_pieces (P : KnotPartition) : Fintype.card (Fin P.M ⊕ Bool) = P.M + 2 := by
  simp [Fintype.card_sum, Fintype.card_fin, Fintype.card_bool]

/-- The pieces of `𝒫` cover `ℝ`. -/
theorem exists_piece_mem (P : KnotPartition) (x : ℝ) : ∃ i, x ∈ (P.piece i).set := by
  classical
  by_cases h0 : x ≤ P.t 0
  · exact ⟨Sum.inr false, h0⟩
  by_cases hM : P.t (Fin.last P.M) ≤ x
  · exact ⟨Sum.inr true, hM⟩
  rw [not_le] at h0 hM
  set S : Finset (Fin (P.M + 1)) := Finset.univ.filter (fun j => P.t j ≤ x) with hS
  have hne : S.Nonempty := ⟨0, by simp [hS, h0.le]⟩
  set j₀ := S.max' hne with hj₀
  have hj₀mem : j₀ ∈ S := Finset.max'_mem S hne
  have hle : P.t j₀ ≤ x := by simpa [hS] using hj₀mem
  have hlt : j₀.val < P.M := by
    rcases Nat.lt_or_ge j₀.val P.M with h | h
    · exact h
    · exfalso
      have : j₀ = Fin.last P.M := Fin.ext (le_antisymm (Nat.le_of_lt_succ j₀.isLt) h)
      rw [this] at hle
      exact absurd hle (not_le.mpr hM)
  refine ⟨Sum.inl ⟨j₀.val, hlt⟩, ?_⟩
  show x ∈ Set.Icc (P.t (Fin.castSucc ⟨j₀.val, hlt⟩)) (P.t (Fin.succ ⟨j₀.val, hlt⟩))
  have hcast : Fin.castSucc (⟨j₀.val, hlt⟩ : Fin P.M) = j₀ := Fin.ext rfl
  rw [hcast]
  refine ⟨hle, ?_⟩
  by_contra hcon
  rw [not_le] at hcon
  have hmem : Fin.succ (⟨j₀.val, hlt⟩ : Fin P.M) ∈ S :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, hcon.le⟩
  have h1 := Finset.le_max' S _ hmem
  rw [← hj₀] at h1
  have h2 : j₀ < Fin.succ (⟨j₀.val, hlt⟩ : Fin P.M) :=
    Fin.lt_def.mpr (Nat.lt_succ_self _)
  exact absurd h1 (not_le.mpr h2)

/-- The pieces of `𝒫` that meet `[l, u]`: the paper's `R_p` for the range
`[l_p, u_p]` of the input node `p`. -/
noncomputable def meeting (P : KnotPartition) (l u : ℝ) : Finset (Fin P.M ⊕ Bool) := by
  classical
  exact Finset.univ.filter fun i => ((P.piece i).set ∩ Set.Icc l u).Nonempty

theorem mem_meeting (P : KnotPartition) (l u : ℝ) (i : Fin P.M ⊕ Bool) :
    i ∈ P.meeting l u ↔ ((P.piece i).set ∩ Set.Icc l u).Nonempty := by
  classical
  simp [meeting]

/-- **Lemma 2 (iv), bound on `r_p`.**  `r_p = |R_p| ≤ M + 2 = G + 2k + 2`. -/
theorem card_meeting_le (P : KnotPartition) (l u : ℝ) : (P.meeting l u).card ≤ P.M + 2 := by
  classical
  calc (P.meeting l u).card ≤ (Finset.univ : Finset (Fin P.M ⊕ Bool)).card :=
        Finset.card_le_univ _
    _ = P.M + 2 := by rw [Finset.card_univ, card_pieces]

/-- The piece assignments `J ∈ R_1 × ⋯ × R_n` for input ranges `[l p, u p]`. -/
noncomputable def assignments {n : Type*} [Fintype n] [DecidableEq n] (P : KnotPartition)
    (l u : n → ℝ) : Finset (n → Fin P.M ⊕ Bool) :=
  Fintype.piFinset fun p => P.meeting (l p) (u p)

theorem mem_assignments {n : Type*} [Fintype n] [DecidableEq n] (P : KnotPartition)
    (l u : n → ℝ) (J : n → Fin P.M ⊕ Bool) :
    J ∈ P.assignments l u ↔ ∀ p, J p ∈ P.meeting (l p) (u p) := by
  simp [assignments, Fintype.mem_piFinset]

/-- **Lemma 2 (iv), the count.**  The number of piece assignments is
`∏_p r_p`.  The definition of `assignments` takes only `P`, `l`, `u` (one
range per *input* node), so the count does not depend on the output width. -/
theorem card_assignments {n : Type*} [Fintype n] [DecidableEq n] (P : KnotPartition)
    (l u : n → ℝ) :
    (P.assignments l u).card = ∏ p, (P.meeting (l p) (u p)).card :=
  Fintype.card_piFinset _

end KnotPartition

/-! ### Region stars -/

section RegionStar

variable {n κ π : Type*} [Fintype n] [DecidableEq n] [Fintype κ]

/-- The rows `x p ∈ J p`, written as the halfspaces `(J p).h i * x p ≤ (J p).g i`
on the ambient variables: one row per constraint of each piece. -/
def pieceRows (J : n → KnotPiece) : Matrix (Σ p, Fin (J p).rows) n ℝ :=
  fun r p' => if p' = r.1 then (J r.1).h r.2 else 0

/-- Right-hand sides of `pieceRows`. -/
def pieceRhs (J : n → KnotPiece) : (Σ p, Fin (J p).rows) → ℝ := fun r => (J r.1).g r.2

theorem pieceRows_mulVec_apply (J : n → KnotPiece) (x : n → ℝ) (r : Σ p, Fin (J p).rows) :
    (pieceRows J *ᵥ x) r = (J r.1).h r.2 * x r.1 := by
  simp [pieceRows, mulVec, dotProduct, ite_mul, Finset.sum_ite_eq']

/-- The halfspaces of `pieceRows` describe exactly `{x : x p ∈ J p ∀ p}`. -/
theorem setOf_pieceRows (J : n → KnotPiece) :
    {x : n → ℝ | pieceRows J *ᵥ x ≤ pieceRhs J} = {x | ∀ p, x p ∈ (J p).set} := by
  ext x
  simp only [Set.mem_setOf_eq, Pi.le_def, pieceRows_mulVec_apply, pieceRhs]
  constructor
  · intro hx p
    rw [KnotPiece.set_eq_rows]
    intro i
    exact hx ⟨p, i⟩
  · intro hx r
    have := hx r.1
    rw [KnotPiece.set_eq_rows] at this
    exact this r.2

/-- The **region star** `Θ_J = Θ ∩ {x : x_p ∈ J_p for all p}`, as a star:
`Θ` refined by the halfspace rows of the pieces `J p`. -/
def _root_.StarSet.regionStar (Θ : StarSet n κ π) (J : n → KnotPiece) :
    StarSet n κ (π ⊕ Σ p, Fin (J p).rows) :=
  Θ.refine (pieceRows J) (pieceRhs J)

/-- **Lemma 2 (ii), the set.**  The region star represents exactly
`Θ ∩ {x : x_p ∈ J_p for all p}`. -/
theorem regionStar_set (Θ : StarSet n κ π) (J : n → KnotPiece) :
    (StarSet.regionStar Θ J).set = Θ.set ∩ {x | ∀ p, x p ∈ (J p).set} := by
  rw [StarSet.regionStar, StarSet.set_refine, setOf_pieceRows]

omit [DecidableEq n] in
/-- **Lemma 2 (ii), the row count.**  The region star appends
`∑_p rows (J p) ≤ 2n` predicate rows to those of `Θ`. -/
theorem card_regionStar_extraRows (J : n → KnotPiece) :
    Fintype.card (Σ p, Fin (J p).rows) ≤ 2 * Fintype.card n := by
  rw [Fintype.card_sigma]
  simp only [Fintype.card_fin]
  calc ∑ p, (J p).rows ≤ ∑ _p : n, 2 := Finset.sum_le_sum fun p _ => (J p).rows_le_two
    _ = 2 * Fintype.card n := by rw [Finset.sum_const, Finset.card_univ, smul_eq_mul, mul_comm]

omit [DecidableEq n] in
/-- **Lemma 2 (ii), total rows.**  With `|π|` rows in `Θ`, the region star has
at most `|π| + 2n` rows. -/
theorem card_regionStar_rows [Fintype π] (J : n → KnotPiece) :
    Fintype.card (π ⊕ Σ p, Fin (J p).rows) ≤ Fintype.card π + 2 * Fintype.card n := by
  rw [Fintype.card_sum]
  exact Nat.add_le_add_left (card_regionStar_extraRows J) _

/-- Points of the region star lie in `Θ` and have `x p ∈ J p`. -/
theorem regionStar_subset (Θ : StarSet n κ π) (J : n → KnotPiece) :
    (StarSet.regionStar Θ J).set ⊆ Θ.set := by
  rw [regionStar_set]; exact Set.inter_subset_left

/-- A nonempty region star of the partition has its assignment in
`R_1 × ⋯ × R_n`, for any ranges `[l p, u p]` that contain `x p` on `Θ`. -/
theorem mem_assignments_of_nonempty (P : KnotPartition) (Θ : StarSet n κ π) (l u : n → ℝ)
    (hrange : ∀ x ∈ Θ.set, ∀ p, x p ∈ Set.Icc (l p) (u p)) (J : n → Fin P.M ⊕ Bool)
    (hne : (StarSet.regionStar Θ (fun p => P.piece (J p))).set.Nonempty) :
    J ∈ P.assignments l u := by
  obtain ⟨x, hx⟩ := hne
  rw [regionStar_set] at hx
  rw [KnotPartition.mem_assignments]
  intro p
  rw [KnotPartition.mem_meeting]
  exact ⟨x p, hx.2 p, hrange x hx.1 p⟩

/-- **Lemma 2 (i).**  The region stars of the assignments `J ∈ R_1 × ⋯ × R_n`
cover `Θ`, where `R_p` is the set of pieces meeting a range `[l p, u p]` that
contains `x p` for every `x ∈ Θ` (in the paper, the exact range of `x p`). -/
theorem regionStars_cover (P : KnotPartition) (Θ : StarSet n κ π) (l u : n → ℝ)
    (hrange : ∀ x ∈ Θ.set, ∀ p, x p ∈ Set.Icc (l p) (u p)) :
    (⋃ J ∈ P.assignments l u, (StarSet.regionStar Θ (fun p => P.piece (J p))).set) = Θ.set := by
  apply Set.Subset.antisymm
  · intro x hx
    simp only [Set.mem_iUnion] at hx
    obtain ⟨J, _, hxJ⟩ := hx
    exact regionStar_subset Θ _ hxJ
  · intro x hx
    choose J hJ using fun p => P.exists_piece_mem (x p)
    have hmem : x ∈ (StarSet.regionStar Θ (fun p => P.piece (J p))).set := by
      rw [regionStar_set]; exact ⟨hx, hJ⟩
    simp only [Set.mem_iUnion]
    exact ⟨J, mem_assignments_of_nonempty P Θ l u hrange J ⟨x, hmem⟩, hmem⟩

end RegionStar

/-! ### Edges on a piece (Lemma 2 (iii)) -/

namespace CaseSplits
/-- The SiLU base activation `x / (1 + e^{-x})` (the same function as `silu` in
`BSpline`; kept in this sub-namespace so that the two files do not clash). -/
noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))
end CaseSplits

/-- A KAN edge `φ(x) = w·silu(x) + (spline part)(x)` of the paper's Eq. (1):
`w` is the base-branch weight and `spl` the spline part `∑ᵢ cᵢ B_{i,k}`. -/
noncomputable def kanEdge (w : ℝ) (spl : ℝ → ℝ) (x : ℝ) : ℝ := w * CaseSplits.silu x + spl x

namespace KnotPartition

/-- The conclusion of **Lemma 1** (piecewise with zero tails) for the spline
part `f` of an edge of degree `k`: on every knot cell `f` coincides with a
polynomial of degree at most `k`, and on both tails it is identically zero.
Lemma 1 itself is formalized separately; here it is a hypothesis. -/
structure PiecewisePolyZeroTails (P : KnotPartition) (k : ℕ) (f : ℝ → ℝ) : Prop where
  cell : ∀ j : Fin P.M, ∃ ρ : Polynomial ℝ, ρ.natDegree ≤ k ∧
    ∀ x ∈ Set.Icc (P.t j.castSucc) (P.t j.succ), f x = ρ.eval x
  lower : ∀ x ≤ P.t 0, f x = 0
  upper : ∀ x, P.t (Fin.last P.M) ≤ x → f x = 0

/-- On every piece of `𝒫` (knot cell or tail) the spline part is one polynomial
of degree at most `k`: the zero polynomial on a tail. -/
theorem PiecewisePolyZeroTails.poly_on_piece {P : KnotPartition} {k : ℕ} {f : ℝ → ℝ}
    (hf : P.PiecewisePolyZeroTails k f) (i : Fin P.M ⊕ Bool) :
    ∃ ρ : Polynomial ℝ, ρ.natDegree ≤ k ∧ ∀ x ∈ (P.piece i).set, f x = ρ.eval x := by
  rcases i with j | b
  · exact hf.cell j
  · cases b
    · exact ⟨0, by simp, fun x hx => by rw [hf.lower x hx]; simp⟩
    · exact ⟨0, by simp, fun x hx => by rw [hf.upper x hx]; simp⟩

end KnotPartition

/-- **Lemma 2 (iii), one edge on one piece.**  Under the conclusion of Lemma 1
for its spline part, an edge `φ = w·silu + spl` equals `w·silu + ρ` on the piece
`J_p` for a polynomial `ρ` of degree at most `k`. -/
theorem kanEdge_poly_on_piece (P : KnotPartition) (k : ℕ) (w : ℝ) (spl : ℝ → ℝ)
    (hspl : P.PiecewisePolyZeroTails k spl) (i : Fin P.M ⊕ Bool) :
    ∃ ρ : Polynomial ℝ, ρ.natDegree ≤ k ∧
      ∀ x ∈ (P.piece i).set, kanEdge w spl x = w * CaseSplits.silu x + ρ.eval x := by
  obtain ⟨ρ, hdeg, hρ⟩ := hspl.poly_on_piece i
  exact ⟨ρ, hdeg, fun x hx => by rw [kanEdge, hρ x hx]⟩

/-- **Lemma 2 (iii).**  Let the layer's edges be `φ_{q,p} = w_{q,p}·silu + spl_{q,p}`
with every spline part satisfying the conclusion of Lemma 1 for the layer's
partition `P` and degree `k`.  Then on the region star `Θ_J` every edge
`φ_{q,p}` equals `w_{q,p}·silu + ρ_{q,p}` for a polynomial `ρ_{q,p}` of degree
at most `k`, evaluated at the input coordinate `x p ∈ J_p`. -/
theorem regionStar_edge_poly {m n κ π : Type*} [Fintype n] [DecidableEq n] [Fintype κ]
    (P : KnotPartition) (k : ℕ) (Θ : StarSet n κ π)
    (w : m → n → ℝ) (spl : m → n → ℝ → ℝ)
    (hspl : ∀ q p, P.PiecewisePolyZeroTails k (spl q p)) (J : n → Fin P.M ⊕ Bool) :
    ∀ q p, ∃ ρ : Polynomial ℝ, ρ.natDegree ≤ k ∧
      ∀ x ∈ (StarSet.regionStar Θ (fun p => P.piece (J p))).set,
        kanEdge (w q p) (spl q p) (x p) = w q p * CaseSplits.silu (x p) + ρ.eval (x p) := by
  intro q p
  obtain ⟨ρ, hdeg, hρ⟩ := kanEdge_poly_on_piece P k (w q p) (spl q p) (hspl q p) (J p)
  refine ⟨ρ, hdeg, fun x hx => ?_⟩
  rw [regionStar_set] at hx
  exact hρ (x p) (hx.2 p)

/-- Degree-1 no-base specialization: the conclusion of Lemma 1 with `k = 1`
yields slope/intercept data on every piece (zero on the tails), which is the
hypothesis of `exact_layer_eq_affine` and of Theorem 1. -/
theorem KnotPartition.PiecewisePolyZeroTails.affine_on_piece {P : KnotPartition} {f : ℝ → ℝ}
    (hf : P.PiecewisePolyZeroTails 1 f) (i : Fin P.M ⊕ Bool) :
    ∃ s β : ℝ, ∀ x ∈ (P.piece i).set, f x = s * x + β := by
  obtain ⟨ρ, hdeg, hρ⟩ := hf.poly_on_piece i
  obtain ⟨a, b, hab⟩ := Polynomial.exists_eq_X_add_C_of_natDegree_le_one hdeg
  refine ⟨a, b, fun x hx => ?_⟩
  rw [hρ x hx, hab]
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]

end KanVerify

#print axioms KanVerify.regionStars_cover
#print axioms KanVerify.regionStar_set
#print axioms KanVerify.card_regionStar_rows
#print axioms KanVerify.regionStar_edge_poly
#print axioms KanVerify.KnotPartition.card_assignments
#print axioms KanVerify.KnotPartition.card_meeting_le
