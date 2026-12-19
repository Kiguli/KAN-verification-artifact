/-
B-splines on the uniform extended grid of a KAN edge, and Lemma 1 of the paper
("KANs are piecewise with zero tails").

Section 3 of the paper fixes, per layer, a grid `[a, b]` of `G` cells of width
`h = (b − a)/G`, the knots `t_j = a + j h` (`j = −k, …, G + k`), the `G + 2k`
knot cells `[t_j, t_{j+1}]`, the extended grid `[t_{−k}, t_{G+k}]`, and the
extended partition `𝒫` of `ℝ` into the knot cells and the two tails
`(−∞, t_{−k}]` and `[t_{G+k}, ∞)`.  The basis functions `B_{i,k}` are the
B-splines of degree `k` on these knots (Cox–de Boor recursion), the spline part
of an edge is `φ = ∑_{i=−k}^{G−1} c_i B_{i,k}`, and an edge of equation (1) is
`w · silu + φ`.

Formal model (every Lean notion ↔ paper notion):
* grid: `a h : ℝ` with `0 < h` and `G k : ℕ`.  We parametrize by the cell width
  `h = (b − a)/G` instead of the right end `b`.  `knot a h j = a + j h` is `t_j`;
  it is defined for every `j : ℤ` and agrees with the paper's knots on
  `j = −k, …, G + k`.
* `bspline a h k i` is `B_{i,k}`, defined by the Cox–de Boor recursion with the
  usual half-open convention `B_{i,0} = 𝟙_{[t_i, t_{i+1})}` for the degree-0
  start.  (That convention only affects degree `0`; the paper assumes `k ≥ 1`,
  where the B-splines are continuous.)
* `splinePart a h G k c` is `φ = ∑_{i=−k}^{G−1} c_i B_{i,k}`; `silu` is
  `x / (1 + e^{−x})`; `edge a h G k w c` is the edge `w · silu + φ`; the layer is
  `kanLayer` of `KanLayer.lean` (equation (1)).
* "coincides on `[t_j, t_{j+1}]` with a polynomial of degree at most `k`" is
  `∃ p : Polynomial ℝ, p.natDegree ≤ k ∧ ∀ x ∈ Set.Icc t_j t_{j+1}, φ x = p.eval x`.
  (`natDegree 0 = 0`, so the zero polynomial qualifies.)
* `Piece G k` indexes the `G + 2k + 2` pieces of `𝒫` and `pieceSet` is the
  piece as a subset of `ℝ` (`pieceSet_cover`: the pieces cover `ℝ`).
  "`f` is continuous piecewise affine" is `Continuous f ∧ PiecewiseAffineOn f`,
  i.e. `f` is continuous and agrees with some affine function `x ↦ α x + β` on
  every piece of `𝒫`.  For a layer `ℝⁿ → ℝᵐ`, "continuous piecewise affine"
  is: continuous, and on every product of pieces (one piece of `𝒫` per input
  node `p`) equal to an affine map `x ↦ A x + b` (written as in `KanLayer.lean`:
  `(∑ p, s q p * x p) + ∑ p, β q p`).
-/
import Mathlib.Algebra.Polynomial.Degree.SmallDegree
import Mathlib.Algebra.Polynomial.Degree.Lemmas
import Mathlib.Algebra.Polynomial.BigOperators
import Mathlib.Topology.Algebra.Polynomial
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Data.Int.Interval
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Topology.Order.DenselyOrdered
import Mathlib.Topology.Separation.Hausdorff
import KanVerify.KanLayer

open Set

namespace KanVerify

noncomputable section

/-! ### Knots -/

/-- The knot `t_j = a + j h` of the uniform grid with left end `a` and cell width `h`. -/
def knot (a h : ℝ) (j : ℤ) : ℝ := a + j * h

theorem knot_sub_knot (a h : ℝ) (i j : ℤ) : knot a h i - knot a h j = (i - j : ℤ) * h := by
  simp only [knot, Int.cast_sub]; ring

theorem knot_lt_knot {a h : ℝ} (hh : 0 < h) {i j : ℤ} (hij : i < j) :
    knot a h i < knot a h j := by
  have h1 : (0 : ℝ) < ((j - i : ℤ) : ℝ) := by exact_mod_cast sub_pos.mpr hij
  have h2 : knot a h j - knot a h i = (j - i : ℤ) * h := knot_sub_knot a h j i
  nlinarith

theorem knot_le_knot {a h : ℝ} (hh : 0 < h) {i j : ℤ} (hij : i ≤ j) :
    knot a h i ≤ knot a h j := by
  rcases hij.lt_or_eq with hlt | rfl
  · exact (knot_lt_knot hh hlt).le
  · exact le_rfl

theorem knot_lt_knot_iff {a h : ℝ} (hh : 0 < h) {i j : ℤ} :
    knot a h i < knot a h j ↔ i < j := by
  constructor
  · intro hlt
    by_contra hcon
    exact absurd hlt (not_lt.mpr (knot_le_knot hh (not_lt.mp hcon)))
  · exact knot_lt_knot hh

theorem knot_le_knot_iff {a h : ℝ} (hh : 0 < h) {i j : ℤ} :
    knot a h i ≤ knot a h j ↔ i ≤ j := by
  constructor
  · intro hle
    by_contra hcon
    exact absurd hle (not_le.mpr (knot_lt_knot hh (not_le.mp hcon)))
  · exact knot_le_knot hh

/-! ### B-splines (Cox–de Boor) -/

/-- The B-spline `B_{i,k}` of degree `k` on the knots `t_j`, by the Cox–de Boor
recursion
`B_{i,0} = 𝟙_{[t_i, t_{i+1})}`,
`B_{i,k+1}(x) = (x − t_i)/(t_{i+k+1} − t_i) · B_{i,k}(x)
              + (t_{i+k+2} − x)/(t_{i+k+2} − t_{i+1}) · B_{i+1,k}(x)`.
(Degree `k + 1` is written through its predecessor `k`, so `t_{i+(k+1)} = t_{i+k+1}`
and `t_{i+(k+1)+1} = t_{i+k+2}`.) -/
def bspline (a h : ℝ) : ℕ → ℤ → ℝ → ℝ
  | 0, i, x => if knot a h i ≤ x ∧ x < knot a h (i + 1) then 1 else 0
  | k + 1, i, x =>
      (x - knot a h i) / (knot a h (i + k + 1) - knot a h i) * bspline a h k i x
        + (knot a h (i + k + 2) - x) / (knot a h (i + k + 2) - knot a h (i + 1))
          * bspline a h k (i + 1) x

variable {a h : ℝ}

/-- `B_{i,k}` vanishes to the left of `t_i`. -/
theorem bspline_eq_zero_of_lt (hh : 0 < h) (k : ℕ) (i : ℤ) {x : ℝ} (hx : x < knot a h i) :
    bspline a h k i x = 0 := by
  induction k generalizing i with
  | zero =>
    simp only [bspline, ite_eq_right_iff, one_ne_zero, imp_false, not_and, not_lt]
    intro h1
    exact absurd hx (not_lt.mpr h1)
  | succ k ih =>
    simp only [bspline]
    rw [ih i hx, ih (i + 1) (hx.trans (knot_lt_knot hh (by omega)))]
    ring

/-- `B_{i,k}` vanishes from `t_{i+k+1}` on. -/
theorem bspline_eq_zero_of_ge (hh : 0 < h) (k : ℕ) (i : ℤ) {x : ℝ}
    (hx : knot a h (i + k + 1) ≤ x) : bspline a h k i x = 0 := by
  induction k generalizing i with
  | zero =>
    simp only [bspline, ite_eq_right_iff, one_ne_zero, imp_false, not_and, not_lt]
    intro _
    simpa using hx
  | succ k ih =>
    simp only [bspline]
    have h1 : knot a h (i + k + 1) ≤ x :=
      le_trans (knot_le_knot hh (by push_cast; omega)) hx
    have h2 : knot a h (i + 1 + k + 1) ≤ x := by
      have : (i + 1 + k + 1 : ℤ) = i + ((k + 1 : ℕ) : ℤ) + 1 := by push_cast; ring
      rw [this]; exact hx
    rw [ih i h1, ih (i + 1) h2]
    ring

/-- For `k ≥ 1`, `B_{i,k}` vanishes at its left knot `t_i` (so its support is the open
interval `(t_i, t_{i+k+1})`). -/
theorem bspline_knot_eq_zero (hh : 0 < h) (k : ℕ) (hk : 1 ≤ k) (i : ℤ) :
    bspline a h k i (knot a h i) = 0 := by
  obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  simp only [bspline]
  rw [bspline_eq_zero_of_lt hh k (i + 1) (knot_lt_knot hh (by omega))]
  ring

/-- The degree-1 B-spline is the hat function `max 0 (min ((x − t_i)/h) ((t_{i+2} − x)/h))`. -/
theorem bspline_one (hh : 0 < h) (i : ℤ) (x : ℝ) :
    bspline a h 1 i x = max 0 (min ((x - knot a h i) / h) ((knot a h (i + 2) - x) / h)) := by
  have e1 : knot a h (i + 1) = knot a h i + h := by simp only [knot]; push_cast; ring
  have e2 : knot a h (i + 2) = knot a h i + 2 * h := by simp only [knot]; push_cast; ring
  have e0 : knot a h (i + (0 : ℕ) + 1) = knot a h (i + 1) := by congr 1; push_cast; ring
  have e0' : knot a h (i + (0 : ℕ) + 2) = knot a h (i + 2) := by congr 1; push_cast; ring
  have e11 : knot a h (i + 1 + 1) = knot a h (i + 2) := by congr 1; ring
  simp only [bspline, e0, e0', e11]
  rw [e1, e2]
  set t := knot a h i
  have hd1 : t + h - t = h := by ring
  have hd2 : t + 2 * h - (t + h) = h := by ring
  rw [hd1, hd2]
  rcases lt_or_ge x t with hx0 | hx0
  · -- x < t_i : everything is zero
    rw [if_neg (by intro hc; linarith [hc.1]), if_neg (by intro hc; linarith [hc.1])]
    have : (x - t) / h < 0 := div_neg_of_neg_of_pos (by linarith) hh
    rw [max_eq_left (le_of_lt (lt_of_le_of_lt (min_le_left _ _) this))]
    ring
  rcases lt_or_ge x (t + h) with hx1 | hx1
  · -- t_i ≤ x < t_{i+1}
    rw [if_pos ⟨hx0, hx1⟩, if_neg (by intro hc; linarith [hc.1])]
    have hmin : min ((x - t) / h) ((t + 2 * h - x) / h) = (x - t) / h :=
      min_eq_left (by rw [div_le_div_iff_of_pos_right hh]; linarith)
    rw [hmin, max_eq_right (div_nonneg (by linarith) hh.le)]
    ring
  rcases lt_or_ge x (t + 2 * h) with hx2 | hx2
  · -- t_{i+1} ≤ x < t_{i+2}
    rw [if_neg (by intro hc; linarith [hc.2]), if_pos ⟨hx1, hx2⟩]
    have hmin : min ((x - t) / h) ((t + 2 * h - x) / h) = (t + 2 * h - x) / h :=
      min_eq_right (by rw [div_le_div_iff_of_pos_right hh]; linarith)
    rw [hmin, max_eq_right (div_nonneg (by linarith) hh.le)]
    ring
  · -- t_{i+2} ≤ x
    rw [if_neg (by intro hc; linarith [hc.2]), if_neg (by intro hc; linarith [hc.2])]
    have : (t + 2 * h - x) / h ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hh.le
    rw [max_eq_left (le_trans (min_le_right _ _) this)]
    ring

/-- For `k ≥ 1`, every `B_{i,k}` is continuous (`k = 1`: the hat function; then
induction through the Cox–de Boor recursion). -/
theorem bspline_continuous (hh : 0 < h) (k : ℕ) (hk : 1 ≤ k) (i : ℤ) :
    Continuous (bspline a h k i) := by
  induction k generalizing i with
  | zero => omega
  | succ k ih =>
    rcases Nat.eq_zero_or_pos k with rfl | hk'
    · have : bspline a h 1 i =
          fun x => max 0 (min ((x - knot a h i) / h) ((knot a h (i + 2) - x) / h)) :=
        funext (bspline_one hh i)
      rw [this]
      fun_prop
    · have ih1 := ih hk' i
      have ih2 := ih hk' (i + 1)
      have : bspline a h (k + 1) i = fun x =>
          (x - knot a h i) / (knot a h (i + k + 1) - knot a h i) * bspline a h k i x
            + (knot a h (i + k + 2) - x) / (knot a h (i + k + 2) - knot a h (i + 1))
              * bspline a h k (i + 1) x := by
        funext x; simp only [bspline]
      rw [this]
      fun_prop

/-- On the half-open knot cell `[t_j, t_{j+1})`, `B_{i,k}` coincides with a polynomial of
degree at most `k`. -/
theorem bspline_eq_poly_on_Ico (hh : 0 < h) (k : ℕ) (i j : ℤ) :
    ∃ p : Polynomial ℝ, p.natDegree ≤ k ∧
      ∀ x ∈ Ico (knot a h j) (knot a h (j + 1)), bspline a h k i x = p.eval x := by
  induction k generalizing i with
  | zero =>
    refine ⟨if i = j then 1 else 0, ?_, ?_⟩
    · split_ifs <;> simp
    · intro x hx
      simp only [bspline]
      by_cases hij : i = j
      · subst hij
        rw [if_pos ⟨hx.1, hx.2⟩, if_pos rfl, Polynomial.eval_one]
      · rw [if_neg hij, Polynomial.eval_zero, if_neg]
        rintro ⟨h1, h2⟩
        have h3 := (knot_lt_knot_iff hh).1 (h1.trans_lt hx.2)
        have h4 := (knot_lt_knot_iff hh).1 (hx.1.trans_lt h2)
        omega
  | succ k ih =>
    obtain ⟨p₁, hp₁, hp₁x⟩ := ih i
    obtain ⟨p₂, hp₂, hp₂x⟩ := ih (i + 1)
    open Polynomial in
    refine ⟨C (1 / (knot a h (i + k + 1) - knot a h i)) * ((X - C (knot a h i)) * p₁)
        + C (1 / (knot a h (i + k + 2) - knot a h (i + 1)))
          * ((C (knot a h (i + k + 2)) - X) * p₂), ?_, ?_⟩
    · refine (Polynomial.natDegree_add_le _ _).trans (max_le ?_ ?_)
      · refine (Polynomial.natDegree_C_mul_le _ _).trans ?_
        refine Polynomial.natDegree_mul_le.trans ?_
        have := Polynomial.natDegree_X_sub_C_le (knot a h i)
        omega
      · refine (Polynomial.natDegree_C_mul_le _ _).trans ?_
        refine Polynomial.natDegree_mul_le.trans ?_
        have : (Polynomial.C (knot a h (i + k + 2)) - Polynomial.X : Polynomial ℝ).natDegree ≤ 1 := by
          rw [← Polynomial.natDegree_neg, neg_sub]
          exact Polynomial.natDegree_X_sub_C_le _
        omega
    · intro x hx
      simp only [bspline, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C,
        Polynomial.eval_sub, Polynomial.eval_X]
      rw [hp₁x x hx, hp₂x x hx]
      ring

/-! ### The spline part and the edge -/

/-- The spline part `φ = ∑_{i=−k}^{G−1} c_i B_{i,k}` of an edge, with coefficients `c i`. -/
def splinePart (a h : ℝ) (G k : ℕ) (c : ℤ → ℝ) (x : ℝ) : ℝ :=
  ∑ i ∈ Finset.Ico (-(k : ℤ)) (G : ℤ), c i * bspline a h k i x

/-- `silu(x) = x / (1 + e^{−x})`. -/
def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

/-- An edge `φ_{q,p}(x) = w · silu(x) + ∑_i c_i B_{i,k}(x)` of equation (1); `w = 0` is the
no-base case. -/
def edge (a h : ℝ) (G k : ℕ) (w : ℝ) (c : ℤ → ℝ) (x : ℝ) : ℝ :=
  w * silu x + splinePart a h G k c x

theorem edge_zero (G k : ℕ) (c : ℤ → ℝ) : edge a h G k 0 c = splinePart a h G k c := by
  funext x; simp [edge]

/-- **Lemma 1, continuity.**  The spline part is continuous for `k ≥ 1`. -/
theorem splinePart_continuous (hh : 0 < h) (G k : ℕ) (hk : 1 ≤ k) (c : ℤ → ℝ) :
    Continuous (splinePart a h G k c) := by
  unfold splinePart
  exact continuous_finset_sum _ fun i _ => continuous_const.mul (bspline_continuous hh k hk i)

/-- **Lemma 1, one polynomial per knot cell.**  For `k ≥ 1`, on every closed knot cell
`[t_j, t_{j+1}]` the spline part coincides with a polynomial of degree at most `k`.
(Stated for every `j : ℤ`; the paper's knot cells are `j = −k, …, G + k − 1`.) -/
theorem splinePart_eq_poly_on_cell (hh : 0 < h) (G k : ℕ) (hk : 1 ≤ k) (c : ℤ → ℝ) (j : ℤ) :
    ∃ p : Polynomial ℝ, p.natDegree ≤ k ∧
      ∀ x ∈ Icc (knot a h j) (knot a h (j + 1)), splinePart a h G k c x = p.eval x := by
  choose P hP using fun i => bspline_eq_poly_on_Ico (a := a) hh k i j
  refine ⟨∑ i ∈ Finset.Ico (-(k : ℤ)) (G : ℤ), Polynomial.C (c i) * P i, ?_, ?_⟩
  · exact Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
      (Polynomial.natDegree_C_mul_le _ _).trans (hP i).1
  · have hIco : EqOn (splinePart a h G k c)
        (fun x => Polynomial.eval x (∑ i ∈ Finset.Ico (-(k : ℤ)) (G : ℤ), Polynomial.C (c i) * P i))
        (Ico (knot a h j) (knot a h (j + 1))) := by
      intro x hx
      simp only [splinePart, Polynomial.eval_finset_sum, Polynomial.eval_mul, Polynomial.eval_C]
      exact Finset.sum_congr rfl fun i _ => by rw [(hP i).2 x hx]
    have hcl := hIco.closure (splinePart_continuous hh G k hk c) (Polynomial.continuous _)
    rw [closure_Ico (knot_lt_knot hh (by omega)).ne] at hcl
    exact hcl

/-- **Lemma 1, left tail.**  For `k ≥ 1`, the spline part vanishes on `(−∞, t_{−k}]`. -/
theorem splinePart_eq_zero_left (hh : 0 < h) (G k : ℕ) (hk : 1 ≤ k) (c : ℤ → ℝ) {x : ℝ}
    (hx : x ≤ knot a h (-(k : ℤ))) : splinePart a h G k c x = 0 := by
  unfold splinePart
  refine Finset.sum_eq_zero fun i hi => ?_
  rw [Finset.mem_Ico] at hi
  have hxi : x ≤ knot a h i := hx.trans (knot_le_knot hh hi.1)
  rcases hxi.lt_or_eq with hlt | heq
  · rw [bspline_eq_zero_of_lt hh k i hlt, mul_zero]
  · rw [heq, bspline_knot_eq_zero hh k hk i, mul_zero]

/-- **Lemma 1, right tail.**  The spline part vanishes on `[t_{G+k}, ∞)`. -/
theorem splinePart_eq_zero_right (hh : 0 < h) (G k : ℕ) (c : ℤ → ℝ) {x : ℝ}
    (hx : knot a h (G + k) ≤ x) : splinePart a h G k c x = 0 := by
  unfold splinePart
  refine Finset.sum_eq_zero fun i hi => ?_
  rw [Finset.mem_Ico] at hi
  rw [bspline_eq_zero_of_ge hh k i (le_trans (knot_le_knot hh (by omega)) hx), mul_zero]

/-- **Lemma 1 (KANs are piecewise with zero tails), spline part.**
Let `φ = ∑_{i=−k}^{G−1} c_i B_{i,k}` be the spline part of an edge on the grid with
left end `a`, cell width `h > 0` and `G` cells, with `k ≥ 1`.  Then `φ` is continuous,
on every knot cell `[t_j, t_{j+1}]` it coincides with a polynomial of degree at most
`k`, and on the tails `(−∞, t_{−k}]` and `[t_{G+k}, ∞)` it is identically zero. -/
theorem lemma_pieces (hh : 0 < h) (G k : ℕ) (hk : 1 ≤ k) (c : ℤ → ℝ) :
    Continuous (splinePart a h G k c) ∧
    (∀ j : ℤ, ∃ p : Polynomial ℝ, p.natDegree ≤ k ∧
        ∀ x ∈ Icc (knot a h j) (knot a h (j + 1)), splinePart a h G k c x = p.eval x) ∧
    (∀ x ∈ Iic (knot a h (-(k : ℤ))), splinePart a h G k c x = 0) ∧
    (∀ x ∈ Ici (knot a h (G + k)), splinePart a h G k c x = 0) :=
  ⟨splinePart_continuous hh G k hk c, splinePart_eq_poly_on_cell hh G k hk c,
    fun _ hx => splinePart_eq_zero_left hh G k hk c hx,
    fun _ hx => splinePart_eq_zero_right hh G k c hx⟩

/-! ### The extended partition and piecewise affine functions -/

/-- The pieces of the extended partition `𝒫`: the left tail `(−∞, t_{−k}]`, the `G + 2k`
knot cells `[t_j, t_{j+1}]` for `j = −k, …, G + k − 1` (`cell m` is `j = −k + m`), and the
right tail `[t_{G+k}, ∞)`. -/
inductive Piece (G k : ℕ) where
  | leftTail : Piece G k
  | cell : Fin (G + 2 * k) → Piece G k
  | rightTail : Piece G k

/-- A piece of `𝒫` as a subset of `ℝ`. -/
def pieceSet (a h : ℝ) (G k : ℕ) : Piece G k → Set ℝ
  | .leftTail => Iic (knot a h (-(k : ℤ)))
  | .cell m => Icc (knot a h (-(k : ℤ) + (m : ℕ))) (knot a h (-(k : ℤ) + (m : ℕ) + 1))
  | .rightTail => Ici (knot a h (G + k))

/-- The pieces of `𝒫` cover `ℝ` (so `𝒫` is a partition of `ℝ` into closed pieces that
share endpoints, as in Section 3). -/
theorem pieceSet_cover (hh : 0 < h) (G k : ℕ) (x : ℝ) : ∃ P : Piece G k, x ∈ pieceSet a h G k P := by
  by_cases h1 : x ≤ knot a h (-(k : ℤ))
  · exact ⟨.leftTail, h1⟩
  by_cases h2 : knot a h (G + k) ≤ x
  · exact ⟨.rightTail, h2⟩
  push Not at h1 h2
  set j : ℤ := ⌊(x - a) / h⌋ with hj
  have hj1 : knot a h j ≤ x := by
    have := Int.floor_le ((x - a) / h)
    rw [le_div_iff₀ hh] at this
    simp only [knot]; linarith
  have hj2 : x < knot a h (j + 1) := by
    have := Int.lt_floor_add_one ((x - a) / h)
    rw [div_lt_iff₀ hh] at this
    simp only [knot]; push_cast; linarith
  have hlo : -(k : ℤ) ≤ j := by
    have := (knot_lt_knot_iff hh).1 (h1.trans hj2)
    omega
  have hhi : j < G + k := by
    have := (knot_lt_knot_iff hh).1 (hj1.trans_lt h2)
    omega
  refine ⟨.cell ⟨(j + k).toNat, by omega⟩, ?_⟩
  simp only [pieceSet]
  have hcast : (((j + k).toNat : ℕ) : ℤ) = j + k := Int.toNat_of_nonneg (by omega)
  rw [hcast]
  have e1 : (-(k : ℤ) + (j + k)) = j := by ring
  rw [e1]
  exact ⟨hj1, hj2.le⟩

/-- `f` is affine on every piece of the extended partition `𝒫`. -/
def PiecewiseAffineOn (a h : ℝ) (G k : ℕ) (f : ℝ → ℝ) : Prop :=
  ∀ P : Piece G k, ∃ α β : ℝ, ∀ x ∈ pieceSet a h G k P, f x = α * x + β

/-- **Lemma 1, consequence for edges.**  With `k = 1` and no base branch (`w = 0`), every
edge is continuous piecewise affine: continuous, and affine on every piece of `𝒫`. -/
theorem edge_deg1_noBase_piecewiseAffine (hh : 0 < h) (G : ℕ) (c : ℤ → ℝ) :
    Continuous (edge a h G 1 0 c) ∧ PiecewiseAffineOn a h G 1 (edge a h G 1 0 c) := by
  rw [edge_zero]
  refine ⟨splinePart_continuous hh G 1 le_rfl c, ?_⟩
  intro P
  cases P with
  | leftTail =>
    refine ⟨0, 0, fun x hx => ?_⟩
    rw [splinePart_eq_zero_left hh G 1 le_rfl c hx]; ring
  | rightTail =>
    refine ⟨0, 0, fun x hx => ?_⟩
    rw [splinePart_eq_zero_right hh G 1 c hx]; ring
  | cell m =>
    obtain ⟨p, hp, hpx⟩ := splinePart_eq_poly_on_cell hh G 1 le_rfl c (-(1 : ℤ) + (m : ℕ))
    obtain ⟨α, β, rfl⟩ := Polynomial.exists_eq_X_add_C_of_natDegree_le_one hp
    refine ⟨α, β, fun x hx => ?_⟩
    have hx' : x ∈ Icc (knot a h (-(1 : ℤ) + (m : ℕ))) (knot a h (-(1 : ℤ) + (m : ℕ) + 1)) := by
      simpa [pieceSet] using hx
    rw [hpx x hx']
    simp

/-- **Lemma 1, consequence for layers.**  With `k = 1` and `w ≡ 0`, every KAN layer
`x ↦ (∑_p φ_{q,p}(x_p))_q` is continuous piecewise affine: continuous, and on every
product of pieces of `𝒫` (one piece `J p` per input node `p`) equal to an affine map
`x ↦ A x + b`, written `(∑ p, s q p * x p) + ∑ p, β q p` with `A q p = s q p`,
`b q = ∑ p, β q p`. -/
theorem kanLayer_deg1_noBase_piecewiseAffine {m n : Type*} [Fintype n]
    (hh : 0 < h) (G : ℕ) (c : m → n → ℤ → ℝ) :
    Continuous (kanLayer fun q p => edge a h G 1 0 (c q p)) ∧
    ∀ J : n → Piece G 1, ∃ s β : m → n → ℝ, ∀ x : n → ℝ,
      (∀ p, x p ∈ pieceSet a h G 1 (J p)) →
      ∀ q, kanLayer (fun q p => edge a h G 1 0 (c q p)) x q =
        (∑ p, s q p * x p) + ∑ p, β q p := by
  constructor
  · refine continuous_pi fun q => ?_
    unfold kanLayer
    exact continuous_finset_sum _ fun p _ =>
      (edge_deg1_noBase_piecewiseAffine hh G (c q p)).1.comp (continuous_apply p)
  · intro J
    have haff : ∀ q p, ∃ α β : ℝ, ∀ x ∈ pieceSet a h G 1 (J p), edge a h G 1 0 (c q p) x = α * x + β :=
      fun q p => (edge_deg1_noBase_piecewiseAffine hh G (c q p)).2 (J p)
    choose s β hsβ using haff
    refine ⟨s, β, fun x hx q => ?_⟩
    unfold kanLayer
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun p _ => hsβ q p (x p) (hx p)

end

end KanVerify

#print axioms KanVerify.lemma_pieces
#print axioms KanVerify.edge_deg1_noBase_piecewiseAffine
#print axioms KanVerify.kanLayer_deg1_noBase_piecewiseAffine
#print axioms KanVerify.pieceSet_cover
