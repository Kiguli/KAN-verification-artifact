/-
Bridge from Lemma 1 (B-splines, `BSpline`) to Lemma 2 (iii) (`CaseSplits`) and
Theorem 1 (`ExactReach`): the statements of the paper for *actual* B-spline
KANs, with no piecewise hypothesis left.

`BSpline` defines the uniform knots `knot a h j = a + j h` (`j : ℤ`), the
Cox–de Boor basis `bspline a h k i`, the spline part
`splinePart a h G k c = ∑_{i=-k}^{G-1} c_i B_{i,k}`, the edge
`edge a h G k w c = w·silu + splinePart`, and proves **Lemma 1**
(`lemma_pieces`).  `CaseSplits` and `ExactReach` take the conclusion of
Lemma 1 as the hypothesis `KnotPartition.PiecewisePolyZeroTails`.  Here:

* `KnotPartition.ofGrid a h hh G k` is the extended partition of the grid with
  left end `a`, cell width `h` and `G` cells for degree `k`: its knots are
  `t i = knot a h (i - k)`, `i = 0, …, G + 2k`, i.e. the paper's
  `t_{-k}, …, t_{G+k}` (`ofGrid_t_castSucc`, `ofGrid_t_succ`, `ofGrid_t_zero`,
  `ofGrid_t_last`); `uniform_eq_ofGrid` identifies it with
  `KnotPartition.uniform a b` for `h = (b - a)/G`.
* `splinePart_piecewisePolyZeroTails`: for `k ≥ 1` the B-spline spline part
  satisfies `PiecewisePolyZeroTails` on `ofGrid a h hh G k` (this is Lemma 1
  read in the vocabulary of Lemma 2 / Theorem 1).
* `caseSplits_silu_eq`, `kanEdge_eq_edge`: the two SiLU definitions agree
  (`rfl`), and `kanEdge w (splinePart …) = edge a h G k w c`.
* **Lemma 2 (iii) for B-spline edges**, `regionStar_edge_poly_bspline`.
* **Theorem 1 for degree-1 no-base B-spline KANs**, `BSplineNet.exact_reach`:
  a `BSplineNet` is a list of `BSplineLayer1` (grid `a, h > 0, G`, coefficients
  `c q p : ℤ → ℝ`; every edge is `edge a h G 1 0 (c q p)`), evaluated purely
  from the B-spline edges (`BSplineNet.eval`); the frontier is that of the
  corresponding `KanNet` (`BSplineNet.toKanNet`, built with
  `AffineLayer.ofDegreeOneNoBase`), and the conclusion is that of
  `KanNet.exact_reach` with `N.eval` the B-spline network's own function.
  `BSplineNet.witness` is Corollary 1 for the same networks.
-/
import KanVerify.BSpline
import KanVerify.Witness

open Matrix

namespace KanVerify

/-! ### The extended partition of a B-spline grid -/

namespace KnotPartition

/-- The extended partition `𝒫` of the grid with left end `a`, cell width `h ≥ 0`,
`G` cells and degree `k`: the `G + 2k` knot cells between the knots
`t_{-k}, …, t_{G+k}` of `BSpline`, reindexed `t i = knot a h (i - k)`. -/
noncomputable def ofGrid (a h : ℝ) (hh : 0 ≤ h) (G k : ℕ) : KnotPartition where
  M := G + 2 * k
  t := fun i => knot a h (((i : ℕ) : ℤ) - k)
  mono := by
    intro i j hij
    simp only [knot]
    have : ((((i : ℕ) : ℤ) - k : ℤ) : ℝ) ≤ ((((j : ℕ) : ℤ) - k : ℤ) : ℝ) := by
      have : ((i : ℕ) : ℤ) ≤ ((j : ℕ) : ℤ) := by exact_mod_cast hij
      exact_mod_cast (by omega : ((i : ℕ) : ℤ) - k ≤ ((j : ℕ) : ℤ) - k)
    nlinarith

variable (a h : ℝ) (hh : 0 ≤ h) (G k : ℕ)

@[simp] theorem ofGrid_M : (ofGrid a h hh G k).M = G + 2 * k := rfl

theorem ofGrid_t_castSucc (j : Fin (ofGrid a h hh G k).M) :
    (ofGrid a h hh G k).t j.castSucc = knot a h (((j : ℕ) : ℤ) - k) := rfl

theorem ofGrid_t_succ (j : Fin (ofGrid a h hh G k).M) :
    (ofGrid a h hh G k).t j.succ = knot a h (((j : ℕ) : ℤ) - k + 1) := by
  show knot a h (((j.succ : ℕ) : ℤ) - k) = _
  rw [Fin.val_succ]
  congr 1
  push_cast
  ring

theorem ofGrid_t_zero : (ofGrid a h hh G k).t 0 = knot a h (-(k : ℤ)) := by
  show knot a h ((((0 : Fin (G + 2 * k + 1)) : ℕ) : ℤ) - k) = _
  simp

theorem ofGrid_t_last :
    (ofGrid a h hh G k).t (Fin.last (ofGrid a h hh G k).M) = knot a h ((G : ℤ) + k) := by
  show knot a h (((Fin.last (G + 2 * k) : ℕ) : ℤ) - k) = _
  rw [Fin.val_last]
  congr 1
  push_cast
  ring

/-- The paper's grid `[a, b]` of `G` cells: `uniform a b` is `ofGrid a ((b-a)/G)`. -/
theorem uniform_eq_ofGrid (a b : ℝ) (hab : a ≤ b) (G k : ℕ) :
    uniform a b hab G k =
      ofGrid a ((b - a) / G) (div_nonneg (sub_nonneg.mpr hab) (Nat.cast_nonneg G)) G k := by
  unfold uniform ofGrid
  congr 1
  funext j
  simp only [knot]
  push_cast
  ring

end KnotPartition

/-! ### Lemma 1 in the vocabulary of Lemma 2 and Theorem 1 -/

variable {a h : ℝ}

/-- **Lemma 1 ⇒ the hypothesis of Lemma 2 (iii) and Theorem 1.**  For `k ≥ 1`
the B-spline spline part `∑_{i=-k}^{G-1} c_i B_{i,k}` is a polynomial of degree
at most `k` on every knot cell of `ofGrid a h G k` and zero on both tails. -/
theorem splinePart_piecewisePolyZeroTails (hh : 0 < h) (G k : ℕ) (hk : 1 ≤ k) (c : ℤ → ℝ) :
    (KnotPartition.ofGrid a h hh.le G k).PiecewisePolyZeroTails k (splinePart a h G k c) where
  cell := fun j => by
    obtain ⟨p, hp, hpx⟩ := splinePart_eq_poly_on_cell hh G k hk c (((j : ℕ) : ℤ) - k)
    refine ⟨p, hp, fun x hx => hpx x ?_⟩
    rwa [KnotPartition.ofGrid_t_castSucc, KnotPartition.ofGrid_t_succ] at hx
  lower := fun x hx => by
    rw [KnotPartition.ofGrid_t_zero] at hx
    exact splinePart_eq_zero_left hh G k hk c hx
  upper := fun x hx => by
    rw [KnotPartition.ofGrid_t_last] at hx
    exact splinePart_eq_zero_right hh G k c hx

/-- The two definitions of SiLU coincide. -/
theorem caseSplits_silu_eq : CaseSplits.silu = silu := rfl

/-- The abstract edge of `CaseSplits` with a B-spline spline part is the
B-spline edge of `BSpline`. -/
theorem kanEdge_eq_edge (G k : ℕ) (w : ℝ) (c : ℤ → ℝ) :
    kanEdge w (splinePart a h G k c) = edge a h G k w c := rfl

/-! ### Lemma 2 (iii) for B-spline edges -/

/-- **Lemma 2 (iii) for B-spline KAN edges.**  For a layer on the grid
`(a, h > 0, G)` of degree `k ≥ 1`, whose edges are `φ_{q,p} = edge a h G k w_{q,p} c_{q,p}`
(`= w_{q,p}·silu + ∑_i c_{q,p,i} B_{i,k}`), on every region star `Θ_J` every edge
equals `w_{q,p}·silu + ρ_{q,p}` for a polynomial `ρ_{q,p}` of degree at most `k`. -/
theorem regionStar_edge_poly_bspline {m n κ π : Type*} [Fintype n] [DecidableEq n] [Fintype κ]
    (hh : 0 < h) (G k : ℕ) (hk : 1 ≤ k) (Θ : StarSet n κ π)
    (w : m → n → ℝ) (c : m → n → ℤ → ℝ) (J : n → Fin (G + 2 * k) ⊕ Bool) :
    ∀ q p, ∃ ρ : Polynomial ℝ, ρ.natDegree ≤ k ∧
      ∀ x ∈ (Θ.regionStar (fun p => (KnotPartition.ofGrid a h hh.le G k).piece (J p))).set,
        edge a h G k (w q p) (c q p) (x p) = w q p * silu (x p) + ρ.eval (x p) :=
  regionStar_edge_poly (KnotPartition.ofGrid a h hh.le G k) k Θ w
    (fun q p => splinePart a h G k (c q p))
    (fun q p => splinePart_piecewisePolyZeroTails hh G k hk (c q p)) J

/-! ### Theorem 1 for degree-1 no-base B-spline KANs -/

/-- A **degree-1 no-base B-spline KAN layer** with `n` inputs and `m` outputs:
grid with left end `a`, cell width `h > 0` and `G` cells, and B-spline
coefficients `c q p i` (`i = -1, …, G-1` are used).  Its edges are
`φ_{q,p} = edge a h G 1 0 (c q p) = ∑_i c_{q,p,i} B_{i,1}`. -/
structure BSplineLayer1 (n m : ℕ) where
  /-- Left end of the grid. -/
  a : ℝ
  /-- Cell width. -/
  h : ℝ
  hh : 0 < h
  /-- Number of grid cells. -/
  G : ℕ
  /-- B-spline coefficients of each edge. -/
  c : Fin m → Fin n → ℤ → ℝ

namespace BSplineLayer1

variable {n m : ℕ}

/-- The paper's grid `[a, b]` of `G ≥ 1` cells of width `h = (b - a)/G`. -/
noncomputable def ofInterval (a b : ℝ) (hab : a < b) (G : ℕ) (hG : 0 < G)
    (c : Fin m → Fin n → ℤ → ℝ) : BSplineLayer1 n m :=
  ⟨a, (b - a) / G, div_pos (sub_pos.mpr hab) (Nat.cast_pos.mpr hG), G, c⟩

/-- The edges `φ_{q,p} = edge a h G 1 0 (c q p)` (degree 1, no base branch). -/
noncomputable def edges (L : BSplineLayer1 n m) : Fin m → Fin n → ℝ → ℝ :=
  fun q p => edge L.a L.h L.G 1 0 (L.c q p)

/-- The layer as a function, Eq. (1): `L(x)_q = ∑_p φ_{q,p}(x_p)`. -/
noncomputable def eval (L : BSplineLayer1 n m) : (Fin n → ℝ) → Fin m → ℝ := kanLayer L.edges

/-- The layer as an `AffineLayer` of `ExactReach`, via Lemma 1 with `k = 1`. -/
noncomputable def toAffineLayer (L : BSplineLayer1 n m) : AffineLayer n m :=
  AffineLayer.ofDegreeOneNoBase (KnotPartition.ofGrid L.a L.h L.hh.le L.G 1)
    (fun q p => splinePart L.a L.h L.G 1 (L.c q p))
    (fun q p => splinePart_piecewisePolyZeroTails L.hh L.G 1 le_rfl (L.c q p))

/-- The `AffineLayer` has exactly the B-spline edges. -/
theorem toAffineLayer_φ (L : BSplineLayer1 n m) : L.toAffineLayer.φ = L.edges := rfl

/-- The `AffineLayer` computes exactly the B-spline layer. -/
theorem toAffineLayer_eval (L : BSplineLayer1 n m) : L.toAffineLayer.eval = L.eval := rfl

end BSplineLayer1

/-- A **degree-1 no-base B-spline KAN** `N = L_D ∘ ⋯ ∘ L_1 : ℝⁿ → ℝᵒ`: a list of
`BSplineLayer1` layers, each with its own grid and coefficients; `cons L N`
applies `L` first and then `N`. -/
inductive BSplineNet : ℕ → ℕ → Type
  | nil {n : ℕ} : BSplineNet n n
  | cons {n m o : ℕ} (L : BSplineLayer1 n m) (N : BSplineNet m o) : BSplineNet n o

namespace BSplineNet

/-- The network as a function, computed from the B-spline edges only. -/
noncomputable def eval : {n o : ℕ} → BSplineNet n o → (Fin n → ℝ) → (Fin o → ℝ)
  | _, _, .nil, x => x
  | _, _, .cons L N, x => N.eval (L.eval x)

/-- The number of layers `D`. -/
def depth : {n o : ℕ} → BSplineNet n o → ℕ
  | _, _, .nil => 0
  | _, _, .cons _ N => N.depth + 1

/-- The corresponding `KanNet` of `ExactReach` (same layers, as `AffineLayer`s). -/
noncomputable def toKanNet : {n o : ℕ} → BSplineNet n o → KanNet n o
  | _, _, .nil => .nil
  | _, _, .cons L N => .cons L.toAffineLayer N.toKanNet

/-- The `KanNet` computes exactly the B-spline network. -/
theorem eval_toKanNet : ∀ {n o : ℕ} (N : BSplineNet n o), N.toKanNet.eval = N.eval
  | _, _, .nil => rfl
  | _, _, .cons L N => by
    funext x
    show N.toKanNet.eval (L.toAffineLayer.eval x) = N.eval (L.eval x)
    rw [eval_toKanNet N, BSplineLayer1.toAffineLayer_eval]

variable {n₀ C : ℕ}

/-- The list `𝓕_D` of Theorem 1 for the B-spline network: `𝓕_0 = (⟨0, I, 𝔹⟩)`
propagated through its layers by the construction of `ExactReach`. -/
noncomputable def exactFrontier (N : BSplineNet n₀ C) (lo hi : Fin n₀ → ℝ) : List (Entry n₀ C) :=
  N.toKanNet.exactFrontier lo hi

/-- **Theorem 1 (exact degree-1 reachability) for B-spline KANs.**  Let `N` be a
degree-1 no-base B-spline KAN (`BSplineNet`: Cox–de Boor B-spline edges on
per-layer uniform grids, no base branch), `𝔹 = [lo, hi]` a box, and
`𝓕_D = exactFrontier N lo hi`.  Then every entry `Ω_i = ⟨c_i, V_i, P_i⟩` of `𝓕_D`
satisfies `P_i ⊆ 𝔹` and `N(α) = c_i + V_i α` for all `α ∈ P_i`; the `P_i` cover
`𝔹`; and `⋃_i Ω_i = N(𝔹)`.  No piecewise hypothesis: Lemma 1 is used. -/
theorem exact_reach (N : BSplineNet n₀ C) (lo hi : Fin n₀ → ℝ) :
    (∀ e ∈ N.exactFrontier lo hi,
        e.2.pred ⊆ Set.Icc lo hi ∧ ∀ α ∈ e.2.pred, N.eval α = e.2.c + e.2.V *ᵥ α) ∧
    (∀ α ∈ Set.Icc lo hi, ∃ e ∈ N.exactFrontier lo hi, α ∈ e.2.pred) ∧
    (⋃ e ∈ N.exactFrontier lo hi, e.2.set) = N.eval '' Set.Icc lo hi := by
  have h := N.toKanNet.exact_reach lo hi
  rw [eval_toKanNet] at h
  exact h

/-- **Corollary 1 (decision procedure with counterexamples) for B-spline KANs**:
`witness` of `Witness` for a `BSplineNet`, with `N.eval` the B-spline network. -/
theorem witness (N : BSplineNet n₀ C) (lo hi : Fin n₀ → ℝ) (hB : (Set.Icc lo hi).Nonempty)
    (ystar : Fin C) :
    (N.eval '' Set.Icc lo hi ⊆ robustProp ystar ↔
        ∀ e ∈ N.exactFrontier lo hi, ∀ j, j ≠ ystar → 0 < mu e ystar j) ∧
    (∀ e ∈ N.exactFrontier lo hi, ∀ j, j ≠ ystar → mu e ystar j < 0 →
        ∀ α ∈ e.2.pred, IsMinOn (marginFun e ystar j) e.2.pred α →
          α ∈ Set.Icc lo hi ∧ N.eval α ystar < N.eval α j) ∧
    ((∀ e ∈ N.exactFrontier lo hi, ∀ j, j ≠ ystar → 0 ≤ mu e ystar j) →
      (∃ e ∈ N.exactFrontier lo hi, ∃ j, j ≠ ystar ∧ mu e ystar j = 0) →
        ¬ N.eval '' Set.Icc lo hi ⊆ robustProp ystar ∧
        ∀ x ∈ Set.Icc lo hi, ∀ j, j ≠ ystar → N.eval x j ≤ N.eval x ystar) := by
  have h := KanVerify.witness N.toKanNet lo hi hB ystar
  rw [eval_toKanNet] at h
  exact h

end BSplineNet

end KanVerify

#print axioms KanVerify.splinePart_piecewisePolyZeroTails
#print axioms KanVerify.regionStar_edge_poly_bspline
#print axioms KanVerify.BSplineNet.exact_reach
#print axioms KanVerify.BSplineNet.witness
