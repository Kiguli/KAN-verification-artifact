/-
Proposition 1 of the paper ("unsound extrapolation"): replacing the zero tails of
the edges of a degree-1 no-base KAN by the affine continuations of the adjacent
knot cells can turn a violated property into a (falsely) verified one.

Formal model (every Lean notion ↔ paper notion):
* `Layer1 n m`: a degree-1 no-base KAN layer `ℝⁿ → ℝᵐ`, with its per-layer grid
  (left end `a`, cell width `h > 0`, `G` cells) and B-spline coefficients
  `c q p i` (`i = −1, …, G − 1`) on every edge `(q, p)`.  Its edges are
  `splinePart a h G 1 (c q p) = ∑_{i=−1}^{G−1} c q p i · B_{i,1}` (equation (1)
  with `k = 1` and `w ≡ 0`, see `BSpline.lean`) and the layer map is `kanLayer`
  of `KanLayer.lean` (node `q` sums its incoming edges).
* `Kan1 n m`: a degree-1 no-base KAN `N = L_D ∘ ⋯ ∘ L_1` (`D ≥ 1` layers), with
  `Kan1.eval` its map `ℝⁿ → ℝᵐ`.
* `tailExtrapolate a h G φ`: the edge `φ` on the extended grid `[t_{−1}, t_{G+1}]`,
  and on each tail the affine function through the two endpoint values of the
  adjacent knot cell (`[t_{−1}, t_0]` on the left, `[t_G, t_{G+1}]` on the right).
  Whenever `φ` is affine on that knot cell, as a degree-1 spline part is by
  Lemma 1, this is exactly the affine continuation of the cell
  (`tailExtrapolate_right_of_affine`, `tailExtrapolate_left_of_affine`), so
  `Kan1.evalTilde` is the network `Ñ` of Proposition 1: every edge of every layer
  has its zero tails replaced by the affine continuations of the adjacent cells.
* `box lo hi` (from `SoundCompose.lean`) is the input box `𝔹 = [lo, hi] ⊆ ℝⁿ`; the property `Π` is the
  linear property with the single strict row `∑_q H_q y_q < g`
  (`{y : y > σh/2}` in the paper's proof, i.e. `H = (−1)`, `g = −σh/2`).

`prop_tails` is the paper's construction for every grid and every `σ > 0`;
`exists_unsound_extrapolation` is Proposition 1 as stated.
-/
import KanVerify.BSpline
import KanVerify.SoundCompose

open Set

namespace KanVerify

noncomputable section

/-! ### Degree-1 no-base KANs -/

/-- A degree-1 no-base KAN layer `ℝⁿ → ℝᵐ`: grid `(a, h, G)` and coefficients `c q p i`
on edge `(q, p)`. -/
structure Layer1 (n m : ℕ) where
  a : ℝ
  h : ℝ
  hpos : 0 < h
  G : ℕ
  c : Fin m → Fin n → ℤ → ℝ

/-- The tail extrapolation of a degree-1 edge `φ` on the grid `(a, h, G)`: `φ` itself on the
extended grid `[t_{−1}, t_{G+1}]`, and on each tail the line through the two endpoint
values of the adjacent knot cell. -/
def tailExtrapolate (a h : ℝ) (G : ℕ) (φ : ℝ → ℝ) (x : ℝ) : ℝ :=
  if x < knot a h (-1) then
    φ (knot a h (-1)) + (φ (knot a h 0) - φ (knot a h (-1))) / h * (x - knot a h (-1))
  else if knot a h (G + 1) < x then
    φ (knot a h G) + (φ (knot a h (G + 1)) - φ (knot a h G)) / h * (x - knot a h G)
  else φ x

namespace Layer1

variable {n m : ℕ}

/-- Edge `(q, p)`: the spline part `∑_{i=−1}^{G−1} c q p i · B_{i,1}` (no base branch). -/
def edge (L : Layer1 n m) (q : Fin m) (p : Fin n) : ℝ → ℝ :=
  splinePart L.a L.h L.G 1 (L.c q p)

/-- The layer map `x ↦ (∑_p φ_{q,p}(x_p))_q`. -/
def eval (L : Layer1 n m) : (Fin n → ℝ) → (Fin m → ℝ) := kanLayer L.edge

/-- Edge `(q, p)` with its zero tails replaced by the affine continuations. -/
def edgeTilde (L : Layer1 n m) (q : Fin m) (p : Fin n) : ℝ → ℝ :=
  tailExtrapolate L.a L.h L.G (L.edge q p)

/-- The layer map with every edge tail-extrapolated. -/
def evalTilde (L : Layer1 n m) : (Fin n → ℝ) → (Fin m → ℝ) := kanLayer L.edgeTilde

end Layer1

/-- A degree-1 no-base KAN: a composition of `D ≥ 1` layers `L_D ∘ ⋯ ∘ L_1`
(`single L₁` is `D = 1`; `cons L₁ N` prepends `L₁` to the network `N`). -/
inductive Kan1 : ℕ → ℕ → Type
  | single {n m : ℕ} (L : Layer1 n m) : Kan1 n m
  | cons {n m o : ℕ} (L : Layer1 n m) (N : Kan1 m o) : Kan1 n o

namespace Kan1

/-- The network map `N = L_D ∘ ⋯ ∘ L_1`. -/
def eval : {n m : ℕ} → Kan1 n m → (Fin n → ℝ) → (Fin m → ℝ)
  | _, _, single L => L.eval
  | _, _, cons L N => N.eval ∘ L.eval

/-- The network `Ñ`: every edge of every layer with its zero tails replaced by the affine
continuations of the adjacent knot cells. -/
def evalTilde : {n m : ℕ} → Kan1 n m → (Fin n → ℝ) → (Fin m → ℝ)
  | _, _, single L => L.evalTilde
  | _, _, cons L N => N.evalTilde ∘ L.evalTilde

end Kan1

/-! ### `tailExtrapolate` is the affine continuation of the boundary knot cells -/

variable {a h : ℝ}

/-- On the extended grid the tail extrapolation is the edge itself. -/
theorem tailExtrapolate_of_mem (G : ℕ) (φ : ℝ → ℝ) {x : ℝ}
    (hx : x ∈ Icc (knot a h (-1)) (knot a h (G + 1))) : tailExtrapolate a h G φ x = φ x := by
  unfold tailExtrapolate
  rw [if_neg (not_lt.mpr hx.1), if_neg (not_lt.mpr hx.2)]

/-- If `φ` is affine on the last knot cell `[t_G, t_{G+1}]`, the tail extrapolation is that
affine function on the whole right tail `[t_{G+1}, ∞)`. -/
theorem tailExtrapolate_right_of_affine (hh : 0 < h) (G : ℕ) (φ : ℝ → ℝ) {α β : ℝ}
    (hφ : ∀ x ∈ Icc (knot a h G) (knot a h (G + 1)), φ x = α * x + β) {x : ℝ}
    (hx : knot a h (G + 1) ≤ x) : tailExtrapolate a h G φ x = α * x + β := by
  have hlt : knot a h (-1) < knot a h (G + 1) := knot_lt_knot hh (by omega)
  have hcell : knot a h (G + 1) = knot a h G + h := by simp only [knot]; push_cast; ring
  have hG : φ (knot a h G) = α * knot a h G + β :=
    hφ _ ⟨le_rfl, (knot_le_knot hh (by omega))⟩
  have hG1 : φ (knot a h (G + 1)) = α * knot a h (G + 1) + β :=
    hφ _ ⟨knot_le_knot hh (by omega), le_rfl⟩
  unfold tailExtrapolate
  rw [if_neg (not_lt.mpr (hlt.le.trans hx))]
  rcases hx.lt_or_eq with hgt | heq
  · rw [if_pos hgt, hG, hG1, hcell]
    field_simp
    ring
  · rw [if_neg (not_lt.mpr heq.ge), ← heq, hG1]

/-- If `φ` is affine on the first knot cell `[t_{−1}, t_0]`, the tail extrapolation is that
affine function on the whole left tail `(−∞, t_{−1}]`. -/
theorem tailExtrapolate_left_of_affine (hh : 0 < h) (G : ℕ) (φ : ℝ → ℝ) {α β : ℝ}
    (hφ : ∀ x ∈ Icc (knot a h (-1)) (knot a h 0), φ x = α * x + β) {x : ℝ}
    (hx : x ≤ knot a h (-1)) : tailExtrapolate a h G φ x = α * x + β := by
  have hcell : knot a h 0 = knot a h (-1) + h := by simp only [knot]; push_cast; ring
  have h0 : φ (knot a h 0) = α * knot a h 0 + β :=
    hφ _ ⟨knot_le_knot hh (by omega), le_rfl⟩
  have hm1 : φ (knot a h (-1)) = α * knot a h (-1) + β :=
    hφ _ ⟨le_rfl, knot_le_knot hh (by omega)⟩
  unfold tailExtrapolate
  rcases hx.lt_or_eq with hlt | heq
  · rw [if_pos hlt, h0, hm1, hcell]
    field_simp
    ring
  · have hlt : knot a h (-1) < knot a h (G + 1) := knot_lt_knot hh (by omega)
    rw [heq, if_neg (lt_irrefl _), if_neg (not_lt.mpr hlt.le), hm1]

/-! ### The construction of the proof of Proposition 1 -/

/-- The one-edge KAN of the proof of Proposition 1: the `[1,1]` network `N = φ` with `k = 1`,
`w = 0`, grid `(a, h, G)`, coefficient `c_{G−1} = −σ h` and all other coefficients `0`. -/
def tailsExample (a h : ℝ) (hh : 0 < h) (G : ℕ) (σ : ℝ) : Kan1 1 1 :=
  .single ⟨a, h, hh, G, fun _ _ i => if i = (G : ℤ) - 1 then -σ * h else 0⟩

/-- The edge of `tailsExample`, as a function. -/
theorem tailsExample_edge (G : ℕ) (σ : ℝ) (x : ℝ) :
    splinePart a h G 1 (fun i : ℤ => if i = (G : ℤ) - 1 then -σ * h else 0) x
      = -σ * h * bspline a h 1 ((G : ℤ) - 1) x := by
  unfold splinePart
  rw [Finset.sum_eq_single_of_mem ((G : ℤ) - 1)]
  · simp
  · rw [Finset.mem_Ico]; push_cast; omega
  · intro i _ hi
    simp only [if_neg hi, zero_mul]

/-- On the last knot cell `[t_G, t_{G+1}]` the edge of `tailsExample` is `σ (x − t_{G+1})`. -/
theorem tailsExample_edge_lastCell (hh : 0 < h) (G : ℕ) (σ : ℝ) {x : ℝ}
    (hx : x ∈ Icc (knot a h G) (knot a h (G + 1))) :
    splinePart a h G 1 (fun i : ℤ => if i = (G : ℤ) - 1 then -σ * h else 0) x
      = σ * x + (-σ * knot a h (G + 1)) := by
  rw [tailsExample_edge G σ x, bspline_one hh]
  have e1 : knot a h ((G : ℤ) - 1 + 2) = knot a h (G + 1) := by congr 1; ring
  have e2 : knot a h ((G : ℤ) - 1) = knot a h G - h := by simp only [knot]; push_cast; ring
  have e3 : knot a h (G + 1) = knot a h G + h := by simp only [knot]; push_cast; ring
  rw [e1, e2]
  obtain ⟨hx1, hx2⟩ := hx
  have hmin : min ((x - (knot a h G - h)) / h) ((knot a h (G + 1) - x) / h)
      = (knot a h (G + 1) - x) / h := by
    apply min_eq_right
    rw [div_le_div_iff_of_pos_right hh]
    rw [e3] at hx2 ⊢
    linarith
  rw [hmin, max_eq_right (div_nonneg (by linarith) hh.le)]
  field_simp
  ring

/-- **Proposition 1 (unsound extrapolation), the paper's construction.**
For every grid `(a, h, G)` with `h > 0` and every `σ > 0`: the degree-1 no-base `[1,1]` KAN
`N` with `c_{G−1} = −σ h` (all other coefficients `0`), the box
`𝔹 = [t_{G+1} + h, t_{G+1} + 2h]` and the property `Π = {y : y > σh/2}` satisfy
`N(𝔹) ∩ Π = ∅`, whereas the tail-extrapolated network `Ñ` satisfies `Ñ(𝔹) ⊆ Π`
(indeed `N(𝔹) = {0}` and `Ñ(𝔹) = [σh, 2σh]`). -/
theorem prop_tails (a h : ℝ) (hh : 0 < h) (G : ℕ) (σ : ℝ) (hσ : 0 < σ) :
    (tailsExample a h hh G σ).eval ''
        box (fun _ : Fin 1 => knot a h (G + 1) + h) (fun _ => knot a h (G + 1) + 2 * h)
      ∩ {y : Fin 1 → ℝ | σ * h / 2 < y 0} = ∅ ∧
    (tailsExample a h hh G σ).evalTilde ''
        box (fun _ : Fin 1 => knot a h (G + 1) + h) (fun _ => knot a h (G + 1) + 2 * h)
      ⊆ {y : Fin 1 → ℝ | σ * h / 2 < y 0} := by
  have hσh : 0 < σ * h := mul_pos hσ hh
  -- the edge, on the box: `N` is zero, `Ñ` is `σ (x − t_{G+1})`
  have hN : ∀ x : Fin 1 → ℝ,
      x ∈ box (fun _ : Fin 1 => knot a h (G + 1) + h) (fun _ => knot a h (G + 1) + 2 * h) →
      (tailsExample a h hh G σ).eval x 0 = 0 := by
    intro x hx
    have hx0 := (mem_box.1 hx) 0
    simp only [tailsExample, Kan1.eval, Layer1.eval, kanLayer, Layer1.edge, Fin.sum_univ_one]
    apply splinePart_eq_zero_right hh G 1
    push_cast
    linarith [hx0.1]
  have hNt : ∀ x : Fin 1 → ℝ,
      x ∈ box (fun _ : Fin 1 => knot a h (G + 1) + h) (fun _ => knot a h (G + 1) + 2 * h) →
      (tailsExample a h hh G σ).evalTilde x 0 = σ * x 0 + (-σ * knot a h (G + 1)) := by
    intro x hx
    have hx0 := (mem_box.1 hx) 0
    simp only [tailsExample, Kan1.evalTilde, Layer1.evalTilde, kanLayer, Layer1.edgeTilde,
      Layer1.edge, Fin.sum_univ_one]
    exact tailExtrapolate_right_of_affine hh G _ (fun y hy => tailsExample_edge_lastCell hh G σ hy)
      (by linarith [hx0.1])
  constructor
  · rw [Set.eq_empty_iff_forall_notMem]
    rintro y ⟨⟨x, hx, rfl⟩, hy⟩
    simp only [Set.mem_setOf_eq] at hy
    rw [hN x hx] at hy
    linarith
  · rintro y ⟨x, hx, rfl⟩
    simp only [Set.mem_setOf_eq]
    rw [hNt x hx]
    have := ((mem_box.1 hx) 0).1
    nlinarith

/-- **Proposition 1 (unsound extrapolation).**  There exist a degree-1 no-base KAN `N`, a
(nonempty) box `𝔹 = [lo, hi]` and a linear property `Π = {y : ∑_q H_q y_q < g}` with
`N(𝔹) ∩ Π = ∅` such that the network `Ñ` obtained from `N` by replacing, on every edge, the
zero tails by the affine continuations of the adjacent knot cells satisfies `Ñ(𝔹) ⊆ Π`. -/
theorem exists_unsound_extrapolation :
    ∃ (n m : ℕ) (N : Kan1 n m) (lo hi : Fin n → ℝ) (H : Fin m → ℝ) (g : ℝ),
      (∀ p, lo p < hi p) ∧
      N.eval '' box lo hi ∩ {y | ∑ q, H q * y q < g} = ∅ ∧
      N.evalTilde '' box lo hi ⊆ {y | ∑ q, H q * y q < g} := by
  have h01 : (0 : ℝ) < 1 := one_pos
  obtain ⟨h1, h2⟩ := prop_tails 0 1 h01 1 1 one_pos
  refine ⟨1, 1, tailsExample 0 1 h01 1 1, fun _ => knot 0 1 (1 + 1) + 1,
    fun _ => knot 0 1 (1 + 1) + 2 * 1, fun _ => -1, -(1 * 1 / 2), fun _ => by linarith, ?_, ?_⟩
  · have e : {y : Fin 1 → ℝ | ∑ q, (fun _ : Fin 1 => (-1 : ℝ)) q * y q < -(1 * 1 / 2)}
        = {y : Fin 1 → ℝ | 1 * 1 / 2 < y 0} := by
      ext y; simp only [Set.mem_setOf_eq, Fin.sum_univ_one]; constructor <;> intro hy <;> linarith
    rw [e]
    simpa using h1
  · have e : {y : Fin 1 → ℝ | ∑ q, (fun _ : Fin 1 => (-1 : ℝ)) q * y q < -(1 * 1 / 2)}
        = {y : Fin 1 → ℝ | 1 * 1 / 2 < y 0} := by
      ext y; simp only [Set.mem_setOf_eq, Fin.sum_univ_one]; constructor <;> intro hy <;> linarith
    rw [e]
    simpa using h2

end

end KanVerify

#print axioms KanVerify.prop_tails
#print axioms KanVerify.exists_unsound_extrapolation
#print axioms KanVerify.tailExtrapolate_right_of_affine
#print axioms KanVerify.tailExtrapolate_left_of_affine
