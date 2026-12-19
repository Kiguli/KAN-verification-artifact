/-
Decision procedure with counterexamples (Corollary 1 of the paper).

The paper's objects and their Lean counterparts:

* `N`, `𝔹 = [lo, hi]` and the output stars `Ω_1, …, Ω_r` of Theorem 1 — a
  `KanNet n₀ C`, `Set.Icc lo hi`, and the entries of
  `KanNet.exactFrontier N lo hi` (`ExactReach`); the number of classes `C` is
  the output width, classes are `Fin C`, the label is `ystar`;
* the robustness property `Π = ⋂_{j ≠ y*} {y : y_{y*} > y_j}` — `robustProp ystar`;
* the margin `y_{y*} - y_j` — `margin ystar j`, and the margin of the star
  `Ω_i = ⟨c_i, V_i, P_i⟩` as a function of its predicate variables,
  `α ↦ (c_i + V_i α)_{y*} - (c_i + V_i α)_j` — `marginFun e ystar j`;
* `μ_ij = min_{α ∈ P_i} marginFun` — `mu e ystar j`, defined as the infimum
  `sInf` of the margin over `P_i`.  The paper's "an LP" and "the minimum"
  presuppose that the infimum is attained; `mu_attained` proves it: `P_i` is
  a nonempty (`exactFrontier_pred_nonempty`, since `𝔹 ≠ ∅`) closed
  (`StarSet.isClosed_pred`) subset of the compact box `𝔹` (Theorem 1), and the
  margin is continuous, so some `α* ∈ P_i` has `marginFun α* = μ_ij ≤ marginFun α`
  for all `α ∈ P_i`.  A *minimizer* is an `α* ∈ P_i` with
  `IsMinOn (marginFun e ystar j) P_i α*`; by `mu_eq_of_isMinOn` its margin is
  `μ_ij`.  We chose the infimum formulation (with attainment proved) over
  taking minimizers as hypotheses because the paper's statement quantifies
  over "every minimizer" of an LP whose optimum it asserts exists.

**Corollary 1** (`witness`), for `𝔹 ≠ ∅`:
* (i)   `N(𝔹) ⊆ Π` iff all the values `μ_ij` (one per entry `i` of `𝓕_D` and
        class `j ≠ y*`, i.e. `r(C-1)` of them) are positive;
* (ii)  if `μ_ij < 0`, every minimizer `α*` lies in `𝔹` and
        `N(α*)_j > N(α*)_{y*}`;
* (iii) if `min_{i,j} μ_ij = 0` — stated as: all `μ_ij ≥ 0` and some
        `μ_ij = 0` — then `N(𝔹) ⊄ Π` while `N(x)_{y*} ≥ N(x)_j` for all
        `x ∈ 𝔹`, `j ≠ y*`.
-/
import KanVerify.ExactReach
import Mathlib.Topology.Order.Compact
import Mathlib.Topology.Algebra.Ring.Real
import Mathlib.Topology.Algebra.Monoid

open Matrix

namespace KanVerify

/-! ### Predicate polytopes are closed; inside a box they are compact -/

namespace StarSet

variable {ι κ π : Type*} [Fintype κ]

/-- Each coordinate of `a ↦ V a` is continuous. -/
theorem continuous_mulVec_apply (V : Matrix ι κ ℝ) (i : ι) :
    Continuous fun a : κ → ℝ => (V *ᵥ a) i := by
  show Continuous fun a : κ → ℝ => ∑ j, V i j * a j
  exact continuous_finset_sum _ fun j _ => continuous_const.mul (continuous_apply j)

/-- Each coordinate of `a ↦ c + V a` is continuous. -/
theorem continuous_affine_apply (c : ι → ℝ) (V : Matrix ι κ ℝ) (i : ι) :
    Continuous fun a : κ → ℝ => (c + V *ᵥ a) i := by
  show Continuous fun a : κ → ℝ => c i + (V *ᵥ a) i
  exact continuous_const.add (continuous_mulVec_apply V i)

/-- The predicate polytope `{a : C a ≤ d}` is closed. -/
theorem isClosed_pred (S : StarSet ι κ π) : IsClosed S.pred := by
  have : S.pred = ⋂ i, {a | (S.C *ᵥ a) i ≤ S.d i} := by
    ext a; simp [StarSet.pred, Pi.le_def]
  rw [this]
  exact isClosed_iInter fun i => isClosed_le (continuous_mulVec_apply S.C i) continuous_const

/-- A predicate polytope contained in a box is compact. -/
theorem isCompact_pred_of_subset_Icc {n : ℕ} (S : StarSet ι (Fin n) π) (lo hi : Fin n → ℝ)
    (hsub : S.pred ⊆ Set.Icc lo hi) : IsCompact S.pred :=
  IsCompact.of_isClosed_subset isCompact_Icc (StarSet.isClosed_pred S) hsub

end StarSet

/-! ### Margins, the robustness property, and the LP values `μ_ij` -/

variable {n₀ C : ℕ}

/-- The margin of class `y` over class `j` in the output vector `v`. -/
def margin (y j : Fin C) (v : Fin C → ℝ) : ℝ := v y - v j

/-- The robustness property `Π = ⋂_{j ≠ y*} {v : v_{y*} > v_j}` with label `y`. -/
def robustProp (y : Fin C) : Set (Fin C → ℝ) := {v | ∀ j, j ≠ y → v j < v y}

theorem mem_robustProp_iff (y : Fin C) (v : Fin C → ℝ) :
    v ∈ robustProp y ↔ ∀ j, j ≠ y → 0 < margin y j v := by
  simp [robustProp, margin, sub_pos]

/-- The margin of the output star `e = ⟨c, V, P⟩` as a function of its
predicate variables: `α ↦ (c + V α)_y - (c + V α)_j`. -/
def marginFun (e : Entry n₀ C) (y j : Fin C) (α : Fin n₀ → ℝ) : ℝ :=
  margin y j (e.2.c + e.2.V *ᵥ α)

theorem continuous_marginFun (e : Entry n₀ C) (y j : Fin C) : Continuous (marginFun e y j) :=
  (StarSet.continuous_affine_apply e.2.c e.2.V y).sub
    (StarSet.continuous_affine_apply e.2.c e.2.V j)

/-- The LP value `μ_ij = min_{α ∈ P_i} [(c_i + V_i α)_{y*} - (c_i + V_i α)_j]`,
as the infimum of the margin over the predicate polytope. -/
noncomputable def mu (e : Entry n₀ C) (y j : Fin C) : ℝ := sInf (marginFun e y j '' e.2.pred)

/-- Every minimizer of the margin over `P_i` attains the value `μ_ij`. -/
theorem mu_eq_of_isMinOn (e : Entry n₀ C) (y j : Fin C) {α : Fin n₀ → ℝ} (hα : α ∈ e.2.pred)
    (hmin : IsMinOn (marginFun e y j) e.2.pred α) : marginFun e y j α = mu e y j := by
  symm
  apply IsLeast.csInf_eq
  refine ⟨⟨α, hα, rfl⟩, ?_⟩
  rintro v ⟨β, hβ, rfl⟩
  exact (isMinOn_iff.mp hmin) β hβ

/-- **The minimum is attained.**  Over a nonempty predicate polytope inside a
box, the margin attains its infimum `μ_ij` at some minimizer `α* ∈ P_i`. -/
theorem mu_attained (e : Entry n₀ C) (lo hi : Fin n₀ → ℝ) (hne : e.2.pred.Nonempty)
    (hsub : e.2.pred ⊆ Set.Icc lo hi) (y j : Fin C) :
    ∃ α ∈ e.2.pred, IsMinOn (marginFun e y j) e.2.pred α ∧ marginFun e y j α = mu e y j := by
  obtain ⟨α, hα, hmin⟩ := (StarSet.isCompact_pred_of_subset_Icc e.2 lo hi hsub).exists_isMinOn hne
    (continuous_marginFun e y j).continuousOn
  exact ⟨α, hα, hmin, mu_eq_of_isMinOn e y j hα hmin⟩

/-- `μ_ij` bounds the margin from below on `P_i`. -/
theorem mu_le_marginFun (e : Entry n₀ C) (lo hi : Fin n₀ → ℝ) (hne : e.2.pred.Nonempty)
    (hsub : e.2.pred ⊆ Set.Icc lo hi) (y j : Fin C) {α : Fin n₀ → ℝ} (hα : α ∈ e.2.pred) :
    mu e y j ≤ marginFun e y j α := by
  obtain ⟨β, _, hmin, hμ⟩ := mu_attained e lo hi hne hsub y j
  rw [← hμ]
  exact (isMinOn_iff.mp hmin) α hα

/-- On an output star of Theorem 1, the star's margin function is the margin
of the network output: `marginFun e y j α = margin y j (N α)` for `α ∈ P_i`. -/
theorem marginFun_eq_margin_eval (N : KanNet n₀ C) (lo hi : Fin n₀ → ℝ)
    {e : Entry n₀ C} (he : e ∈ N.exactFrontier lo hi) (y j : Fin C)
    {α : Fin n₀ → ℝ} (hα : α ∈ e.2.pred) :
    marginFun e y j α = margin y j (N.eval α) := by
  rw [marginFun, ((N.exact_reach lo hi).1 e he).2 α hα]

/-! ### Corollary 1 -/

/-- **Corollary 1 (decision procedure with counterexamples).**  Let `N`, `𝔹 = [lo, hi] ≠ ∅`
and the output stars `Ω_i = ⟨c_i, V_i, P_i⟩` (the entries of `exactFrontier N lo hi`)
be as in Theorem 1, let `Π = robustProp ystar` be the robustness property with
`C` classes, and let `μ_ij = mu e ystar j` for `j ≠ ystar`.  Then
(i) `N(𝔹) ⊆ Π` iff all `μ_ij` are positive;
(ii) if `μ_ij < 0`, every minimizer `α*` of the margin over `P_i` lies in `𝔹`
and satisfies `N(α*)_j > N(α*)_{y*}`;
(iii) if all `μ_ij ≥ 0` and some `μ_ij = 0` (that is, `min_{i,j} μ_ij = 0`),
then `N(𝔹) ⊄ Π` while `N(x)_{y*} ≥ N(x)_j` for all `x ∈ 𝔹` and `j ≠ y*`. -/
theorem witness (N : KanNet n₀ C) (lo hi : Fin n₀ → ℝ) (hB : (Set.Icc lo hi).Nonempty)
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
  obtain ⟨h₁, h₂, -⟩ := N.exact_reach lo hi
  have hne := N.exactFrontier_pred_nonempty lo hi hB
  -- the margin of `N` at any point of `𝔹` is bounded below by some `μ_ij`
  have lower : ∀ x ∈ Set.Icc lo hi, ∀ j, ∃ e ∈ N.exactFrontier lo hi,
      mu e ystar j ≤ margin ystar j (N.eval x) := by
    intro x hx j
    obtain ⟨e, he, hxe⟩ := h₂ x hx
    refine ⟨e, he, ?_⟩
    rw [← marginFun_eq_margin_eval N lo hi he ystar j hxe]
    exact mu_le_marginFun e lo hi (hne e he) (h₁ e he).1 ystar j hxe
  -- each `μ_ij` is the margin of `N` at a point of `𝔹`
  have attained : ∀ e ∈ N.exactFrontier lo hi, ∀ j, ∃ α ∈ Set.Icc lo hi,
      margin ystar j (N.eval α) = mu e ystar j := by
    intro e he j
    obtain ⟨α, hα, _, hμ⟩ := mu_attained e lo hi (hne e he) (h₁ e he).1 ystar j
    exact ⟨α, (h₁ e he).1 hα, by rw [← hμ, marginFun_eq_margin_eval N lo hi he ystar j hα]⟩
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · -- (i) →
    intro hprop e he j hj
    obtain ⟨α, hα, hμ⟩ := attained e he j
    rw [← hμ]
    exact (mem_robustProp_iff ystar _).mp (hprop ⟨α, hα, rfl⟩) j hj
  · -- (i) ←
    intro hμ
    rintro y ⟨x, hx, rfl⟩
    rw [mem_robustProp_iff]
    intro j hj
    obtain ⟨e, he, hle⟩ := lower x hx j
    exact lt_of_lt_of_le (hμ e he j hj) hle
  · -- (ii)
    intro e he j _ hneg α hα hmin
    have hμ := mu_eq_of_isMinOn e ystar j hα hmin
    rw [marginFun_eq_margin_eval N lo hi he ystar j hα] at hμ
    refine ⟨(h₁ e he).1 hα, ?_⟩
    have : margin ystar j (N.eval α) < 0 := hμ ▸ hneg
    unfold margin at this
    linarith
  · -- (iii)
    intro hnonneg ⟨e, he, j, hj, hzero⟩
    constructor
    · intro hprop
      obtain ⟨α, hα, hμ⟩ := attained e he j
      have := (mem_robustProp_iff ystar _).mp (hprop ⟨α, hα, rfl⟩) j hj
      rw [hμ, hzero] at this
      exact lt_irrefl 0 this
    · intro x hx j' hj'
      obtain ⟨e', he', hle⟩ := lower x hx j'
      have : 0 ≤ margin ystar j' (N.eval x) := le_trans (hnonneg e' he' j' hj') hle
      unfold margin at this
      linarith

end KanVerify

#print axioms KanVerify.witness
#print axioms KanVerify.mu_attained
