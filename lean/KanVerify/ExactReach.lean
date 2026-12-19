/-
Exact degree-1 reachability (Theorem 1 of the paper).

The paper's objects and their Lean counterparts:

* a *degree-1 no-base KAN layer* `L : ℝⁿ → ℝᵐ`, `L(x)_q = ∑_p φ_{q,p}(x_p)`,
  whose edges are affine on every piece of its extended partition `𝒫` (the
  consequence of Lemma 1 with `k = 1`, `w ≡ 0`) — `AffineLayer n m`: the
  partition `P`, the edges `φ`, and per-piece slopes `s` and intercepts `β`
  with `φ q p x = s q p i * x + β q p i` on the piece `i`.  This per-piece
  affineness is taken as an explicit hypothesis (the field `affine`); Lemma 1
  is formalized separately, and `AffineLayer.ofDegreeOneNoBase` builds an
  `AffineLayer` from edges `φ = 0·silu + spl` whose spline parts satisfy the
  conclusion of Lemma 1 with `k = 1`;
* the KAN `N = L_D ∘ ⋯ ∘ L_1` — `KanNet n₀ C`, a typed list of layers,
  `KanNet.eval` its function, `KanNet.depth` the number `D` of layers;
* the box `𝔹 = [lo, hi]` and the star `⟨0, I, 𝔹⟩` — `Set.Icc lo hi` and
  `boxStar lo hi` (`boxStar_pred`, `boxStar_set`);
* an entry `⟨c, V, P⟩` of a list `𝓕_d`, whose predicate variables are the `n₀`
  input coordinates — `Entry n₀ n`: a `StarSet (Fin n) (Fin n₀) π` packaged
  with its row type `π` (the row type grows with every split, so entries of
  one list have different row types);
* the lists `𝓕_0 = (⟨0, I, 𝔹⟩)`, `𝓕_d = (L_d(Θ_J))_{Θ ∈ 𝓕_{d-1}, Θ_J ≠ ∅}` —
  `KanNet.exactFrontier N lo hi`, obtained by folding `AffineLayer.step` over
  the layers: `step L Θ` lists, over all piece assignments `J ∈ 𝒫ⁿ` whose
  region star `Θ_J` (of `CaseSplits`) is nonempty, the star
  `L(Θ_J) = (Θ_J).affineMap S_J b_J` with `(S_J)_{q,p} = s_{q,p}(J_p)`,
  `(b_J)_q = ∑_p β_{q,p}(J_p)`.  (The paper enumerates `J ∈ R_1 × ⋯ × R_n`;
  by `mem_assignments_of_nonempty` every nonempty region star has
  `J ∈ R_1 × ⋯ × R_n`, so the two enumerations produce the same nonempty
  region stars.)

**Theorem 1** (`exact_reach`): every entry `Ω_i = ⟨c_i, V_i, P_i⟩` of `𝓕_D`
has `P_i ⊆ 𝔹` and `N(α) = c_i + V_i α` for all `α ∈ P_i`; the `P_i` cover
`𝔹`; and `⋃_i Ω_i = N(𝔹)`.  The proof is the paper's induction over the
layers (`KanNet.frontier_inv`), with the layer step `AffineLayer.step_inv`
resting on `exact_layer_eq_affine` (`KanLayer`), `StarSet.set_affineMap`
(`Star`) and the region stars of `CaseSplits`.
-/
import KanVerify.CaseSplits

open Matrix

namespace KanVerify

/-! ### Predicates of refined and mapped stars -/

namespace StarSet

variable {ι κ π ρ ο : Type*} [Fintype κ] [Fintype ι]

/-- Membership in the predicate of a refined star: the old predicate plus the
halfspaces evaluated at the represented point. -/
theorem mem_pred_refine (H : Matrix ρ ι ℝ) (g : ρ → ℝ) (S : StarSet ι κ π) (a : κ → ℝ) :
    a ∈ (S.refine H g).pred ↔ a ∈ S.pred ∧ H *ᵥ (S.c + S.V *ᵥ a) ≤ g := by
  simp only [StarSet.pred, StarSet.refine, Set.mem_setOf_eq, fromRows_mulVec, Pi.le_def]
  constructor
  · intro h
    refine ⟨fun i => by simpa using h (Sum.inl i), fun i => ?_⟩
    have := h (Sum.inr i)
    simp only [Sum.elim_inr, Pi.sub_apply] at this
    rw [← mulVec_mulVec] at this
    simp only [mulVec_add, Pi.add_apply]
    linarith
  · rintro ⟨h₁, h₂⟩ i
    cases i with
    | inl i => simpa using h₁ i
    | inr i =>
      have := h₂ i
      simp only [mulVec_add, Pi.add_apply] at this
      simp only [Sum.elim_inr, Pi.sub_apply]
      rw [← mulVec_mulVec]
      linarith

/-- An affine map leaves the predicate untouched. -/
theorem pred_affineMap (W : Matrix ο ι ℝ) (b : ο → ℝ) (S : StarSet ι κ π) :
    (S.affineMap W b).pred = S.pred := rfl

omit [Fintype ι] in
/-- The represented set is nonempty iff the predicate polytope is. -/
theorem set_nonempty_iff (S : StarSet ι κ π) : S.set.Nonempty ↔ S.pred.Nonempty :=
  Set.image_nonempty

omit [Fintype ι] in
/-- A point of the predicate gives a point of the set. -/
theorem mem_set_of_mem_pred (S : StarSet ι κ π) {a : κ → ℝ} (ha : a ∈ S.pred) :
    S.c + S.V *ᵥ a ∈ S.set :=
  ⟨a, ha, rfl⟩

end StarSet

@[simp] theorem regionStar_c {n κ π : Type*} [Fintype n] [DecidableEq n] [Fintype κ]
    (Θ : StarSet n κ π) (J : n → KnotPiece) : (StarSet.regionStar Θ J).c = Θ.c := rfl

@[simp] theorem regionStar_V {n κ π : Type*} [Fintype n] [DecidableEq n] [Fintype κ]
    (Θ : StarSet n κ π) (J : n → KnotPiece) : (StarSet.regionStar Θ J).V = Θ.V := rfl

/-- Membership in the predicate of a region star: the old predicate, and the
represented point has `x p ∈ J p` for every input node `p`. -/
theorem mem_pred_regionStar {n κ π : Type*} [Fintype n] [DecidableEq n] [Fintype κ]
    (Θ : StarSet n κ π) (J : n → KnotPiece) (a : κ → ℝ) :
    a ∈ (StarSet.regionStar Θ J).pred ↔ a ∈ Θ.pred ∧ ∀ p, (Θ.c + Θ.V *ᵥ a) p ∈ (J p).set := by
  rw [StarSet.regionStar, StarSet.mem_pred_refine]
  have := Set.ext_iff.mp (setOf_pieceRows J) (Θ.c + Θ.V *ᵥ a)
  simp only [Set.mem_setOf_eq] at this
  rw [this]

/-! ### The box star `⟨0, I, 𝔹⟩` -/

/-- The box `𝔹 = [lo, hi]` as the star `⟨0, I, 𝔹⟩`: predicate rows
`-α ≤ -lo`, `α ≤ hi`. -/
def boxStar {n : ℕ} (lo hi : Fin n → ℝ) : StarSet (Fin n) (Fin n) (Fin n ⊕ Fin n) :=
  ⟨0, 1, fromRows (-1) 1, Sum.elim (-lo) hi⟩

theorem boxStar_pred {n : ℕ} (lo hi : Fin n → ℝ) : (boxStar lo hi).pred = Set.Icc lo hi := by
  ext a
  simp only [StarSet.pred, boxStar, Set.mem_setOf_eq, fromRows_mulVec, neg_mulVec, one_mulVec,
    Set.mem_Icc, Pi.le_def]
  constructor
  · intro h
    refine ⟨fun i => ?_, fun i => by simpa using h (Sum.inr i)⟩
    have := h (Sum.inl i)
    simp only [Sum.elim_inl, Pi.neg_apply] at this
    linarith
  · rintro ⟨h₁, h₂⟩ i
    cases i with
    | inl i => simp only [Sum.elim_inl, Pi.neg_apply]; linarith [h₁ i]
    | inr i => simpa using h₂ i

theorem boxStar_set {n : ℕ} (lo hi : Fin n → ℝ) : (boxStar lo hi).set = Set.Icc lo hi := by
  rw [StarSet.set, boxStar_pred]
  have : (fun a : Fin n → ℝ => (boxStar lo hi).c + (boxStar lo hi).V *ᵥ a) = id := by
    funext a; simp [boxStar, one_mulVec]
  rw [this, Set.image_id]

/-! ### Degree-1 no-base layers -/

/-- A **degree-1 no-base KAN layer** with `n` inputs and `m` outputs, as the
consequence of Lemma 1 presents it: an extended partition `P` and edges `φ`
that are affine on every piece of `P`, with slope `s q p i` and intercept
`β q p i` on the piece `i` (both zero on the tails, in the paper).  The layer
computes `x ↦ (∑_p φ q p (x p))_q` (Eq. (1) with `w ≡ 0`). -/
structure AffineLayer (n m : ℕ) where
  /-- The layer's extended partition `𝒫`. -/
  P : KnotPartition
  /-- The edges `φ_{q,p}`. -/
  φ : Fin m → Fin n → ℝ → ℝ
  /-- Slope of `φ_{q,p}` on each piece. -/
  s : Fin m → Fin n → (Fin P.M ⊕ Bool) → ℝ
  /-- Intercept of `φ_{q,p}` on each piece. -/
  β : Fin m → Fin n → (Fin P.M ⊕ Bool) → ℝ
  /-- Lemma 1 with `k = 1`, `w ≡ 0`: every edge is affine on every piece. -/
  affine : ∀ q p i, ∀ x ∈ (P.piece i).set, φ q p x = s q p i * x + β q p i

namespace AffineLayer

variable {n m : ℕ}

/-- The layer as a function, Eq. (1): `L(x)_q = ∑_p φ_{q,p}(x_p)`. -/
def eval (L : AffineLayer n m) (x : Fin n → ℝ) : Fin m → ℝ := kanLayer L.φ x

/-- The slope matrix `S_J` of the piece assignment `J`: `(S_J)_{q,p} = s_{q,p}(J_p)`. -/
def S (L : AffineLayer n m) (J : Fin n → Fin L.P.M ⊕ Bool) : Matrix (Fin m) (Fin n) ℝ :=
  fun q p => L.s q p (J p)

/-- The offset `b_J` of the piece assignment `J`: `(b_J)_q = ∑_p β_{q,p}(J_p)`. -/
def b (L : AffineLayer n m) (J : Fin n → Fin L.P.M ⊕ Bool) : Fin m → ℝ :=
  fun q => ∑ p, L.β q p (J p)

/-- **Layer step of Theorem 1.**  On the region of the piece assignment `J`
the layer is the affine map `x ↦ S_J x + b_J` (`exact_layer_eq_affine`). -/
theorem eval_eq_affine (L : AffineLayer n m) (J : Fin n → Fin L.P.M ⊕ Bool) (x : Fin n → ℝ)
    (hx : ∀ p, x p ∈ (L.P.piece (J p)).set) : L.eval x = L.S J *ᵥ x + L.b J := by
  have h := exact_layer_eq_affine L.φ (fun q p => L.s q p (J p)) (fun q p => L.β q p (J p)) x x
    (fun q p t ht => by
      rw [Set.Icc_self, Set.mem_singleton_iff] at ht
      subst ht
      exact L.affine q p (J p) (x p) (hx p))
    x (fun p => Set.left_mem_Icc.mpr le_rfl)
  funext q
  rw [eval, h q]
  simp [S, b, mulVec, dotProduct]

/-- A degree-1 no-base layer from edges `φ_{q,p} = 0·silu + spl_{q,p}` whose
spline parts satisfy the conclusion of Lemma 1 with `k = 1`: the per-piece
slopes and intercepts are chosen from `affine_on_piece`. -/
noncomputable def ofDegreeOneNoBase (P : KnotPartition) (spl : Fin m → Fin n → ℝ → ℝ)
    (hspl : ∀ q p, P.PiecewisePolyZeroTails 1 (spl q p)) : AffineLayer n m where
  P := P
  φ := fun q p => kanEdge 0 (spl q p)
  s := fun q p i => Classical.choose ((hspl q p).affine_on_piece i)
  β := fun q p i => Classical.choose (Classical.choose_spec ((hspl q p).affine_on_piece i))
  affine := fun q p i x hx => by
    have := Classical.choose_spec (Classical.choose_spec ((hspl q p).affine_on_piece i)) x hx
    simp only [kanEdge, zero_mul, zero_add]
    exact this

/-- The edges of `ofDegreeOneNoBase` are the given spline parts (no base branch). -/
theorem ofDegreeOneNoBase_φ (P : KnotPartition) (spl : Fin m → Fin n → ℝ → ℝ)
    (hspl : ∀ q p, P.PiecewisePolyZeroTails 1 (spl q p)) (q : Fin m) (p : Fin n) (x : ℝ) :
    (ofDegreeOneNoBase P spl hspl).φ q p x = spl q p x := by
  simp [ofDegreeOneNoBase, kanEdge]

end AffineLayer

/-! ### Networks -/

/-- A degree-1 no-base KAN `N = L_D ∘ ⋯ ∘ L_1 : ℝⁿ → ℝᵒ` as a typed list of
layers; `cons L N` applies `L` first and then `N`. -/
inductive KanNet : ℕ → ℕ → Type
  | nil {n : ℕ} : KanNet n n
  | cons {n m o : ℕ} (L : AffineLayer n m) (N : KanNet m o) : KanNet n o

namespace KanNet

/-- The network as a function. -/
def eval : {n o : ℕ} → KanNet n o → (Fin n → ℝ) → (Fin o → ℝ)
  | _, _, .nil, x => x
  | _, _, .cons L N, x => N.eval (L.eval x)

/-- The number of layers `D`. -/
def depth : {n o : ℕ} → KanNet n o → ℕ
  | _, _, .nil => 0
  | _, _, .cons _ N => N.depth + 1

end KanNet

/-! ### The frontier lists `𝓕_d` -/

/-- An entry of a frontier list: a star in ambient dimension `n` whose
predicate variables are the `n₀` input coordinates, with some row type `π`. -/
abbrev Entry (n₀ n : ℕ) := Σ π : Type, StarSet (Fin n) (Fin n₀) π

namespace AffineLayer

variable {n₀ n m : ℕ}

open Classical in
/-- One layer of the list construction: for every piece assignment `J ∈ 𝒫ⁿ`
whose region star `Θ_J` is nonempty, the star `L(Θ_J) = ⟨S_J c + b_J, S_J V, P_J⟩`. -/
noncomputable def step (L : AffineLayer n m) (e : Entry n₀ n) : List (Entry n₀ m) :=
  ((Finset.univ : Finset (Fin n → Fin L.P.M ⊕ Bool)).toList.filter
      fun J => decide (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).set.Nonempty).map
    fun J => ⟨_, (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).affineMap (L.S J) (L.b J)⟩

theorem mem_step (L : AffineLayer n m) (e : Entry n₀ n) (e' : Entry n₀ m) :
    e' ∈ L.step e ↔ ∃ J : Fin n → Fin L.P.M ⊕ Bool,
      (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).set.Nonempty ∧
      e' = ⟨_, (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).affineMap (L.S J) (L.b J)⟩ := by
  classical
  simp only [step, List.mem_map, List.mem_filter, Finset.mem_toList, Finset.mem_univ, true_and,
    decide_eq_true_iff]
  constructor
  · rintro ⟨J, hne, rfl⟩; exact ⟨J, hne, rfl⟩
  · rintro ⟨J, hne, rfl⟩; exact ⟨J, hne, rfl⟩

/-- The paper enumerates `J ∈ R_1 × ⋯ × R_n` (`KnotPartition.assignments`) for
ranges `[l p, u p]` of the input nodes over `Θ`; `step` enumerates all of `𝒫ⁿ`.
Both keep exactly the nonempty region stars, so they list the same entries. -/
theorem mem_step_iff_assignments (L : AffineLayer n m) (e : Entry n₀ n) (l u : Fin n → ℝ)
    (hrange : ∀ x ∈ e.2.set, ∀ p, x p ∈ Set.Icc (l p) (u p)) (e' : Entry n₀ m) :
    e' ∈ L.step e ↔ ∃ J ∈ L.P.assignments l u,
      (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).set.Nonempty ∧
      e' = ⟨_, (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).affineMap (L.S J) (L.b J)⟩ := by
  rw [mem_step]
  constructor
  · rintro ⟨J, hne, rfl⟩
    exact ⟨J, mem_assignments_of_nonempty L.P e.2 l u hrange J hne, hne, rfl⟩
  · rintro ⟨J, _, hne, rfl⟩
    exact ⟨J, hne, rfl⟩

end AffineLayer

namespace KanNet

variable {n₀ n o : ℕ}

/-- Fold the list construction over the layers of `N`, starting from `F`. -/
noncomputable def frontier : {n o : ℕ} → KanNet n o → List (Entry n₀ n) → List (Entry n₀ o)
  | _, _, .nil, F => F
  | _, _, .cons L N, F => N.frontier (List.flatMap L.step F)

/-- The list `𝓕_D` of Theorem 1: `𝓕_0 = (⟨0, I, 𝔹⟩)` propagated through all
`D` layers of `N`. -/
noncomputable def exactFrontier (N : KanNet n₀ o) (lo hi : Fin n₀ → ℝ) : List (Entry n₀ o) :=
  N.frontier [⟨Fin n₀ ⊕ Fin n₀, boxStar lo hi⟩]

end KanNet

/-! ### The induction -/

/-- The invariant of the paper's induction: every entry has its predicate in
`B` and represents the map `G` computed so far on its predicate, and the
predicates cover `B`. -/
def FrontierInv {n₀ n : ℕ} (B : Set (Fin n₀ → ℝ)) (G : (Fin n₀ → ℝ) → Fin n → ℝ)
    (F : List (Entry n₀ n)) : Prop :=
  (∀ e ∈ F, e.2.pred ⊆ B ∧ ∀ α ∈ e.2.pred, G α = e.2.c + e.2.V *ᵥ α) ∧
  (∀ α ∈ B, ∃ e ∈ F, α ∈ e.2.pred)

namespace AffineLayer

variable {n₀ n m : ℕ}

/-- **Theorem 1, one layer.**  The invariant passes through `step`. -/
theorem step_inv (L : AffineLayer n m) (B : Set (Fin n₀ → ℝ)) (G : (Fin n₀ → ℝ) → Fin n → ℝ)
    (F : List (Entry n₀ n)) (h : FrontierInv B G F) :
    FrontierInv B (fun α => L.eval (G α)) (List.flatMap L.step F) := by
  obtain ⟨h₁, h₂⟩ := h
  constructor
  · intro e' he'
    rw [List.mem_flatMap] at he'
    obtain ⟨e, he, he'⟩ := he'
    rw [mem_step] at he'
    obtain ⟨J, _, rfl⟩ := he'
    obtain ⟨hsub, hrep⟩ := h₁ e he
    simp only [StarSet.pred_affineMap]
    constructor
    · intro α hα
      rw [mem_pred_regionStar] at hα
      exact hsub hα.1
    · intro α hα
      rw [mem_pred_regionStar] at hα
      obtain ⟨hαP, hαJ⟩ := hα
      rw [hrep α hαP, L.eval_eq_affine J _ hαJ]
      simp only [StarSet.affineMap, mulVec_add, ← mulVec_mulVec, regionStar_c, regionStar_V]
      abel
  · intro α hα
    obtain ⟨e, he, hαe⟩ := h₂ α hα
    choose J hJ using fun p => L.P.exists_piece_mem ((e.2.c + e.2.V *ᵥ α) p)
    have hmem : α ∈ (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).pred := by
      rw [mem_pred_regionStar]; exact ⟨hαe, hJ⟩
    have hne : (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).set.Nonempty :=
      (StarSet.set_nonempty_iff _).mpr ⟨α, hmem⟩
    refine ⟨⟨_, (StarSet.regionStar e.2 (fun p => L.P.piece (J p))).affineMap (L.S J) (L.b J)⟩, ?_, ?_⟩
    · rw [List.mem_flatMap]
      exact ⟨e, he, (mem_step L e _).mpr ⟨J, hne, rfl⟩⟩
    · simpa [StarSet.pred_affineMap] using hmem

/-- Entries produced by `step` have nonempty predicates. -/
theorem step_pred_nonempty (L : AffineLayer n m) (e : Entry n₀ n) :
    ∀ e' ∈ L.step e, e'.2.pred.Nonempty := by
  intro e' he'
  rw [mem_step] at he'
  obtain ⟨J, hne, rfl⟩ := he'
  simp only [StarSet.pred_affineMap]
  exact (StarSet.set_nonempty_iff _).mp hne

end AffineLayer

namespace KanNet

variable {n₀ : ℕ}

/-- **Theorem 1, the induction over the layers.** -/
theorem frontier_inv {n o : ℕ} (N : KanNet n o) (B : Set (Fin n₀ → ℝ)) :
    ∀ (G : (Fin n₀ → ℝ) → Fin n → ℝ) (F : List (Entry n₀ n)), FrontierInv B G F →
      FrontierInv B (fun α => N.eval (G α)) (N.frontier F) := by
  induction N with
  | nil => intro G F h; exact h
  | cons L N ih =>
    intro G F h
    exact ih _ _ (L.step_inv B G F h)

/-- Entries of the frontier have nonempty predicates whenever the initial
entries do (after at least one layer, by construction; before, by assumption). -/
theorem frontier_pred_nonempty {n o : ℕ} (N : KanNet n o) :
    ∀ F : List (Entry n₀ n), (∀ e ∈ F, e.2.pred.Nonempty) →
      ∀ e ∈ N.frontier F, e.2.pred.Nonempty := by
  induction N with
  | nil => intro F h; exact h
  | cons L N ih =>
    intro F _ e he
    refine ih _ ?_ e he
    intro e' he'
    rw [List.mem_flatMap] at he'
    obtain ⟨e₀, _, he'⟩ := he'
    exact L.step_pred_nonempty e₀ e' he'

/-- **Theorem 1 (exact degree-1 reachability).**  Let `N` be a degree-1
no-base KAN (`KanNet`), `𝔹 = [lo, hi]` a box, and `𝓕_D = exactFrontier N lo hi`
the list obtained from `𝓕_0 = (⟨0, I, 𝔹⟩)` by the construction of the paper.
Then every entry `Ω_i = ⟨c_i, V_i, P_i⟩` of `𝓕_D` satisfies `P_i ⊆ 𝔹` and
`N(α) = c_i + V_i α` for all `α ∈ P_i`; the polytopes `P_i` cover `𝔹`; and
`⋃_i Ω_i = N(𝔹)`. -/
theorem exact_reach {C : ℕ} (N : KanNet n₀ C) (lo hi : Fin n₀ → ℝ) :
    (∀ e ∈ N.exactFrontier lo hi,
        e.2.pred ⊆ Set.Icc lo hi ∧ ∀ α ∈ e.2.pred, N.eval α = e.2.c + e.2.V *ᵥ α) ∧
    (∀ α ∈ Set.Icc lo hi, ∃ e ∈ N.exactFrontier lo hi, α ∈ e.2.pred) ∧
    (⋃ e ∈ N.exactFrontier lo hi, e.2.set) = N.eval '' Set.Icc lo hi := by
  have h0 : FrontierInv (Set.Icc lo hi) (fun α => α) [⟨Fin n₀ ⊕ Fin n₀, boxStar lo hi⟩] := by
    constructor
    · intro e he
      rw [List.mem_singleton] at he
      subst he
      refine ⟨by rw [boxStar_pred], fun α _ => ?_⟩
      simp [boxStar, one_mulVec]
    · intro α hα
      exact ⟨⟨Fin n₀ ⊕ Fin n₀, boxStar lo hi⟩, List.mem_singleton_self _, by rwa [boxStar_pred]⟩
  obtain ⟨h₁, h₂⟩ := N.frontier_inv (Set.Icc lo hi) _ _ h0
  refine ⟨h₁, h₂, ?_⟩
  apply Set.Subset.antisymm
  · intro y hy
    simp only [Set.mem_iUnion] at hy
    obtain ⟨e, he, α, hα, rfl⟩ := hy
    obtain ⟨hsub, hrep⟩ := h₁ e he
    exact ⟨α, hsub hα, hrep α hα⟩
  · rintro y ⟨α, hα, rfl⟩
    obtain ⟨e, he, hαe⟩ := h₂ α hα
    simp only [Set.mem_iUnion]
    refine ⟨e, he, α, hαe, ?_⟩
    exact ((h₁ e he).2 α hαe).symm

/-- The entries of `𝓕_D` have nonempty predicate polytopes when `𝔹 ≠ ∅`. -/
theorem exactFrontier_pred_nonempty {C : ℕ} (N : KanNet n₀ C) (lo hi : Fin n₀ → ℝ)
    (hB : (Set.Icc lo hi).Nonempty) : ∀ e ∈ N.exactFrontier lo hi, e.2.pred.Nonempty := by
  apply N.frontier_pred_nonempty
  intro e he
  rw [List.mem_singleton] at he
  subst he
  simpa [boxStar_pred] using hB

end KanNet

end KanVerify

#print axioms KanVerify.KanNet.exact_reach
#print axioms KanVerify.AffineLayer.step_inv
#print axioms KanVerify.AffineLayer.eval_eq_affine
