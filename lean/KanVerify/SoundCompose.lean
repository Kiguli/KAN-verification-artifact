/-
Theorem 2 of the paper (soundness of the lifted star), in full: the single-layer
inclusion `L(Θ) ⊆ Ω(Θ)` in set form, the fact that `Ω(Θ)` is the star the paper
describes, and the "Consequently" part — the composition over the layers of a
KAN, `N(𝔹) ⊆ ⋃_{Ω ∈ 𝓕_D} Ω`, together with the property corollary.

Correspondence with the paper (Theorem 2 in the hybrid/approx subsection, and its
proof in Appendix B):

* a KAN layer `L` with edges `φ_{q,p}` is `kanLayer φ` (file `KanLayer.lean`);
* the box `[l_1,u_1] × ⋯ × [l_n,u_n]` is `box l u`;
* the lifted set `Ω(Θ) = { S x + E δ : x ∈ Θ, o̲ ≤ δ ≤ ō, φ̲ ≤ s x_p + δ ≤ φ̄ }`
  is `liftedSet s olo ohi elo ehi Θ`, with `(S x)_q = ∑_p s_{q,p} x_p` and
  `(E δ)_q = ∑_p δ_{q,p}`; `olo/ohi` are the offsets `o̲/ō` and `elo/ehi` the
  certified ranges `φ̲/φ̄`;
* `liftedStar` is the star with center `S c`, generator matrix `[S V  E]` and
  predicate variables `(α, δ)` of the paper, and `set_liftedStar` shows that it
  represents exactly `Ω(Θ)` (its last two blocks of rows are the tighten rows);
* a piece assignment `J` is a family of pieces `J : n → Set ℝ`, and the region
  star `Θ_J = Θ ∩ {x : x_p ∈ J_p ∀ p}` is `regionStar Θ J`;
* the lists `𝓕_d` are modelled by the sets `𝓕 d : Set (Set (dims d → ℝ))` of
  the point sets their stars represent (the conclusion of the theorem only
  concerns these point sets; `set_liftedStar` and `StarSet.set_affineMap` show
  that every entry produced is a star);
* `LayerStep φ 𝓕 𝓕'` is one step `𝓕_{d-1} ↦ 𝓕_d` of the recurrence: for every
  `Θ ∈ 𝓕_{d-1}` there are finitely many piece assignments whose region stars
  cover `Θ`, and for each of them `𝓕_d` contains `Ω(Θ_J)` (with offsets and
  ranges certified on a box containing `Θ_J`, as in the first part) or
  `L_d(Θ_J)` (when every edge of `L_d` is affine on the ranges of `Θ_J`);
* `compose L D` is the network `N = L_D ∘ ⋯ ∘ L_1` where `L d` is the paper's
  layer `L_{d+1} : ℝ^{n_d} → ℝ^{n_{d+1}}` and `dims d` indexes `ℝ^{n_d}`;
* `𝓕_0 = {⟨0, I, 𝔹⟩}`: the star `⟨0, I, 𝔹⟩` represents the set `𝔹`
  (`StarSet.set_identity`), so the hypothesis reads `𝓕 0 = {B}`.
-/
import KanVerify.Star
import KanVerify.KanLayer

open Matrix

/-! ### The identity star `⟨0, I, P⟩` -/

namespace StarSet

variable {ι π : Type*} [Fintype ι] [DecidableEq ι]

/-- The star `⟨0, I, P⟩` with predicate polytope `P = {α : C α ≤ d}` represents
exactly `P`; with `P = 𝔹` this is the paper's `𝓕_0 = {⟨0, I, 𝔹⟩}`. -/
theorem set_identity (C : Matrix π ι ℝ) (d : π → ℝ) :
    (⟨0, 1, C, d⟩ : StarSet ι ι π).set = {α | C *ᵥ α ≤ d} := by
  unfold set pred
  ext x
  constructor
  · rintro ⟨a, ha, rfl⟩
    simpa [one_mulVec] using ha
  · intro hx
    exact ⟨x, hx, by simp [one_mulVec]⟩

end StarSet

namespace KanVerify

variable {m n : Type*} [Fintype n]

/-! ### Boxes and the lifted set `Ω(Θ)` -/

/-- The box `[l_1,u_1] × ⋯ × [l_n,u_n]`. -/
def box (l u : n → ℝ) : Set (n → ℝ) :=
  Set.pi Set.univ fun p => Set.Icc (l p) (u p)

omit [Fintype n] in
@[simp] theorem mem_box {l u x : n → ℝ} :
    x ∈ box l u ↔ ∀ p, x p ∈ Set.Icc (l p) (u p) :=
  Set.mem_univ_pi

/-- The lifted set of the paper,
`Ω(Θ) = { S x + E δ : x ∈ Θ, o̲_{q,p} ≤ δ_{q,p} ≤ ō_{q,p},
φ̲_{q,p} ≤ s_{q,p} x_p + δ_{q,p} ≤ φ̄_{q,p} ∀ q,p }`
with `(S x)_q = ∑_p s_{q,p} x_p` and `(E δ)_q = ∑_p δ_{q,p}`.  `olo`/`ohi` are
the offsets `o̲`/`ō`, `elo`/`ehi` the certified ranges `φ̲`/`φ̄`. -/
def liftedSet (s olo ohi elo ehi : m → n → ℝ) (Θ : Set (n → ℝ)) : Set (m → ℝ) :=
  {y | ∃ x ∈ Θ, ∃ δ : m → n → ℝ,
    (∀ q p, δ q p ∈ Set.Icc (olo q p) (ohi q p)) ∧
    (∀ q p, s q p * x p + δ q p ∈ Set.Icc (elo q p) (ehi q p)) ∧
    y = fun q => (∑ p, s q p * x p) + ∑ p, δ q p}

/-- **Theorem 2, first part (`L(Θ) ⊆ Ω(Θ)`).**  Let `Θ ⊆ [l_1,u_1] × ⋯ × [l_n,u_n]`
and let the slopes `s`, offsets `[olo, ohi]` and ranges `[elo, ehi]` satisfy, for
every edge `(q,p)` and every `t ∈ [l_p,u_p]`, `φ_{q,p}(t) − s_{q,p} t ∈ [olo, ohi]`
and `φ_{q,p}(t) ∈ [elo, ehi]`.  Then the image of `Θ` under the layer lies in the
lifted set `Ω(Θ)`.  (The paper's side conditions `o̲ ≤ ō` and `φ̲ ≤ φ̄` are not
needed, so they are not assumed.)  This is the set form of
`relaxed_layer_sound`. -/
theorem lifted_sound (φ : m → n → ℝ → ℝ) (s olo ohi elo ehi : m → n → ℝ) (l u : n → ℝ)
    (hoff : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p),
      φ q p t - s q p * t ∈ Set.Icc (olo q p) (ohi q p))
    (hrange : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p),
      φ q p t ∈ Set.Icc (elo q p) (ehi q p))
    (Θ : Set (n → ℝ)) (hΘ : Θ ⊆ box l u) :
    kanLayer φ '' Θ ⊆ liftedSet s olo ohi elo ehi Θ := by
  rintro _ ⟨x, hx, rfl⟩
  obtain ⟨δ, h₁, h₂, h₃⟩ :=
    relaxed_layer_sound φ s olo ohi elo ehi l u hoff hrange x (mem_box.1 (hΘ hx))
  exact ⟨x, hx, δ, h₁, h₂, funext h₃⟩

/-! ### `Ω(Θ)` is a star -/

section LiftedStar

variable {κ π : Type*} [Fintype κ] [Fintype m] [DecidableEq m] [DecidableEq n]

/-- The matrix `E` with `(E δ)_q = ∑_p δ_{q,p}`, on the flattened lifted
variables `δ : m × n → ℝ`. -/
def liftE : Matrix m (m × n) ℝ := fun q e => if e.1 = q then 1 else 0

omit [DecidableEq n] in
theorem liftE_mulVec (δ : m × n → ℝ) (q : m) :
    (liftE *ᵥ δ) q = ∑ p, δ (q, p) := by
  simp only [liftE, mulVec, dotProduct]
  rw [← Finset.univ_product_univ, Finset.sum_product]
  simp [Finset.sum_ite_eq']

/-- The matrix of the slopes, `S = (s_{q,p})`. -/
def slopeMat (s : m → n → ℝ) : Matrix m n ℝ := Matrix.of s

omit [Fintype m] [DecidableEq m] [DecidableEq n] in
theorem slopeMat_mulVec (s : m → n → ℝ) (x : n → ℝ) (q : m) :
    (slopeMat s *ᵥ x) q = ∑ p, s q p * x p := by
  simp [slopeMat, mulVec, dotProduct]

/-- The matrix `G` with rows `G_{(q,p)} = s_{q,p} V_p`, so that
`(G α)_{(q,p)} = s_{q,p} (V α)_p` is the generator part of `s_{q,p} x_p`. -/
def tightenMat (s : m → n → ℝ) (V : Matrix n κ ℝ) : Matrix (m × n) κ ℝ :=
  fun e k => s e.1 e.2 * V e.2 k

omit [Fintype n] [Fintype m] [DecidableEq m] [DecidableEq n] in
theorem tightenMat_mulVec (s : m → n → ℝ) (V : Matrix n κ ℝ) (a : κ → ℝ) (e : m × n) :
    (tightenMat s V *ᵥ a) e = s e.1 e.2 * (V *ᵥ a) e.2 := by
  simp [tightenMat, mulVec, dotProduct, Finset.mul_sum, mul_assoc]

/-- The lifted star of the paper: center `S c`, generator matrix `[S V  E]`,
predicate variables `(α, δ)`.  Its predicate rows are, in order, the rows
`C α ≤ d` of `Θ`, the offset rows `δ_{q,p} ≤ ō_{q,p}` and `−δ_{q,p} ≤ −o̲_{q,p}`,
and the tighten rows `s_{q,p} (V α)_p + δ_{q,p} ≤ φ̄_{q,p} − s_{q,p} c_p` and
`−s_{q,p} (V α)_p − δ_{q,p} ≤ −φ̲_{q,p} + s_{q,p} c_p`, i.e.
`φ̲_{q,p} ≤ s_{q,p} x_p + δ_{q,p} ≤ φ̄_{q,p}` for `x = c + V α`. -/
def liftedStar (Θ : StarSet n κ π) (s olo ohi elo ehi : m → n → ℝ) :
    StarSet m (κ ⊕ m × n) (π ⊕ ((m × n ⊕ m × n) ⊕ (m × n ⊕ m × n))) :=
  ⟨slopeMat s *ᵥ Θ.c,
   fromCols (slopeMat s * Θ.V) liftE,
   fromRows (fromCols Θ.C 0)
     (fromRows (fromRows (fromCols 0 1) (fromCols 0 (-1)))
       (fromRows (fromCols (tightenMat s Θ.V) 1) (fromCols (-tightenMat s Θ.V) (-1)))),
   Sum.elim Θ.d
     (Sum.elim (Sum.elim (fun e => ohi e.1 e.2) (fun e => -olo e.1 e.2))
       (Sum.elim (fun e => ehi e.1 e.2 - s e.1 e.2 * Θ.c e.2)
         (fun e => -elo e.1 e.2 + s e.1 e.2 * Θ.c e.2)))⟩

/-- The predicate of the lifted star, row by row. -/
theorem mem_liftedStar_pred (Θ : StarSet n κ π) (s olo ohi elo ehi : m → n → ℝ)
    (a : κ ⊕ m × n → ℝ) :
    a ∈ (liftedStar Θ s olo ohi elo ehi).pred ↔
      Θ.C *ᵥ (a ∘ Sum.inl) ≤ Θ.d ∧
      (∀ e, a (Sum.inr e) ≤ ohi e.1 e.2) ∧ (∀ e, olo e.1 e.2 ≤ a (Sum.inr e)) ∧
      (∀ e, s e.1 e.2 * (Θ.c e.2 + (Θ.V *ᵥ (a ∘ Sum.inl)) e.2) + a (Sum.inr e) ≤ ehi e.1 e.2) ∧
      (∀ e, elo e.1 e.2 ≤ s e.1 e.2 * (Θ.c e.2 + (Θ.V *ᵥ (a ∘ Sum.inl)) e.2) + a (Sum.inr e)) := by
  simp only [StarSet.pred, liftedStar, Set.mem_setOf_eq, Pi.le_def, Sum.forall, fromRows_mulVec,
    fromCols_mulVec, Sum.elim_inl, Sum.elim_inr, Pi.add_apply, zero_mulVec, one_mulVec,
    neg_mulVec, Pi.neg_apply, tightenMat_mulVec, add_zero, zero_add, Function.comp_apply]
  constructor
  · rintro ⟨hC, ⟨hhi, hlo⟩, hehi, helo⟩
    refine ⟨hC, fun e => hhi e, fun e => ?_, fun e => ?_, fun e => ?_⟩
    · have := hlo e; linarith
    · have := hehi e; linarith
    · have := helo e; linarith
  · rintro ⟨hC, hhi, hlo, hehi, helo⟩
    refine ⟨hC, ⟨fun e => hhi e, fun e => ?_⟩, fun e => ?_, fun e => ?_⟩
    · have := hlo e; linarith
    · have := hehi e; linarith
    · have := helo e; linarith

/-- **The lifted star represents exactly `Ω(Θ)`.**  Hence `Ω(Θ)` is a star, as the
paper states, and Theorem 2 applies to the object the implementation builds. -/
theorem set_liftedStar (Θ : StarSet n κ π) (s olo ohi elo ehi : m → n → ℝ) :
    (liftedStar Θ s olo ohi elo ehi).set = liftedSet s olo ohi elo ehi Θ.set := by
  ext y
  simp only [StarSet.set, Set.mem_image, liftedSet, Set.mem_setOf_eq]
  constructor
  · rintro ⟨a, ha, rfl⟩
    obtain ⟨hC, hhi, hlo, hehi, helo⟩ := (mem_liftedStar_pred Θ s olo ohi elo ehi a).1 ha
    refine ⟨Θ.c + Θ.V *ᵥ (a ∘ Sum.inl), ⟨a ∘ Sum.inl, hC, rfl⟩,
      fun q p => a (Sum.inr (q, p)), fun q p => ⟨hlo (q, p), hhi (q, p)⟩,
      fun q p => ⟨helo (q, p), hehi (q, p)⟩, ?_⟩
    funext q
    simp only [liftedStar, Pi.add_apply, fromCols_mulVec, liftE_mulVec, ← mulVec_mulVec,
      slopeMat_mulVec, Function.comp_apply, mul_add, Finset.sum_add_distrib]
    ring
  · rintro ⟨x, ⟨a, ha, rfl⟩, δ, hδ, hδ', rfl⟩
    refine ⟨Sum.elim a (fun e => δ e.1 e.2), ?_, ?_⟩
    · refine (mem_liftedStar_pred Θ s olo ohi elo ehi _).2 ⟨?_, ?_, ?_, ?_, ?_⟩
      · simpa [Sum.elim_comp_inl] using ha
      · intro e; simpa using (hδ e.1 e.2).2
      · intro e; simpa using (hδ e.1 e.2).1
      · intro e; simpa [Sum.elim_comp_inl] using (hδ' e.1 e.2).2
      · intro e; simpa [Sum.elim_comp_inl] using (hδ' e.1 e.2).1
    · funext q
      simp only [liftedStar, Pi.add_apply, fromCols_mulVec, liftE_mulVec, ← mulVec_mulVec,
        slopeMat_mulVec, Sum.elim_comp_inl, Sum.elim_comp_inr, mul_add, Finset.sum_add_distrib]
      ring

end LiftedStar

/-! ### The exact-affine entries `L_d(Θ_J)` -/

/-- When every edge is affine on the ranges of `Θ`, the image `L(Θ)` is the affine
image `S Θ + b` with `b_q = ∑_p β_{q,p}`, which `StarSet.set_affineMap` represents
exactly as a star: this is the entry `L_d(Θ_J)` of the recurrence. -/
theorem image_kanLayer_eq_affine_of_affine (φ : m → n → ℝ → ℝ) (s β : m → n → ℝ) (l u : n → ℝ)
    (haff : ∀ q p, ∀ t ∈ Set.Icc (l p) (u p), φ q p t = s q p * t + β q p)
    (Θ : Set (n → ℝ)) (hΘ : Θ ⊆ box l u) :
    kanLayer φ '' Θ = (fun x q => (∑ p, s q p * x p) + ∑ p, β q p) '' Θ := by
  refine Set.image_congr fun x hx => funext fun q => ?_
  exact exact_layer_eq_affine φ s β l u haff x (mem_box.1 (hΘ hx)) q

/-! ### The recurrence `𝓕_{d-1} ↦ 𝓕_d` -/

/-- The region star `Θ_J = Θ ∩ {x : x_p ∈ J_p for all p}` of the piece assignment
`J` (a piece `J_p ⊆ ℝ` for every input node `p`). -/
def regionStar (Θ : Set (n → ℝ)) (J : n → Set ℝ) : Set (n → ℝ) :=
  Θ ∩ {x | ∀ p, x p ∈ J p}

/-- One layer of the recurrence of Theorem 2, from `𝓕_{d-1} = 𝓕` to `𝓕_d = 𝓕'`
under the layer with edges `φ`: every `Θ ∈ 𝓕` has finitely many piece
assignments `J ∈ 𝒥` whose region stars cover `Θ`, and for each of them, with
`Θ_J ⊆ [l_1,u_1] × ⋯ × [l_n,u_n]` ("the ranges of `Θ_J`"), `𝓕'` contains either

* the lifted star `Ω(Θ_J)`, with slopes, offsets and ranges certified on the box
  as in the first part of the theorem, or
* `L_d(Θ_J)`, when every edge is affine on the ranges of `Θ_J`.

Only membership in `𝓕'` is required, so the theorem also covers any list that
contains these entries; the paper's `𝓕_d`, which consists of exactly them, is
the special case. -/
def LayerStep (φ : m → n → ℝ → ℝ) (𝓕 : Set (Set (n → ℝ))) (𝓕' : Set (Set (m → ℝ))) : Prop :=
  ∀ Θ ∈ 𝓕, ∃ 𝒥 : Set (n → Set ℝ), 𝒥.Finite ∧ Θ ⊆ ⋃ J ∈ 𝒥, regionStar Θ J ∧
    ∀ J ∈ 𝒥, ∃ l u : n → ℝ, regionStar Θ J ⊆ box l u ∧
      ((∃ s olo ohi elo ehi : m → n → ℝ,
          (∀ q p, ∀ t ∈ Set.Icc (l p) (u p),
            φ q p t - s q p * t ∈ Set.Icc (olo q p) (ohi q p)) ∧
          (∀ q p, ∀ t ∈ Set.Icc (l p) (u p), φ q p t ∈ Set.Icc (elo q p) (ehi q p)) ∧
          liftedSet s olo ohi elo ehi (regionStar Θ J) ∈ 𝓕') ∨
       (∃ s β : m → n → ℝ,
          (∀ q p, ∀ t ∈ Set.Icc (l p) (u p), φ q p t = s q p * t + β q p) ∧
          kanLayer φ '' regionStar Θ J ∈ 𝓕'))

/-- One layer step is sound: the image of `⋃ 𝓕` under the layer lies in `⋃ 𝓕'`. -/
theorem layerStep_sound (φ : m → n → ℝ → ℝ) {𝓕 : Set (Set (n → ℝ))} {𝓕' : Set (Set (m → ℝ))}
    (h : LayerStep φ 𝓕 𝓕') : kanLayer φ '' ⋃₀ 𝓕 ⊆ ⋃₀ 𝓕' := by
  rintro _ ⟨x, hx, rfl⟩
  obtain ⟨Θ, hΘ, hxΘ⟩ := Set.mem_sUnion.1 hx
  obtain ⟨𝒥, -, hcover, hJ⟩ := h Θ hΘ
  obtain ⟨J, hJ𝒥, hxJ⟩ := Set.mem_iUnion₂.1 (hcover hxΘ)
  obtain ⟨l, u, hbox, hrel | haff⟩ := hJ J hJ𝒥
  · obtain ⟨s, olo, ohi, elo, ehi, hoff, hrange, hmem⟩ := hrel
    exact Set.mem_sUnion.2 ⟨_, hmem,
      lifted_sound φ s olo ohi elo ehi l u hoff hrange _ hbox ⟨x, hxJ, rfl⟩⟩
  · obtain ⟨s, β, -, hmem⟩ := haff
    exact Set.mem_sUnion.2 ⟨_, hmem, ⟨x, hxJ, rfl⟩⟩

/-! ### The composed network -/

variable {dims : ℕ → Type*}

/-- The network `N = L_D ∘ ⋯ ∘ L_1`, where `L d : ℝ^{n_d} → ℝ^{n_{d+1}}` is the
paper's layer `L_{d+1}`; `compose L D` has `D` layers. -/
def compose (L : ∀ d, (dims d → ℝ) → (dims (d + 1) → ℝ)) : ∀ D, (dims 0 → ℝ) → (dims D → ℝ)
  | 0 => id
  | D + 1 => L D ∘ compose L D

@[simp] theorem compose_zero (L : ∀ d, (dims d → ℝ) → (dims (d + 1) → ℝ)) :
    compose L 0 = id := rfl

@[simp] theorem compose_succ (L : ∀ d, (dims d → ℝ) → (dims (d + 1) → ℝ)) (D : ℕ) :
    compose L (D + 1) = L D ∘ compose L D := rfl

variable [∀ d, Fintype (dims d)]

/-- **Theorem 2, "Consequently" part (soundness of the composed lists).**  Let
`N = L_D ∘ ⋯ ∘ L_1` be the KAN with layers `L d = kanLayer (φ d)`, let
`𝓕 0 = {B}` (the star `⟨0, I, 𝔹⟩` represents `B = 𝔹`, `StarSet.set_identity`), and
let `𝓕 (d+1)` arise from `𝓕 d` by one step of the recurrence (`LayerStep`) for
every `d < D`.  Then `N(𝔹) ⊆ ⋃_{Ω ∈ 𝓕_D} Ω`. -/
theorem compose_sound (φ : ∀ d, dims (d + 1) → dims d → ℝ → ℝ) (D : ℕ)
    (𝓕 : ∀ d, Set (Set (dims d → ℝ))) (B : Set (dims 0 → ℝ))
    (h0 : 𝓕 0 = {B}) (hstep : ∀ d < D, LayerStep (φ d) (𝓕 d) (𝓕 (d + 1))) :
    compose (fun d => kanLayer (φ d)) D '' B ⊆ ⋃₀ 𝓕 D := by
  induction D with
  | zero =>
    rw [compose_zero, Set.image_id, h0, Set.sUnion_singleton]
  | succ D ih =>
    rw [compose_succ, Set.image_comp]
    refine (Set.image_mono (ih fun d hd => hstep d (hd.trans (Nat.lt_succ_self D)))).trans ?_
    exact layerStep_sound (φ D) (hstep D (Nat.lt_succ_self D))

/-- **Theorem 2, property corollary.**  Under the hypotheses of `compose_sound`,
for every property `Π = P`, if `Ω ⊆ Π` for every `Ω ∈ 𝓕_D`, then `N(𝔹) ⊆ Π`. -/
theorem compose_sound_property (φ : ∀ d, dims (d + 1) → dims d → ℝ → ℝ) (D : ℕ)
    (𝓕 : ∀ d, Set (Set (dims d → ℝ))) (B : Set (dims 0 → ℝ))
    (h0 : 𝓕 0 = {B}) (hstep : ∀ d < D, LayerStep (φ d) (𝓕 d) (𝓕 (d + 1)))
    (P : Set (dims D → ℝ)) (hP : ∀ Ω ∈ 𝓕 D, Ω ⊆ P) :
    compose (fun d => kanLayer (φ d)) D '' B ⊆ P :=
  (compose_sound φ D 𝓕 B h0 hstep).trans (Set.sUnion_subset hP)

end KanVerify

#print axioms KanVerify.lifted_sound
#print axioms KanVerify.set_liftedStar
#print axioms KanVerify.compose_sound
#print axioms KanVerify.compose_sound_property
