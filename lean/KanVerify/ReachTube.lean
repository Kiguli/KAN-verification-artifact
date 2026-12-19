/-
Multi-step reach tubes for KAN-ODEs (discrete time): the Euler step of CS3 and
the reach tube of the paper's case-study appendix.

The recurrence the implementation runs is

    Ω₀ = ⟨X₀⟩,   Ω_{k+1} = merge (E (R (Ω_k)))

where `R` is the (sound) star reach operator for the KAN vector field `N`
with the input retained in the predicate, `E` is the Euler map
`x ↦ x + Δt N(x)` acting per star, and `merge` is the identity or any sound
union over-approximation.  The reach tube is sound: every trajectory of
`x_{k+1} = x_k + Δt N(x_k)` from `X₀` satisfies `x_k ∈ Ω_k` for all `k`.

The content is that soundness is an *induction over single-step containment*,
with each ingredient contributing exactly one containment:

* `StarSet.set_eulerStar` — `E` is exact on a star: it is an affine-in-
  predicate transform (the `Δt c' + (Π_in + Δt V') α` of the paper), so it
  loses nothing.  This is the Euler-step instance of Lemma 5
  (`StarSet.set_affineMap`), with the same "predicate untouched" shape.
* `eulerStep_image_subset_eulerStar` — soundness of `R` (Theorems 1 and 2)
  turns that exactness into one-step containment.
* `SoundMerge` — merge is *any* superset, which is why the merge schedule is
  a tightness knob and never a soundness obligation.
* `reachTube_of_stepSubset` — `Nat` induction glues the steps.

Continuous time (the `(Δt²/2)·M_k` bloat with the inflate-and-check
certificate for `H_k`, reported with the reach tubes in the paper's case-study
appendix) is *not* formalized here; it needs a Taylor remainder over a flow.
-/
import KanVerify.Star

open Matrix

/-! ### The Euler transform of a star is exact -/

namespace StarSet

variable {ι κ π : Type*} [Fintype κ]

/-- The Euler transform `E` of a star, in the form the verifier uses.

`S = ⟨c', V', C, d⟩` is the star produced by propagating the KAN vector field
`N`: its ambient point is `N(x) = c' + V' α`, and the input is retained in the
predicate, recoverable as `x = c_in + Π_in α` (the paper writes the pure
projection `x = Π_in α`; allowing a center `c_in` covers the usual case where
the input star itself has one).  Then

    x + Δt N(x) = (c_in + Δt c') + (Π_in + Δt V') α,

a star over the *same* predicate `{a : C a ≤ d}`. -/
def eulerStar (dt : ℝ) (cin : ι → ℝ) (Pin : Matrix ι κ ℝ) (S : StarSet ι κ π) :
    StarSet ι κ π :=
  ⟨cin + dt • S.c, Pin + dt • S.V, S.C, S.d⟩

/-- **Euler step of CS3, exactness of `E` (Lemma 5 instance).**  `eulerStar`
represents exactly the set of Euler-stepped points `(c_in + Π_in α) +
Δt (c' + V' α)` as `α` ranges over the predicate polytope — no
over-approximation, and the predicate is untouched. -/
theorem set_eulerStar (dt : ℝ) (cin : ι → ℝ) (Pin : Matrix ι κ ℝ)
    (S : StarSet ι κ π) :
    (S.eulerStar dt cin Pin).set
      = (fun a => (cin + Pin *ᵥ a) + dt • (S.c + S.V *ᵥ a)) '' S.pred := by
  unfold set eulerStar pred
  refine Set.image_congr fun a _ => ?_
  simp only
  rw [Matrix.add_mulVec, Matrix.smul_mulVec]
  ext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

end StarSet

namespace KanVerify

variable {ι κ π : Type*} [Fintype κ]

/-! ### The Euler discretization -/

/-- One explicit-Euler step of the vector field `N` with time step `Δt`. -/
def eulerStep (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) (x : ι → ℝ) : ι → ℝ :=
  x + dt • N x

/-- `x` is a trajectory of `x_{k+1} = x_k + Δt N(x_k)` started in `X₀`. -/
def IsEulerTraj (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) (X₀ : Set (ι → ℝ))
    (x : ℕ → ι → ℝ) : Prop :=
  x 0 ∈ X₀ ∧ ∀ k, x (k + 1) = eulerStep dt N (x k)

/-! ### `R`, `E`, `merge` -/

/-- Soundness of the reach operator `R` on `Ω`: the returned set of
(input, value) pairs contains the graph of `N` over `Ω`.  This is what star
propagation with the input retained in the predicate delivers — Theorems 1 and 2,
built from `StarSet.set_affineMap` and `StarSet.set_refine`. -/
def SoundReach (N : (ι → ℝ) → ι → ℝ) (Ω : Set (ι → ℝ))
    (P : Set ((ι → ℝ) × (ι → ℝ))) : Prop :=
  ∀ x ∈ Ω, (x, N x) ∈ P

/-- The Euler transform `E` on a set of (input, vector-field-value) pairs:
`(x, v) ↦ x + Δt v`. -/
def eulerTransform (dt : ℝ) (P : Set ((ι → ℝ) × (ι → ℝ))) : Set (ι → ℝ) :=
  (fun p => p.1 + dt • p.2) '' P

/-- `merge` is sound when it only ever over-approximates: the identity, the
interval-hull star, or anything else. -/
def SoundMerge (m : Set (ι → ℝ) → Set (ι → ℝ)) : Prop := ∀ A, A ⊆ m A

theorem soundMerge_id : SoundMerge (id : Set (ι → ℝ) → Set (ι → ℝ)) :=
  fun _ => subset_rfl

/-! ### Single-step containment -/

/-- A sound `R` plus the exact `E` gives one-step containment. -/
theorem eulerStep_image_subset_eulerTransform (dt : ℝ) (N : (ι → ℝ) → ι → ℝ)
    {Ω : Set (ι → ℝ)} {P : Set ((ι → ℝ) × (ι → ℝ))} (h : SoundReach N Ω P) :
    eulerStep dt N '' Ω ⊆ eulerTransform dt P := by
  rintro _ ⟨x, hx, rfl⟩
  exact ⟨(x, N x), h x hx, rfl⟩

/-- `S`, with input recovery `x = c_in + Π_in α`, is a sound reach result for
`N` on `Ω`: every `x ∈ Ω` is witnessed by a predicate point of `S` whose
ambient value is `N x`.  `R` returns a union of such stars, one per region. -/
def StarReachOn (N : (ι → ℝ) → ι → ℝ) (Ω : Set (ι → ℝ)) (cin : ι → ℝ)
    (Pin : Matrix ι κ ℝ) (S : StarSet ι κ π) : Prop :=
  ∀ x ∈ Ω, ∃ a ∈ S.pred, cin + Pin *ᵥ a = x ∧ S.c + S.V *ᵥ a = N x

/-- One-step containment through a single star: the Euler image of `Ω` lands
in the star `E(S)` produced by `eulerStar`. -/
theorem eulerStep_image_subset_eulerStar (dt : ℝ) (N : (ι → ℝ) → ι → ℝ)
    {Ω : Set (ι → ℝ)} {cin : ι → ℝ} {Pin : Matrix ι κ ℝ} {S : StarSet ι κ π}
    (h : StarReachOn N Ω cin Pin S) :
    eulerStep dt N '' Ω ⊆ (S.eulerStar dt cin Pin).set := by
  rintro _ ⟨x, hx, rfl⟩
  obtain ⟨a, ha, hin, hout⟩ := h x hx
  rw [StarSet.set_eulerStar]
  refine ⟨a, ha, ?_⟩
  show cin + Pin *ᵥ a + dt • (S.c + S.V *ᵥ a) = eulerStep dt N x
  rw [hin, hout]
  rfl

/-- One-step containment through a *union* of stars followed by a merge:
`R` covers `Ω` by region stars `S j`, `E` maps each exactly, and `Ω'` is any
set containing every resulting star. -/
theorem eulerStep_image_subset_of_starCover
    (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) {Ω Ω' : Set (ι → ℝ)}
    {J : Type*} {κ' π' : J → Type*} [∀ j, Fintype (κ' j)]
    {S : ∀ j, StarSet ι (κ' j) (π' j)} {cin : J → ι → ℝ}
    {Pin : ∀ j, Matrix ι (κ' j) ℝ}
    (hR : ∀ x ∈ Ω, ∃ j, ∃ a ∈ (S j).pred,
      cin j + Pin j *ᵥ a = x ∧ (S j).c + (S j).V *ᵥ a = N x)
    (hmerge : ∀ j, ((S j).eulerStar dt (cin j) (Pin j)).set ⊆ Ω') :
    eulerStep dt N '' Ω ⊆ Ω' := by
  rintro _ ⟨x, hx, rfl⟩
  obtain ⟨j, a, ha, hin, hout⟩ := hR x hx
  refine hmerge j ?_
  rw [StarSet.set_eulerStar]
  refine ⟨a, ha, ?_⟩
  show cin j + Pin j *ᵥ a + dt • ((S j).c + (S j).V *ᵥ a) = eulerStep dt N x
  rw [hin, hout]
  rfl

/-! ### The induction -/

/-- The composition argument: reach-tube soundness *is* `Nat` induction over
single-step containment. -/
theorem reachTube_of_stepSubset (dt : ℝ) (N : (ι → ℝ) → ι → ℝ)
    {X₀ : Set (ι → ℝ)} {Ω : ℕ → Set (ι → ℝ)}
    (hΩ₀ : X₀ ⊆ Ω 0) (hstep : ∀ k, eulerStep dt N '' Ω k ⊆ Ω (k + 1))
    {x : ℕ → ι → ℝ} (hx : IsEulerTraj dt N X₀ x) :
    ∀ k, x k ∈ Ω k := by
  intro k
  induction k with
  | zero => exact hΩ₀ hx.1
  | succ k ih =>
    rw [hx.2 k]
    exact hstep k ⟨x k, ih, rfl⟩

/-- **Reach tube — sound multi-step reach tubes for KAN-ODEs.**

Given a sound reach operator `R` for the KAN vector field `N`, a sound `merge`,
an initial over-approximation `X₀ ⊆ Ω₀`, and the tube built by the paper's
recurrence `Ω_{k+1} = merge (E (R (Ω_k)))`, every Euler trajectory from `X₀`
stays in the tube: `x_k ∈ Ω_k` for all `k`. -/
theorem reachTube_sound (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) (X₀ : Set (ι → ℝ))
    (R : Set (ι → ℝ) → Set ((ι → ℝ) × (ι → ℝ)))
    (merge : Set (ι → ℝ) → Set (ι → ℝ)) (Ω : ℕ → Set (ι → ℝ))
    (hR : ∀ A, SoundReach N A (R A)) (hmerge : SoundMerge merge)
    (hΩ₀ : X₀ ⊆ Ω 0)
    (hΩ : ∀ k, Ω (k + 1) = merge (eulerTransform dt (R (Ω k))))
    {x : ℕ → ι → ℝ} (hx : IsEulerTraj dt N X₀ x) :
    ∀ k, x k ∈ Ω k := by
  refine reachTube_of_stepSubset dt N hΩ₀ (fun k => ?_) hx
  rw [hΩ k]
  exact (eulerStep_image_subset_eulerTransform dt N (hR (Ω k))).trans (hmerge _)

/-- **Reach tube, star form.**  The same statement with `R` and `merge`
spelled out as the verifier realizes them: at each step `R` covers `Ω_k` by
region stars `S k j` that retain the input in the predicate and represent `N`
exactly, `E` is `eulerStar` (exact, by `StarSet.set_eulerStar`), and `merge` is
any `Ω_{k+1}` containing all of them. -/
theorem reachTube_sound_stars
    (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) (X₀ : Set (ι → ℝ)) (Ω : ℕ → Set (ι → ℝ))
    {J : ℕ → Type*} {κ' : ∀ k, J k → Type*} {π' : ∀ k, J k → Type*}
    [∀ k j, Fintype (κ' k j)]
    (S : ∀ k j, StarSet ι (κ' k j) (π' k j)) (cin : ∀ k, J k → ι → ℝ)
    (Pin : ∀ k j, Matrix ι (κ' k j) ℝ)
    (hΩ₀ : X₀ ⊆ Ω 0)
    (hR : ∀ k, ∀ x ∈ Ω k, ∃ j, ∃ a ∈ (S k j).pred,
      cin k j + Pin k j *ᵥ a = x ∧ (S k j).c + (S k j).V *ᵥ a = N x)
    (hmerge : ∀ k j, ((S k j).eulerStar dt (cin k j) (Pin k j)).set ⊆ Ω (k + 1))
    {x : ℕ → ι → ℝ} (hx : IsEulerTraj dt N X₀ x) :
    ∀ k, x k ∈ Ω k :=
  reachTube_of_stepSubset dt N hΩ₀
    (fun k => eulerStep_image_subset_of_starCover dt N (hR k) (hmerge k)) hx

/-! ### Reach-avoid -/

/-- **Reach tube, reach-avoid corollary.**  Per-star LPs establishing
`Ω_k ∩ U = ∅` for `k ≤ k*` and `Ω_{k*} ⊆ T` discharge reach-avoid for every
trajectory in the tube. -/
theorem reachAvoid_of_reachTube {Ω : ℕ → Set (ι → ℝ)} {x : ℕ → ι → ℝ}
    (htube : ∀ k, x k ∈ Ω k) {U T : Set (ι → ℝ)} {K : ℕ}
    (hsafe : ∀ k ≤ K, Ω k ∩ U = ∅) (htarget : Ω K ⊆ T) :
    (∀ k ≤ K, x k ∉ U) ∧ x K ∈ T := by
  refine ⟨fun k hk hxU => ?_, htarget (htube K)⟩
  have hmem : x k ∈ Ω k ∩ U := ⟨htube k, hxU⟩
  rw [hsafe k hk] at hmem
  simp at hmem

/-! ### Non-vacuity -/

/-- The tightest possible reach operator: return the graph of `N` itself. -/
def graphReach (N : (ι → ℝ) → ι → ℝ) (A : Set (ι → ℝ)) :
    Set ((ι → ℝ) × (ι → ℝ)) :=
  (fun y => (y, N y)) '' A

theorem soundReach_graphReach (N : (ι → ℝ) → ι → ℝ) (A : Set (ι → ℝ)) :
    SoundReach N A (graphReach N A) :=
  fun x hx => ⟨x, hx, rfl⟩

/-- The tube the paper's recurrence produces with the exact reach operator and
`merge = id`. -/
def exactTube (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) (X₀ : Set (ι → ℝ)) :
    ℕ → Set (ι → ℝ)
  | 0 => X₀
  | k + 1 => id (eulerTransform dt (graphReach N (exactTube dt N X₀ k)))

/-- Non-vacuity: every hypothesis of `reachTube_sound` is dischargeable, and
the theorem then delivers a real containment.  (`merge = id` is the tightest
instance; any other sound merge only widens the tube.) -/
theorem exactTube_sound (dt : ℝ) (N : (ι → ℝ) → ι → ℝ) (X₀ : Set (ι → ℝ))
    {x : ℕ → ι → ℝ} (hx : IsEulerTraj dt N X₀ x) :
    ∀ k, x k ∈ exactTube dt N X₀ k :=
  reachTube_sound dt N X₀ (graphReach N) id (exactTube dt N X₀)
    (soundReach_graphReach N) soundMerge_id subset_rfl (fun _ => rfl) hx

/-! ### A worked instance of the star form -/

section Linear

variable [Fintype ι]

/-- The star tube for the linear field `N x = A x`, run with `merge = id`: the
Euler step acts on the center and the generator matrix, and the predicate is
never touched — the shape `StarSet.set_eulerStar` licenses. -/
def linTube (dt : ℝ) (A : Matrix ι ι ℝ) (S₀ : StarSet ι κ π) :
    ℕ → StarSet ι κ π
  | 0 => S₀
  | k + 1 =>
    ⟨(linTube dt A S₀ k).c + dt • (A *ᵥ (linTube dt A S₀ k).c),
      (linTube dt A S₀ k).V + dt • (A * (linTube dt A S₀ k).V),
      (linTube dt A S₀ k).C, (linTube dt A S₀ k).d⟩

/-- End-to-end instance of `reachTube_sound_stars`: for the linear field
`N x = A x` every hypothesis is discharged concretely (`R` by
`StarSet.set_affineMap`'s computation, `merge` by the identity), and every
Euler trajectory started in the star `S₀` stays inside `linTube` for all `k`. -/
theorem linTube_sound (dt : ℝ) (A : Matrix ι ι ℝ) (S₀ : StarSet ι κ π)
    {x : ℕ → ι → ℝ} (hx : IsEulerTraj dt (fun y => A *ᵥ y) S₀.set x) :
    ∀ k, x k ∈ (linTube dt A S₀ k).set := by
  refine reachTube_sound_stars dt (fun y => A *ᵥ y) S₀.set
    (fun k => (linTube dt A S₀ k).set)
    (J := fun _ => Unit) (κ' := fun _ _ => κ) (π' := fun _ _ => π)
    (fun k _ => ⟨A *ᵥ (linTube dt A S₀ k).c, A * (linTube dt A S₀ k).V,
      (linTube dt A S₀ k).C, (linTube dt A S₀ k).d⟩)
    (fun k _ => (linTube dt A S₀ k).c) (fun k _ => (linTube dt A S₀ k).V)
    subset_rfl ?_ ?_ hx
  · rintro k _ ⟨a, ha, rfl⟩
    refine ⟨(), a, ha, rfl, ?_⟩
    show A *ᵥ (linTube dt A S₀ k).c + (A * (linTube dt A S₀ k).V) *ᵥ a
      = A *ᵥ ((linTube dt A S₀ k).c + (linTube dt A S₀ k).V *ᵥ a)
    rw [mulVec_add, ← mulVec_mulVec]
  · intro k _
    exact subset_rfl

end Linear

end KanVerify
