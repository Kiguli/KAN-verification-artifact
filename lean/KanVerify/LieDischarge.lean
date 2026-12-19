/-
Proposition 2 of the paper (sound Lie-derivative discharge), Appendix B.

Correspondence with the paper:

* the two-layer KAN barrier `B(x) = ∑_q φ_q(z_q)` with hidden nodes
  `z_q = ∑_p ψ_{q,p}(x_p)` is `barrier φ ψ`, with `z_q(x) = kanLayer ψ x q`
  (file `KanLayer.lean`); `n` indexes the inputs `p`, `m` the hidden nodes `q`;
* the vector field `f : ℝ^n → ℝ^n` is `f : (n → ℝ) → (n → ℝ)`;
* the Lie derivative `𝓛_f B(x) = ∇B(x) · f(x)` is `lieDeriv f B x`, the Fréchet
  derivative of `B` at `x` applied to the direction `f(x)`
  (`lieDeriv_eq_sum_partial` writes it as `∑_p ∂B/∂x_p(x) f_p(x)`, and
  `lieDeriv_barrier` is the chain-rule expansion
  `∑_p (∑_q φ'_q(z_q(x)) ψ'_{q,p}(x_p)) f_p(x)`);
* the finitely many boxes `𝔹_i` covering `X` are `box (lo i) (hi i)`, `i : ι`
  with `ι` finite, and `pr_p 𝔹_i = [lo i p, hi i p]`;
* closed intervals and their arithmetic are `Interval` with the standard sum
  `[a,b] + [c,d] = [a+c, b+d]` and product (the hull of the four endpoint
  products); `Interval.mem_add`, `Interval.mem_mul` and `Interval.mem_sum` are
  the inclusion properties, and `Interval.sup` is `sup`;
* the enclosures `[B̲_i, B̄_i] ⊇ B(𝔹_i)`, `[z̲_{q,i}, z̄_{q,i}] ⊇ z_q(𝔹_i)`,
  `F_{p,i} ⊇ f_p(𝔹_i)` are `hB`, `hz`, `hF`; `Ψ_{q,p,i} ∋ ψ'_{q,p}(x)` for
  `x ∈ pr_p 𝔹_i` and `Φ_{q,i} ∋ φ'_q(z)` for `z ∈ [z̲_{q,i}, z̄_{q,i}]`, at the
  points where the derivatives exist, are `hΨ`, `hΦ` (`DifferentiableAt` and
  `deriv`);
* `Γ_i = ∑_p (∑_q Φ_{q,i} Ψ_{q,p,i}) F_{p,i}` in interval arithmetic is
  `lieBound (Φ i) (Ψ i) (F i)`, and `sup Γ_i ≤ 0` is `hΓ`.

`lie_discharge` is the proposition up to its last clause.  The last clause ("for
`k ≥ 2` these are all `x ∈ X` with `B(x) = 0`") rests on the `C^{k-1}`
smoothness of B-splines of degree `k ≥ 2` and of the SiLU base branch, which is
not formalized here; `lie_discharge_of_differentiable` proves the clause from
the hypothesis that every edge is differentiable everywhere.
-/
import KanVerify.SoundCompose
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Prod

namespace KanVerify

/-! ### Closed intervals with the standard interval arithmetic -/

/-- A closed interval `[lo, hi]` of reals, as interval arithmetic handles it. -/
@[ext] structure Interval where
  lo : ℝ
  hi : ℝ

namespace Interval

instance : Membership ℝ Interval := ⟨fun I t => I.lo ≤ t ∧ t ≤ I.hi⟩

theorem mem_def {I : Interval} {t : ℝ} : t ∈ I ↔ I.lo ≤ t ∧ t ≤ I.hi := Iff.rfl

/-- `sup [lo, hi] = hi`. -/
def sup (I : Interval) : ℝ := I.hi

theorem le_sup_of_mem {I : Interval} {t : ℝ} (h : t ∈ I) : t ≤ I.sup := (mem_def.1 h).2

instance : Zero Interval := ⟨⟨0, 0⟩⟩

/-- Interval sum `[a,b] + [c,d] = [a+c, b+d]`. -/
instance : Add Interval := ⟨fun I J => ⟨I.lo + J.lo, I.hi + J.hi⟩⟩

/-- Interval product `[a,b] · [c,d] = [min(ac,ad,bc,bd), max(ac,ad,bc,bd)]`. -/
instance : Mul Interval :=
  ⟨fun I J =>
    ⟨min (min (I.lo * J.lo) (I.lo * J.hi)) (min (I.hi * J.lo) (I.hi * J.hi)),
     max (max (I.lo * J.lo) (I.lo * J.hi)) (max (I.hi * J.lo) (I.hi * J.hi))⟩⟩

@[simp] theorem zero_lo : (0 : Interval).lo = 0 := rfl
@[simp] theorem zero_hi : (0 : Interval).hi = 0 := rfl
@[simp] theorem add_lo (I J : Interval) : (I + J).lo = I.lo + J.lo := rfl
@[simp] theorem add_hi (I J : Interval) : (I + J).hi = I.hi + J.hi := rfl

theorem mul_lo (I J : Interval) :
    (I * J).lo = min (min (I.lo * J.lo) (I.lo * J.hi)) (min (I.hi * J.lo) (I.hi * J.hi)) := rfl

theorem mul_hi (I J : Interval) :
    (I * J).hi = max (max (I.lo * J.lo) (I.lo * J.hi)) (max (I.hi * J.lo) (I.hi * J.hi)) := rfl

/-- Interval sums form a commutative monoid, so finite sums `∑ i, I i` are the
iterated interval sums. -/
instance : AddCommMonoid Interval where
  add_assoc a b c := by ext <;> simp [add_assoc]
  zero_add a := by ext <;> simp
  add_zero a := by ext <;> simp
  add_comm a b := by ext <;> simp [add_comm]
  nsmul := nsmulRec

theorem mem_zero : (0 : ℝ) ∈ (0 : Interval) := ⟨le_rfl, le_rfl⟩

/-- **Inclusion monotonicity of the interval sum.** -/
theorem mem_add {I J : Interval} {x y : ℝ} (hx : x ∈ I) (hy : y ∈ J) : x + y ∈ I + J :=
  ⟨add_le_add (mem_def.1 hx).1 (mem_def.1 hy).1, add_le_add (mem_def.1 hx).2 (mem_def.1 hy).2⟩

/-- `x y` lies between `a y` and `b y` when `a ≤ x ≤ b`. -/
theorem mul_between_right {a b x y : ℝ} (hax : a ≤ x) (hxb : x ≤ b) :
    min (a * y) (b * y) ≤ x * y ∧ x * y ≤ max (a * y) (b * y) := by
  rcases le_total 0 y with hy | hy
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right hax hy),
      (mul_le_mul_of_nonneg_right hxb hy).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_right hxb hy),
      (mul_le_mul_of_nonpos_right hax hy).trans (le_max_left _ _)⟩

/-- `a y` lies between `a c` and `a d` when `c ≤ y ≤ d`. -/
theorem mul_between_left {c d y a : ℝ} (hcy : c ≤ y) (hyd : y ≤ d) :
    min (a * c) (a * d) ≤ a * y ∧ a * y ≤ max (a * c) (a * d) := by
  rcases le_total 0 a with ha | ha
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_left hcy ha),
      (mul_le_mul_of_nonneg_left hyd ha).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_left hyd ha),
      (mul_le_mul_of_nonpos_left hcy ha).trans (le_max_left _ _)⟩

/-- **Inclusion monotonicity of the interval product.** -/
theorem mem_mul {I J : Interval} {x y : ℝ} (hx : x ∈ I) (hy : y ∈ J) : x * y ∈ I * J := by
  obtain ⟨hx₁, hx₂⟩ := mem_def.1 hx
  obtain ⟨hy₁, hy₂⟩ := mem_def.1 hy
  obtain ⟨h₁, h₂⟩ := mul_between_right (y := y) hx₁ hx₂
  obtain ⟨hlo₁, hlo₂⟩ := mul_between_left (a := I.lo) hy₁ hy₂
  obtain ⟨hhi₁, hhi₂⟩ := mul_between_left (a := I.hi) hy₁ hy₂
  rw [mem_def, mul_lo, mul_hi]
  constructor
  · refine le_trans (le_min ?_ ?_) h₁
    · exact (min_le_left _ _).trans hlo₁
    · exact (min_le_right _ _).trans hhi₁
  · refine h₂.trans (max_le ?_ ?_)
    · exact hlo₂.trans (le_max_left _ _)
    · exact hhi₂.trans (le_max_right _ _)

/-- **Inclusion monotonicity of finite interval sums.** -/
theorem mem_sum {ι : Type*} (s : Finset ι) (x : ι → ℝ) (I : ι → Interval)
    (h : ∀ i ∈ s, x i ∈ I i) : ∑ i ∈ s, x i ∈ ∑ i ∈ s, I i := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using mem_zero
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact mem_add (h a (Finset.mem_insert_self a s))
      (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

end Interval

/-! ### The two-layer barrier and its Lie derivative -/

variable {m n : Type*} [Fintype m] [Fintype n]

/-- The two-layer KAN barrier `B(x) = ∑_q φ_q(z_q(x))` with hidden nodes
`z_q(x) = ∑_p ψ_{q,p}(x_p) = kanLayer ψ x q`. -/
def barrier (φ : m → ℝ → ℝ) (ψ : m → n → ℝ → ℝ) (x : n → ℝ) : ℝ :=
  ∑ q, φ q (kanLayer ψ x q)

/-- The Lie derivative `𝓛_f B(x) = ∇B(x) · f(x)`: the derivative of `B` at `x` in
the direction `f(x)`. -/
noncomputable def lieDeriv (f : (n → ℝ) → (n → ℝ)) (B : (n → ℝ) → ℝ) (x : n → ℝ) : ℝ :=
  fderiv ℝ B x (f x)

omit [Fintype m] in
/-- `∇B(x) · f(x) = ∑_p ∂B/∂x_p(x) f_p(x)`, with `∂B/∂x_p(x)` the derivative of
`B` at `x` along the coordinate vector `e_p`. -/
theorem lieDeriv_eq_sum_partial [DecidableEq n] (f : (n → ℝ) → (n → ℝ)) (B : (n → ℝ) → ℝ)
    (x : n → ℝ) :
    lieDeriv f B x = ∑ p, fderiv ℝ B x (Pi.single p 1) * f x p := by
  unfold lieDeriv
  conv_lhs => rw [← Finset.univ_sum_single (f x)]
  rw [map_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  have : (Pi.single p (f x p) : n → ℝ) = f x p • (Pi.single p (1 : ℝ) : n → ℝ) := by
    rw [← Pi.single_smul' p (f x p) (1 : ℝ), smul_eq_mul, mul_one]
  rw [this, map_smul, smul_eq_mul, mul_comm]

/-- **Chain rule for the two-layer barrier.**  If every `ψ_{q,p}` has derivative
`ψ'_{q,p}` at `x_p` and every `φ_q` has derivative `φ'_q` at `z_q(x)`, then `B`
is differentiable at `x` with derivative `∑_q φ'_q ∑_p ψ'_{q,p} e_p^*`, where
`e_p^*` is the `p`-th coordinate projection. -/
theorem barrier_hasFDerivAt (φ : m → ℝ → ℝ) (ψ : m → n → ℝ → ℝ) (φ' : m → ℝ) (ψ' : m → n → ℝ)
    (x : n → ℝ) (hψ : ∀ q p, HasDerivAt (ψ q p) (ψ' q p) (x p))
    (hφ : ∀ q, HasDerivAt (φ q) (φ' q) (kanLayer ψ x q)) :
    HasFDerivAt (barrier φ ψ)
      (∑ q, φ' q • ∑ p, ψ' q p • (ContinuousLinearMap.proj p : (n → ℝ) →L[ℝ] ℝ)) x := by
  have hz : ∀ q, HasFDerivAt (fun y => kanLayer ψ y q)
      (∑ p, ψ' q p • (ContinuousLinearMap.proj p : (n → ℝ) →L[ℝ] ℝ)) x := by
    intro q
    unfold kanLayer
    exact HasFDerivAt.fun_sum fun p _ => (hψ q p).comp_hasFDerivAt x (hasFDerivAt_apply p x)
  unfold barrier
  exact HasFDerivAt.fun_sum fun q _ => (hφ q).comp_hasFDerivAt x (hz q)

/-- **The Lie derivative by the chain rule:**
`𝓛_f B(x) = ∑_p (∑_q φ'_q(z_q(x)) ψ'_{q,p}(x_p)) f_p(x)`. -/
theorem lieDeriv_barrier (φ : m → ℝ → ℝ) (ψ : m → n → ℝ → ℝ) (f : (n → ℝ) → (n → ℝ))
    (φ' : m → ℝ) (ψ' : m → n → ℝ) (x : n → ℝ)
    (hψ : ∀ q p, HasDerivAt (ψ q p) (ψ' q p) (x p))
    (hφ : ∀ q, HasDerivAt (φ q) (φ' q) (kanLayer ψ x q)) :
    lieDeriv f (barrier φ ψ) x = ∑ p, (∑ q, φ' q * ψ' q p) * f x p := by
  unfold lieDeriv
  rw [(barrier_hasFDerivAt φ ψ φ' ψ' x hψ hφ).fderiv]
  simp only [ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
  ring

/-! ### Proposition 2 -/

/-- The interval bound `Γ = ∑_p (∑_q Φ_q Ψ_{q,p}) F_p`, evaluated in interval
arithmetic. -/
def lieBound (Φ : m → Interval) (Ψ : m → n → Interval) (F : n → Interval) : Interval :=
  ∑ p, (∑ q, Φ q * Ψ q p) * F p

/-- **Proposition 2 (sound Lie-derivative discharge).**  Let `B(x) = ∑_q φ_q(z_q)`
with `z_q = ∑_p ψ_{q,p}(x_p)`, let `f` be a vector field and `X` be covered by
the finitely many boxes `𝔹_i = box (lo i) (hi i)`.  Suppose that for every `i`
the intervals `Bint i ⊇ B(𝔹_i)`, `zint i q ⊇ z_q(𝔹_i)`, `F i p ⊇ f_p(𝔹_i)`,
`Ψ i q p ∋ ψ'_{q,p}(t)` for every `t` in the `p`-th side of `𝔹_i` and
`Φ i q ∋ φ'_q(z)` for every `z ∈ zint i q`, at the points where these derivatives
exist, and let `Γ_i = lieBound (Φ i) (Ψ i) (F i)` in interval arithmetic.  If
`sup Γ_i ≤ 0` for every `i` with `0 ∈ Bint i`, then `𝓛_f B(x) ≤ 0` for every
`x ∈ X` with `B(x) = 0` at which all `ψ_{q,p}` are differentiable at `x_p` and all
`φ_q` at `z_q(x)`. -/
theorem lie_discharge (φ : m → ℝ → ℝ) (ψ : m → n → ℝ → ℝ) (f : (n → ℝ) → (n → ℝ))
    (X : Set (n → ℝ)) {ι : Type*} [Finite ι] (lo hi : ι → n → ℝ)
    (hcover : X ⊆ ⋃ i, box (lo i) (hi i))
    (Bint : ι → Interval) (zint : ι → m → Interval) (F : ι → n → Interval)
    (Ψ : ι → m → n → Interval) (Φ : ι → m → Interval)
    (hB : ∀ i, ∀ x ∈ box (lo i) (hi i), barrier φ ψ x ∈ Bint i)
    (hz : ∀ i q, ∀ x ∈ box (lo i) (hi i), kanLayer ψ x q ∈ zint i q)
    (hF : ∀ i p, ∀ x ∈ box (lo i) (hi i), f x p ∈ F i p)
    (hΨ : ∀ i q p, ∀ t ∈ Set.Icc (lo i p) (hi i p),
      DifferentiableAt ℝ (ψ q p) t → deriv (ψ q p) t ∈ Ψ i q p)
    (hΦ : ∀ i q, ∀ z ∈ zint i q, DifferentiableAt ℝ (φ q) z → deriv (φ q) z ∈ Φ i q)
    (hΓ : ∀ i, (0 : ℝ) ∈ Bint i → (lieBound (Φ i) (Ψ i) (F i)).sup ≤ 0) :
    ∀ x ∈ X, barrier φ ψ x = 0 →
      (∀ q p, DifferentiableAt ℝ (ψ q p) (x p)) →
      (∀ q, DifferentiableAt ℝ (φ q) (kanLayer ψ x q)) →
      lieDeriv f (barrier φ ψ) x ≤ 0 := by
  intro x hxX hx0 hdψ hdφ
  obtain ⟨i, hxi⟩ := Set.mem_iUnion.1 (hcover hxX)
  have h0 : (0 : ℝ) ∈ Bint i := hx0 ▸ hB i x hxi
  rw [lieDeriv_barrier φ ψ f (fun q => deriv (φ q) (kanLayer ψ x q))
    (fun q p => deriv (ψ q p) (x p)) x (fun q p => (hdψ q p).hasDerivAt)
    (fun q => (hdφ q).hasDerivAt)]
  refine le_trans (Interval.le_sup_of_mem ?_) (hΓ i h0)
  unfold lieBound
  refine Interval.mem_sum _ _ _ fun p _ => Interval.mem_mul ?_ (hF i p x hxi)
  refine Interval.mem_sum _ _ _ fun q _ => Interval.mem_mul ?_ ?_
  · exact hΦ i q _ (hz i q x hxi) (hdφ q)
  · exact hΨ i q p _ (mem_box.1 hxi p) (hdψ q p)

/-- **Proposition 2, last clause, under an explicit smoothness hypothesis.**  If
every edge `ψ_{q,p}` and `φ_q` is differentiable everywhere (as the spline part
of degree `k ≥ 2` and the SiLU base branch are), the conclusion holds at every
`x ∈ X` with `B(x) = 0`. -/
theorem lie_discharge_of_differentiable (φ : m → ℝ → ℝ) (ψ : m → n → ℝ → ℝ)
    (f : (n → ℝ) → (n → ℝ)) (X : Set (n → ℝ)) {ι : Type*} [Finite ι] (lo hi : ι → n → ℝ)
    (hcover : X ⊆ ⋃ i, box (lo i) (hi i))
    (Bint : ι → Interval) (zint : ι → m → Interval) (F : ι → n → Interval)
    (Ψ : ι → m → n → Interval) (Φ : ι → m → Interval)
    (hB : ∀ i, ∀ x ∈ box (lo i) (hi i), barrier φ ψ x ∈ Bint i)
    (hz : ∀ i q, ∀ x ∈ box (lo i) (hi i), kanLayer ψ x q ∈ zint i q)
    (hF : ∀ i p, ∀ x ∈ box (lo i) (hi i), f x p ∈ F i p)
    (hΨ : ∀ i q p, ∀ t ∈ Set.Icc (lo i p) (hi i p),
      DifferentiableAt ℝ (ψ q p) t → deriv (ψ q p) t ∈ Ψ i q p)
    (hΦ : ∀ i q, ∀ z ∈ zint i q, DifferentiableAt ℝ (φ q) z → deriv (φ q) z ∈ Φ i q)
    (hΓ : ∀ i, (0 : ℝ) ∈ Bint i → (lieBound (Φ i) (Ψ i) (F i)).sup ≤ 0)
    (hψd : ∀ q p, Differentiable ℝ (ψ q p)) (hφd : ∀ q, Differentiable ℝ (φ q)) :
    ∀ x ∈ X, barrier φ ψ x = 0 → lieDeriv f (barrier φ ψ) x ≤ 0 :=
  fun x hx h0 =>
    lie_discharge φ ψ f X lo hi hcover Bint zint F Ψ Φ hB hz hF hΨ hΦ hΓ x hx h0
      (fun q p => hψd q p _) (fun q => hφd q _)

end KanVerify

#print axioms KanVerify.Interval.mem_add
#print axioms KanVerify.Interval.mem_mul
#print axioms KanVerify.Interval.mem_sum
#print axioms KanVerify.lieDeriv_barrier
#print axioms KanVerify.lie_discharge
#print axioms KanVerify.lie_discharge_of_differentiable
