/-
Derivative bound for polynomials in centered form by interval arithmetic on
the coefficients (the derivative bound stated after Lemma 6 of the paper).

For `p(x) = ∑ⱼ aⱼ (x − t)ʲ` and `x ∈ [l, u]`, every centered power satisfies
`|x − t| ≤ s_max = max |l − t| |u − t|`, so bounding the derivative term by
term gives `|p'(x)| ≤ ∑_{j≥1} j |aⱼ| s_max^{j−1}`.  This is exactly the
Lipschitz constant `kanverify.relax` computes for a spline cell from its local
polynomial coefficients.
-/
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

open Finset Set

namespace KanVerify

/-- A degree-`≤ d` polynomial in centered form `x ↦ ∑ⱼ aⱼ (x − t)ʲ`. -/
noncomputable def centeredPoly (d : ℕ) (a : Fin (d + 1) → ℝ) (t x : ℝ) : ℝ :=
  ∑ j : Fin (d + 1), a j * (x - t) ^ (j : ℕ)

/-- The derivative `x ↦ ∑ⱼ aⱼ · j (x − t)^{j−1}` of `centeredPoly`.  The
`j = 0` term vanishes thanks to the factor `(j : ℝ) = 0` (the `ℕ`-subtraction
`0 - 1 = 0` in the exponent is harmless). -/
noncomputable def centeredPolyDeriv (d : ℕ) (a : Fin (d + 1) → ℝ) (t x : ℝ) : ℝ :=
  ∑ j : Fin (d + 1), a j * ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1))

/-- `centeredPolyDeriv` really is the derivative of `centeredPoly`. -/
theorem centeredPoly_hasDerivAt (d : ℕ) (a : Fin (d + 1) → ℝ) (t x : ℝ) :
    HasDerivAt (centeredPoly d a t) (centeredPolyDeriv d a t x) x := by
  have h : ∀ j : Fin (d + 1),
      HasDerivAt (fun y : ℝ => a j * (y - t) ^ (j : ℕ))
        (a j * ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1))) x := by
    intro j
    have h1 : HasDerivAt (fun y : ℝ => (y - t) ^ (j : ℕ))
        ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1) * 1) x :=
      ((hasDerivAt_id' x).sub_const t).fun_pow (j : ℕ)
    have h2 := h1.const_mul (a j)
    have he : a j * ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1) * 1)
        = a j * ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1)) := by ring
    rwa [he] at h2
  have hsum : HasDerivAt (fun y : ℝ => ∑ j : Fin (d + 1), a j * (y - t) ^ (j : ℕ))
      (∑ j : Fin (d + 1), a j * ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1))) x :=
    HasDerivAt.fun_sum fun j _ => h j
  exact hsum

/-- **Derivative bound stated after Lemma 6 of the paper (by interval arithmetic on the
coefficients).**  On `[l, u]`, with `s_max = max |l − t| |u − t|`:
`|p'(x)| ≤ ∑ⱼ j |aⱼ| s_max^{j−1}`. -/
theorem poly_deriv_bound (d : ℕ) (a : Fin (d + 1) → ℝ) (t l u : ℝ) :
    ∀ x ∈ Icc l u, |centeredPolyDeriv d a t x| ≤
      ∑ j : Fin (d + 1), (j : ℕ) * |a j| * max |l - t| |u - t| ^ ((j : ℕ) - 1) := by
  intro x hx
  set smax : ℝ := max |l - t| |u - t| with hsmax
  have hxt : |x - t| ≤ smax := by
    rw [abs_le]
    constructor
    · have h1 : -smax ≤ -|l - t| := neg_le_neg (le_max_left _ _)
      have h2 : -|l - t| ≤ l - t := neg_abs_le _
      linarith [hx.1]
    · have h1 : u - t ≤ |u - t| := le_abs_self _
      have h2 : |u - t| ≤ smax := le_max_right _ _
      linarith [hx.2]
  calc |centeredPolyDeriv d a t x|
      ≤ ∑ j : Fin (d + 1), |a j * ((j : ℕ) * (x - t) ^ ((j : ℕ) - 1))| := by
        rw [centeredPolyDeriv]
        exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin (d + 1), (j : ℕ) * |a j| * smax ^ ((j : ℕ) - 1) := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul, abs_mul, abs_pow, Nat.abs_cast]
        have hpow : |x - t| ^ ((j : ℕ) - 1) ≤ smax ^ ((j : ℕ) - 1) :=
          pow_le_pow_left₀ (abs_nonneg _) hxt _
        calc |a j| * ((j : ℕ) * |x - t| ^ ((j : ℕ) - 1))
            ≤ |a j| * ((j : ℕ) * smax ^ ((j : ℕ) - 1)) :=
              mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_left hpow (Nat.cast_nonneg _)) (abs_nonneg _)
          _ = (j : ℕ) * |a j| * smax ^ ((j : ℕ) - 1) := by ring

/-- The derivative bound restated for `deriv`. -/
theorem poly_deriv_bound' (d : ℕ) (a : Fin (d + 1) → ℝ) (t l u : ℝ) :
    ∀ x ∈ Icc l u, |deriv (centeredPoly d a t) x| ≤
      ∑ j : Fin (d + 1), (j : ℕ) * |a j| * max |l - t| |u - t| ^ ((j : ℕ) - 1) := by
  intro x hx
  rw [(centeredPoly_hasDerivAt d a t x).deriv]
  exact poly_deriv_bound d a t l u x hx

end KanVerify
