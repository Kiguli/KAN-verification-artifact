/-
KanVerify: machine-checked lemmas for star-set reachability of
Kolmogorov–Arnold Networks.

Formalized statements (numbering follows the paper):
* `StarSet.set_affineMap`, `StarSet.set_refine` — Lemma 5: stars transform
  exactly under affine maps and halfspace refinement.
* `KanVerify.certified_min` / `certified_max` — Lemma 6: Lipschitz-sampled
  extrema are sound; `KanVerify.poly_deriv_bound` — the derivative bound
  stated after Lemma 6.
* `KanVerify.parallel_bounds_iff`, `KanVerify.parallel_relax_sound` — Lemma 3(i)
  and the end-to-end soundness of the implementation's parallel relaxation.
* `KanVerify.chord_gap_bound` — Lemma 4, with the weaker constant 1/4.
* `KanVerify.relaxed_layer_sound`, `KanVerify.exact_layer_eq_affine` — the
  single-layer steps of Theorems 3 and 1.
* `StarSet.set_eulerStar`, `KanVerify.reachTube_sound`,
  `KanVerify.reachTube_sound_stars` — the Euler step of CS3 and the reach tube
  of the paper's case-study appendix: the Euler transform is exact on a
  star, and the discrete-time reach tube `Ω_{k+1} = merge (E (R (Ω_k)))`
  contains every Euler trajectory from `X₀`.  The continuous-time
  certificate is not formalized.
-/
import KanVerify.Star
import KanVerify.Sampling
import KanVerify.Relaxation
import KanVerify.ChordGap
import KanVerify.PolyBound
import KanVerify.KanLayer
import KanVerify.ReachTube
