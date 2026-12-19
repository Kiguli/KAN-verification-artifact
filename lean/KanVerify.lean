/-
Machine-checked statements of the paper on verifying Kolmogorov–Arnold
networks (numbering follows the paper).

* Lemma 1 (KANs are piecewise with zero tails): `KanVerify.lemma_pieces`,
  `KanVerify.edge_deg1_noBase_piecewiseAffine`,
  `KanVerify.kanLayer_deg1_noBase_piecewiseAffine` (BSpline).
* Lemma 2 (knot-cell case splits), (i)–(iv): `KanVerify.regionStars_cover`,
  `KanVerify.regionStar_set`, `KanVerify.card_regionStar_rows`,
  `KanVerify.regionStar_edge_poly`, `KanVerify.KnotPartition.card_assignments`,
  `KanVerify.KnotPartition.card_meeting_le` (CaseSplits); (iii) for B-spline
  edges `KanVerify.regionStar_edge_poly_bspline` (Bridge).
* Theorem 1 (exact degree-1 reachability): `KanVerify.KanNet.exact_reach`
  (ExactReach), and for degree-1 no-base B-spline networks
  `KanVerify.BSplineNet.exact_reach` (Bridge); single-layer step
  `KanVerify.exact_layer_eq_affine` (KanLayer).
* Corollary 1 (decision procedure with counterexamples): `KanVerify.witness`,
  `KanVerify.mu_attained` (Witness), `KanVerify.BSplineNet.witness` (Bridge).
* Lemma 3 (tightest parallel bounds): (i)–(ii) `KanVerify.parallel_bounds_iff`,
  `KanVerify.parallel_exact_of_affine` (Relaxation),
  `KanVerify.parallel_offsets_sound`, `KanVerify.parallel_offsets_tight`,
  `KanVerify.gap_eq_zero_of_affine` (Offsets); (iii)
  `KanVerify.chordSlope_optimal` (ChordOptimal).
* Lemma 4 (quadratic relaxation gap, sharp constant M₂h²/8 and its equality
  case): `KanVerify.sharp_gap_bound`, `KanVerify.sharp_gap_eq` (SharpGap).
* Lemma 5 (star transformations): `StarSet.set_affineMap`,
  `StarSet.set_refine` (Star).
* Lemma 6 (uniform-grid Lipschitz bound): `KanVerify.certified_min`,
  `KanVerify.certified_max` (Sampling), `KanVerify.poly_deriv_bound` (PolyBound),
  `KanVerify.parallel_relax_sound` (Relaxation).
* Theorem 2 (soundness of the lifted star), both parts:
  `KanVerify.lifted_sound`, `KanVerify.set_liftedStar`, `KanVerify.compose_sound`,
  `KanVerify.compose_sound_property` (SoundCompose).
* Proposition 1 (unsound extrapolation): `KanVerify.prop_tails`,
  `KanVerify.exists_unsound_extrapolation` (Tails).
* Proposition 2 (sound Lie-derivative discharge): `KanVerify.lie_discharge`,
  `KanVerify.lie_discharge_of_differentiable` (LieDischarge); the clause for
  k ≥ 2, `KanVerify.lie_discharge_deg_ge_two` (LieSmooth).
* Proposition 3 (native vs. hinge-wise relaxation), (i)–(iii):
  `KanVerify.hinge_native_vs_hingewise` (Hinge).
* Reach-tube soundness (E14): `KanVerify.reachTube_sound`,
  `KanVerify.reachTube_sound_stars` (ReachTube).
-/
import KanVerify.Star
import KanVerify.Sampling
import KanVerify.Relaxation
import KanVerify.ChordGap
import KanVerify.PolyBound
import KanVerify.KanLayer
import KanVerify.ReachTube
import KanVerify.BSpline
import KanVerify.Tails
import KanVerify.CaseSplits
import KanVerify.ExactReach
import KanVerify.Witness
import KanVerify.Offsets
import KanVerify.ChordOptimal
import KanVerify.SharpGap
import KanVerify.Hinge
import KanVerify.SoundCompose
import KanVerify.LieDischarge
import KanVerify.Bridge
import KanVerify.LieSmooth
