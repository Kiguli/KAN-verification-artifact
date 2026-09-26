"""The smallest interesting case, worked end to end and printed.

A ``[1, 1]`` KAN -- one input, one output, *one edge* -- with a degree-1 spline
on 4 cells.  The whole network is a single continuous piecewise-linear function
of one variable, so you can check every number below by hand.

Run it to see, concretely:

* what the knot partition looks like and where the network's kinks are;
* that exact star reachability splits the input interval at exactly those
  knots, and nowhere else;
* that the resulting certified output range equals the true range;
* that raising the spline degree to 3 makes the same function non-piecewise-
  affine, so the same query now needs relaxation -- and what that costs.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kanverify import KAN, box_star, reach            # noqa: E402
from kanverify.reach import _regions                  # noqa: E402


def rule():
    print("-" * 68)


def show_partition(layer):
    knots, poly = layer.pieces()
    print(f"grid            [{layer.grid_min}, {layer.grid_max}], "
          f"G = {layer.num_cells} cells, degree k = {layer.degree}")
    print(f"extended knots  {np.round(knots, 3).tolist()}")
    print(f"pieces          {layer.n_cells} bounded + 2 zero tails")
    print("the edge phi(x), piece by piece (coefficients in powers of x - t_g):")
    for g in range(layer.n_cells):
        c = poly[0, 0, g]
        if not np.abs(c).any():
            continue
        terms = " + ".join(f"{v:+.4f}*s^{j}" for j, v in enumerate(c)
                           if abs(v) > 1e-12)
        print(f"    x in [{knots[g]:+.2f}, {knots[g + 1]:+.2f}]   "
              f"s = x - ({knots[g]:+.2f}):  {terms}")


def main():
    # ---------------------------------------------------------------- model
    net = KAN([1, 1], seed=0, degree=1, num_cells=4, use_base=False,
              grid_min=-1.0, grid_max=1.0)
    layer = net.layers[0]
    layer.coef[0, 0] = np.array([0.0, 1.0, -0.5, 1.5, 0.2])

    rule()
    print("A ONE-EDGE KAN.  z = phi(x), phi a degree-1 spline.")
    rule()
    show_partition(layer)

    # ---------------------------------------------------- exact reachability
    lo, hi = -0.35, 0.62
    rule()
    print(f"QUERY: certify the range of z over x in [{lo}, {hi}].")
    rule()

    knots, _ = layer.pieces()
    regs = _regions(knots, lo, hi)
    print(f"The input interval meets {len(regs)} pieces of the partition, so "
          f"exact\nreachability splits the star into {len(regs)} of them:")
    for rlo, rhi, cell in regs:
        tag = "zero tail" if cell is None else f"cell {cell}"
        print(f"    [{rlo:+.4f}, {rhi:+.4f}]   {tag}")
    print("\nNote what the split is: a box constraint on the *input* "
          "coordinate,\nat knots fixed before training.  A ReLU network would "
          "split on the sign\nof a learned affine form instead.")

    stars, stats = reach(net, box_star([lo], [hi]), mode="exact")
    print(f"\n{stats}")
    print("output stars, one per piece:")
    for s, (rlo, rhi, _) in zip(stars, regs):
        a, b = s.bounds()
        print(f"    x in [{rlo:+.4f}, {rhi:+.4f}]  ->  "
              f"z in [{a[0]:+.6f}, {b[0]:+.6f}]")

    cl = min(s.bounds()[0][0] for s in stars)
    ch = max(s.bounds()[1][0] for s in stars)
    xs = np.linspace(lo, hi, 200001)
    zs = net.forward(xs[:, None])[:, 0]
    print(f"\ncertified range   [{cl:+.9f}, {ch:+.9f}]")
    print(f"true range (dense) [{zs.min():+.9f}, {zs.max():+.9f}]")
    print(f"gap               {cl - zs.min():+.2e} / {ch - zs.max():+.2e}   "
          f"(exact: sound and complete)")
    assert cl <= zs.min() + 1e-12 and ch >= zs.max() - 1e-12

    # --------------------------------------------------- what degree 3 costs
    rule()
    print("SAME QUERY, degree-3 spline (the KAN default).")
    rule()
    net3 = KAN([1, 1], seed=0, degree=3, num_cells=4, use_base=False,
               grid_min=-1.0, grid_max=1.0)
    net3.layers[0].coef[0, 0] = np.array([0.0, 1.0, -0.5, 1.5, 0.2, -0.3, 0.4])
    show_partition(net3.layers[0])

    stars3, stats3 = reach(net3, box_star([lo], [hi]), mode="hybrid")
    cl3 = min(s.bounds()[0][0] for s in stars3)
    ch3 = max(s.bounds()[1][0] for s in stars3)
    zs3 = net3.forward(xs[:, None])[:, 0]
    print(f"\n{stats3}")
    print(f"certified range   [{cl3:+.9f}, {ch3:+.9f}]")
    print(f"true range (dense) [{zs3.min():+.9f}, {zs3.max():+.9f}]")
    print(f"gap               {cl3 - zs3.min():+.2e} / {ch3 - zs3.max():+.2e}")
    print("\nStill split at exactly the same knots -- the partition is a "
          "property of\nthe grid, not the degree.  What changed is that each "
          "piece is now a cubic,\nso within a piece the affine bounds are a "
          "relaxation rather than the\nfunction itself.  That is the whole "
          "difference degree makes.")
    assert cl3 <= zs3.min() + 1e-9 and ch3 >= zs3.max() - 1e-9

    # --------------------------------------------------------- two dimensions
    rule()
    print("TWO INPUTS: where the cost actually lives.")
    rule()
    for n_out in (2, 8, 32):
        net2 = KAN([2, n_out], seed=1, degree=1, num_cells=4, use_base=False,
                   grid_min=-1.0, grid_max=1.0)
        _, st = reach(net2, box_star([-0.35, -0.35], [0.62, 0.62]),
                      mode="exact")
        edges = 2 * n_out
        print(f"    n_out = {n_out:2d}   edges = {edges:3d}   "
              f"nonlinear units = {edges:3d}   output stars = {st.stars_out}")
    print("\nThe number of nonlinear units grows with n_out, the number of "
          "case splits\ndoes not: all n_out edges leaving input coordinate p "
          "are functions of the\nsame scalar x_p.  That is the shared-branching "
          "lemma, and it is why a KAN's\nedge-quadratic nonlinearity count is "
          "not the disaster it looks like.")
    rule()


if __name__ == "__main__":
    main()
