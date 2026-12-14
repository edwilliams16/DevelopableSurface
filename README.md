# developablesurface

`DevelopableSurface_FP.py` is a FreeCAD macro that makes a parametric
(FeaturePython) developable ruled surface between two closed, planar, convex
curves, normally periodic B-splines. The curves' planes need not be parallel.

## Use

1. Copy or link `DevelopableSurface_FP.py` into the FreeCAD macro directory.
   Keep the name: saved documents need it there to recompute.
2. Select two closed edges, or two sketches with one closed curve each.
3. Run the macro.
4. Optional: select the surface and run the macro again to add its flat pattern,
   an `UnrolledSurface` object on the xy-plane.

## Properties

| Property | Meaning |
|---|---|
| Curve1, Curve2 | The linked edges |
| Tolerance | Allowed distance between the surface edges and the curves |
| AngularTolerance | Allowed change of the surface normal along a ruling |
| MaxSamples | Upper limit for the number of rulings interpolated |
| Samples, EdgeDeviation, Twist | Results achieved (read-only) |
| AngleAnomaly | Gaussian curvature integrated over the surface, in degrees (read-only). Zero if exactly developable, otherwise negative |

AngleAnomaly leaves out rulings where one end is practically standing still (below
0.1% of the average speed), as the surface normal is not defined at that end.

The flat pattern has two properties: Source (the surface) and Seam, the position
of the cut around the surface from 0 to 1. The cut starts along the Y axis with
curve 1 at the origin, and the outside of the surface faces up (+Z). Move the
pattern with its Placement.

## Limits

- FreeCAD's `Shape.Area` can be off by a few tenths of a percent for flat
  patterns of curves with straight stretches. The outline itself is accurate.
- The edges of the surface approximate the curves within Tolerance.
- Each curve must lie entirely on one side of the other's plane.
- Curves with sharp corners are not supported.
- A curve inside an `App::Part` or Body is linked by its path from the outermost
  container, which makes the surface depend on that container. The surface itself
  can therefore not be put in the same container without relinking its curves.

## Tests

    freecadcmd tests/test_developable.py
