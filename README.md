# developablesurface

`DevelopableSurface_FP.py` is a FreeCAD macro that makes a parametric
(FeaturePython) developable surface between two closed, planar curves. The
curves may have corners and need not be convex, and their planes need not be
parallel.

## Use

1. Copy or link `DevelopableSurface_FP.py` into the FreeCAD macro directory.
   Keep the name: saved documents need it there to recompute.
2. Select two closed curves: each an edge, a sketch with one closed curve (for
   example a polygon of lines), or a planar face, whose outer edge is used.
3. Run the macro.
4. Optional: select the surface and run the macro again to add its flat pattern,
   an `UnrolledSurface` object on the xy-plane.

## The surface

The surface is made of pieces of two kinds:

- strips, where the rulings move along both curves, and
- cone fans, where one end of the rulings stays at an apex while the other end
  runs along the other curve.

Fans sit at the corners of a curve, where a straight edge faces a single point
of the other curve, and over the dents of a curve that is not convex. Where
the surface can be smooth the pieces join without a crease. They meet at a
crease where both curves have a corner on the same ruling, as in a pyramid
frustum, or where no smooth surface exists, as at the inner corners of a star.

For two convex curves the surface is the side of their convex hull. For other
curves there are often many developable surfaces; the macro takes the one with
the least total bending between neighbouring rulings.

Two smooth convex curves give one face. Otherwise each piece is a face, and
the result is a shell of them, or a compound of faces if MakeShell is false.
Pieces that lie in one plane are joined into one flat face.

## Properties

| Property | Meaning |
|---|---|
| Curve1, Curve2 | The linked curves |
| Tolerance | Allowed distance between the surface edges and the curves |
| AngularTolerance | Allowed change of the surface normal along a ruling |
| MaxSamples | Upper limit for the number of rulings interpolated in each face |
| MakeShell | Join several faces into one shell (default), else leave a compound |
| Samples, EdgeDeviation, Twist | Results achieved (read-only) |
| Pieces | Number of faces (read-only) |
| Crease | Largest angle between neighbouring faces, in degrees (read-only). Within AngularTolerance where they join smoothly |
| AngleAnomaly | Gaussian curvature integrated over the surface, in degrees (read-only). Zero if exactly developable, otherwise negative |

AngleAnomaly leaves out rulings where one end is practically standing still (below
0.1% of the average speed), as the surface normal is not defined at that end.

The flat pattern has two properties: Source (the surface) and Seam, the position
of the cut around the surface from 0 to 1. The cut starts along the Y axis with
curve 1 at the origin, and the outside of the surface faces up (+Z). Move the
pattern with its Placement.

The flat pattern is a shell of planar faces, one for each face of the surface,
joined at the rulings between them. Where the seam cuts through a face of the
surface, that face gives two faces of the pattern, one at each end.

Set ColorFaces to true to see which faces correspond: each face of the surface
gets its own colour, and its faces in the pattern get the same one. Setting it
back to false gives both objects back a single colour. The read-only property
SourceFaces lists, for each face of the pattern, the number of its face in the
surface (1 for Face1).

## Limits

- FreeCAD's `Shape.Area` can be off by a few tenths of a percent for flat
  patterns of curves with straight stretches. The outline itself is accurate.
- The edges of the surface approximate the curves within Tolerance.
- Each curve must lie entirely on one side of the other's plane.
- Corners are found where edges meet at an angle. A corner inside a single
  edge, such as a B-spline with a knot of full multiplicity, is not found.
- For curves with deep or many dents, the surface found may fold or cross
  itself, or no surface may be found.
- A curve inside an `App::Part` or Body is linked by its path from the outermost
  container, which makes the surface depend on that container. The surface itself
  can therefore not be put in the same container without relinking its curves.

## Tests

    freecadcmd tests/test_developable.py
