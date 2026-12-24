"""Run with:  freecadcmd tests/test_developable.py   (from the project directory)

Reports each case; raises at the end if any failed.
"""
import os
import sys
import tempfile
import time
from math import acos, cos, degrees, pi, sin

import FreeCAD as App
import numpy as np
import Part

sys.path.insert(0, os.getcwd())
import DevelopableSurface_FP as D

V = App.Vector
failures: list[str] = []


def check(name, ok, info=""):
    print("PASS" if ok else "FAIL", name, info, flush=True)
    if not ok:
        failures.append(name)


def spline(points, placement=None):
    c = Part.BSplineCurve()
    c.interpolate(Points=points, PeriodicFlag=True)
    e = c.toShape()
    if placement:
        e.Placement = placement
    return e


def poles(points, placement=None):
    c = Part.BSplineCurve()
    c.buildFromPoles(points, True, 3)
    e = c.toShape()
    if placement:
        e.Placement = placement
    return e


def ellipse(a, b, n=24, start=0.0, sign=1):
    return [V(a * cos(start + sign * 2 * pi * k / n), b * sin(start + sign * 2 * pi * k / n), 0) for k in range(n)]


def box(a, b):
    """Rectangle with enough collinear poles to make straight stretches."""
    k = (-1, -0.6, -0.2, 0.2, 0.6)
    return ([V(a * t, -b, 0) for t in k] + [V(a, b * t, 0) for t in k]
            + [V(-a * t, b, 0) for t in k] + [V(-a, -b * t, 0) for t in k])


def egg(n=12):
    return [V((20 + 4 * cos(2 * pi * k / n)) * cos(2 * pi * k / n), 14 * sin(2 * pi * k / n), 0) for k in range(n)]


def place(x, y, z, axis=V(0, 0, 1), angle=0):
    return App.Placement(V(x, y, z), App.Rotation(axis, angle))


def feature(doc, e1, e2):
    a, b = doc.addObject("Part::Feature", "A"), doc.addObject("Part::Feature", "B")
    a.Shape, b.Shape = e1, e2
    fp = D.makeDevelopableSurface(doc, (a, ""), (b, ""))
    doc.recompute()
    return fp


def true_area(surf):
    """Integrate between knots: Shape.Area is not accurate for many knots."""
    edges = [surf.vIso(v) for v in (0.0, 1.0)]
    knots = surf.getUKnots()
    nodes, weights = np.polynomial.legendre.leggauss(5)
    area = 0
    for a, b in zip(knots, knots[1:]):
        for x, wx in zip(nodes, weights):
            (p1, d1), (p2, d2) = (c.getD1((a + b + (b - a) * x) / 2) for c in edges)
            for y, wy in zip(nodes, weights):
                v = (y + 1) / 2
                area += wx * wy * (b - a) / 4 * (d1 * (1 - v) + d2 * v).cross(p2 - p1).Length
    return area


def outline_area(flat):
    """Area of a flat pattern: the sum of the areas inside the outlines of its
    faces, from fine polygons."""
    return sum(face_area(f) for f in flat.Faces)


def face_area(flat):
    """Area inside the outline of a planar face, from a fine polygon."""
    points: list = []
    for e in flat.OuterWire.OrderedEdges:
        first, last = e.ParameterRange
        us = np.linspace(first, last, 20001)
        pts = [tuple(e.valueAt(u))[:2] for u in us]
        if points and np.hypot(*np.subtract(points[-1], pts[0])) > np.hypot(*np.subtract(points[-1], pts[-1])):
            pts.reverse()
        elif not points:
            following = flat.OuterWire.OrderedEdges[1]
            start = [np.array(tuple(v.Point)[:2]) for v in following.Vertexes]
            if min(np.hypot(*(pts[-1] - v)) for v in start) > 1e-6:
                pts.reverse()
        points += pts
    x, y = np.array(points).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def gauss(face):
    """Largest |K| * size^2, independent of the macro's own measurements."""
    u0, u1, v0, v1 = face.ParameterRange
    size = face.BoundBox.DiagonalLength
    return max(
        abs(face.curvatureAt(u0 + (u1 - u0) * (i + 0.37) / 200, v)[0]
            * face.curvatureAt(u0 + (u1 - u0) * (i + 0.37) / 200, v)[1])
        for i in range(200) for v in (0.1, 0.5, 0.9)
    ) * size**2


base = spline(ellipse(30, 20))
cases = {
    "parallel, similar": (base, spline(ellipse(15, 10), place(0, 0, 40))),
    "parallel, crossed ellipses": (base, spline(ellipse(10, 25), place(5, 3, 40))),
    "other direction and start": (base, spline(ellipse(10, 25, n=48, start=2.0, sign=-1), place(5, 3, 40))),
    "curve 2 below": (base, spline(ellipse(10, 25), place(5, 3, -40))),
    "tilted 30": (base, spline(egg(), place(0, 5, 45, V(1, 0.3, 0), 30))),
    "tilted 75": (base, spline(egg(), place(60, 5, 50, V(0, 1, 0), 75))),
    "far offset": (base, spline(egg(), place(150, 40, 30, V(1, 1, 0), 10))),
    "control points": (poles(ellipse(30, 20, n=8)), poles(ellipse(10, 25, n=7, start=1.0), place(4, 2, 35, V(1, 2, 0), 20))),
    "flat sides": (poles(box(30, 15)), poles(box(12, 20), place(3, 2, 30, V(0, 0, 1), 20))),
    "parallel flat sides": (poles(box(30, 15)), poles(box(12, 20), place(0, 0, 30))),
    "flat sides, tilted": (poles(box(30, 15)), poles(box(12, 20), place(3, 2, 40, V(1, 1, 0), 25))),
    "circle to spline": (Part.makeCircle(20), spline(egg(), place(0, 0, 30))),
}
doc = App.newDocument("T")
for name, (e1, e2) in cases.items():
    t = time.time()
    fp = feature(doc, e1, e2)
    ok = fp.isValid() and not fp.Shape.isNull()
    if not ok:
        check(name, False, fp.getStatusString())
        continue
    face = fp.Shape
    info = (f"n={fp.Samples} dev={fp.EdgeDeviation:.2g} twist={fp.Twist:.2g} "
            f"K*L^2={gauss(face):.2g} anomaly={fp.AngleAnomaly:.2g} {time.time() - t:.1f}s")
    # The true curves must lie on the surface
    gap = max(Part.Vertex(p).distToShape(face)[0] for e in (e1, e2) for p in e.discretize(40))
    # The surface lies on the convex hull: tangent planes have everything on one side
    u0, u1, _, _ = face.ParameterRange
    pts = e1.discretize(60) + e2.discretize(60)
    worst = 0
    for i in range(50):
        u = u0 + (u1 - u0) * i / 50
        n, p = face.normalAt(u, 0.5), face.valueAt(u, 0.5)
        h = [(q - p).dot(n) for q in pts]
        worst = max(worst, min(max(h), -min(h)))
    ok = (face.isValid() and fp.EdgeDeviation <= 0.001 and fp.Twist <= 0.05
          and -1e-4 < fp.AngleAnomaly < 1e-9 and gap < 0.002 and worst < 0.02 and len(face.Faces) == 1)
    check(name, ok, info + f" gap={gap:.2g} hull={worst:.2g}")

    # The flat pattern has the same area, edge lengths and inner distances
    for seam in (0.0, 0.37):
        flat = D.makeUnrolledSurface(doc, fp)
        flat.Seam = seam
        doc.recompute()
        if not flat.isValid():
            check(name + " unrolled", False, flat.getStatusString())
            continue
        f = flat.Shape
        surf = face.Surface
        want = [surf.vIso(0.0).length(), surf.vIso(1.0).length()]
        ruling = (surf.value(seam, 0.0) - surf.value(seam, 1.0)).Length
        got = sorted(e.Length for e in f.Edges)
        err = max(abs(a - b) for a, b in zip(got, sorted(want + [ruling, ruling])))
        area = abs(outline_area(f) / true_area(surf) - 1)
        # Corner to corner distances between nearby rulings
        u, ends = D.unroll(surf, seam)
        diag = max(
            abs(np.linalg.norm(ends[k, 0] - ends[k + 1, 1])
                - (surf.value(u[k] % 1, 0.0) - surf.value(u[k + 1] % 1, 1.0)).Length)
            for k in range(len(u) - 1)
        )
        # The outline passes through the ends of all rulings
        outline = f.Faces[0].OuterWire
        off = max(Part.Vertex(*p).distToShape(outline)[0] for p in ends[::3].reshape(-1, 3))
        ok = (f.isValid() and area < 1e-5 and err < 2e-3 and diag < 2e-3 and off < 1e-3
              and f.ShapeType == "Shell" and len(f.Faces) == 1
              and f.BoundBox.ZLength < 1e-6 and f.Faces[0].normalAt(0, 0).z > 0.99)
        check(f"{name} unrolled at {seam}", ok,
              f"area={area:.1g} lengths={err:.1g} diagonals={diag:.1g} off={off:.1g} valid={f.isValid()}")

# Known answer: two circles give a cone frustum
fp = feature(doc, Part.makeCircle(20), Part.makeCircle(10, V(0, 0, 30)))
exact = pi * 30 * (10**2 + 30**2) ** 0.5
check("cone area", abs(fp.Shape.Area / exact - 1) < 1e-5, f"{fp.Shape.Area:.4f} {exact:.4f}")

flat = D.makeUnrolledSurface(doc, fp)
doc.recompute()
slant = (10**2 + 30**2) ** 0.5
a, b = [e for e in flat.Shape.Edges if e.Curve.TypeId == "Part::GeomLine"]
angle = a.tangentAt(a.FirstParameter).getAngle(b.tangentAt(b.FirstParameter))
angle = min(angle, pi - angle)
sector = 2 * pi * 10 / slant  # sector angle of the cone
sector = min(sector % pi, pi - sector % pi)
check("cone sector angle", abs(angle - sector) < 1e-4, f"{angle:.6f} {sector:.6f}")
flat.Placement.Base.x = 100
doc.recompute()
fp.touch()
doc.recompute()
check("pattern keeps its placement", flat.Placement.Base.x == 100 and flat.Shape.BoundBox.XMax > 100)

# Known answer: a hyperboloid, from equal circles with one turned by alpha.
# For a surface of revolution the integral of K is -2 pi times the change of dr/ds.
for alpha in (0.01, 0.5, 1.5):
    R, half, n = 20.0, 15.0, 200
    params = [k / n for k in range(n + 1)]
    rings = [
        D.interpolate(np.array([[R * cos(2 * pi * u + a), R * sin(2 * pi * u + a), z] for u in params[:-1]]), params)
        for a, z in ((0, -half), (alpha, half))
    ]
    surf = Part.BSplineSurface()
    surf.buildFromPolesMultsKnots(
        [list(p) for p in zip(*(c.getPoles() for c in rings))],
        rings[0].getMultiplicities(), [2, 2], rings[0].getKnots(), [0.0, 1.0], True, False, 3, 1,
    )
    slope = R * sin(alpha / 2) ** 2 / half
    exact = -4 * pi * slope / (1 + slope**2) ** 0.5
    got = D.angle_anomaly(surf)
    check(f"anomaly of hyperboloid {alpha}", abs(got / exact - 1) < 1e-5, f"{got:.8f} {exact:.8f}")

# Invalid input must give an error, not a surface
bent = [V(p.x, p.y, 3 * sin(2 * k)) for k, p in enumerate(ellipse(20, 20))]
good = spline(ellipse(10, 10), place(0, 0, 30))
for name, e1, e2, text in [
    ("non-planar", spline(bent), good, "not planar"),
    ("open", Part.makeLine(V(), V(1, 0, 0)), good, "not closed"),
    ("crossing planes", base, spline(ellipse(10, 10), place(0, 0, 2, V(1, 0, 0), 45)), "crosses"),
    ("coplanar", base, spline(ellipse(5, 5)), "crosses"),
]:
    try:
        D.developable_shape(D.closed_wire(e1, "Curve1"), D.closed_wire(e2, "Curve2"), 1e-3, 1e-3, 256)
        check(name, False, "no error")
    except ValueError as error:
        check(name, text in str(error), str(error))

# Corners and curves that are not convex: several faces, cones at the corners
def polygon(points, placement=None):
    w = Part.makePolygon(points + points[:1])
    if placement:
        w.Placement = placement
    return w


def rounded_rect(a, b, r, z=0):
    """Lines and arcs, joined smoothly."""
    corners = [(a - r, -b + r, -pi / 2), (a - r, b - r, 0), (-a + r, b - r, pi / 2), (-a + r, -b + r, pi)]
    edges = []
    for k, (x, y, start) in enumerate(corners):
        p = [V(x + r * cos(start + f * pi / 2), y + r * sin(start + f * pi / 2), z) for f in (0, 0.5, 1)]
        edges.append(Part.Arc(*p).toShape())
        x2, y2, start2 = corners[(k + 1) % 4]
        edges.append(Part.makeLine(p[2], V(x2 + r * cos(start2), y2 + r * sin(start2), z)))
    return Part.Wire(Part.__sortEdges__(edges))


def wobbly(r, amp, lobes, n=48):
    return [V((r + amp * cos(lobes * t)) * cos(t), (r + amp * cos(lobes * t)) * sin(t), 0)
            for t in [2 * pi * k / n for k in range(n)]]


square = [V(-15, -15, 0), V(15, -15, 0), V(15, 15, 0), V(-15, 15, 0)]
tilt = place(2, 3, 30, V(1, 0.4, 0), 25)
kidney = [V(20 * cos(t), 12 * sin(t) + 5 * sin(2 * t), 0) for t in [2 * pi * k / 48 for k in range(48)]]
star = [V((20 if k % 2 == 0 else 11) * cos(pi * k / 5), (20 if k % 2 == 0 else 11) * sin(pi * k / 5), 0) for k in range(10)]
el = spline(ellipse(12, 7), tilt)
# name: (curve 1, curve 2, convex, known crease in degrees or None for smooth)
pieces_cases = {
    "square to circle": (polygon(square), Part.makeCircle(10, V(0, 0, 30)), True, None),
    "square frustum": (polygon(square), polygon([p * 0.5 + V(0, 0, 30) for p in square]), True,
                       degrees(acos(7.5**2 / (30**2 + 7.5**2)))),
    "triangle to tilted square": (polygon([V(0, 20, 0), V(-17, -10, 0), V(17, -10, 0)]),
                                  polygon([V(-8, -8, 0), V(8, -8, 0), V(8, 8, 0), V(-8, 8, 0)], tilt), True, False),
    "pentagon to tilted ellipse": (polygon([V(20 * cos(2 * pi * k / 5), 20 * sin(2 * pi * k / 5), 0) for k in range(5)]),
                                   el, True, None),
    "D to circle": (Part.Wire(Part.__sortEdges__([Part.Arc(V(0, -15, 0), V(15, 0, 0), V(0, 15, 0)).toShape(),
                                                   Part.makeLine(V(0, 15, 0), V(0, -15, 0))])),
                    Part.makeCircle(8, V(0, 0, 25)), True, None),
    "rounded rectangle to circle": (rounded_rect(25, 15, 5), Part.makeCircle(10, V(0, 0, 30)), True, None),
    "rounded rectangles": (rounded_rect(25, 15, 5), rounded_rect(12, 8, 3, 30), True, None),
    "dents to circle": (spline(wobbly(20, 8, 3)), Part.makeCircle(10, V(0, 0, 30)), False, None),
    "dents to dents": (spline(wobbly(20, 6, 3)), spline([p * 0.5 + V(0, 0, 30) for p in wobbly(20, 6, 3)]), False, None),
    "kidney to ellipse": (spline(kidney), spline(ellipse(12, 7), place(0, 0, 25)), False, None),
    "star to circle": (polygon(star), Part.makeCircle(6, V(0, 0, 30)), False, False),
    "L to square": (polygon([V(-15, -15, 0), V(15, -15, 0), V(15, 0, 0), V(0, 0, 0), V(0, 15, 0), V(-15, 15, 0)]),
                    polygon([V(-8, -8, 30), V(8, -8, 30), V(8, 8, 30), V(-8, 8, 30)]), False, False),
}
for name, (e1, e2, convex, crease) in pieces_cases.items():
    t = time.time()
    fp = feature(doc, e1, e2)
    if not fp.isValid() or fp.Shape.isNull():
        check(name, False, fp.getStatusString())
        continue
    shape = fp.Shape
    gap = max(Part.Vertex(p).distToShape(shape)[0] for e in (e1, e2) for p in e.discretize(60))
    info = (f"{shape.ShapeType} faces={fp.Pieces} n={fp.Samples} dev={fp.EdgeDeviation:.2g} twist={fp.Twist:.2g} "
            f"crease={fp.Crease:.3g} anomaly={fp.AngleAnomaly:.2g} gap={gap:.2g} {time.time() - t:.1f}s")
    ok = (shape.isValid() and fp.EdgeDeviation <= 0.001 and fp.Twist <= 0.05 and abs(fp.AngleAnomaly) < 1e-4
          and gap < 0.002 and len(shape.Faces) == fp.Pieces)
    if fp.Pieces > 1:
        ok = ok and shape.ShapeType == "Shell" and len(shape.Shells) == 1
    if crease is None:
        ok = ok and fp.Crease < 0.05  # pieces join smoothly
    elif crease is not False:
        ok = ok and abs(fp.Crease - crease) < 1e-6
    if convex:
        # On the convex hull: the tangent planes have both curves on one side
        pts = e1.discretize(60) + e2.discretize(60)
        worst = 0
        for f in shape.Faces:
            u0, u1, v0, v1 = f.ParameterRange
            for i in range(12):
                u = u0 + (u1 - u0) * (i + 0.5) / 12
                n, p = f.normalAt(u, 0.5), f.valueAt(u, 0.5)
                h = [(q - p).dot(n) for q in pts]
                worst = max(worst, min(max(h), -min(h)))
        ok = ok and worst < 0.02
        info += f" hull={worst:.2g}"
    check(name, ok, info)
    for seam in (0.0, 0.37):
        flat = D.makeUnrolledSurface(doc, fp)
        flat.Seam = seam
        doc.recompute()
        f = flat.Shape
        area = sum(true_area(s) for s in D.surfaces_of(shape))
        err = abs(outline_area(f) / area - 1) if f.isValid() else 1
        # One face for each piece, and one more if the seam cuts a piece in two
        bounds = [b for s in D.surfaces_of(shape) for b in s.bounds()[:2]]
        cut = fp.Pieces > 1 and min(abs((seam - b + 0.5) % 1 - 0.5) for b in bounds) > 1e-6
        # The faces join at the rulings between them: the rest is the outline
        free = [e for e in f.Edges if len(f.ancestorsOfType(e, Part.Face)) == 1]
        joined = len(f.Edges) - len(free) == len(f.Faces) - 1
        # SourceFaces: the faces from each face of the surface add up to its area
        mapped = len(flat.SourceFaces) == len(f.Faces) and max(
            abs(sum(face_area(g) for g, k in zip(f.Faces, flat.SourceFaces) if k == n + 1)
                - true_area(shape.Faces[n].Surface))
            for n in range(len(shape.Faces))) < 1e-5 * area
        check(f"{name} unrolled at {seam}", flat.isValid() and f.isValid() and err < 1e-5
              and f.ShapeType == "Shell" and len(f.Faces) == fp.Pieces + cut and joined and mapped
              and f.BoundBox.ZLength < 1e-6 and all(g.normalAt(0, 0).z > 0.99 for g in f.Faces),
              f"area={err:.1g} faces={len(f.Faces)} pieces={fp.Pieces} joined={joined} mapped={mapped}")

fp = feature(doc, pieces_cases["square to circle"][0], pieces_cases["square to circle"][1])
fp.MakeShell = False
doc.recompute()
check("compound when asked", fp.Shape.ShapeType == "Compound" and len(fp.Shape.Faces) == 8, fp.Shape.ShapeType)

# Mapping a sketch on the pattern back onto the surface. The development keeps
# lengths and areas, so the images of lines and discs keep theirs.
square = polygon([V(-15, -15, 0), V(15, -15, 0), V(15, 15, 0), V(-15, 15, 0)])
stadium = Part.Wire(Part.__sortEdges__([
    Part.Arc(V(-15, -10, 20), V(-25, 0, 20), V(-15, 10, 20)).toShape(), Part.makeLine(V(-15, 10, 20), V(15, 10, 20)),
    Part.Arc(V(15, 10, 20), V(25, 0, 20), V(15, -10, 20)).toShape(), Part.makeLine(V(15, -10, 20), V(-15, -10, 20))]))
map_cases = {  # curves, whether curved, seam
    "cone": (Part.makeCircle(20), Part.makeCircle(10, V(0, 0, 30)), True, 0.1),
    "cylinder": (Part.makeCircle(10), Part.makeCircle(10, V(0, 0, 30)), True, 0.1),
    "square to circle": (square, Part.makeCircle(10, V(0, 0, 30)), True, 0.1),
    "square frustum": (square, polygon([V(-8, -8, 30), V(8, -8, 30), V(8, 8, 30), V(-8, 8, 30)]), False, 0.1),
    # A fan at the seam, whose apex moves the ends of the first ruling a little
    "circle to stadium": (Part.makeCircle(30), stadium, True, 0.0),
}


def part_feature(doc, name, shape):
    obj = doc.addObject("Part::Feature", name)
    obj.Shape = shape
    return obj


for name, (e1, e2, curved, seam) in map_cases.items():
    fp = feature(doc, e1, e2)
    flat = D.makeUnrolledSurface(doc, fp)
    flat.Seam = seam
    doc.recompute()
    dev = D.Development(D.surfaces_of(fp.Shape), flat.Seam)
    a, b = (V(*p) for p in dev.stretches[-1].ends[-1])
    mid = (a + b) / 2
    along = (b - a).normalize()
    across = V(-along.y, along.x, 0)
    # A disc on the last ruling, which goes on over the first, a line across
    # it and a point at its centre
    line = Part.makeLine(mid - across * 12 - along * 3, mid + across * 12 + along * 3)
    sketch = part_feature(doc, "Sketch", Part.Compound([Part.makeCircle(5, mid), line, Part.Vertex(mid)]))
    m = D.makeMappedSketch(doc, flat, sketch)
    m.MakeFaces = True
    t = time.time()
    doc.recompute()
    s = m.Shape
    face_area = sum(f.Area for f in s.Faces)
    lines = [w for w in s.Wires if not s.ancestorsOfType(w.Edges[0], Part.Face)]
    length = sum(w.Length for w in lines)
    gap = max(Part.Vertex(p).distToShape(fp.Shape)[0] for e in s.Edges for p in e.discretize(20))
    # The point lies at the middle of the ruling at the seam
    at = next(f for f in fp.Shape.Faces if f.Surface.bounds()[0] - 1e-9 <= flat.Seam <= f.Surface.bounds()[1] + 1e-9)
    want = at.Surface.value(flat.Seam, 0.5)
    last = s.childShapes()[-1]
    point = (last.Point - want).Length if last.ShapeType == "Vertex" else 1
    ok = (m.isValid() and len(s.Shells) == 1 and len(s.Shells[0].Faces) > 1 and abs(face_area / (25 * pi) - 1) < 1e-4
          and len(lines) == 1 and abs(length / line.Length - 1) < 1e-5 and gap < 1e-6 and point < 1e-6
          and m.EdgeDeviation <= m.Tolerance.Value)
    check(f"map onto {name}", ok, f"faces={len(s.Faces)} area={face_area / (25 * pi) - 1:.1g} "
          f"length={length / line.Length - 1:.1g} gap={gap:.1g} point={point:.1g} dev={m.EdgeDeviation:.2g} {time.time() - t:.1f}s")

    m.Outward = m.Inward = 1
    t = time.time()
    doc.recompute()
    solids = m.Shape.Solids
    # With equal offsets each way the volume is the area times the thickness
    ok = m.isValid() and len(solids) == 1 and solids[0].isValid() and abs(solids[0].Volume / (50 * pi) - 1) < 1e-4
    check(f"thicken on {name}", ok, f"solids={len(solids)} volume={solids[0].Volume / (50 * pi) - 1 if solids else 0:.1g} "
          f"{time.time() - t:.1f}s")
    if curved:
        # Deeper than the radius of curvature, the inner offset folds
        m.Inward = 30
        doc.recompute()
        check(f"too thick on {name}", m.isValid() and not m.Shape.Solids and len(m.Shape.Faces) == len(s.Faces))

    if name == "cone":
        # Moving the pattern and the sketch together changes nothing
        m.Inward = 0
        m.Outward = 0
        doc.recompute()
        box = m.Shape.BoundBox
        flat.Placement = place(50, 20, 0, V(0, 0, 1), 30)
        sketch.Placement = flat.Placement
        doc.recompute()
        moved = m.Shape.BoundBox
        check("map follows the pattern", m.isValid() and (moved.getPoint(0) - box.getPoint(0)).Length < 1e-6
              and (moved.getPoint(6) - box.getPoint(6)).Length < 1e-6, str(moved))
        sketch.Placement.Base.z = 1
        doc.recompute()
        check("sketch off the plane", not m.isValid(), m.getStatusString())
        sketch.Placement.Base.z = 0
        # Open wires stay wires without MakeFaces, closed ones too
        m.MakeFaces = False
        doc.recompute()
        length = sum(w.Length for w in m.Shape.Wires)
        want = 10 * pi + line.Length
        check("map without faces", m.isValid() and not m.Shape.Faces and len(m.Shape.Wires) == 2
              and len(m.Shape.Vertexes) > 0 and abs(length / want - 1) < 1e-6, f"{length:.6f} {want:.6f}")

    if name == "cylinder":
        # A line longer than a turn, and one along the seam: each comes out as
        # one wire of the same length, the second straight
        start = V(*dev.stretches[0].ends[0][0])
        ruling = V(*dev.stretches[0].ends[0][1]) - start
        turn = 2 * pi * 10
        helix = Part.makeLine(mid - across * 5 - along * 5, mid + across * (1.3 * turn) + along * 5)
        seam_line = Part.makeLine(start + ruling * 0.1, start + ruling * 0.9)
        sketch.Shape = Part.Compound([helix, seam_line])
        m.MakeFaces = False
        doc.recompute()
        wires = sorted(m.Shape.Wires, key=lambda w: w.Length)
        ok = (m.isValid() and len(wires) == 2 and abs(wires[1].Length / helix.Length - 1) < 1e-6
              and abs(wires[0].Length / seam_line.Length - 1) < 1e-9 and m.EdgeDeviation <= m.Tolerance.Value)
        check("long line and seam line", ok, f"{[round(w.Length, 6) for w in wires]} {helix.Length:.6f} "
              f"{seam_line.Length:.6f} dev={m.EdgeDeviation:.2g}")

# Sketches, one inside a moved App::Part
doc2 = App.newDocument("S")
sketches = []
for z, pts in ((0, ellipse(30, 20)), (10, ellipse(10, 25))):
    sk = doc2.addObject("Sketcher::SketchObject", "Sketch")
    c = Part.BSplineCurve()
    c.interpolate(Points=pts, PeriodicFlag=True)
    sk.addGeometry(c)
    sk.Placement.Base.z = z
    sketches.append(sk)
part = doc2.addObject("App::Part", "Part")
part.addObject(sketches[1])
part.Placement.Base.z = 30
fp = D.makeDevelopableSurface(doc2, (sketches[0], "Edge1"), (part, f"{sketches[1].Name}.Edge1"))
doc2.recompute()
check("sketch in moved Part", abs(fp.Shape.BoundBox.ZMax - 40) < 1e-3, str(fp.Shape.BoundBox))

part.Placement.Base.z = 35
doc2.recompute()
check("follows a moved Part", abs(fp.Shape.BoundBox.ZMax - 45) < 1e-3, str(fp.Shape.BoundBox))
part.Placement.Base.z = 30

# The same sketch through a link to the Part, as a whole object
link = doc2.addObject("App::Link", "Link")
link.LinkedObject = part
link.Placement = place(7, 0, 50)
fp2 = D.makeDevelopableSurface(doc2, (sketches[0], ""), (link, f"{sketches[1].Name}."))
doc2.recompute()
check("sketch through a Link", abs(fp2.Shape.BoundBox.ZMax - 60) < 1e-3, str(fp2.Shape.BoundBox))
check("original beside the Link", abs(fp.Shape.BoundBox.ZMax - 40) < 1e-3, str(fp.Shape.BoundBox))

# The surface in another, moved and turned Part: the same place globally
holder = doc2.addObject("App::Part", "Holder")
holder.Placement = place(5, -8, 12, V(1, 2, 0), 40)
holder.addObject(fp2)
fp2.touch()
doc2.recompute()
box2 = holder.getSubObject(f"{fp2.Name}.").BoundBox
check("surface in a moved Part", fp2.isValid() and abs(box2.ZMax - 60) < 1e-2 and abs(box2.ZMin) < 1e-2, str(box2))

# Surface and curves in one Part, linked relative to it
both = doc2.addObject("App::Part", "Both")
both.Placement = place(0, 0, 100, V(1, 0, 0), 90)
rings = [doc2.addObject("Part::Feature", "Ring") for _ in range(2)]
for ring, z in zip(rings, (0, 25)):
    ring.Shape = Part.makeCircle(10, V(0, 0, z))
fp3 = D.makeDevelopableSurface(doc2, (rings[0], "Edge1"), (rings[1], "Edge1"))
both.addObjects([*rings, fp3])
doc2.recompute()
check("all in one Part", fp3.isValid() and abs(fp3.Shape.BoundBox.ZMax - 25) < 1e-3, str(fp3.Shape.BoundBox))

# A sketch of lines, and the face of a solid
sk = doc2.addObject("Sketcher::SketchObject", "Hexagon")
hexagon = [V(20 * cos(pi * k / 3), 20 * sin(pi * k / 3), 0) for k in range(6)]
for a, b in zip(hexagon, hexagon[1:] + hexagon[:1]):
    sk.addGeometry(Part.LineSegment(a, b))
cyl = doc2.addObject("Part::Cylinder", "Cylinder")
cyl.Radius, cyl.Height = 8, 5
cyl.Placement.Base.z = 30
doc2.recompute()
top = next(f"Face{k + 1}" for k, f in enumerate(cyl.Shape.Faces) if abs(f.CenterOfMass.z - 35) < 1e-6)
fp4 = D.makeDevelopableSurface(doc2, (sk, ""), (cyl, top))
doc2.recompute()
check("hexagon sketch to face of a cylinder", fp4.isValid() and fp4.Pieces == 12 and fp4.Crease < 0.05
      and abs(fp4.Shape.BoundBox.ZMax - 35) < 1e-6, f"{fp4.Pieces} {fp4.Crease:.3g} {fp4.Shape.BoundBox}")

# Parametric update, save and reopen
sketches[1].Placement.Base.z = 30
doc2.recompute()
check("follows its curves", abs(fp.Shape.BoundBox.ZMax - 60) < 1e-3)
flat = D.makeUnrolledSurface(doc2, fp)
doc2.recompute()
area = flat.Shape.Area
middle = D.Development(D.surfaces_of(fp.Shape), 0.0).stretches[0].ends[20].mean(axis=0)
mapped = D.makeMappedSketch(doc2, flat, part_feature(doc2, "Disc", Part.Wire(Part.makeCircle(3, V(*middle)))))
mapped.MakeFaces = True
doc2.recompute()
path = os.path.join(tempfile.mkdtemp(), "t.FCStd")
doc2.saveAs(path)
name, sketch_name = fp.Name, sketches[1].Name
App.closeDocument(doc2.Name)
fp = App.openDocument(path).getObject(name)
fp.Document.getObject(sketch_name).Placement.Base.z = 0
fp.Document.recompute()
check("save and reopen", fp.Proxy is not None and abs(fp.Shape.BoundBox.ZMax - 30) < 1e-3, repr(fp.Proxy))

flat = fp.Document.getObject("UnrolledSurface")
check("pattern reopens and updates", flat.Shape.Area < area - 1
      and abs(flat.Shape.Area / true_area(fp.Shape.Face1.Surface) - 1) < 1e-3, f"{area:.1f} {flat.Shape.Area:.1f}")
mapped = fp.Document.getObject("MappedSketch")
check("mapped sketch reopens and updates", mapped.isValid() and abs(mapped.Shape.Area / (9 * pi) - 1) < 1e-4
      and abs(mapped.Shape.BoundBox.ZMax) < 31, f"{mapped.Shape.Area:.4f} {mapped.Shape.BoundBox}")

# A saved document: sketches drawn over a pattern, among them a circle across
# its cut and a wire longer than a turn of the surface
doc3 = App.openDocument(os.path.join(os.getcwd(), "tests", "test_map_back.fcstd"))
for obj in doc3.Objects:
    obj.touch()
doc3.recompute()
check("map back document recomputes", all(obj.isValid() for obj in doc3.Objects),
      ", ".join(f"{obj.Label}: {obj.getStatusString()}" for obj in doc3.Objects if not obj.isValid()))
for m in (obj for obj in doc3.Objects if type(getattr(obj, "Proxy", None)).__name__ == "MappedSketch_FP"):
    faces, edges, points = D.sketch_parts(m.Sketch.Shape, True)
    wires = D.wires_of(edges)
    shapes = m.Shape.childShapes()
    solids = [x for x in shapes if x.ShapeType == "Solid"]
    lines = [x for x in shapes if x.ShapeType == "Wire"]
    # Every face thickened, every wire whole and as long as in the sketch
    ok = (m.isValid() and len(solids) == len(faces) and all(x.isValid() for x in solids)
          and len(lines) == len(wires) and m.EdgeDeviation <= m.Tolerance.Value
          and all(abs(a.Length / b.Length - 1) < 1e-6
                  for a, b in zip(sorted(lines, key=lambda x: x.Length), sorted(wires, key=lambda x: x.Length))))
    check(f"{m.Label} thickened", ok, f"solids={len(solids)}/{len(faces)} wires={len(lines)}/{len(wires)} "
          f"dev={m.EdgeDeviation:.2g}")
    # Unthickened, the faces have the area they have in the sketch
    outward, inward = m.Outward, m.Inward
    m.Outward = m.Inward = 0
    doc3.recompute()
    area, want = sum(f.Area for f in m.Shape.Faces), sum(f.Area for f in faces)
    check(f"{m.Label} faces", m.isValid() and len(m.Shape.Faces) >= len(faces) and abs(area / want - 1) < 1e-5,
          f"{area:.4f} {want:.4f}")
    m.Outward, m.Inward = outward, inward
App.closeDocument(doc3.Name)

print("FAILED: " + ", ".join(failures) if failures else "ALL PASSED", flush=True)
