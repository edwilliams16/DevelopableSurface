"""Run with:  freecadcmd tests/test_developable.py   (from the project directory)

Reports each case; raises at the end if any failed.
"""
import os
import sys
import tempfile
import time
from math import cos, pi, sin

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
    """Area inside the outline of a flat pattern, from a fine polygon."""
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
        outline = f.OuterWire
        off = max(Part.Vertex(*p).distToShape(outline)[0] for p in ends[::3].reshape(-1, 3))
        ok = (f.isValid() and area < 1e-5 and err < 2e-3 and diag < 2e-3 and off < 1e-3
              and f.BoundBox.ZLength < 1e-6 and f.normalAt(0, 0).z > 0.99)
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
dent = [V((20 + 8 * cos(3 * t)) * cos(t), (20 + 8 * cos(3 * t)) * sin(t), 0) for t in [2 * pi * k / 24 for k in range(24)]]
bent = [V(p.x, p.y, 3 * sin(2 * k)) for k, p in enumerate(ellipse(20, 20))]
good = spline(ellipse(10, 10), place(0, 0, 30))
for name, e1, e2, text in [
    ("non-convex", spline(dent), good, "not convex"),
    ("non-planar", spline(bent), good, "not planar"),
    ("open", Part.makeLine(V(), V(1, 0, 0)), good, "not closed"),
    ("crossing planes", base, spline(ellipse(10, 10), place(0, 0, 2, V(1, 0, 0), 45)), "crosses"),
    ("coplanar", base, spline(ellipse(5, 5)), "crosses"),
]:
    try:
        D.developable_face(e1, e2, 1e-3, 1e-3, 256)
        check(name, False, "no error")
    except ValueError as error:
        check(name, text in str(error), str(error))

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

# Parametric update, save and reopen
sketches[1].Placement.Base.z = 30
doc2.recompute()
check("follows its curves", abs(fp.Shape.BoundBox.ZMax - 60) < 1e-3)
flat = D.makeUnrolledSurface(doc2, fp)
doc2.recompute()
area = flat.Shape.Area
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

print("FAILED: " + ", ".join(failures) if failures else "ALL PASSED", flush=True)
