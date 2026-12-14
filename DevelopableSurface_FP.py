# SPDX-License-Identifier: LGPL-2.1-or-later
"""Developable ruled surface between two closed, planar, convex curves.

Select two closed edges (or two sketches each holding one closed periodic
B-spline) and run the macro. To unroll the result onto the xy-plane, select it
and run the macro again. This file must be in the FreeCAD macro directory
under its own name, because saved documents import the proxy class from it.

Method
------
A ruled surface is developable when the tangent plane is constant along each
ruling, i.e. the ruling C1(s) -> C2(t) satisfies

    det(C1'(s), C2'(t), C2(t) - C1(s)) = 0

For each s there are two such t. The one wanted is on the convex hull: rotate a
plane about the tangent line at C1(s) until it touches C2 from outside. With n1
the normal of plane 1 (towards C2) and N1 the outward in-plane normal at C1(s),
the touching point maximizes over t

    (C2(t) - C1(s)).N1 / (C2(t) - C1(s)).n1

The pairs (s, t) form a monotone path, which is parametrized by s + t. Both
curves are interpolated along it by cubic periodic B-splines with common knots,
which become the two edges of a degree 3 x 1 surface.
"""

__Name__ = "DevelopableSurface_FP"
__Comment__ = "Parametric developable ruled surface between two closed planar convex curves."
__Author__ = "Ed Williams"
__Version__ = "0.4.0"
__Date__ = "2026-12-14"
__License__ = "LGPL-2.1-or-later"
__Requires__ = "FreeCAD >= 1.1"
__Help__ = "Select two closed edges or sketches, or a surface to unroll, then run the macro."

from math import degrees, pi
from pathlib import Path as pyPath

import FreeCAD as App
import numpy as np
import Part
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

TITLE = "Developable Surface"
GRID = 720  # points per curve used to bracket the rulings
START_SAMPLES = 32
MIN_INTERVAL = 1e-6  # of the turn around the surface
FLAT_BIAS = 1e-7
PLANAR_TOL = 1e-5  # relative to curve size


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class ClosedCurve:
    """A closed planar edge parametrized periodically on [0, 1)."""

    def __init__(self, edge, name):
        if not edge.isClosed():
            raise ValueError(f"{name} is not closed")
        self.name = name
        self.edge = edge
        self.first, last = edge.ParameterRange
        self.range = last - self.first
        self.reverse = False

        self.grid = np.arange(GRID) / GRID
        self.sample()
        self.size = np.linalg.norm(np.ptp(self.points, axis=0))
        self.centre = self.points.mean(axis=0)
        # The smallest principal direction is the plane normal
        self.normal = np.linalg.svd(self.points - self.centre)[2][2]
        if np.abs(self.height(self.points)).max() > PLANAR_TOL * self.size:
            raise ValueError(f"{name} is not planar")

    def sample(self):
        self.points = np.array([self.point(t) for t in self.grid])
        self.tangents = np.array([self.tangent(t) for t in self.grid])
        if np.linalg.norm(self.tangents, axis=1).min() < 1e-9:
            raise ValueError(f"{self.name} has a point with zero derivative")

    def param(self, t):
        t = t % 1.0
        return self.first + self.range * (1.0 - t if self.reverse else t)

    def point(self, t):
        return np.array(self.edge.valueAt(self.param(t)))

    def tangent(self, t):
        d = np.array(self.edge.derivative1At(self.param(t))) * self.range
        return -d if self.reverse else d

    def height(self, points):
        """Signed distance of points from the plane of the curve."""
        return (points - self.centre) @ self.normal

    def orient(self, direction):
        """Make the normal point along direction and the curve run
        anticlockwise about it, then check that it is convex."""
        if self.normal @ direction < 0:
            self.normal = -self.normal
        area = np.cross(self.points - self.centre, self.tangents).sum(axis=0)
        if area @ self.normal < 0:
            self.reverse = not self.reverse
            self.sample()

        t0 = unit(self.tangents)
        t1 = np.roll(t0, -1, axis=0)
        turn = np.arctan2(np.cross(t0, t1) @ self.normal, (t0 * t1).sum(axis=1))
        if turn.min() < -1e-5 or abs(turn.sum() - 2 * pi) > 1e-3:
            x, y, z = self.points[turn.argmin()]
            raise ValueError(f"{self.name} is not convex near ({x:.3f}, {y:.3f}, {z:.3f})")


class Rulings:
    """Finds the rulings of the developable surface joining two curves."""

    def __init__(self, c1, c2):
        self.c1, self.c2 = c1, c2
        tol = PLANAR_TOL * max(c1.size, c2.size)
        for a, b in ((c1, c2), (c2, c1)):
            h = a.height(b.points)
            if h.min() < tol and h.max() > -tol:
                raise ValueError(f"{b.name} touches or crosses the plane of {a.name}")
        # Both normals point from curve 1 to curve 2
        c1.orient(c1.normal * c1.height(c2.centre))
        c2.orient(-c2.normal * c2.height(c1.centre))

        # Bracket: the touching point on C2 for every grid point of C1
        outward = np.cross(unit(c1.tangents), c1.normal)
        along = c2.points @ outward.T - (c1.points * outward).sum(axis=1)
        touch = np.argmax(along / c1.height(c2.points)[:, None], axis=0)
        # Unwrap: it only moves forward, apart from one-step grid noise
        step = (np.diff(touch) + 2) % GRID - 2
        t = np.concatenate(([0], np.cumsum(step))) + touch[0]
        t = np.maximum.accumulate(t) / GRID
        self.start = t[0]
        self.lead = (t - c1.grid).mean()  # typical t - s
        s = c1.grid
        # s + t over three periods, so that every bracket is interior
        self.s = np.concatenate((s - 1, s, s + 1))
        self.sum = np.concatenate((s + t - 2, s + t, s + t + 2))

    def mismatch(self, s, total):
        """Zero when (s, total - s) is a ruling, increasing through it."""
        t = total - s
        c1, c2 = self.c1, self.c2
        d1, d2 = unit(c1.tangent(s)), unit(c2.tangent(t))
        v = c2.point(t) - c1.point(s)
        outward = np.cross(d1, c1.normal)
        twist = (d2 @ outward) * (v @ c1.normal) - (v @ outward) * (d2 @ c1.normal)
        # Between two parallel flat pieces every pair is a ruling. A bias too
        # small to matter elsewhere picks the one that advances both evenly.
        return twist + FLAT_BIAS * c2.size * (s - t + self.lead)

    def at(self, u):
        """Return the ends of the ruling at u in [0, 1]."""
        total = self.start + 2 * u
        i = np.searchsorted(self.sum, total)
        lo, hi = float(self.s[i - 1]) - 2 / GRID, float(self.s[i]) + 2 / GRID
        # The grid does not place rulings well on flat pieces: widen if needed
        limit = hi - lo + 0.5
        while self.mismatch(lo, total) > 0 and hi - lo < limit:
            lo -= 2 / GRID
        while self.mismatch(hi, total) < 0 and hi - lo < limit:
            hi += 2 / GRID
        if hi - lo >= limit:
            raise ValueError("no ruling found: check that both curves are smooth and convex")
        s = brentq(self.mismatch, lo, hi, args=(total,), xtol=1e-13)
        return np.array([self.c1.point(s), self.c2.point(total - s)])


def interpolate(points, params):
    """Return the C2 periodic cubic through points at params, which has one more
    value, for the return to the first point. Unlike the interpolation in Part
    this is also C2 at the seam, and allows coincident points."""
    n = len(points)
    spline = make_interp_spline(params, np.vstack((points, points[:1])), k=3, bc_type="periodic")
    curve = Part.BSplineCurve()
    curve.buildFromPolesMultsKnots(
        [App.Vector(*p) for p in spline.c[:n]], [1] * (n + 1), params, True, 3
    )
    return curve


def errors(curves, lengths, u, ends=None):
    """Return the distance of the curves at u from the exact ruling ends, if
    given, and the angle (radians) between the surface normals at the two ends
    of the ruling."""
    points, derivs = zip(*([np.array(v) for v in c.getD1(float(u))] for c in curves))
    ruling = points[1] - points[0]
    deviation, normals = 0.0, []
    for p, d, end, length in zip(points, derivs, points if ends is None else ends, lengths):
        gap = p - end
        speed = np.linalg.norm(d)
        # At the apex of a flat piece one end stands still and has no normal
        if speed > 1e-3 * length:
            gap = gap - d * (gap @ d) / speed**2  # slip along the curve is harmless
            normals.append(np.cross(d, ruling))
        deviation = max(deviation, float(np.linalg.norm(gap)))
    if len(normals) < 2:
        return deviation, 0.0
    n1, n2 = normals
    return deviation, np.arctan2(np.linalg.norm(np.cross(n1, n2)), n1 @ n2)


def developable_face(edge1, edge2, tolerance, angle_tolerance, max_samples):
    """Return (face, samples, deviation, twist in radians)."""
    rulings = Rulings(ClosedCurve(edge1, "Curve1"), ClosedCurve(edge2, "Curve2"))
    exact = {}

    def ends(u):
        if u not in exact:
            exact[u] = rulings.at(u)
        return exact[u]

    # Refine only where needed: the map between the curves has a kink wherever
    # the curvature of either curve jumps, as at the seam of many splines.
    params = [k / START_SAMPLES for k in range(START_SAMPLES + 1)]
    while True:
        points = np.array([ends(u) for u in params[:-1]])
        curves = [interpolate(points[:, i], params) for i in (0, 1)]
        lengths = [c.length() for c in curves]
        deviation = twist = 0.0
        split = []
        for a, b in zip(params, params[1:]):
            # Off the interpolated points there is no exact ruling at hand, but
            # the twist can be checked there: it peaks near the ends.
            found = [errors(curves, lengths, u, ends(u)) for u in (a, (a + b) / 2)]
            found += [errors(curves, lengths, a + (b - a) * f) for f in (0.05, 0.25, 0.75, 0.95)]
            dev, ang = (max(e) for e in zip(*found))
            deviation, twist = max(deviation, dev), max(twist, ang)
            if (dev > tolerance or ang > angle_tolerance) and b - a > MIN_INTERVAL:
                split.append((a + b) / 2)
        if not split or len(params) - 1 + len(split) > max_samples:
            break
        params = sorted(params + split)

    c1, c2 = curves
    surface = Part.BSplineSurface()
    surface.buildFromPolesMultsKnots(
        [list(pair) for pair in zip(c1.getPoles(), c2.getPoles())],
        c1.getMultiplicities(), [2, 2],
        c1.getKnots(), [0.0, 1.0],
        True, False, c1.Degree, 1,
    )
    return surface.toShape(), len(params) - 1, deviation, twist


def angle_anomaly(surface):
    """Return the integral of the Gaussian curvature over a ruled surface, in
    radians. It is zero if the surface is developable, otherwise negative.

    With r(u) the ruling vector and n0, n1 the unit normals at its two ends,
    integrating K dA along the ruling gives exactly

        -(r' x r).(n1 - n0) / |r|^2 du

    and Gauss-Legendre quadrature between the knots does the rest.
    """
    curves = [surface.vIso(v) for v in (0.0, 1.0)]
    slow = [1e-3 * c.length() for c in curves]
    nodes, weights = np.polynomial.legendre.leggauss(5)
    knots = surface.getUKnots()
    total = 0.0
    for a, b in zip(knots, knots[1:]):
        for x, weight in zip(nodes, weights):
            (p1, d1), (p2, d2) = (
                [np.array(v) for v in c.getD1(float((a + b + (b - a) * x) / 2))] for c in curves
            )
            # At the apex of a flat piece one end stands still and has no normal
            if np.linalg.norm(d1) < slow[0] or np.linalg.norm(d2) < slow[1]:
                continue
            r = p2 - p1
            change = unit(np.cross(d2, r)) - unit(np.cross(d1, r))
            total -= weight * (b - a) / 2 * (np.cross(d2 - d1, r) @ change) / (r @ r)
    return total


def unroll(surface, seam):
    """Develop a developable_face surface on the xy-plane. Return the parameters
    of successive rulings and an array of their two ends.

    The surface is cut along the ruling at seam (0 to 1). That ruling is laid
    along +Y from the origin, with the outside of the surface facing +Z.

    In the plane, a ruling is the complex number exp(i phi). The tangent plane
    is constant along a ruling, so phi and the first edge z follow from the
    components of the derivatives in that plane.
    """
    curves = [surface.vIso(v) for v in (0.0, 1.0)]

    def frame(u):
        """Return d(phi)/du, both edge derivatives relative to the ruling
        direction, and the ruling length."""
        (p1, d1), (p2, d2) = (
            [np.array(v) for v in c.getD1(float(u % 1.0))] for c in curves
        )
        length = np.linalg.norm(p2 - p1)
        e = (p2 - p1) / length
        side = np.cross(unit(np.cross(d1 + d2, e)), e)
        edges = [complex(d @ e, d @ side) for d in (d1, d2)]
        return (edges[1].imag - edges[0].imag) / length, edges, length

    knots = [k + turn for turn in (0, 1) for k in surface.getUKnots()[:-1]]
    inner = [k for k in knots if seam + MIN_INTERVAL < k < seam + 1 - MIN_INTERVAL]
    params = np.array([seam, *inner, seam + 1])
    params = np.sort(np.concatenate((params, (params[1:] + params[:-1]) / 2)))

    phi, z = pi / 2, 0j
    points = []
    here = frame(params[0])
    for k, u in enumerate(params):
        turn = np.exp(1j * phi)
        points.append((z, z + here[2] * turn))
        if k + 1 == len(params):
            break
        # Simpson's rule, with phi at the middle to the same order
        step = params[k + 1] - u
        mid, after = frame(u + step / 2), frame(params[k + 1])
        phi_mid = phi + step * (5 * here[0] + 8 * mid[0] - after[0]) / 24
        phi += step * (here[0] + 4 * mid[0] + after[0]) / 6
        z += step / 6 * (
            here[1][0] * turn + 4 * mid[1][0] * np.exp(1j * phi_mid) + after[1][0] * np.exp(1j * phi)
        )
        here = after

    return params, np.array([[(end.real, end.imag, 0.0) for end in pair] for pair in points])


def outline_edge(points):
    """Return a cubic B-spline edge through points, parametrized by length.

    Points that nearly coincide are dropped: there one end of the ruling stands
    still, and keeping them gives tiny loops that make the face invalid.
    """
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    spacing = length / 1000
    kept = [points[0]]
    for p in points[1:-1]:
        if min(np.linalg.norm(p - kept[-1]), np.linalg.norm(p - points[-1])) > spacing:
            kept.append(p)
    through = np.array([*kept, points[-1]])
    at = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(through, axis=0), axis=1))))
    spline = make_interp_spline(at, through, k=3)
    knots, mults = np.unique(spline.t, return_counts=True)
    curve = Part.BSplineCurve()
    curve.buildFromPolesMultsKnots(
        [App.Vector(*p) for p in spline.c.reshape(-1, 3)], mults.tolist(), knots.tolist(), False, 3
    )
    return curve.toShape()


def unrolled_face(surface, seam):
    """Return the flat pattern of a developable_face surface as a planar face."""
    _, ends = unroll(surface, seam)
    seams = [Part.makeLine(App.Vector(*a), App.Vector(*b)) for a, b in (ends[0], ends[-1])]
    wire = Part.Wire([outline_edge(ends[:, 0]), seams[1], outline_edge(ends[:, 1]), seams[0]])
    return Part.Face(Part.Plane(App.Vector(), App.Vector(0, 0, 1)), wire)


def container_placement(obj):
    """Return the global placement of the container that holds obj."""
    paths = set(obj.Parents)
    if not paths:
        return App.Placement()
    if len(paths) > 1:
        raise ValueError(f"{obj.Label} appears in more than one place: its position is ambiguous")
    root, path = paths.pop()
    own = App.GeoFeature.getGlobalPlacementOf(obj, root, path)  # type: ignore[attr-defined]  # new in 1.1
    return own * obj.Placement.inverse()


def linked_edge(fp, name):
    """Return the edge linked by a property, in the coordinates of fp's container.

    The link holds an object and the path from it to the edge, such as
    (Part, "Body.Sketch.Edge1"), so that it is clear which occurrence is meant
    if the sketch is also shown elsewhere through an App::Link.
    """
    link = getattr(fp, name)
    if not link or link[0] is None:
        raise ValueError(f"{name} is not set")
    obj, subs = link
    if len(subs) > 1:
        raise ValueError(f"{name} must be a single closed edge")
    # In the coordinates of the container of obj
    shape = obj.getSubObject(subs[0] if subs else "")
    if shape is None or len(shape.Edges) != 1:
        raise ValueError(f"{name} must be a single closed edge")
    edge = shape.Edges[0].copy()
    if obj.getParentGeoFeatureGroup() != fp.getParentGeoFeatureGroup():
        edge.Placement = container_placement(fp).inverse() * container_placement(obj) * edge.Placement
    return edge


class DevelopableSurface_FP:
    def __init__(self, fp):
        # When run as a macro the class lives in __main__, which cannot be
        # imported when a saved document is reopened: use the file name.
        self.__module__ = pyPath(__file__).stem

        fp.addProperty("App::PropertyLinkSubGlobal", "Curve1", "Curves", "First closed planar convex edge")
        fp.addProperty("App::PropertyLinkSubGlobal", "Curve2", "Curves", "Second closed planar convex edge")
        fp.addProperty("App::PropertyLength", "Tolerance", "Accuracy",
                       "Allowed distance between the surface edges and the curves").Tolerance = 0.001
        fp.addProperty("App::PropertyAngle", "AngularTolerance", "Accuracy",
                       "Allowed change of the surface normal along a ruling").AngularTolerance = 0.05
        fp.addProperty("App::PropertyInteger", "MaxSamples", "Accuracy",
                       "Upper limit for the number of rulings interpolated").MaxSamples = 1024
        fp.addProperty("App::PropertyInteger", "Samples", "Result", "Number of rulings interpolated", 1 | 8)
        fp.addProperty("App::PropertyFloat", "EdgeDeviation", "Result",
                       "Largest distance found between the surface edges and the curves (mm)", 1 | 8)
        fp.addProperty("App::PropertyFloat", "Twist", "Result",
                       "Largest change found of the surface normal along a ruling (degrees)", 1 | 8)
        fp.addProperty("App::PropertyFloat", "AngleAnomaly", "Result",
                       "Gaussian curvature integrated over the surface (degrees), "
                       "zero if exactly developable", 1 | 8)
        fp.Proxy = self

    def execute(self, fp):
        tolerance, angle = fp.Tolerance.Value, fp.AngularTolerance.Value
        face, fp.Samples, fp.EdgeDeviation, twist = developable_face(
            linked_edge(fp, "Curve1"), linked_edge(fp, "Curve2"),
            tolerance, angle * pi / 180, fp.MaxSamples,
        )
        fp.Twist = degrees(twist)
        fp.AngleAnomaly = degrees(angle_anomaly(face.Surface))
        fp.Shape = face
        if fp.EdgeDeviation > tolerance or fp.Twist > angle:
            App.Console.PrintWarning(
                f"{fp.Label}: tolerance not reached with {fp.Samples} samples: "
                f"edge deviation {fp.EdgeDeviation:.3g} mm, twist {fp.Twist:.3g} deg\n"
            )

    def dumps(self):
        return None

    def loads(self, state):
        return None


class UnrolledSurface_FP:
    """The development of a DevelopableSurface_FP object on the xy-plane."""

    def __init__(self, fp):
        self.__module__ = pyPath(__file__).stem  # see DevelopableSurface_FP
        fp.addProperty("App::PropertyLinkGlobal", "Source", "Unroll", "Developable surface to unroll")
        fp.addProperty("App::PropertyFloatConstraint", "Seam", "Unroll",
                       "Position of the cut around the surface, from 0 to 1").Seam = (0.0, 0.0, 1.0, 0.05)
        fp.Proxy = self

    def execute(self, fp):
        if not is_developable(fp.Source) or fp.Source.Shape.isNull():
            raise ValueError("Source must be a valid DevelopableSurface")
        placement = fp.Placement
        fp.Shape = unrolled_face(fp.Source.Shape.Face1.Surface, fp.Seam)
        fp.Placement = placement
        if not fp.Shape.isValid():
            App.Console.PrintWarning(f"{fp.Label}: the flat pattern overlaps itself: try another Seam\n")

    def dumps(self):
        return None

    def loads(self, state):
        return None


def is_developable(obj):
    # Compare names: the class is a different object when run as a macro
    return type(getattr(obj, "Proxy", None)).__name__ == "DevelopableSurface_FP"


def makeUnrolledSurface(doc, source):
    fp = doc.addObject("Part::FeaturePython", "UnrolledSurface")
    UnrolledSurface_FP(fp)
    fp.Source = source
    if fp.ViewObject:
        fp.ViewObject.Proxy = 0
    return fp


def makeDevelopableSurface(doc, curve1, curve2):
    """Create the object. Each curve is (object, subname), where subname is the
    path from the object to the edge, such as "Body.Sketch.Edge1". It may be ""
    if the object has only one edge, or end in "." to mean a whole object."""
    fp = doc.addObject("Part::FeaturePython", "DevelopableSurface")
    DevelopableSurface_FP(fp)
    fp.Curve1 = (curve1[0], [curve1[1]])
    fp.Curve2 = (curve2[0], [curve2[1]])
    if fp.ViewObject:
        fp.ViewObject.Proxy = 0
    return fp


def short_path(sub):
    """Remove the mapped element name (";g1;SKT") from a selected subname."""
    return ".".join(part for part in sub.split(".") if not part.startswith(";"))


def main():
    import FreeCADGui as Gui
    from PySide import QtWidgets  # type: ignore[import-not-found]  # FreeCAD's own shim

    # 0: do not resolve, which keeps the path from the top-level object
    curves = [
        (sel.Object, short_path(sub))
        for sel in Gui.Selection.getSelectionEx("", 0)
        for sub in (sel.SubElementNames or ("",))
    ]
    targets = [obj.getSubObject(sub, retType=1) for obj, sub in curves]
    unroll = bool(targets) and targets[0] == targets[-1] and is_developable(targets[0])
    if not unroll and len(curves) != 2:
        QtWidgets.QMessageBox.information(
            Gui.getMainWindow(), TITLE,
            "Select two closed edges, or two sketches with one closed curve each, to make a surface.\n"
            "Select a developable surface to unroll it.",
        )
        return
    doc = App.ActiveDocument
    assert doc is not None  # the selection is in it
    doc.openTransaction(TITLE)
    try:
        if unroll:
            makeUnrolledSurface(doc, targets[0])
        else:
            makeDevelopableSurface(doc, *curves)
        doc.recompute()
        doc.commitTransaction()
    except Exception:
        doc.abortTransaction()
        raise


if __name__ == "__main__":
    main()
