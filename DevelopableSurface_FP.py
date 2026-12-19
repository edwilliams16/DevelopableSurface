# SPDX-License-Identifier: LGPL-2.1-or-later
"""Developable surface between two closed planar curves.

Select two closed curves (edges, closed wires, sketches or faces) and run the
macro. To unroll the result onto the xy-plane, select it and run the macro
again. This file must be in the FreeCAD macro directory under its own name,
because saved documents import the proxy class from it.

Method
------
A ruled surface is developable when the tangent plane is constant along each
ruling, i.e. the ruling C1(s) -> C2(t) satisfies

    F(s, t) = det(C1'(s), C2'(t), C2(t) - C1(s)) = 0

The surface is a sequence of pieces of two kinds:

- strips, where s and t both advance along a branch of F = 0, and
- cone fans, where one end of the ruling stays at an apex while the other end
  runs along the other curve. Fans sit at the corners of a curve, and wherever
  a curve is not convex enough for a strip to continue.

A fan joins the next piece without a crease when F = 0 on the ruling between
them. Where one curve has a corner and the other has one at the same ruling,
or no such ruling exists, the pieces meet at a crease.

The pieces are found on a grid of points of the two curves: any monotone path
through the grid that goes once around both is a band of flat triangles, which
is developable. Dynamic programming finds the path with least total angle
between neighbouring triangles. Straight runs of the path at corners, or with
a sharp bend across them, become fans; the rest follows F = 0, solved exactly
along lines of constant s + t. Pieces are also split where the edges of a
curve join, as the curvature may jump there. Each piece is interpolated by
cubic B-splines with common knots on its two edges, which give a degree 3 x 1
surface.

For two convex curves this is the side of their convex hull.
"""

__Name__ = "DevelopableSurface_FP"
__Comment__ = "Parametric developable surface between two closed planar curves."
__Author__ = "Ed Williams"
__Version__ = "0.5.2"
__Date__ = "2026-12-19"
__License__ = "LGPL-2.1-or-later"
__Requires__ = "FreeCAD >= 1.1"
__Help__ = "Select two closed curves, or a surface to unroll, then run the macro."

from bisect import bisect_right
from colorsys import hsv_to_rgb
from math import ceil, degrees, pi
from pathlib import Path as pyPath

import FreeCAD as App
import numpy as np
import Part
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

TITLE = "Developable Surface"
CHECK = 720  # points per curve used to check it
GRID = 360  # points per curve in the path search, besides corners
SEARCH = 10  # grid steps searched around the path for an exact ruling
FAN_ANGLE = 1.5 * pi / 180  # crease inside a straight run that makes it a possible fan
AREA_WEIGHT = 1e-3  # prefers the smaller of otherwise equal surfaces
START_SAMPLES = 32  # for the whole turn
MIN_INTERVAL = 1e-6  # of the turn around the surface
FLAT_BIAS = 1e-7
PLANAR_TOL = 1e-5  # relative to curve size
CORNER_ANGLE = 1e-6  # radians
EXACT = 1e-12  # in the curve parameter
ZERO = 1e-12  # F in a flat stretch
UNROLL_STEPS = 4  # integration steps between knots
END_STEP = 1e-7  # of a piece, to find the direction of its edges at the ends


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle_between(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(axis=-1))


def closed_wire(shape, name):
    """Return the single closed wire of shape: an edge, a wire, the edges of a
    sketch, or the outer wire of a face."""
    if shape.ShapeType == "Face" or (len(shape.Faces) == 1 and shape.ShapeType != "Wire"):
        return shape.Faces[0].OuterWire
    if len(shape.Wires) == 1 and len(shape.Wires[0].Edges) == len(shape.Edges):
        wire = shape.Wires[0]
    elif shape.Edges:
        groups = Part.sortEdges(shape.Edges)  # type: ignore[attr-defined]
        if len(groups) != 1:
            raise ValueError(f"{name} must be a single closed curve")
        wire = Part.Wire(groups[0])
    else:
        raise ValueError(f"{name} has no edges")
    if not wire.isClosed():
        raise ValueError(f"{name} is not closed")
    return wire


class Outline:
    """A closed planar wire, parametrized on [0, 1) by the share of length of
    its edges. tangent() is the derivative with respect to that parameter."""

    def __init__(self, wire, name):
        if not wire.isClosed():
            raise ValueError(f"{name} is not closed")
        self.name = name
        self.edges = list(wire.OrderedEdges)
        # Run each edge on from the end of the one before
        ends = [(np.array(e.valueAt(e.FirstParameter)), np.array(e.valueAt(e.LastParameter)))
                for e in self.edges]
        self.flip = [False] * len(self.edges)
        if len(self.edges) > 1:
            following = ends[1]
            self.flip[0] = (min(np.linalg.norm(ends[0][0] - p) for p in following)
                            < min(np.linalg.norm(ends[0][1] - p) for p in following))
            last = ends[0][0] if self.flip[0] else ends[0][1]
            for k in range(1, len(self.edges)):
                first, end = ends[k]
                self.flip[k] = bool(np.linalg.norm(end - last) < np.linalg.norm(first - last))
                last = first if self.flip[k] else end
        lengths = np.array([e.Length for e in self.edges])
        self.cuts = np.concatenate(([0.0], np.cumsum(lengths) / lengths.sum()))
        self.cuts[-1] = 1.0
        self.reverse = False

        self.grid = np.arange(CHECK) / CHECK
        self.sample()
        self.size = np.linalg.norm(np.ptp(self.points, axis=0))
        self.centre = self.points.mean(axis=0)
        # The smallest principal direction is the plane normal
        self.normal = np.linalg.svd(self.points - self.centre)[2][2]
        if np.abs(self.height(self.points)).max() > PLANAR_TOL * self.size:
            raise ValueError(f"{name} is not planar")
        self.corners, self.joints = [], []

    def sample(self):
        self.points = np.array([self.point(t) for t in self.grid])
        self.tangents = np.array([self.tangent(t) for t in self.grid])
        if np.linalg.norm(self.tangents, axis=1).min() < 1e-9:
            raise ValueError(f"{self.name} has a point with zero derivative")

    def locate(self, s, side=0):
        """Return the edge, its parameter at s and d(parameter)/ds. At a vertex,
        side -1 takes the edge before it and +1 the edge after it."""
        s = float(s) % 1.0
        if self.reverse:
            s, side = (1.0 - s) % 1.0, -side
        k = min(bisect_right(self.cuts, s) - 1, len(self.edges) - 1)
        if side < 0 and s - self.cuts[k] < EXACT:
            if k == 0:
                k, s = len(self.edges) - 1, 1.0
            else:
                k -= 1
        elif side > 0 and self.cuts[k + 1] - s < EXACT:
            k, s = (k + 1) % len(self.edges), self.cuts[(k + 1) % len(self.edges)]
        e = self.edges[k]
        span = self.cuts[k + 1] - self.cuts[k]
        f = min(max((s - self.cuts[k]) / span, 0.0), 1.0)
        rate = (e.LastParameter - e.FirstParameter) / span
        if self.flip[k]:
            f, rate = 1.0 - f, -rate
        if self.reverse:
            rate = -rate
        return e, e.FirstParameter + f * (e.LastParameter - e.FirstParameter), rate

    def point(self, s):
        e, p, _ = self.locate(s)
        return np.array(e.valueAt(p))

    def tangent(self, s, side=0):
        e, p, rate = self.locate(s, side)
        return np.array(e.derivative1At(p)) * rate

    def straight(self, s, side):
        """Whether the curve is straight just before (side -1) or after (+1) s."""
        e, p, rate = self.locate(s, side)
        step = 1e-3 * (e.LastParameter - e.FirstParameter) * side * (1 if rate > 0 else -1)
        q = min(max(p + step, e.FirstParameter), e.LastParameter)
        return e.curvatureAt(q) * self.size < 1e-9

    def height(self, points):
        """Signed distance of points from the plane of the curve."""
        return (points - self.centre) @ self.normal

    def orient(self, direction):
        """Make the normal point along direction and the curve run
        anticlockwise about it, then find its corners."""
        if self.normal @ direction < 0:
            self.normal = -self.normal
        area = np.cross(self.points - self.centre, self.tangents).sum(axis=0)
        if area @ self.normal < 0:
            self.reverse = not self.reverse
            self.sample()
        joints = sorted({float(1.0 - c) % 1.0 if self.reverse else float(c) for c in self.cuts[:-1]})
        self.corners = [
            s for s in joints
            if angle_between(unit(self.tangent(s, -1)), unit(self.tangent(s, 1))) > CORNER_ANGLE
        ]
        # Smooth joints between edges, where the curvature may jump
        self.joints = [s for s in joints if s not in self.corners] if len(self.edges) > 1 else []

    def search_grid(self, n):
        """Return n evenly spaced parameters, moved onto the corners near them,
        and the indices of the corners."""
        g = np.arange(n) / n
        if self.corners:
            c = np.array(self.corners)
            gap = np.abs(g[:, None] - c[None, :])
            keep = np.minimum(gap, 1 - gap).min(axis=1) > 0.5 / n
            g = np.sort(np.concatenate((g[keep], c)))
        return g, {int(np.searchsorted(g, c)) for c in self.corners}


# --- The path through the grid ---------------------------------------------


def best_path(costs, rows, cols, offset):
    """Return the moves ("H": s advances, "V": t advances) of the cheapest path
    from grid node (0, offset) to (rows, offset + cols - 1)."""
    turn, area_h, area_v = costs
    n2 = area_h.shape[1]
    ids = (offset + np.arange(cols)) % n2
    cost_h = np.full((rows + 1, cols), np.inf)  # arriving by an H move
    cost_v = np.full((rows + 1, cols), np.inf)
    from_h = np.zeros((rows + 1, cols), bool)  # whether the move before was H
    from_v = np.zeros((rows + 1, cols), bool)
    for i in range(rows + 1):
        a = i % area_h.shape[0]
        begin = np.full(cols, np.inf)
        if i == 0:
            begin[0] = 0.0
            cost_h[0] = begin
        else:
            p = (i - 1) % area_h.shape[0]
            hh = cost_h[i - 1] + turn["HH"][p, ids]
            vh = cost_v[i - 1] + turn["VH"][p, ids]
            from_h[i] = hh <= vh
            cost_h[i] = np.minimum(hh, vh) + area_h[p, ids]
        # Along the row: cost_v[j] = min(begin[j], b[j], cost_v[j - 1] + step[j])
        b = np.full(cols, np.inf)
        b[1:] = cost_h[i, :-1] + turn["HV"][a, ids[:-1]] + area_v[a, ids[:-1]]
        step = np.zeros(cols)
        step[1:] = turn["VV"][a, ids[:-1]] + area_v[a, ids[:-1]]
        total = np.cumsum(step)
        start = np.minimum(b, begin) - total
        best = np.minimum.accumulate(start)
        cost_v[i] = best + total
        from_v[i] = start <= best

    i, j = rows, cols - 1
    state = "H" if cost_h[i, j] <= cost_v[i, j] else "V"
    moves = []
    while (i, j) != (0, 0):
        moves.append(state)
        if state == "H":
            state = "H" if from_h[i, j] else "V"
            i -= 1
        else:
            state = "H" if from_v[i, j] else "V"
            j -= 1
    return moves[::-1]


class Path:
    """The cheapest closed band of triangles between grid points of the curves.

    Nodes are (i, j) grid indices, unwrapped: i = len(g1) is s = 1 again. The
    cost of the band is the sum of the angles between neighbouring triangles,
    plus a little of its area.
    """

    def __init__(self, c1, c2):
        self.g1, self.corner1 = c1.search_grid(GRID)
        self.g2, self.corner2 = c2.search_grid(GRID)
        n1, n2 = len(self.g1), len(self.g2)
        p1 = np.array([c1.point(s) for s in self.g1])
        p2 = np.array([c2.point(t) for t in self.g2])
        ruling = p2[None, :, :] - p1[:, None, :]
        # Triangles (s_i, s_i+1, t_j) and (s_i, t_j, t_j+1), normals outward
        normal_h = np.cross((np.roll(p1, -1, axis=0) - p1)[:, None, :], ruling)
        normal_v = np.cross((np.roll(p2, -1, axis=0) - p2)[None, :, :], ruling)
        area_h = np.linalg.norm(normal_h, axis=-1) / 2
        area_v = np.linalg.norm(normal_v, axis=-1) / 2
        unit_h = normal_h / np.maximum(2 * area_h, 1e-300)[..., None]
        unit_v = normal_v / np.maximum(2 * area_v, 1e-300)[..., None]
        before_h, before_v = np.roll(unit_h, 1, axis=0), np.roll(unit_v, 1, axis=1)
        turn = {
            "HH": angle_between(before_h, unit_h), "HV": angle_between(before_h, unit_v),
            "VH": angle_between(before_v, unit_h), "VV": angle_between(before_v, unit_v),
        }
        weight = AREA_WEIGHT / (area_h.sum() / n2 + area_v.sum() / n1)
        costs = (turn, weight * area_h, weight * area_v)
        # The crease there would be if the path turned at a node
        self.crease = angle_between(unit_h, unit_v)

        # Twice around from an arbitrary start: the middle is close to the best
        # closed path, which is then found starting from there.
        moves = best_path(costs, 2 * n1, 2 * n2 + 1, 0)
        i = j = 0
        for m in moves:
            if i == n1:
                break
            i, j = (i + 1, j) if m == "H" else (i, j + 1)
        start = j % n2
        moves = best_path(costs, n1, n2 + 1, start)

        # Start at a change of direction, so that no straight run wraps around
        k = next(k for k in range(len(moves)) if moves[k] != moves[k - 1])
        i = j = 0
        for m in moves[:k]:
            i, j = (i + 1, j) if m == "H" else (i, j + 1)
        self.moves = moves[k:] + moves[:k]
        nodes = [(i, start + j)]
        for m in self.moves:
            i, j = nodes[-1]
            nodes.append((i + 1, j) if m == "H" else (i, j + 1))
        self.nodes = np.array(nodes)
        self.s = self.param(self.g1, self.nodes[:, 0])
        self.t = self.param(self.g2, self.nodes[:, 1])
        self.w = self.s + self.t
        self.step1, self.step2 = 1.0 / n1, 1.0 / n2

    @staticmethod
    def param(grid, index):
        return grid[index % len(grid)] + index // len(grid)

    def s_at(self, w):
        """Return s on the path where s + t = w, for any turn."""
        turns = np.floor((w - self.w[0]) / 2)
        return float(np.interp(w - 2 * turns, self.w, self.s) + turns)

    def t_at_s(self, s):
        turns = np.floor(s - self.s[0])
        return float(np.interp(s - turns, self.s, self.t) + turns)

    def s_at_t(self, t):
        turns = np.floor(t - self.t[0])
        return float(np.interp(t - turns, self.t, self.s) + turns)

    def runs(self):
        """Yield (move, first node, last node) of each straight run."""
        k = 0
        while k < len(self.moves):
            end = k
            while end < len(self.moves) and self.moves[end] == self.moves[k]:
                end += 1
            yield self.moves[k], k, end
            k = end

    def is_corner(self, kind, k):
        i, j = self.nodes[k]
        if kind == "V":
            return int(i) % len(self.g1) in self.corner1
        return int(j) % len(self.g2) in self.corner2


# --- Pieces -------------------------------------------------------------------


class Fan:
    """A cone with its apex on curve 1 (kind "V": s fixed) or curve 2 ("H": t
    fixed), from path node k0 to k1. fixed is the parameter of the apex, first
    at node apex. a and b become (s, t) at its two ends."""

    def __init__(self, kind, k0, k1, corner, apex=None):
        self.kind, self.k0, self.k1, self.corner = kind, k0, k1, corner
        self.apex = k0 if apex is None else apex
        self.fixed = None
        self.a = self.b = None

    def ruling(self, moving):
        return (self.fixed, moving) if self.kind == "V" else (moving, self.fixed)


class Piece:
    """A face of the surface: kind "strip", "fan" or "flat", from ruling a to
    ruling b, each given as (s, t)."""

    def __init__(self, kind, a, b):
        self.kind, self.a, self.b = kind, a, b
        self.lead = 0.0  # progress of s ahead of t in flat stretches, as a share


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
        self.path = Path(c1, c2)
        self.pieces = self.plan()

    def ruling(self, s, t):
        return np.array([self.c1.point(s), self.c2.point(t)])

    def mismatch(self, s, t, side1=0, side2=0):
        """Return F(s, t) for unit tangents and ruling, and whether the
        surface on both sides of the ruling faces the same way."""
        d1 = self.c1.tangent(s, side1)
        d2 = self.c2.tangent(t, side2)
        v = self.c2.point(t) - self.c1.point(s)
        v = v / np.linalg.norm(v)
        n1, n2 = np.cross(d1, v), np.cross(d2, v)
        f = float(np.cross(unit(d1), unit(d2)) @ v)
        return f, float(n1 @ n2) >= 0.0

    def monotone(self, s, t, side1=0, side2=0, toward=(0, 0)):
        """Whether F = 0 at (s, t) runs with s and t both increasing: at a fold
        of the branch the surface would turn back on itself. toward gives the
        direction of the one-sided differences, for an end at a corner."""
        h = 1e-7

        def f(ds, dt):
            return self.mismatch(s + ds, t + dt, side1, side2)[0]

        here = f(0, 0)
        fs = (f(h, 0) - f(-h, 0)) / (2 * h) if toward[0] == 0 else (f(toward[0] * h, 0) - here) / (toward[0] * h)
        ft = (f(0, h) - f(0, -h)) / (2 * h) if toward[1] == 0 else (f(0, toward[1] * h) - here) / (toward[1] * h)
        return fs * ft <= 1e-6 * (fs * fs + ft * ft)

    def roots(self, func, lo, hi, step, accept, at_ends=False):
        """Return the roots of func in [lo, hi] for which accept(x) holds,
        found between samples about step apart. Jumps, as at corners, are not
        roots. With at_ends, a root just at lo or hi counts if there is no
        other."""
        n = max(2, int(ceil((hi - lo) / step)) + 1)
        xs = np.linspace(lo, hi, n)
        vals = [func(x) for x in xs]
        found = []

        def edge(zero, other):
            """The edge of a stretch where func is zero, between zero and other."""
            for _ in range(50):
                mid = (zero + other) / 2
                if abs(func(mid)) < ZERO:
                    zero = mid
                else:
                    other = mid
            return zero

        for x0, x1, f0, f1 in zip(xs, xs[1:], vals, vals[1:]):
            z0, z1 = abs(f0) < ZERO, abs(f1) < ZERO
            candidates = [x0] if z0 else []
            if z1 and not z0:
                candidates.append(edge(x1, x0))  # a flat stretch begins
            elif z0 and not z1:
                candidates.append(edge(x0, x1))  # a flat stretch ends
            elif f0 * f1 < 0:
                candidates.append(brentq(func, x0, x1, xtol=1e-14))
            for x in candidates:
                if abs(func(x)) < 1e-7 and accept(x):
                    found.append(x)
        if not found and at_ends:
            # A root just at an end, as where a strip ends at an apex
            found = [x for x, f in ((xs[0], vals[0]), (xs[-1], vals[-1])) if abs(f) < 1e-7 and accept(x)]
        return found

    def fan_end(self, fan, fixed, at_start, lo, hi):
        """Return the root of F along a fan with its apex at fixed, near its
        first or last node, searched in [lo, hi] of the moving parameter, or
        None. The strip that adjoins it there comes from smaller s and t at the
        start, and goes on to greater ones at the end."""
        path, k = self.path, fan.k0 if at_start else fan.k1
        side = -1 if at_start else 1
        if fan.kind == "V":
            near, step = path.t[k], path.step2

            def func(t):
                return self.mismatch(fixed, t, side1=side)[0]

            def accept(t):
                return (self.mismatch(fixed, t, side1=side)[1]
                        and self.monotone(fixed, t, side1=side, toward=(side, 0)))
        else:
            near, step = path.s[k], path.step1

            def func(s):
                return self.mismatch(s, fixed, side2=side)[0]

            def accept(s):
                return (self.mismatch(s, fixed, side2=side)[1]
                        and self.monotone(s, fixed, side2=side, toward=(0, side)))
        found = self.roots(func, lo, hi, step / 2, accept)
        return min(found, key=lambda x: abs(x - near)) if found else None

    def place(self, fans):
        """Set the apexes and ends of the fans. Where two fans touch they share
        the ruling between their apexes; elsewhere a strip follows, and the end
        is where F = 0, so that the two meet without a crease. A fan not at a
        corner may move its apex a little for that. Return the fans not at
        corners whose ends could not be found."""
        path, failed = self.path, []
        turn = len(path.moves)
        count = len(fans)
        for fan in fans:
            if fan.fixed is None:
                fan.fixed = float((path.s if fan.kind == "V" else path.t)[fan.apex])

        def touching(n):
            """The fans before and after fan n that share a ruling with it, or
            None: fans at corners of both curves, which meet at a crease, and the
            parts of a fan split at a corner of the curve it runs along."""
            fan, before, after = fans[n], fans[n - 1], fans[(n + 1) % count]
            if count < 2:
                return None, None
            wrap_before = turn if n == 0 else 0
            wrap_after = turn if n == count - 1 else 0

            def pinned(other):
                return other.kind == fan.kind or (other.corner and fan.corner)

            return (before if before.k1 - wrap_before == fan.k0 and pinned(before) else None,
                    after if after.k0 + wrap_after == fan.k1 and pinned(after) else None)

        def shared(fan, other, k, shift):
            """The moving parameter of fan where it touches other at node k."""
            if other.kind != fan.kind:
                return other.fixed + shift
            return float((path.t if fan.kind == "V" else path.s)[k])  # at a corner of the other curve

        for n, fan in enumerate(fans):
            before, after = touching(n)
            values, step = (path.t, path.step2) if fan.kind == "V" else (path.s, path.step1)
            mid = (values[fan.k0] + values[fan.k1]) / 2
            # Search well beyond the ends of the run, but not past the next fans
            reach = 4 * SEARCH * step
            low = values[fan.k0] - reach
            high = values[fan.k1] + reach
            if count > 1:
                low = max(low, values[fans[n - 1].k1] - (1.0 if n == 0 else 0.0) - 2 * step)
                high = min(high, values[fans[(n + 1) % count].k0] + (1.0 if n == count - 1 else 0.0) + 2 * step)
            offsets = [0] if fan.corner else [0] + [m * sign for m in range(1, SEARCH + 1) for sign in (1, -1)]
            base = fan.fixed
            for m in offsets:
                fixed = base + m * (path.step1 if fan.kind == "V" else path.step2)
                if before is not None:
                    first = shared(fan, before, fan.k0, -1.0 if n == 0 else 0.0)
                else:
                    first = self.fan_end(fan, fixed, True, low, max(mid, values[fan.k0] + step))
                if after is not None:
                    last = shared(fan, after, fan.k1, 1.0 if n == count - 1 else 0.0)
                else:
                    last = self.fan_end(fan, fixed, False, min(mid, values[fan.k1] - step), high)
                if first is not None and last is not None and first <= last:
                    break
            else:
                if not fan.corner:
                    failed.append(fan)
                    continue
                # A crease: the other curve has a corner here too, or no ruling fits
                fixed = base
                first = values[fan.k0] if first is None else first
                last = values[fan.k1] if last is None else last
                if first > last:
                    first = last = (first + last) / 2
            fan.fixed = fixed
            fan.a, fan.b = fan.ruling(first), fan.ruling(last)
        # Touching fans share the ruling between their apexes
        for n, fan in enumerate(fans):
            if fan in failed:
                continue
            before, after = touching(n)
            if before is not None and before.kind != fan.kind and before not in failed:
                fan.a = fan.ruling(before.fixed - (1.0 if n == 0 else 0.0))
            if after is not None and after.kind != fan.kind and after not in failed:
                fan.b = fan.ruling(after.fixed + (1.0 if n == count - 1 else 0.0))
        return failed

    def candidates(self):
        """Return the possible fans along the path, in order."""
        path = self.path
        n1, n2 = len(path.g1), len(path.g2)
        fans = []
        for kind, k0, k1 in path.runs():
            if path.is_corner(kind, k0):
                fans.append(Fan(kind, k0, k1, True))
                continue
            inner = path.nodes[k0 + 1:k1]
            if len(inner) and path.crease[inner[:, 0] % n1, inner[:, 1] % n2].max() > FAN_ANGLE:
                last = fans[-1] if fans else None
                if last and not last.corner and last.kind == kind and k0 - last.k1 <= 2:
                    # The same fan, split by a step or two: keep the longer apex
                    apex = last.apex if last.k1 - last.k0 >= k1 - k0 else k0
                    fans[-1] = Fan(kind, last.k0, k1, False, apex)
                else:
                    fans.append(Fan(kind, k0, k1, False))
        # A fan cannot run past a corner of the other curve
        split = []
        for fan in fans:
            other = "H" if fan.kind == "V" else "V"
            cuts = [k for k in range(fan.k0 + 1, fan.k1) if path.is_corner(other, k)]
            for k0, k1 in zip([fan.k0, *cuts], [*cuts, fan.k1]):
                split.append(Fan(fan.kind, k0, k1, fan.corner, fan.apex if k0 <= fan.apex <= k1 else k0))
        # Corners the path passes without a run there get a fan of no length
        size = {"V": n1, "H": n2}

        def key(kind, k):
            return kind, int(path.nodes[k][0 if kind == "V" else 1]) % size[kind]

        covered = {key(f.kind, f.k0) for f in split if f.corner}
        for k in range(len(path.moves)):
            for kind in ("V", "H"):
                if path.is_corner(kind, k) and key(kind, k) not in covered:
                    covered.add(key(kind, k))
                    split.append(Fan(kind, k, k, True))
        return sorted(split, key=lambda f: (f.k0, f.k1))

    def plan(self):
        """Return the pieces of the surface in order, the last ending where the
        first starts, one turn on."""
        fans = self.candidates()
        while True:
            failed = self.place(fans)
            if not failed:
                break
            fans = [f for f in fans if f not in failed]
        if not fans:
            whole = self.closed_strip()
            pieces = self.split_at_joints([whole])
            if len(pieces) == 1:
                return pieces
            # Start at a joint rather than at an arbitrary ruling
            first = pieces[0].b
            return self.split_at_joints([Piece("strip", first, (first[0] + 1, first[1] + 1))])

        count = len(fans)
        for n, fan in enumerate(fans):
            following = fans[(n + 1) % count]
            shift = 1.0 if n == count - 1 else 0.0
            for c in (0, 1):
                gap = following.a[c] + shift - fan.b[c]
                if gap >= 0:
                    continue
                # In a flat stretch any ruling fits: move one end to meet the other
                moves_following = (following.kind == "V") == (c == 1)
                if moves_following and following.a[c] - gap <= following.b[c]:
                    following.a = tuple(fan.b[i] - shift if i == c else following.a[i] for i in (0, 1))
                elif not moves_following and fan.b[c] + gap >= fan.a[c]:
                    fan.b = tuple(following.a[i] + shift if i == c else fan.b[i] for i in (0, 1))
                else:
                    raise ValueError("the pieces of the surface overlap: the curves may be too complex")

        pieces = []
        for n, fan in enumerate(fans):
            if fan.b[0] - fan.a[0] + fan.b[1] - fan.a[1] > MIN_INTERVAL:
                pieces.append(Piece("fan", fan.a, fan.b))
            following = fans[(n + 1) % count]
            shift = 1.0 if n == count - 1 else 0.0
            start = (following.a[0] + shift, following.a[1] + shift)
            gap = (start[0] - fan.b[0], start[1] - fan.b[1])
            if gap[0] > MIN_INTERVAL and gap[1] > MIN_INTERVAL:
                pieces.append(Piece("strip", fan.b, start))
            elif max(gap) > MIN_INTERVAL:
                pieces.append(Piece("fan", fan.b, start))
        return self.join_flat(self.split_at_joints(self.join_flat(pieces)))

    def split_at_joints(self, pieces):
        """Split the pieces at the joints of the curves, where the curvature may
        jump: the map between the curves has a kink there, which interpolation
        follows badly. Where one end of the rulings stands still between two
        joints, as where a straight edge faces a point, the piece is a fan."""
        out = []
        for piece in pieces:
            if piece.kind == "flat":
                out.append(piece)
                continue
            (sa, ta), (sb, tb) = piece.a, piece.b
            cuts = []
            for joints, lo, hi, axis in ((self.c1.joints, sa, sb, 0), (self.c2.joints, ta, tb, 1)):
                for j in joints:
                    for x in (j + np.floor(lo) + turn for turn in (-1, 0, 1, 2)):
                        if lo + MIN_INTERVAL < x < hi - MIN_INTERVAL:
                            cut = self.joint_ruling(piece, x, axis)
                            if cut is not None:
                                cuts.append(cut)
            cuts.sort(key=lambda r: r[0] + r[1])
            start = piece.a
            for cut in [*cuts, piece.b]:
                ds, dt = cut[0] - start[0], cut[1] - start[1]
                if ds + dt <= MIN_INTERVAL or ds < -EXACT or dt < -EXACT:
                    continue
                kind = piece.kind
                if kind == "strip" and min(ds, dt) <= MIN_INTERVAL:
                    kind = "fan"
                    cut = (cut[0], start[1]) if dt <= MIN_INTERVAL else (start[0], cut[1])
                out.append(Piece(kind, start, cut))
                start = cut
        return out

    def joint_ruling(self, piece, x, axis):
        """Return the ruling (s, t) of a piece at s = x (axis 0) or t = x (axis
        1), or None if there is none."""
        (sa, ta), (sb, tb) = piece.a, piece.b
        if piece.kind != "strip":
            u = (x - piece.a[axis]) / (piece.b[axis] - piece.a[axis])
            return sa + u * (sb - sa), ta + u * (tb - ta)
        path = self.path
        if axis == 0:
            near = path.t_at_s(x)
            found = self.roots(lambda t: self.mismatch(x, t)[0], ta, tb, path.step2 / 2,
                               lambda t: self.mismatch(x, t)[1], at_ends=True)
        else:
            near = path.s_at_t(x)
            found = self.roots(lambda s: self.mismatch(s, x)[0], sa, sb, path.step1 / 2,
                               lambda s: self.mismatch(s, x)[1], at_ends=True)
        if not found:
            return None
        y = min(found, key=lambda y: abs(y - near))

        def flat_between(a, b):
            return all(abs((self.mismatch(x, z) if axis == 0 else self.mismatch(z, x))[0]) < ZERO
                       for z in (a + (b - a) * f for f in (0.25, 0.5, 0.75)))

        # The roots in one stretch where F is zero with the nearest
        found = sorted(found)
        k = found.index(y)
        lo = hi = k
        while lo > 0 and flat_between(found[lo - 1], found[lo]):
            lo -= 1
        while hi + 1 < len(found) and flat_between(found[hi], found[hi + 1]):
            hi += 1
        if hi > lo:
            # Facing a flat stretch, where any ruling fits: one that starts it
            # or ends it, as this curve starts or ends a straight edge here
            curve = self.c1 if axis == 0 else self.c2
            before, after = curve.straight(x, -1), curve.straight(x, 1)
            if after and not before:
                y = found[lo]
            elif before and not after:
                y = found[hi]
        return (x, y) if axis == 0 else (y, x)

    def closed_strip(self):
        """The whole surface as one strip. In flat stretches its rulings keep s
        ahead of t by the average along the path, as far as they can."""
        path = self.path
        lead = float(np.mean(path.s - path.t))
        w = path.w[0]
        start = Piece("strip", (w / 2 - 1, w / 2 - 1), (w / 2 + 1, w / 2 + 1))
        start.lead = lead / 2
        s0, t0 = self.strip_params(start, w)
        piece = Piece("strip", (s0, t0), (s0 + 1, t0 + 1))
        piece.lead = lead - (s0 - t0)
        return piece

    def flat(self, piece):
        """Whether the piece lies in a plane."""
        points = np.vstack([self.ends(piece, u) for u in np.linspace(0, 1, 7)])
        centred = points - points.mean(axis=0)
        return np.linalg.svd(centred, compute_uv=False)[2] < 1e-9 * max(self.c1.size, self.c2.size)

    def join_flat(self, pieces):
        """Join neighbouring pieces that lie in one plane into a flat piece."""
        if len(pieces) < 2:
            return pieces
        joined = [pieces[0]]
        for piece in pieces[1:]:
            both = Piece("flat", joined[-1].a, piece.b)
            if self.flat(joined[-1]) and self.flat(piece) and self.flat(both):
                joined[-1] = both
            else:
                joined.append(piece)
        first, last = joined[0], joined[-1]
        if len(joined) > 2:
            around = Piece("flat", (last.a[0] - 1, last.a[1] - 1), first.b)
            if self.flat(first) and self.flat(last) and self.flat(around):
                joined = [around] + joined[1:-1]
        return joined

    def ends(self, piece, u):
        """Return the ends of the ruling at u in [0, 1] of a piece."""
        (sa, ta), (sb, tb) = piece.a, piece.b
        if u <= 0.0:
            return self.ruling(sa, ta)
        if u >= 1.0:
            return self.ruling(sb, tb)
        if piece.kind != "strip":
            # Fans: one end stands still. Flat pieces: straight edges.
            return self.ruling(sa + u * (sb - sa), ta + u * (tb - ta))
        return self.ruling(*self.strip_params(piece, (sa + ta) + u * ((sb + tb) - (sa + ta))))

    def strip_params(self, piece, w):
        """Return (s, t) of the ruling of a strip with s + t = w."""
        (sa, ta), (sb, tb) = piece.a, piece.b
        lo, hi = max(sa, w - tb), min(sb, w - ta)
        near = min(max(self.path.s_at(w), lo), hi)

        def side(x, a, b):
            return 1 if x - a < b - x else -1

        def mismatch(s):
            t = w - s
            return self.mismatch(s, t, side(s, sa, sb), side(t, ta, tb))[0]

        # Between two parallel flat pieces every pair is a ruling. A bias too
        # small to matter elsewhere picks the one that advances both evenly. It
        # must change the same way as F, else it adds roots where they meet.
        step = self.path.step1
        window = (max(lo, near - SEARCH * step), min(hi, near + SEARCH * step))
        sign = -1.0 if mismatch(window[1]) <= mismatch(window[0]) else 1.0

        def func(s):
            t = w - s
            lead = (s - sa) / (sb - sa) - (t - ta) / (tb - ta) - piece.lead
            return mismatch(s) + sign * FLAT_BIAS * lead

        def accept(s):
            t = w - s
            sides = side(s, sa, sb), side(t, ta, tb)
            if not self.mismatch(s, t, *sides)[1]:
                return False
            # At the edge of a flat stretch any way goes
            flat = min(abs(mismatch(x)) for x in (max(lo, s - step / 4), min(hi, s + step / 4))) < 1e-7
            return flat or self.monotone(s, t, *sides)

        for a, b, at_ends in (*window, False), (lo, hi, True):
            found = self.roots(func, a, b, step / 2, accept, at_ends)
            if found:
                s = min(found, key=lambda x: abs(x - near))
                return s, w - s
        # Wholly in a flat stretch, where the bias line misses: take its edge
        xs = np.linspace(lo, hi, 9)
        if max(abs(mismatch(x)) for x in xs) < 1e-7:
            s = min(xs, key=lambda x: abs(func(x)))
            return s, w - s
        raise ValueError("no ruling found: the curves may be too complex")


# --- Faces ---------------------------------------------------------------------


def interpolate(points, params, periodic=True):
    """Return the cubic through points at params. If periodic, params has one
    more value, for the return to the first point. Unlike the interpolation in
    Part this is also C2 at the seam, and allows coincident points."""
    if periodic:
        n = len(points)
        spline = make_interp_spline(params, np.vstack((points, points[:1])), k=3, bc_type="periodic")
        curve = Part.BSplineCurve()
        curve.buildFromPolesMultsKnots(
            [App.Vector(*p) for p in spline.c[:n]], [1] * (n + 1), params, True, 3
        )
        return curve
    spline = make_interp_spline(params, points, k=3)
    knots, mults = np.unique(spline.t, return_counts=True)
    curve = Part.BSplineCurve()
    curve.buildFromPolesMultsKnots(
        [App.Vector(*p) for p in spline.c.reshape(-1, 3)], mults.tolist(), knots.tolist(), False, 3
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
        # At an apex one end stands still and has no normal
        if speed > 1e-3 * length and length > 1e-9 * max(lengths):
            gap = gap - d * (gap @ d) / speed**2  # slip along the curve is harmless
            normals.append(np.cross(d, ruling))
        deviation = max(deviation, float(np.linalg.norm(gap)))
    if len(normals) < 2:
        return deviation, 0.0
    n1, n2 = normals
    return deviation, np.arctan2(np.linalg.norm(np.cross(n1, n2)), n1 @ n2)


def fit(ends, periodic, start, tolerance, angle_tolerance, max_samples):
    """Interpolate the rulings ends(u), u in [0, 1]. Return the two edge curves
    and the samples, deviation and twist reached."""
    exact = {}

    def at(u):
        if u not in exact:
            exact[u] = ends(u)
        return exact[u]

    # Refine only where needed: the map between the curves has a kink wherever
    # the curvature of either curve jumps, as at the seam of many splines.
    params = [k / start for k in range(start + 1)]
    while True:
        points = np.array([at(u) for u in (params[:-1] if periodic else params)])
        curves = [interpolate(points[:, i], params, periodic) for i in (0, 1)]
        lengths = [c.length() for c in curves]
        deviation = twist = 0.0
        split = []
        for a, b in zip(params, params[1:]):
            # Off the interpolated points there is no exact ruling at hand, but
            # the twist can be checked there: it peaks near the ends.
            found = [errors(curves, lengths, u, at(u)) for u in (a, (a + b) / 2)]
            found += [errors(curves, lengths, a + (b - a) * f) for f in (0.05, 0.25, 0.75, 0.95)]
            dev, ang = (max(e) for e in zip(*found))
            deviation, twist = max(deviation, dev), max(twist, ang)
            if (dev > tolerance or ang > angle_tolerance) and b - a > MIN_INTERVAL:
                split.append((a + b) / 2)
        if not periodic:
            # The surface normal must also be right at the ends, to half the
            # tolerance, for the next piece to join without a crease
            for u, sign, (a, b) in ((0.0, 1, params[:2]), (1.0, -1, params[-2:])):
                ruling = at(u)[1] - at(u)[0]
                direction = sign * (at(u + sign * END_STEP) - at(u))
                for curve, want in zip(curves, direction):
                    have = np.array(curve.getD1(u)[1])
                    normals = np.cross(have, ruling), np.cross(want, ruling)
                    if (np.linalg.norm(want) > 1e-9 * END_STEP * max(lengths)
                            and np.linalg.norm(normals[0]) > 0
                            and angle_between(*normals) > angle_tolerance / 2
                            and b - a > MIN_INTERVAL and (a + b) / 2 not in split):
                        split.append((a + b) / 2)
        if not split or len(params) - 1 + len(split) > max_samples:
            break
        params = sorted(params + split)
    return curves, len(params) - 1, deviation, twist


def ruled_surface(c1, c2, periodic, u0=0.0, u1=1.0, apex=None):
    """Return the degree 3 x 1 surface between two curves with the same knots,
    taking u from u0 to u1. apex (0 or 1) collapses that edge to its point."""
    poles = [c1.getPoles(), c2.getPoles()]
    if apex is not None:
        poles[apex] = [poles[apex][0]] * len(poles[apex])
    knots = [u0 + (u1 - u0) * k for k in c1.getKnots()]
    surface = Part.BSplineSurface()
    surface.buildFromPolesMultsKnots(
        [list(pair) for pair in zip(*poles)],
        c1.getMultiplicities(), [2, 2], knots, [0.0, 1.0],
        periodic, False, c1.Degree, 1,
    )
    return surface


class Result:
    def __init__(self):
        self.surfaces, self.samples, self.deviation, self.twist, self.crease = [], 0, 0.0, 0.0, 0.0


def developable_surfaces(wire1, wire2, tolerance, angle_tolerance, max_samples):
    """Return a Result with the surfaces of the pieces, in order of u, and the
    accuracy reached."""
    rulings = Rulings(Outline(wire1, "Curve1"), Outline(wire2, "Curve2"))
    pieces = rulings.pieces
    result = Result()
    origin = pieces[0].a[0] + pieces[0].a[1]
    periodic = len(pieces) == 1 and pieces[0].kind == "strip"
    for piece in pieces:
        u0 = (piece.a[0] + piece.a[1] - origin) / 2
        u1 = (piece.b[0] + piece.b[1] - origin) / 2
        start = max(4, int(ceil(START_SAMPLES * (u1 - u0))))
        curves, samples, deviation, twist = fit(
            lambda u, p=piece: rulings.ends(p, u), periodic, start,
            tolerance, angle_tolerance, max_samples,
        )
        apex = None
        if piece.kind == "fan":
            # The end that stands still
            apex = 0 if abs(piece.b[0] - piece.a[0]) < abs(piece.b[1] - piece.a[1]) else 1
        result.surfaces.append(ruled_surface(*curves, periodic, u0, u1, apex))
        result.samples += samples
        result.deviation = max(result.deviation, deviation)
        result.twist = max(result.twist, twist)
    if not periodic:
        for one, other in zip(result.surfaces, result.surfaces[1:] + result.surfaces[:1]):
            u = one.bounds()[1]
            v = other.bounds()[0]
            normals = [np.array(surface.normal(p, 0.5)) for surface, p in ((one, u), (other, v))]
            result.crease = max(result.crease, float(angle_between(*normals)))
    return result


def developable_shape(wire1, wire2, tolerance, angle_tolerance, max_samples, shell=True):
    """Return (shape, Result). The shape is a face, or for several pieces a
    shell or a compound of faces. The faces are sewn within tolerance."""
    result = developable_surfaces(wire1, wire2, tolerance, angle_tolerance, max_samples)
    faces = [s.toShape() for s in result.surfaces]
    if len(faces) == 1:
        return faces[0], result
    shape = Part.Compound(faces)
    if shell:
        shape.sewShape(tolerance)
        if len(shape.Shells) == 1 and len(shape.Shells[0].Faces) == len(faces):
            shape = shape.Shells[0]
        else:
            App.Console.PrintWarning("Developable surface: the faces could not be joined into one shell\n")
            shape = Part.Compound(faces)
    return shape, result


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
            # At an apex one end stands still and has no normal
            if np.linalg.norm(d1) <= slow[0] or np.linalg.norm(d2) <= slow[1]:
                continue
            r = p2 - p1
            change = unit(np.cross(d2, r)) - unit(np.cross(d1, r))
            total -= weight * (b - a) / 2 * (np.cross(d2 - d1, r) @ change) / (r @ r)
    return total


# --- Flat pattern ----------------------------------------------------------------


def face_order(shape):
    """Return the indices of the faces of a developable shape, in order of u."""
    faces = shape.Faces
    return sorted(range(len(faces)), key=lambda k: faces[k].Surface.bounds()[0])


def surfaces_of(shape):
    """Return the surfaces of the faces of a developable shape, in order."""
    faces = shape.Faces
    return [faces[k].Surface for k in face_order(shape)]


def unroll_pieces(surfaces, seam):
    """Develop developable surfaces, in order of u, on the xy-plane. Return,
    for each stretch between the seam and the joins of the surfaces, the
    parameters of successive rulings and an array of their two ends.

    The surface is cut along the ruling at seam (0 to 1). That ruling is laid
    along +Y from the origin, with the outside of the surface facing +Z.

    In the plane, a ruling is the complex number exp(i phi). The tangent plane
    is constant along a ruling, so phi and the first edge z follow from the
    components of the derivatives in that plane.
    """
    if not isinstance(surfaces, (list, tuple)):
        surfaces = [surfaces]
    stretches = []
    for surface in surfaces:
        a, b = surface.bounds()[:2]
        if surface.isUPeriodic():
            stretches.append((seam, seam + 1, surface))
            continue
        for shift in (0.0, 1.0):
            lo, hi = max(a + shift, seam), min(b + shift, seam + 1)
            if hi - lo > MIN_INTERVAL:
                stretches.append((lo, hi, surface))
    stretches.sort(key=lambda x: x[0])

    phi, z = pi / 2, 0j
    result = []
    for lo, hi, surface in stretches:
        curves = [surface.vIso(v) for v in (0.0, 1.0)]
        first, last = surface.bounds()[:2]

        def local(u):
            if surface.isUPeriodic():
                return float(u % 1.0)
            return float(min(max(u - (1.0 if u > last + MIN_INTERVAL else 0.0), first), last))

        def frame(u):
            """Return d(phi)/du, both edge derivatives relative to the ruling
            direction, and the ruling length."""
            (p1, d1), (p2, d2) = ([np.array(v) for v in c.getD1(local(u))] for c in curves)
            length = np.linalg.norm(p2 - p1)
            e = (p2 - p1) / length
            side = np.cross(unit(np.cross(d1 + d2, e)), e)
            edges = [complex(d @ e, d @ side) for d in (d1, d2)]
            return (edges[1].imag - edges[0].imag) / length, edges, length

        knots = [k + turn for turn in (0, 1) for k in surface.getUKnots()]
        inner = sorted({k for k in knots if lo + MIN_INTERVAL < k < hi - MIN_INTERVAL})
        params = np.array([lo, *inner, hi])
        params = np.concatenate([np.linspace(a, b, UNROLL_STEPS + 1)[:-1] for a, b in zip(params, params[1:])] + [[hi]])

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
        result.append((params, np.array([[(end.real, end.imag, 0.0) for end in pair] for pair in points]), surface))
    return result


def unroll(surfaces, seam):
    """Return the parameters of successive rulings of the development and an
    array of their two ends: see unroll_pieces."""
    pieces = unroll_pieces(surfaces, seam)
    params = np.concatenate([pieces[0][0]] + [p[1:] for p, _, _ in pieces[1:]])
    ends = np.concatenate([pieces[0][1]] + [e[1:] for _, e, _ in pieces[1:]])
    return params, ends


def outline_edge(points):
    """Return a cubic B-spline edge through points, parametrized by length, or
    None if they practically coincide.

    Points that nearly coincide are dropped: there one end of the ruling stands
    still, and keeping them gives tiny loops that make the face invalid.
    """
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if length < 1e-9 * (1 + np.abs(points).max()):
        return None
    spacing = length / 1000
    kept = [points[0]]
    for p in points[1:-1]:
        if min(np.linalg.norm(p - kept[-1]), np.linalg.norm(p - points[-1])) > spacing:
            kept.append(p)
    through = np.array([*kept, points[-1]])
    if len(through) < 4:
        return Part.makeLine(App.Vector(*through[0]), App.Vector(*through[-1]))
    at = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(through, axis=0), axis=1))))
    return interpolate(through, at, periodic=False).toShape()


def unrolled_shell(surfaces, seam):
    """Return the flat pattern of developable surfaces as a shell of planar
    faces, one for each piece of the surface between the seam and the joins of
    the pieces, and for each face the index of its surface. A piece that the
    seam cuts gives a face at each end."""
    pieces = unroll_pieces(surfaces, seam)
    chunks = [ends.copy() for _, ends, _ in pieces]
    size = max(s.vIso(float(v)).length() for _, _, s in pieces for v in (0, 1))
    still = [[s.vIso(float(side)).length() < 1e-9 * size for side in (0, 1)] for _, _, s in pieces]
    # Neighbouring pieces fit their common ruling separately: make it one
    for one, other in zip(chunks, chunks[1:]):
        one[-1] = other[0] = (one[-1] + other[0]) / 2
    for side in (0, 1):
        # At an apex, where the edge stands still, the integration leaves a
        # small spread: make it one point, which its neighbours end at
        k = 0
        while k < len(chunks):
            if not still[k][side]:
                k += 1
                continue
            end = k
            while end < len(chunks) and still[end][side]:
                end += 1
            point = np.vstack([c[:, side] for c in chunks[k:end]]).mean(axis=0)
            for c in chunks[k:end]:
                c[:, side] = point
            if k > 0:
                chunks[k - 1][-1, side] = point
            if end < len(chunks):
                chunks[end][0, side] = point
            k = end

    def ruling(pair):
        return Part.makeLine(App.Vector(*pair[0]), App.Vector(*pair[1]))

    # Each ruling between two faces is one edge of both
    rulings = [ruling(c[0]) for c in chunks] + [ruling(chunks[-1][-1])]
    plane = Part.Plane(App.Vector(), App.Vector(0, 0, 1))
    faces = []
    for k, c in enumerate(chunks):
        edges = [rulings[k], rulings[k + 1]]
        edges += [outline_edge(c[:, side]) for side in (0, 1) if not still[k][side]]
        wire = Part.Wire(Part.__sortEdges__([e for e in edges if e is not None]))  # type: ignore[attr-defined]
        faces.append(Part.Face(plane, wire))
    origins = [next(i for i, s in enumerate(surfaces) if s is surface) for _, _, surface in pieces]
    if len(faces) == 1:
        return Part.Shell(faces), origins
    joined = Part.Compound(faces)
    joined.sewShape(1e-7 * size)
    if len(joined.Shells) == 1 and len(joined.Shells[0].Faces) == len(faces):
        # Sewing may reorder the faces: find each by its centre
        centres = [f.CenterOfMass for f in faces]
        sewn = joined.Shells[0]
        order = [min(range(len(faces)), key=lambda k: (centres[k] - f.CenterOfMass).Length) for f in sewn.Faces]
        return sewn, [origins[k] for k in order]
    App.Console.PrintWarning("Flat pattern: the faces could not be joined into one shell\n")
    return Part.Compound(faces), origins


def face_colors(count):
    """Return count colours that tell neighbouring faces apart: the hue moves
    on by the golden ratio, so no two are alike."""
    return [(*hsv_to_rgb((0.6 + k * 0.381966) % 1.0, 0.5, 0.95), 1.0) for k in range(count)]


def show_face_colors(obj, colors):
    """Colour the faces of obj in the GUI, or with no colours give it back
    one colour."""
    view = getattr(obj, "ViewObject", None)
    if view is None:
        return
    view.DiffuseColor = colors or [view.ShapeColor]


# --- Document objects ----------------------------------------------------------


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


def linked_wire(fp, name):
    """Return the closed curve linked by a property, as a wire in the
    coordinates of fp's container.

    The link holds an object and the path from it to the curve, such as
    (Part, "Body.Sketch.Edge1"), so that it is clear which occurrence is meant
    if the sketch is also shown elsewhere through an App::Link.
    """
    link = getattr(fp, name)
    if not link or link[0] is None:
        raise ValueError(f"{name} is not set")
    obj, subs = link
    if len(subs) > 1:
        raise ValueError(f"{name} must be a single closed curve")
    # In the coordinates of the container of obj
    shape = obj.getSubObject(subs[0] if subs else "")
    if shape is None or shape.isNull():
        raise ValueError(f"{name} must be a single closed curve")
    wire = closed_wire(shape, name).copy()
    if obj.getParentGeoFeatureGroup() != fp.getParentGeoFeatureGroup():
        wire.Placement = container_placement(fp).inverse() * container_placement(obj) * wire.Placement
    return wire


def add_properties(fp):
    """Add the properties that fp does not have yet: also used to bring objects
    saved by earlier versions up to date."""
    have = set(fp.PropertiesList)

    def add(kind, name, group, doc, mode=0):
        if name in have:
            return None
        fp.addProperty(kind, name, group, doc, mode)
        return True

    add("App::PropertyLinkSubGlobal", "Curve1", "Curves",
        "First closed planar curve: an edge, a closed wire, a sketch or a face")
    add("App::PropertyLinkSubGlobal", "Curve2", "Curves",
        "Second closed planar curve: an edge, a closed wire, a sketch or a face")
    if add("App::PropertyLength", "Tolerance", "Accuracy",
           "Allowed distance between the surface edges and the curves"):
        fp.Tolerance = 0.001
    if add("App::PropertyAngle", "AngularTolerance", "Accuracy",
           "Allowed change of the surface normal along a ruling"):
        fp.AngularTolerance = 0.05
    if add("App::PropertyInteger", "MaxSamples", "Accuracy",
           "Upper limit for the number of rulings interpolated in each face"):
        fp.MaxSamples = 1024
    if add("App::PropertyBool", "MakeShell", "Shape",
           "Join the faces into one shell when there are several, else leave them a compound"):
        fp.MakeShell = True
    add("App::PropertyInteger", "Samples", "Result", "Number of rulings interpolated", 1 | 8)
    add("App::PropertyInteger", "Pieces", "Result", "Number of faces: strips and cone fans", 1 | 8)
    add("App::PropertyFloat", "EdgeDeviation", "Result",
        "Largest distance found between the surface edges and the curves (mm)", 1 | 8)
    add("App::PropertyFloat", "Twist", "Result",
        "Largest change found of the surface normal along a ruling (degrees)", 1 | 8)
    add("App::PropertyFloat", "AngleAnomaly", "Result",
        "Gaussian curvature integrated over the surface (degrees), zero if exactly developable", 1 | 8)
    add("App::PropertyFloat", "Crease", "Result",
        "Largest angle between neighbouring faces at the ruling they share (degrees)", 1 | 8)


class DevelopableSurface_FP:
    def __init__(self, fp):
        # When run as a macro the class lives in __main__, which cannot be
        # imported when a saved document is reopened: use the file name.
        self.__module__ = pyPath(__file__).stem
        add_properties(fp)
        fp.Proxy = self

    def onDocumentRestored(self, fp):
        add_properties(fp)

    def execute(self, fp):
        tolerance, angle = fp.Tolerance.Value, fp.AngularTolerance.Value
        shape, result = developable_shape(
            linked_wire(fp, "Curve1"), linked_wire(fp, "Curve2"),
            tolerance, angle * pi / 180, fp.MaxSamples, fp.MakeShell,
        )
        fp.Samples, fp.Pieces, fp.EdgeDeviation = result.samples, len(result.surfaces), result.deviation
        fp.Twist = degrees(result.twist)
        fp.Crease = degrees(result.crease)
        fp.AngleAnomaly = degrees(sum(angle_anomaly(s) for s in result.surfaces))
        fp.Shape = shape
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
        self.add_properties(fp)
        fp.Proxy = self

    @staticmethod
    def add_properties(fp):
        have = set(fp.PropertiesList)
        if "Source" not in have:
            fp.addProperty("App::PropertyLinkGlobal", "Source", "Unroll", "Developable surface to unroll")
        if "Seam" not in have:
            fp.addProperty("App::PropertyFloatConstraint", "Seam", "Unroll",
                           "Position of the cut around the surface, from 0 to 1").Seam = (0.0, 0.0, 1.0, 0.05)
        if "ColorFaces" not in have:
            fp.addProperty("App::PropertyBool", "ColorFaces", "Unroll",
                           "Give each face of the surface a colour, and the same colour to its faces in the pattern")
        if "SourceFaces" not in have:
            fp.addProperty("App::PropertyIntegerList", "SourceFaces", "Unroll",
                           "For each face of the pattern, the number of its face in Source", 1 | 8)

    def onDocumentRestored(self, fp):
        self.add_properties(fp)

    def execute(self, fp):
        if not is_developable(fp.Source) or fp.Source.Shape.isNull():
            raise ValueError("Source must be a valid DevelopableSurface")
        placement = fp.Placement
        order = face_order(fp.Source.Shape)
        faces = fp.Source.Shape.Faces
        fp.Shape, origins = unrolled_shell([faces[k].Surface for k in order], fp.Seam)
        fp.Placement = placement
        fp.SourceFaces = [order[k] + 1 for k in origins]
        if fp.ColorFaces:
            self.show_colors(fp)
        if not fp.Shape.isValid():
            App.Console.PrintWarning(f"{fp.Label}: the flat pattern overlaps itself: try another Seam\n")

    def onChanged(self, fp, prop):
        if prop == "ColorFaces" and "Restore" not in fp.State and fp.Source is not None:
            self.show_colors(fp)

    @staticmethod
    def show_colors(fp):
        """Colour corresponding faces alike, or when ColorFaces is turned off
        give both objects back one colour."""
        if not fp.ColorFaces:
            for obj in (fp, fp.Source):
                show_face_colors(obj, None)
            return
        colors = face_colors(len(fp.Source.Shape.Faces))
        show_face_colors(fp.Source, colors)
        show_face_colors(fp, [colors[k - 1] for k in fp.SourceFaces])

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
    path from the object to an edge or face, such as "Body.Sketch.Edge1". It
    may be "" if the object holds one closed curve, or end in "." to mean a
    whole object."""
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
            "Select two closed curves (edges, sketches or faces) to make a surface.\n"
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
