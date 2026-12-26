"""A stroke outline as a centreline with a left and right width at each sample.

This is what the stroke model learns to predict: ``N`` centreline points from
tip to tip of the outline plus the distance from each point to the outline on
either side. Samples are cosine-spaced so they crowd the two ends, where a kai
brush stroke changes shape fastest (press, hook, taper); the end samples sit
on the outline itself, so their widths are close to zero.

All coordinates here are *screen* coordinates (y down) in Make Me a Hanzi's
1024-unit frame: ``y_screen = 900 - y_font``. ``to_font`` converts back so a
decoded outline can be served exactly like a Make Me a Hanzi one.
"""
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon  # noqa: F401
from shapely.validation import make_valid
from svg.path import Move, parse_path

try:
    from numba import njit as _njit
    HAVE_NUMBA = True
except ImportError:
    _njit = None
    HAVE_NUMBA = False

N = 24
_RAY = 400.0          # longest width / end extension searched for, in em units


def cosine_spacing(n=N):
    if n <= 1:
        return np.zeros(max(int(n), 0), dtype=np.float64)
    return (1 - np.cos(np.pi * np.arange(n) / (n - 1))) / 2


def _resample_py(points, ts):
    """Exact pure-Python/NumPy fallback for arc-length polyline resampling."""
    if points.ndim != 2 or points.shape[1] != 2 or ts.ndim != 1:
        return np.empty((0, 2), dtype=np.float64)
    n = points.shape[0]
    m = ts.shape[0]
    if n == 0 or m == 0:
        return np.empty((0, 2), dtype=np.float64)
    out = np.empty((m, 2), dtype=np.float64)
    if n == 1:
        px, py = float(points[0, 0]), float(points[0, 1])
        for j in range(m):
            out[j, 0] = px
            out[j, 1] = py
        return out

    cum = np.empty(n, dtype=np.float64)
    cum[0] = 0.0
    for i in range(1, n):
        dx = float(points[i, 0]) - float(points[i - 1, 0])
        dy = float(points[i, 1]) - float(points[i - 1, 1])
        seg = math.sqrt(dx * dx + dy * dy)
        if not (seg >= 0.0) or not math.isfinite(seg):
            seg = 0.0
        cum[i] = cum[i - 1] + seg

    total = cum[n - 1]
    if not (total > 0.0) or not math.isfinite(total):
        px, py = float(points[0, 0]), float(points[0, 1])
        for j in range(m):
            out[j, 0] = px
            out[j, 1] = py
        return out

    for j in range(m):
        tj = float(ts[j])
        if not (tj >= 0.0):
            tj = 0.0
        elif tj > 1.0:
            tj = 1.0
        s = tj * total
        lo = 0
        hi = n - 1
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if cum[mid] <= s:
                lo = mid
            else:
                hi = mid
        if lo >= n - 1:
            lo = n - 2
        denom = cum[lo + 1] - cum[lo]
        if denom > 0.0 and math.isfinite(denom):
            frac = (s - cum[lo]) / denom
            if not (frac >= 0.0):
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
        else:
            frac = 0.0
        out[j, 0] = float(points[lo, 0]) + frac * (float(points[lo + 1, 0]) - float(points[lo, 0]))
        out[j, 1] = float(points[lo, 1]) + frac * (float(points[lo + 1, 1]) - float(points[lo, 1]))
    return out


def _tangents_py(c):
    """Exact pure-Python/NumPy fallback matching ``np.gradient(c, axis=0)`` normalised."""
    if c.ndim != 2 or c.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float64)
    n = c.shape[0]
    out = np.zeros((n, 2), dtype=np.float64)
    if n <= 1:
        return out
    for i in range(n):
        if i == 0:
            tx = float(c[1, 0]) - float(c[0, 0])
            ty = float(c[1, 1]) - float(c[0, 1])
        elif i == n - 1:
            tx = float(c[n - 1, 0]) - float(c[n - 2, 0])
            ty = float(c[n - 1, 1]) - float(c[n - 2, 1])
        else:
            tx = 0.5 * (float(c[i + 1, 0]) - float(c[i - 1, 0]))
            ty = 0.5 * (float(c[i + 1, 1]) - float(c[i - 1, 1]))
        norm = math.sqrt(tx * tx + ty * ty)
        if math.isfinite(norm) and norm > 0.0:
            out[i, 0] = tx / norm
            out[i, 1] = ty / norm
        elif math.isfinite(tx) and math.isfinite(ty):
            out[i, 0] = tx
            out[i, 1] = ty
    return out


def _point_in_ring_py(ring, px, py):
    """Strict interior point-in-polygon test matching Shapely ``contains``."""
    if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
        return False
    if not (math.isfinite(px) and math.isfinite(py)):
        return False
    n = ring.shape[0]
    inside = False
    for i in range(n):
        j = (i + 1) if (i + 1 < n) else 0
        ax = float(ring[i, 0])
        ay = float(ring[i, 1])
        bx = float(ring[j, 0])
        by = float(ring[j, 1])
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
            continue
        # Reject points sitting directly on the boundary edge (contains() == False).
        ex = bx - ax
        ey = by - ay
        elen2 = ex * ex + ey * ey
        if elen2 > 0.0:
            rx = px - ax
            ry = py - ay
            cross = abs(rx * ey - ry * ex)
            if cross <= 1e-12 * math.sqrt(elen2):
                dot = rx * ex + ry * ey
                if dot >= -1e-12 and dot <= elen2 + 1e-12:
                    return False
        if (ay > py) != (by > py):
            dy = by - ay
            if dy != 0.0:
                x_int = ax + (py - ay) * (bx - ax) / dy
                if px < x_int:
                    inside = not inside
    return inside


def _ray_hit_py(ring, ox, oy, dx, dy, inside, max_ray):
    """Exact pure-Python ray-vs-ring intersection matching ``_hit``."""
    if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
        return 0.0
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(dx)
            and math.isfinite(dy) and math.isfinite(max_ray) and max_ray > 0.0):
        return 0.0
    n = ring.shape[0]
    found = False
    best = 0.0
    for i in range(n):
        j = (i + 1) if (i + 1 < n) else 0
        ax = float(ring[i, 0])
        ay = float(ring[i, 1])
        bx = float(ring[j, 0])
        by = float(ring[j, 1])
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
            continue
        ex = bx - ax
        ey = by - ay
        denom = dx * ey - dy * ex
        if not math.isfinite(denom) or abs(denom) <= 1e-12:
            continue
        rx = ax - ox
        ry = ay - oy
        u = (rx * dy - ry * dx) / denom
        if not (u >= -1e-12) or not (u <= 1.0 + 1e-12):
            continue
        s = (rx * ey - ry * ex) / denom
        if not math.isfinite(s):
            continue
        if inside:
            if s > 0.0 and s <= max_ray:
                if (not found) or (s < best):
                    best = s
                    found = True
        else:
            if s < 0.0 and s >= -max_ray:
                if (not found) or (s > best):
                    best = s
                    found = True
    return best if found else 0.0


def _encode_outline_py(ring, median, cos_ts, max_ray):
    """Exact pure-Python outline encoder for simple (no-hole) polygon rings."""
    k = cos_ts.shape[0]
    if (ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3
            or median.ndim != 2 or median.shape[1] != 2 or median.shape[0] < 2
            or k == 0 or not (max_ray > 0.0) or not math.isfinite(max_ray)):
        return (np.zeros((k, 2), dtype=np.float64),
                np.zeros(k, dtype=np.float64),
                np.zeros(k, dtype=np.float64))

    m = median.shape[0]
    for i in range(m):
        if not (math.isfinite(median[i, 0]) and math.isfinite(median[i, 1])):
            return (np.zeros((k, 2), dtype=np.float64),
                    np.zeros(k, dtype=np.float64),
                    np.zeros(k, dtype=np.float64))

    sx = float(median[0, 0] - median[1, 0])
    sy = float(median[0, 1] - median[1, 1])
    sn = math.sqrt(sx * sx + sy * sy)
    if sn > 0.0 and math.isfinite(sn):
        sx /= sn
        sy /= sn

    ex = float(median[m - 1, 0] - median[m - 2, 0])
    ey = float(median[m - 1, 1] - median[m - 2, 1])
    en = math.sqrt(ex * ex + ey * ey)
    if en > 0.0 and math.isfinite(en):
        ex /= en
        ey /= en

    s_in = _point_in_ring_py(ring, float(median[0, 0]), float(median[0, 1]))
    s_hit = _ray_hit_py(ring, float(median[0, 0]), float(median[0, 1]), sx, sy, s_in, max_ray)
    e_in = _point_in_ring_py(ring, float(median[m - 1, 0]), float(median[m - 1, 1]))
    e_hit = _ray_hit_py(ring, float(median[m - 1, 0]), float(median[m - 1, 1]), ex, ey, e_in, max_ray)

    ext0_x = float(median[0, 0]) + sx * s_hit
    ext0_y = float(median[0, 1]) + sy * s_hit
    ext1_x = float(median[m - 1, 0]) + ex * e_hit
    ext1_y = float(median[m - 1, 1]) + ey * e_hit

    start_idx = 0
    if (not s_in) and s_hit < 0.0:
        while start_idx < m and not _point_in_ring_py(ring, float(median[start_idx, 0]), float(median[start_idx, 1])):
            start_idx += 1

    end_excl = m
    if (not e_in) and e_hit < 0.0:
        while end_excl > start_idx and not _point_in_ring_py(ring, float(median[end_excl - 1, 0]), float(median[end_excl - 1, 1])):
            end_excl -= 1

    mid_count = end_excl - start_idx
    if mid_count < 0:
        mid_count = 0
    spine = np.empty((mid_count + 2, 2), dtype=np.float64)
    spine[0, 0] = ext0_x
    spine[0, 1] = ext0_y
    for i in range(mid_count):
        spine[i + 1, 0] = float(median[start_idx + i, 0])
        spine[i + 1, 1] = float(median[start_idx + i, 1])
    spine[mid_count + 1, 0] = ext1_x
    spine[mid_count + 1, 1] = ext1_y

    centre = _resample_py(spine, cos_ts)
    tangents = _tangents_py(centre)
    left = np.zeros(k, dtype=np.float64)
    right = np.zeros(k, dtype=np.float64)
    for i in range(k):
        px = float(centre[i, 0])
        py = float(centre[i, 1])
        nx = -float(tangents[i, 1])
        ny = float(tangents[i, 0])
        if _point_in_ring_py(ring, px, py):
            left[i] = _ray_hit_py(ring, px, py, nx, ny, True, max_ray)
            right[i] = _ray_hit_py(ring, px, py, -nx, -ny, True, max_ray)
    return centre, left, right


if HAVE_NUMBA:
    @_njit(nogil=True, cache=True)
    def _resample_nb(points, ts):
        if points.ndim != 2 or points.shape[1] != 2 or ts.ndim != 1:
            return np.empty((0, 2), dtype=np.float64)
        n = points.shape[0]
        m = ts.shape[0]
        if n == 0 or m == 0:
            return np.empty((0, 2), dtype=np.float64)
        out = np.empty((m, 2), dtype=np.float64)
        if n == 1:
            px = points[0, 0]
            py = points[0, 1]
            for j in range(m):
                out[j, 0] = px
                out[j, 1] = py
            return out

        cum = np.empty(n, dtype=np.float64)
        cum[0] = 0.0
        for i in range(1, n):
            dx = points[i, 0] - points[i - 1, 0]
            dy = points[i, 1] - points[i - 1, 1]
            seg = math.sqrt(dx * dx + dy * dy)
            if not (seg >= 0.0) or not math.isfinite(seg):
                seg = 0.0
            cum[i] = cum[i - 1] + seg

        total = cum[n - 1]
        if not (total > 0.0) or not math.isfinite(total):
            px = points[0, 0]
            py = points[0, 1]
            for j in range(m):
                out[j, 0] = px
                out[j, 1] = py
            return out

        for j in range(m):
            tj = ts[j]
            if not (tj >= 0.0):
                tj = 0.0
            elif tj > 1.0:
                tj = 1.0
            s = tj * total
            lo = 0
            hi = n - 1
            while lo + 1 < hi:
                mid = (lo + hi) >> 1
                if cum[mid] <= s:
                    lo = mid
                else:
                    hi = mid
            if lo >= n - 1:
                lo = n - 2
            denom = cum[lo + 1] - cum[lo]
            if denom > 0.0 and math.isfinite(denom):
                frac = (s - cum[lo]) / denom
                if not (frac >= 0.0):
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
            else:
                frac = 0.0
            out[j, 0] = points[lo, 0] + frac * (points[lo + 1, 0] - points[lo, 0])
            out[j, 1] = points[lo, 1] + frac * (points[lo + 1, 1] - points[lo, 1])
        return out

    @_njit(nogil=True, cache=True)
    def _tangents_nb(c):
        if c.ndim != 2 or c.shape[1] != 2:
            return np.empty((0, 2), dtype=np.float64)
        n = c.shape[0]
        out = np.zeros((n, 2), dtype=np.float64)
        if n <= 1:
            return out
        for i in range(n):
            if i == 0:
                tx = c[1, 0] - c[0, 0]
                ty = c[1, 1] - c[0, 1]
            elif i == n - 1:
                tx = c[n - 1, 0] - c[n - 2, 0]
                ty = c[n - 1, 1] - c[n - 2, 1]
            else:
                tx = 0.5 * (c[i + 1, 0] - c[i - 1, 0])
                ty = 0.5 * (c[i + 1, 1] - c[i - 1, 1])
            norm = math.sqrt(tx * tx + ty * ty)
            if math.isfinite(norm) and norm > 0.0:
                out[i, 0] = tx / norm
                out[i, 1] = ty / norm
            elif math.isfinite(tx) and math.isfinite(ty):
                out[i, 0] = tx
                out[i, 1] = ty
        return out

    @_njit(nogil=True, cache=True)
    def _point_in_ring_nb(ring, px, py):
        if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
            return False
        if not (math.isfinite(px) and math.isfinite(py)):
            return False
        n = ring.shape[0]
        inside = False
        for i in range(n):
            j = (i + 1) if (i + 1 < n) else 0
            ax = ring[i, 0]
            ay = ring[i, 1]
            bx = ring[j, 0]
            by = ring[j, 1]
            if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
                continue
            ex = bx - ax
            ey = by - ay
            elen2 = ex * ex + ey * ey
            if elen2 > 0.0:
                rx = px - ax
                ry = py - ay
                cross = abs(rx * ey - ry * ex)
                if cross <= 1e-12 * math.sqrt(elen2):
                    dot = rx * ex + ry * ey
                    if dot >= -1e-12 and dot <= elen2 + 1e-12:
                        return False
            if (ay > py) != (by > py):
                dy = by - ay
                if dy != 0.0:
                    x_int = ax + (py - ay) * (bx - ax) / dy
                    if px < x_int:
                        inside = not inside
        return inside

    @_njit(nogil=True, cache=True)
    def _ray_hit_nb(ring, ox, oy, dx, dy, inside, max_ray):
        if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
            return 0.0
        if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(dx)
                and math.isfinite(dy) and math.isfinite(max_ray) and max_ray > 0.0):
            return 0.0
        n = ring.shape[0]
        found = False
        best = 0.0
        for i in range(n):
            j = (i + 1) if (i + 1 < n) else 0
            ax = ring[i, 0]
            ay = ring[i, 1]
            bx = ring[j, 0]
            by = ring[j, 1]
            if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
                continue
            ex = bx - ax
            ey = by - ay
            denom = dx * ey - dy * ex
            if not math.isfinite(denom) or abs(denom) <= 1e-12:
                continue
            rx = ax - ox
            ry = ay - oy
            u = (rx * dy - ry * dx) / denom
            if not (u >= -1e-12) or not (u <= 1.0 + 1e-12):
                continue
            s = (rx * ey - ry * ex) / denom
            if not math.isfinite(s):
                continue
            if inside:
                if s > 0.0 and s <= max_ray:
                    if (not found) or (s < best):
                        best = s
                        found = True
            else:
                if s < 0.0 and s >= -max_ray:
                    if (not found) or (s > best):
                        best = s
                        found = True
        return best if found else 0.0

    @_njit(nogil=True, cache=True)
    def _encode_outline_nb(ring, median, cos_ts, max_ray):
        k = cos_ts.shape[0]
        if (ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3
                or median.ndim != 2 or median.shape[1] != 2 or median.shape[0] < 2
                or k == 0 or not (max_ray > 0.0) or not math.isfinite(max_ray)):
            return (np.zeros((k, 2), dtype=np.float64),
                    np.zeros(k, dtype=np.float64),
                    np.zeros(k, dtype=np.float64))

        m = median.shape[0]
        for i in range(m):
            if not (math.isfinite(median[i, 0]) and math.isfinite(median[i, 1])):
                return (np.zeros((k, 2), dtype=np.float64),
                        np.zeros(k, dtype=np.float64),
                        np.zeros(k, dtype=np.float64))

        sx = median[0, 0] - median[1, 0]
        sy = median[0, 1] - median[1, 1]
        sn = math.sqrt(sx * sx + sy * sy)
        if sn > 0.0 and math.isfinite(sn):
            sx /= sn
            sy /= sn

        ex = median[m - 1, 0] - median[m - 2, 0]
        ey = median[m - 1, 1] - median[m - 2, 1]
        en = math.sqrt(ex * ex + ey * ey)
        if en > 0.0 and math.isfinite(en):
            ex /= en
            ey /= en

        s_in = _point_in_ring_nb(ring, median[0, 0], median[0, 1])
        s_hit = _ray_hit_nb(ring, median[0, 0], median[0, 1], sx, sy, s_in, max_ray)
        e_in = _point_in_ring_nb(ring, median[m - 1, 0], median[m - 1, 1])
        e_hit = _ray_hit_nb(ring, median[m - 1, 0], median[m - 1, 1], ex, ey, e_in, max_ray)

        ext0_x = median[0, 0] + sx * s_hit
        ext0_y = median[0, 1] + sy * s_hit
        ext1_x = median[m - 1, 0] + ex * e_hit
        ext1_y = median[m - 1, 1] + ey * e_hit

        start_idx = 0
        if (not s_in) and s_hit < 0.0:
            while start_idx < m and not _point_in_ring_nb(ring, median[start_idx, 0], median[start_idx, 1]):
                start_idx += 1

        end_excl = m
        if (not e_in) and e_hit < 0.0:
            while end_excl > start_idx and not _point_in_ring_nb(ring, median[end_excl - 1, 0], median[end_excl - 1, 1]):
                end_excl -= 1

        mid_count = end_excl - start_idx
        if mid_count < 0:
            mid_count = 0
        spine = np.empty((mid_count + 2, 2), dtype=np.float64)
        spine[0, 0] = ext0_x
        spine[0, 1] = ext0_y
        for i in range(mid_count):
            spine[i + 1, 0] = median[start_idx + i, 0]
            spine[i + 1, 1] = median[start_idx + i, 1]
        spine[mid_count + 1, 0] = ext1_x
        spine[mid_count + 1, 1] = ext1_y

        centre = _resample_nb(spine, cos_ts)
        tangents = _tangents_nb(centre)
        left = np.zeros(k, dtype=np.float64)
        right = np.zeros(k, dtype=np.float64)
        for i in range(k):
            px = centre[i, 0]
            py = centre[i, 1]
            nx = -tangents[i, 1]
            ny = tangents[i, 0]
            if _point_in_ring_nb(ring, px, py):
                left[i] = _ray_hit_nb(ring, px, py, nx, ny, True, max_ray)
                right[i] = _ray_hit_nb(ring, px, py, -nx, -ny, True, max_ray)
        return centre, left, right
else:
    _resample_nb = _resample_py
    _tangents_nb = _tangents_py
    _point_in_ring_nb = _point_in_ring_py
    _ray_hit_nb = _ray_hit_py
    _encode_outline_nb = _encode_outline_py


def resample(points, ts):
    """Points at arc-length fractions ``ts`` (0..1) along a polyline."""
    p = np.asarray(points, dtype=np.float64)
    t = np.asarray(ts, dtype=np.float64)
    if p.size == 0 or t.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) points array, got shape {p.shape}")
    if t.ndim != 1:
        raise ValueError(f"Expected 1D ts array, got shape {t.shape}")
    return _resample_nb(np.ascontiguousarray(p), np.ascontiguousarray(t))


def outline_polygon(d, samples_per_segment=8):
    """An SVG outline (font coordinates) as a screen-coordinate polygon."""
    rings = []
    current = []
    for segment in parse_path(d):
        if isinstance(segment, Move):
            if len(current) >= 3:
                rings.append(current)
            current = []
            continue
        for i in range(samples_per_segment):
            z = segment.point(i / samples_per_segment)
            current.append((z.real, 900 - z.imag))
    if len(current) >= 3:
        rings.append(current)
    if not rings:
        return Polygon()
    polys = []
    for ring in rings:
        p = Polygon(ring)
        if not p.is_valid:
            p = make_valid(p)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return Polygon()
    if len(polys) == 1:
        return polys[0]
    polys.sort(key=lambda p: p.area, reverse=True)
    merged = polys[0]
    for p in polys[1:]:
        if merged.contains(p.representative_point()):
            merged = merged.symmetric_difference(p)
        else:
            merged = merged.union(p)
    return merged if merged.is_valid else make_valid(merged)


def _tangents(c):
    arr = np.asarray(c, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) array, got shape {arr.shape}")
    return _tangents_nb(np.ascontiguousarray(arr))


def _hit(poly, origin, direction, inside):
    """Distance from ``origin`` to the outline along ``direction``.

    From inside, the nearest boundary crossing ahead; from outside (a median
    that strays past the outline), the nearest crossing behind, as a negative
    distance.
    """
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    if o.shape != (2,) or d.shape != (2,):
        return 0.0
    if not (np.all(np.isfinite(o)) and np.all(np.isfinite(d))):
        return 0.0
    if getattr(poly, 'geom_type', None) == 'Polygon' and len(poly.interiors) == 0:
        ring = np.ascontiguousarray(np.asarray(poly.exterior.coords, dtype=np.float64))
        return float(_ray_hit_nb(ring, float(o[0]), float(o[1]), float(d[0]), float(d[1]), bool(inside), _RAY))

    ray = LineString([tuple(o - d * _RAY), tuple(o + d * _RAY)])
    hits = ray.intersection(poly.boundary)
    if hits.is_empty:
        return 0.0
    pts = [hits] if hits.geom_type == 'Point' else [g for g in getattr(hits, 'geoms', []) if g.geom_type == 'Point']
    s = [float(np.dot(np.array(p.coords[0]) - o, d)) for p in pts]
    ahead = [v for v in s if v > 0] if inside else [v for v in s if v < 0]
    if not ahead:
        return 0.0
    return min(ahead) if inside else max(ahead)


def encode(d, median_font):
    """(centre[N,2], left[N], right[N]) for one Make Me a Hanzi-style stroke."""
    poly = outline_polygon(d)
    if poly.is_empty:
        return np.zeros((N, 2), dtype=np.float64), np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)
    median = np.array([(x, 900 - y) for x, y in median_font], dtype=np.float64) if len(median_font) else np.empty((0, 2), dtype=np.float64)
    arc_len = float(np.linalg.norm(np.diff(median, axis=0), axis=1).sum()) if len(median) > 1 else 0.0
    if len(median) <= 1 or not np.all(np.isfinite(median)) or arc_len <= 1e-6:
        c = poly.centroid
        median = np.array([[c.x - 1, c.y], [c.x + 1, c.y]], dtype=np.float64)

    cos_ts = cosine_spacing()
    if poly.geom_type == 'Polygon' and len(poly.interiors) == 0:
        ring = np.ascontiguousarray(np.asarray(poly.exterior.coords, dtype=np.float64))
        return _encode_outline_nb(ring, np.ascontiguousarray(median), np.ascontiguousarray(cos_ts), _RAY)

    # Fallback for MultiPolygon / polygons with holes.
    start_dir = median[0] - median[1]
    end_dir = median[-1] - median[-2]
    start_dir /= np.linalg.norm(start_dir) or 1
    end_dir /= np.linalg.norm(end_dir) or 1
    s_in = poly.contains(Point(median[0]))
    s_hit = _hit(poly, median[0], start_dir, s_in)
    e_in = poly.contains(Point(median[-1]))
    e_hit = _hit(poly, median[-1], end_dir, e_in)
    ext0 = median[0] + start_dir * s_hit
    ext1 = median[-1] + end_dir * e_hit
    start_idx = 0
    if (not s_in) and s_hit < 0.0:
        while start_idx < len(median) and not poly.contains(Point(median[start_idx])):
            start_idx += 1
    end_excl = len(median)
    if (not e_in) and e_hit < 0.0:
        while end_excl > start_idx and not poly.contains(Point(median[end_excl - 1])):
            end_excl -= 1
    if end_excl > start_idx:
        spine = np.vstack([ext0, median[start_idx:end_excl], ext1])
    else:
        spine = np.vstack([ext0, ext1])
    centre = resample(spine, cos_ts)
    tangents = _tangents(centre)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    left, right = [], []
    for p, n in zip(centre, normals):
        inside = poly.contains(Point(p))
        if inside:
            left.append(_hit(poly, p, n, True))
            right.append(_hit(poly, p, -n, True))
        else:
            left.append(0.0)
            right.append(0.0)
    return centre, np.array(left), np.array(right)


def decode_polygon(centre, left, right):
    """Outline polygon (screen coordinates) from the representation."""
    centre = np.asarray(centre, dtype=float)
    tangents = _tangents(centre)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    lw = np.clip(np.asarray(left), 0, None)[:, None]
    rw = np.clip(np.asarray(right), 0, None)[:, None]
    return np.vstack([centre + normals * lw, (centre - normals * rw)[::-1]])


def to_font(points):
    return [(float(x), float(900 - y)) for x, y in points]


def outline_path(centre, left, right):
    """Smoothed SVG outline in font coordinates, Make Me a Hanzi style.

    Quadratic curves through the midpoints of consecutive polygon vertices
    give a smooth outline without overshooting the sampled widths.
    """
    poly = to_font(decode_polygon(centre, left, right))
    n = len(poly)
    mid = [((poly[i][0] + poly[(i + 1) % n][0]) / 2, (poly[i][1] + poly[(i + 1) % n][1]) / 2) for i in range(n)]
    d = f'M {mid[-1][0]:.0f} {mid[-1][1]:.0f}'
    for i in range(n):
        d += f' Q {poly[i][0]:.0f} {poly[i][1]:.0f} {mid[i][0]:.0f} {mid[i][1]:.0f}'
    return d + ' Z'


def raster(polygons, size=256, frame=(-62.0, -124.0, 1148.0)):
    """Filled mask of screen-coordinate polygons (arrays or shapely)."""
    from PIL import Image, ImageDraw
    x0, y0, span = frame
    image = Image.new('1', (size, size), 0)
    draw = ImageDraw.Draw(image)
    for poly in polygons:
        geoms = getattr(poly, 'geoms', None)
        rings = ([np.asarray(g.exterior.coords) for g in geoms if g.geom_type == 'Polygon'] if geoms is not None
                 else [np.asarray(poly.exterior.coords)] if hasattr(poly, 'exterior') else [np.asarray(poly)])
        for ring in rings:
            if len(ring) >= 3:
                draw.polygon([((x - x0) / span * size, (y - y0) / span * size) for x, y in ring], fill=1)
    return np.asarray(image, dtype=bool)


def glyph_iou(polygons_a, polygons_b):
    """Raster IoU of two whole glyphs; robust to self-intersecting outlines."""
    a, b = raster(polygons_a), raster(polygons_b)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
