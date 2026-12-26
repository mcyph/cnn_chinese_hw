"""Synthetic Tomoe-style inputs from outline medians.

Real Tomoe input differs from an outline font's medians in measurable ways
(training pairs, per-axis-normalised glyph box; see the README):

- every glyph is stretched to fill the box on both axes;
- strokes are sparse polylines, mostly 2-4 vertices (medians have 4-9);
- each stroke is shifted as a whole (median 0.020 of the box), wobbles
  within itself (median 0.011) and runs a little longer at its ends
  (endpoint gap median 0.030).

``tomoe_like`` reproduces those so every outline glyph, not only the ~7,700
with a matching Tomoe entry, can train the model. The parameters below are set
from those measurements; ``python -m cnn_chinese_hw.stroke_model.synthetic``
re-measures the generator against the real pairs.
"""
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

try:
    from numba import njit as _njit
    HAVE_NUMBA = True
except ImportError:
    _njit = None
    HAVE_NUMBA = False

from cnn_chinese_hw.get_package_dir import get_package_dir
from cnn_chinese_hw.parse_data.animcjk_data import HANT_PATH, JA_PATH
from cnn_chinese_hw.parse_data.iter_makemeahanzi_data import DEFAULT_PATH as MMH_PATH
from . import dataset as D
from . import representation as R

CACHE = Path(f'{get_package_dir()}/data/stroke_model/synthetic.npz')
SHIFT_SIGMA = 0.011       # per-stroke drift (extension and simplification add the rest of the measured 0.020)
WOBBLE_SIGMA = 0.009      # per-vertex noise; median 0.011
EXTEND = (0.0, 0.04)      # extra length at each end, fraction of the box
SIMPLIFY = (0.02, 0.06)   # Douglas-Peucker tolerance, fraction of the box


def _rdp_py(points, tolerance):
    """Exact pure-Python/NumPy iterative Ramer-Douglas-Peucker fallback."""
    if points.ndim != 2 or points.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float64)
    n = points.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    if n < 3:
        return points.copy()
    tol = float(tolerance)
    if not (tol >= 0.0) or math.isinf(tol):
        return points.copy()

    keep = np.zeros(n, dtype=np.bool_)
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        ax, ay = float(points[lo, 0]), float(points[lo, 1])
        bx, by = float(points[hi, 0]), float(points[hi, 1])
        abx = bx - ax
        aby = by - ay
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
            for idx in range(lo + 1, hi):
                keep[idx] = True
            continue
        norm = math.sqrt(abx * abx + aby * aby)
        max_d = -1.0
        best_idx = -1
        for idx in range(lo + 1, hi):
            px, py = float(points[idx, 0]), float(points[idx, 1])
            if not (math.isfinite(px) and math.isfinite(py)):
                keep[idx] = True
                continue
            rx = px - ax
            ry = py - ay
            if norm > 0.0:
                d = abs(abx * ry - aby * rx) / norm
            else:
                d = math.sqrt(rx * rx + ry * ry)
            if math.isfinite(d) and d > max_d:
                max_d = d
                best_idx = idx
        if best_idx > lo and best_idx < hi and max_d > tol:
            keep[best_idx] = True
            stack.append((lo, best_idx))
            stack.append((best_idx, hi))

    return points[keep].copy()


def _normalize_and_extend_py(s, lo_x, lo_y, span_x, span_y, ext0, ext1):
    """Exact pure-Python/NumPy fallback for stroke normalization and tip extension."""
    if s.ndim != 2 or s.shape[1] != 2 or s.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    if not (span_x >= 1e-6) or not math.isfinite(span_x):
        span_x = 1.0
    if not (span_y >= 1e-6) or not math.isfinite(span_y):
        span_y = 1.0
    if not math.isfinite(lo_x):
        lo_x = 0.0
    if not math.isfinite(lo_y):
        lo_y = 0.0
    if not math.isfinite(ext0):
        ext0 = 0.0
    if not math.isfinite(ext1):
        ext1 = 0.0

    n = s.shape[0]
    m = 2 if n == 1 else n
    out = np.empty((m, 2), dtype=np.float64)
    for i in range(n):
        out[i, 0] = (float(s[i, 0]) - lo_x) / span_x
        out[i, 1] = (float(s[i, 1]) - lo_y) / span_y
    if n == 1:
        out[1, 0] = out[0, 0] + 1e-3
        out[1, 1] = out[0, 1] + 1e-3

    # Start tip extension (end=0, inward=1).
    vx = out[0, 0] - out[1, 0]
    vy = out[0, 1] - out[1, 1]
    vn = math.sqrt(vx * vx + vy * vy)
    if math.isfinite(vn) and vn > 1e-6:
        out[0, 0] += vx / vn * ext0
        out[0, 1] += vy / vn * ext0

    # End tip extension (end=m-1, inward=m-2).
    vx = out[m - 1, 0] - out[m - 2, 0]
    vy = out[m - 1, 1] - out[m - 2, 1]
    vn = math.sqrt(vx * vx + vy * vy)
    if math.isfinite(vn) and vn > 1e-6:
        out[m - 1, 0] += vx / vn * ext1
        out[m - 1, 1] += vy / vn * ext1
    return out


if HAVE_NUMBA:
    @_njit(nogil=True, cache=True)
    def _rdp_nb(points, tolerance):
        if points.ndim != 2 or points.shape[1] != 2:
            return np.empty((0, 2), dtype=np.float64)
        n = points.shape[0]
        if n == 0:
            return np.empty((0, 2), dtype=np.float64)
        if n < 3:
            out = np.empty((n, 2), dtype=np.float64)
            for i in range(n):
                out[i, 0] = points[i, 0]
                out[i, 1] = points[i, 1]
            return out
        if not (tolerance >= 0.0) or math.isinf(tolerance):
            out = np.empty((n, 2), dtype=np.float64)
            for i in range(n):
                out[i, 0] = points[i, 0]
                out[i, 1] = points[i, 1]
            return out

        keep = np.zeros(n, dtype=np.bool_)
        keep[0] = True
        keep[n - 1] = True
        max_stack = 2 * n + 4
        st_lo = np.empty(max_stack, dtype=np.int64)
        st_hi = np.empty(max_stack, dtype=np.int64)
        sp = 0
        st_lo[sp] = 0
        st_hi[sp] = n - 1
        sp += 1

        while sp > 0:
            sp -= 1
            lo = st_lo[sp]
            hi = st_hi[sp]
            if lo < 0 or hi >= n or hi - lo <= 1:
                continue
            ax = points[lo, 0]
            ay = points[lo, 1]
            bx = points[hi, 0]
            by = points[hi, 1]
            if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(bx) and math.isfinite(by)):
                for idx in range(lo + 1, hi):
                    keep[idx] = True
                continue
            abx = bx - ax
            aby = by - ay
            norm = math.sqrt(abx * abx + aby * aby)
            max_d = -1.0
            best_idx = -1
            for idx in range(lo + 1, hi):
                px = points[idx, 0]
                py = points[idx, 1]
                if not (math.isfinite(px) and math.isfinite(py)):
                    keep[idx] = True
                    continue
                rx = px - ax
                ry = py - ay
                if norm > 0.0:
                    d = abs(abx * ry - aby * rx) / norm
                else:
                    d = math.sqrt(rx * rx + ry * ry)
                if math.isfinite(d) and d > max_d:
                    max_d = d
                    best_idx = idx
            if best_idx > lo and best_idx < hi and max_d > tolerance:
                keep[best_idx] = True
                if sp + 2 <= max_stack:
                    st_lo[sp] = lo
                    st_hi[sp] = best_idx
                    sp += 1
                    st_lo[sp] = best_idx
                    st_hi[sp] = hi
                    sp += 1

        count = 0
        for i in range(n):
            if keep[i]:
                count += 1
        out = np.empty((count, 2), dtype=np.float64)
        j = 0
        for i in range(n):
            if keep[i]:
                out[j, 0] = points[i, 0]
                out[j, 1] = points[i, 1]
                j += 1
        return out

    @_njit(nogil=True, cache=True)
    def _normalize_and_extend_nb(s, lo_x, lo_y, span_x, span_y, ext0, ext1):
        if s.ndim != 2 or s.shape[1] != 2 or s.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        if not (span_x >= 1e-6) or not math.isfinite(span_x):
            span_x = 1.0
        if not (span_y >= 1e-6) or not math.isfinite(span_y):
            span_y = 1.0
        if not math.isfinite(lo_x):
            lo_x = 0.0
        if not math.isfinite(lo_y):
            lo_y = 0.0
        if not math.isfinite(ext0):
            ext0 = 0.0
        if not math.isfinite(ext1):
            ext1 = 0.0

        n = s.shape[0]
        m = 2 if n == 1 else n
        out = np.empty((m, 2), dtype=np.float64)
        for i in range(n):
            out[i, 0] = (s[i, 0] - lo_x) / span_x
            out[i, 1] = (s[i, 1] - lo_y) / span_y
        if n == 1:
            out[1, 0] = out[0, 0] + 1e-3
            out[1, 1] = out[0, 1] + 1e-3

        vx = out[0, 0] - out[1, 0]
        vy = out[0, 1] - out[1, 1]
        vn = math.sqrt(vx * vx + vy * vy)
        if math.isfinite(vn) and vn > 1e-6:
            out[0, 0] += vx / vn * ext0
            out[0, 1] += vy / vn * ext0

        vx = out[m - 1, 0] - out[m - 2, 0]
        vy = out[m - 1, 1] - out[m - 2, 1]
        vn = math.sqrt(vx * vx + vy * vy)
        if math.isfinite(vn) and vn > 1e-6:
            out[m - 1, 0] += vx / vn * ext1
            out[m - 1, 1] += vy / vn * ext1
        return out
else:
    _rdp_nb = _rdp_py
    _normalize_and_extend_nb = _normalize_and_extend_py


def _rdp(points, tolerance):
    """Ramer-Douglas-Peucker simplification, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) array, got shape {pts.shape}")
    if len(pts) < 3:
        return pts.copy()
    return _rdp_nb(np.ascontiguousarray(pts), float(tolerance))


def tomoe_like(medians_screen, rng):
    """Tomoe-frame strokes (0..1000, y down) from screen-coordinate medians."""
    strokes = []
    for m in medians_screen:
        arr = np.asarray(m, dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected (N, 2) median stroke, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Median stroke contains non-finite coordinates")
        strokes.append(arr)
    if not strokes:
        return []

    pts = np.concatenate(strokes)
    lo, hi = pts.min(0), pts.max(0)
    dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    deg_x = dx < 1e-6
    deg_y = dy < 1e-6
    span_x = 1.0 if deg_x else dx
    span_y = 1.0 if deg_y else dy
    lo_x, lo_y = float(lo[0]), float(lo[1])

    out = []
    for s in strokes:
        ext0 = float(rng.uniform(*EXTEND))
        ext1 = float(rng.uniform(*EXTEND))
        s = _normalize_and_extend_nb(np.ascontiguousarray(s), lo_x, lo_y, span_x, span_y, ext0, ext1)
        s = _rdp_nb(np.ascontiguousarray(s), float(rng.uniform(*SIMPLIFY)))
        s = s + rng.normal(0, SHIFT_SIGMA, 2) + rng.normal(0, WOBBLE_SIGMA, s.shape)
        out.append(s)

    # Tomoe fills its box exactly on both axes; keep originally degenerate
    # axes clamped at span=1.0 so wobble noise is never amplified into 0..1000.
    pts = np.concatenate(out)
    lo, hi = pts.min(0), pts.max(0)
    span = np.where(hi - lo < 1e-6, 1.0, hi - lo)
    if deg_x:
        span[0] = 1.0
    if deg_y:
        span[1] = 1.0
    return [(s - lo) / span * 1000.0 for s in out]


def _encode(job):
    char, source, rec = job
    try:
        enc = [R.encode(d, m) for d, m in zip(rec['strokes'], rec['medians'])]
    except Exception:
        return None
    medians = [np.array([(x, 900 - y) for x, y in m], dtype=np.float32) for m in rec['medians']]
    return (char, source, medians,
            np.stack([e[0] for e in enc]).astype(np.float32) / 1024,
            np.stack([e[1] for e in enc]).astype(np.float32) / 1024,
            np.stack([e[2] for e in enc]).astype(np.float32) / 1024)


def build(workers=12, cache=CACHE):
    """Encode every train-split outline glyph (all three sources) with its medians."""
    jobs = []
    for path in (MMH_PATH, JA_PATH, HANT_PATH):
        if not Path(path).is_file():
            continue
        for line in open(path, encoding='utf-8'):
            rec = json.loads(line)
            char = rec.get('character')
            if (isinstance(char, str) and len(char) == 1 and D.split_of(char) == 'train'
                    and rec.get('medians') and len(rec['medians']) == len(rec.get('strokes', []))
                    and len(rec['medians']) <= D.MAX_STROKES):
                jobs.append((char, Path(path).name, rec))
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(_encode, jobs, chunksize=64) if r]
    stroke_counts = np.array([len(r[2]) for r in rows])
    medians = [m for r in rows for m in r[2]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache, chars=np.array([r[0] for r in rows]), sources=np.array([r[1] for r in rows]),
        counts=stroke_counts, median_lengths=np.array([len(m) for m in medians]),
        medians=np.concatenate(medians), centre=np.concatenate([r[3] for r in rows]),
        left=np.concatenate([r[4] for r in rows]), right=np.concatenate([r[5] for r in rows]))
    return len(jobs), len(rows)


def load(cache=CACHE):
    with np.load(cache) as archive:
        z = {key: archive[key] for key in archive.files}
    offsets = np.concatenate([[0], np.cumsum(z['counts'])])
    m_offsets = np.concatenate([[0], np.cumsum(z['median_lengths'])])
    glyphs = []
    for i, ch in enumerate(z['chars']):
        a, b = offsets[i], offsets[i + 1]
        glyphs.append({'char': str(ch), 'source': str(z['sources'][i]),
                       'medians': [z['medians'][m_offsets[k]:m_offsets[k + 1]] for k in range(a, b)],
                       'centre': z['centre'][a:b], 'left': z['left'][a:b], 'right': z['right'][a:b]})
    return glyphs


def sample(glyph, rng):
    """One fresh training example (same dict shape as ``dataset.load``)."""
    strokes = tomoe_like(glyph['medians'], rng)
    return {'inputs': np.stack([D.tomoe_input(s) for s in strokes]).astype(np.float32),
            'centre': glyph['centre'], 'left': glyph['left'], 'right': glyph['right']}


def measure(pairs, sources, rng, limit=3000):
    """Generator statistics on the real pairs' own medians, next to real Tomoe's."""
    real, synth = {'vertices': [], 'shift': [], 'wobble': [], 'endgap': []}, None
    synth = {k: [] for k in real}

    def stats(strokes, medians, into):
        a, b = D._per_axis(strokes), D._per_axis(medians)
        ts = np.linspace(0, 1, 16)
        for x, y in zip(a, b):
            d = R.resample(x, ts) - R.resample(y, ts)
            into['vertices'].append(len(x))
            into['shift'].append(np.linalg.norm(d.mean(0)))
            into['wobble'].append(np.linalg.norm(d - d.mean(0), axis=1).mean())
            into['endgap'].append((np.linalg.norm(x[0] - y[0]) + np.linalg.norm(x[-1] - y[-1])) / 2)

    for char, locale, target, tomoe in pairs[:limit]:
        rec = sources[target][char]
        medians = [np.array([(x, 900 - y) for x, y in m], float) for m in rec['medians']]
        stats([np.asarray(t, float) for t in tomoe], medians, real)
        stats(tomoe_like(medians, rng), medians, synth)
    q = lambda v: np.percentile(v, [25, 50, 75, 90]).round(3).tolist()  # noqa: E731
    for k in real:
        print(f'{k:9s} real {q(real[k])}   synthetic {q(synth[k])}')


if __name__ == '__main__':
    import sys
    import time
    from cnn_chinese_hw.parse_data.StrokeData import StrokeData

    if '--measure' in sys.argv:
        sd = StrokeData()
        D._init()
        by_name = {Path(p).name: D._SOURCES[p] for paths in D._TARGETS.values() for p in paths}
        pairs = [(g['char'], g['locale'], g['target'],
                  [s[4] for s in sd.D[g['locale']][1][ord(g['char'])]])
                 for g in D.load() if g['split'] == 'train']
        measure(pairs, by_name, np.random.default_rng(0))
    else:
        t = time.time()
        total, kept = build()
        print(f'{kept}/{total} train-split outline glyphs encoded in {time.time() - t:.0f}s -> {CACHE}')
