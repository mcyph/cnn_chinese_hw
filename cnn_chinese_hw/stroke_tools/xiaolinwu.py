"""
This file uses functions from the following file for antialised lines using
the "Xiaolin Wu" algorithm:
https://github.com/rcarmo/pngcanvas/blob/master/pngcanvas.py
Modified by Dave Morrissey to only use a single channel.

File under the MIT License (MIT)

Copyright (c) 2013 Rui Carmo

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import math
import numpy as np

try:
    from numba import njit as _njit

    HAVE_NUMBA = True
except Exception:  # noqa: BLE001 - optional accelerator (omitted in ci-backend)
    _njit = None
    HAVE_NUMBA = False


def _point_py(array, x, y, alpha=255, opacity=1.0, binary=False):
    h, w = array.shape[0], array.shape[1]
    if x < 0 or y < 0 or x >= w or y >= h:
        return
    if binary:
        array[y, x] = 255
        return
    cur = float(array[y, x])
    val = min(cur + float(alpha), 255.0) * float(opacity)
    if val > cur:
        array[y, x] = val


def _clip_segment_py(x0, y0, x1, y1, xmax, ymax):
    dx = x1 - x0
    dy = y1 - y0
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return False, 0.0, 0.0, 0.0, 0.0
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, x0), (dx, xmax - x0), (-dy, y0), (dy, ymax - y0)):
        if p == 0.0:
            if q < 0.0:
                return False, 0.0, 0.0, 0.0, 0.0
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False, 0.0, 0.0, 0.0, 0.0
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False, 0.0, 0.0, 0.0, 0.0
                if r < t1:
                    t1 = r
    cx0 = min(max(x0 + t0 * dx, 0.0), xmax)
    cy0 = min(max(y0 + t0 * dy, 0.0), ymax)
    cx1 = min(max(x0 + t1 * dx, 0.0), xmax)
    cy1 = min(max(y0 + t1 * dy, 0.0), ymax)
    return True, cx0, cy0, cx1, cy1


def _line_py(array, x0, y0, x1, y1, opacity=1.0, binary=False):
    h, w = array.shape[0], array.shape[1]
    if w <= 0 or h <= 0:
        return
    x0_f, y0_f, x1_f, y1_f = float(x0), float(y0), float(x1), float(y1)
    if not (math.isfinite(x0_f) and math.isfinite(y0_f) and math.isfinite(x1_f) and math.isfinite(y1_f)):
        return
    ok, x0_f, y0_f, x1_f, y1_f = _clip_segment_py(x0_f, y0_f, x1_f, y1_f, float(w - 1), float(h - 1))
    if not ok or not (math.isfinite(x0_f) and math.isfinite(y0_f) and math.isfinite(x1_f) and math.isfinite(y1_f)):
        return
    x0, y0, x1, y1 = int(x0_f), int(y0_f), int(x1_f), int(y1_f)
    if y0 > y1:
        y0, y1, x0, x1 = y1, y0, x1, x0
    dx = x1 - x0
    if dx < 0:
        sx = -1
    else:
        sx = 1
    dx *= sx
    dy = y1 - y0

    # 'easy' cases
    if dy == 0:
        for x in range(x0, x1, sx):
            _point_py(array, x, y0, 255, opacity, binary)
        return
    if dx == 0:
        for y in range(y0, y1):
            _point_py(array, x0, y, 255, opacity, binary)
        _point_py(array, x1, y1, 255, 1.0, binary)
        return
    if dx == dy:
        for x in range(x0, x1, sx):
            _point_py(array, x, y0, 255, opacity, binary)
            y0 += 1
        return

    # main loop
    _point_py(array, x0, y0, 255, opacity, binary)
    e_acc = 0
    if dy > dx:  # vertical displacement
        e = (dx << 16) // dy
        for _ in range(y0, y1 - 1):
            e_acc_temp, e_acc = e_acc, (e_acc + e) & 0xFFFF
            if e_acc <= e_acc_temp:
                x0 += sx
            w = 0xFF - (e_acc >> 8)
            _point_py(array, x0, y0, w, opacity, binary)
            y0 += 1
            _point_py(array, x0 + sx, y0, 0xFF - w, opacity, binary)
        _point_py(array, x1, y1, 255, opacity, binary)
        return

    # horizontal displacement
    e = (dy << 16) // dx
    for _ in range(x0, x1 - sx, sx):
        e_acc_temp, e_acc = e_acc, (e_acc + e) & 0xFFFF
        if e_acc <= e_acc_temp:
            y0 += 1
        w = 0xFF - (e_acc >> 8)
        _point_py(array, x0, y0, w, opacity, binary)
        x0 += sx
        _point_py(array, x0, y0 + 1, 0xFF - w, opacity, binary)
    _point_py(array, x1, y1, 255, opacity, binary)


def _fading_line_py(array, x0, y0, x1, y1, binary=False):
    x0_f, y0_f, x1_f, y1_f = float(x0), float(y0), float(x1), float(y1)
    if not (math.isfinite(x0_f) and math.isfinite(y0_f) and math.isfinite(x1_f) and math.isfinite(y1_f)):
        return
    one_third_x = (x1_f - x0_f) / 3.0
    one_third_y = (y1_f - y0_f) / 3.0
    two_thirds_x = one_third_x * 2.0
    two_thirds_y = one_third_y * 2.0
    if not (
        math.isfinite(one_third_x) and math.isfinite(one_third_y)
        and math.isfinite(two_thirds_x) and math.isfinite(two_thirds_y)
    ):
        return

    _line_py(array, x0_f, y0_f, x0_f + one_third_x, y0_f + one_third_y, 1.0, binary)
    _line_py(array, x0_f + one_third_x, y0_f + one_third_y, x0_f + two_thirds_x, y0_f + two_thirds_y, 0.6, binary)
    _line_py(array, x0_f + two_thirds_x, y0_f + two_thirds_y, x1_f, y1_f, 0.2, binary)


if HAVE_NUMBA:
    @_njit(nogil=True, cache=True)
    def _point_nb(array, x, y, alpha, opacity, binary):
        h = array.shape[0]
        w = array.shape[1]
        if x < 0 or y < 0 or x >= w or y >= h:
            return
        if binary:
            array[y, x] = 255
            return
        cur = float(array[y, x])
        nxt = cur + float(alpha)
        if nxt > 255.0:
            nxt = 255.0
        val = nxt * opacity
        if val > cur:
            array[y, x] = val

    @_njit(nogil=True, cache=True)
    def _clip_segment_nb(x0, y0, x1, y1, xmax, ymax):
        dx = x1 - x0
        dy = y1 - y0
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return False, 0.0, 0.0, 0.0, 0.0
        t0 = 0.0
        t1 = 1.0
        for edge in range(4):
            if edge == 0:
                p, q = -dx, x0
            elif edge == 1:
                p, q = dx, xmax - x0
            elif edge == 2:
                p, q = -dy, y0
            else:
                p, q = dy, ymax - y0
            if p == 0.0:
                if q < 0.0:
                    return False, 0.0, 0.0, 0.0, 0.0
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return False, 0.0, 0.0, 0.0, 0.0
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return False, 0.0, 0.0, 0.0, 0.0
                    if r < t1:
                        t1 = r
        cx0 = x0 + t0 * dx
        cy0 = y0 + t0 * dy
        cx1 = x0 + t1 * dx
        cy1 = y0 + t1 * dy
        if cx0 < 0.0:
            cx0 = 0.0
        elif cx0 > xmax:
            cx0 = xmax
        if cy0 < 0.0:
            cy0 = 0.0
        elif cy0 > ymax:
            cy0 = ymax
        if cx1 < 0.0:
            cx1 = 0.0
        elif cx1 > xmax:
            cx1 = xmax
        if cy1 < 0.0:
            cy1 = 0.0
        elif cy1 > ymax:
            cy1 = ymax
        return True, cx0, cy0, cx1, cy1

    @_njit(nogil=True, cache=True)
    def _line_nb(array, x0_f, y0_f, x1_f, y1_f, opacity, binary):
        h = array.shape[0]
        w = array.shape[1]
        if w <= 0 or h <= 0:
            return
        if not (math.isfinite(x0_f) and math.isfinite(y0_f) and math.isfinite(x1_f) and math.isfinite(y1_f)):
            return
        ok, cx0, cy0, cx1, cy1 = _clip_segment_nb(x0_f, y0_f, x1_f, y1_f, float(w - 1), float(h - 1))
        if not ok or not (math.isfinite(cx0) and math.isfinite(cy0) and math.isfinite(cx1) and math.isfinite(cy1)):
            return
        x0 = np.int64(cx0)
        y0 = np.int64(cy0)
        x1 = np.int64(cx1)
        y1 = np.int64(cy1)
        if y0 > y1:
            y0, y1, x0, x1 = y1, y0, x1, x0
        dx = x1 - x0
        if dx < 0:
            sx = -1
        else:
            sx = 1
        dx *= sx
        dy = y1 - y0

        if dy == 0:
            for x in range(x0, x1, sx):
                _point_nb(array, x, y0, 255, opacity, binary)
            return
        if dx == 0:
            for y in range(y0, y1):
                _point_nb(array, x0, y, 255, opacity, binary)
            _point_nb(array, x1, y1, 255, 1.0, binary)
            return
        if dx == dy:
            for x in range(x0, x1, sx):
                _point_nb(array, x, y0, 255, opacity, binary)
                y0 += 1
            return

        _point_nb(array, x0, y0, 255, opacity, binary)
        e_acc = 0
        if dy > dx:
            e = (dx << 16) // dy
            for _ in range(y0, y1 - 1):
                e_acc_temp = e_acc
                e_acc = (e_acc + e) & 0xFFFF
                if e_acc <= e_acc_temp:
                    x0 += sx
                w = 0xFF - (e_acc >> 8)
                _point_nb(array, x0, y0, w, opacity, binary)
                y0 += 1
                _point_nb(array, x0 + sx, y0, 0xFF - w, opacity, binary)
            _point_nb(array, x1, y1, 255, opacity, binary)
            return

        e = (dy << 16) // dx
        for _ in range(x0, x1 - sx, sx):
            e_acc_temp = e_acc
            e_acc = (e_acc + e) & 0xFFFF
            if e_acc <= e_acc_temp:
                y0 += 1
            w = 0xFF - (e_acc >> 8)
            _point_nb(array, x0, y0, w, opacity, binary)
            x0 += sx
            _point_nb(array, x0, y0 + 1, 0xFF - w, opacity, binary)
        _point_nb(array, x1, y1, 255, opacity, binary)

    @_njit(nogil=True, cache=True)
    def _fading_line_nb(array, x0, y0, x1, y1, binary):
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            return
        one_third_x = (x1 - x0) / 3.0
        one_third_y = (y1 - y0) / 3.0
        two_thirds_x = one_third_x * 2.0
        two_thirds_y = one_third_y * 2.0
        if not (
            math.isfinite(one_third_x) and math.isfinite(one_third_y)
            and math.isfinite(two_thirds_x) and math.isfinite(two_thirds_y)
        ):
            return

        _line_nb(array, x0, y0, x0 + one_third_x, y0 + one_third_y, 1.0, binary)
        _line_nb(array, x0 + one_third_x, y0 + one_third_y, x0 + two_thirds_x, y0 + two_thirds_y, 0.6, binary)
        _line_nb(array, x0 + two_thirds_x, y0 + two_thirds_y, x1, y1, 0.2, binary)

    @_njit(nogil=True, cache=True)
    def _draw_strokes_csr_nb(array, xs, ys, stroke_ptr, reverse_direction, fade, binary, clamp_zero):
        n_strokes = stroke_ptr.shape[0] - 1
        for s in range(n_strokes):
            start = stroke_ptr[s]
            end = stroke_ptr[s + 1]
            count = end - start
            if count < 2:
                continue
            for i in range(1, count):
                ax = xs[start + i - 1]
                ay = ys[start + i - 1]
                bx = xs[start + i]
                by = ys[start + i]
                if clamp_zero:
                    if ax < 0.0:
                        ax = 0.0
                    if ay < 0.0:
                        ay = 0.0
                    if bx < 0.0:
                        bx = 0.0
                    if by < 0.0:
                        by = 0.0
                if reverse_direction:
                    x1, y1, x2, y2 = bx, by, ax, ay
                else:
                    x1, y1, x2, y2 = ax, ay, bx, by
                if fade:
                    if count == 2:
                        _fading_line_nb(array, x1, y1, x2, y2, binary)
                    else:
                        if reverse_direction:
                            pc = 1.0 - ((i - 1) / (count - 2))
                        else:
                            pc = (i - 1) / (count - 2)
                        _line_nb(array, x1, y1, x2, y2, 0.2 + (1.0 - pc) * 0.8, binary)
                else:
                    _line_nb(array, x1, y1, x2, y2, 1.0, binary)
else:
    _point_nb = None
    _line_nb = None
    _fading_line_nb = None
    _draw_strokes_csr_nb = None


def _pack_strokes_csr(strokes_list):
    n_strokes = len(strokes_list)
    ptr = np.empty(n_strokes + 1, dtype=np.int64)
    ptr[0] = 0
    total = 0
    for s in strokes_list:
        total += len(s)
    xs = np.empty(total, dtype=np.float64)
    ys = np.empty(total, dtype=np.float64)
    pos = 0
    for idx, stroke in enumerate(strokes_list):
        for pt in stroke:
            xs[pos] = pt[0]
            ys[pos] = pt[1]
            pos += 1
        ptr[idx + 1] = pos
    return xs, ys, ptr


def point(array, x, y, alpha=255, opacity=1.0):
    """
    Set a pixel
    """
    _point_py(array, x, y, alpha, opacity, False)


def fading_line(array, x0, y0, x1, y1):
    """
    Draw a line which fades out
    """
    if _fading_line_nb is not None and isinstance(array, np.ndarray) and array.ndim == 2:
        _fading_line_nb(array, float(x0), float(y0), float(x1), float(y1), False)
        return
    _fading_line_py(array, x0, y0, x1, y1, False)


def line(array, x0, y0, x1, y1, opacity=1.0):
    """
    Draw a line using Xiaolin Wu's antialiasing technique
    """
    if _line_nb is not None and isinstance(array, np.ndarray) and array.ndim == 2:
        _line_nb(array, float(x0), float(y0), float(x1), float(y1), float(opacity), False)
        return
    _line_py(array, x0, y0, x1, y1, opacity, False)


def draw_strokes_xiaolinwu(
    array,
    strokes_list,
    reverse_direction=False,
    fade=True,
    binary=False,
    clamp_zero=False,
):
    """Draw a batch of strokes using Xiaolin Wu's algorithm (CSR Numba kernel
    when available, pure-Python fallback otherwise)."""
    if not strokes_list:
        return
    if _draw_strokes_csr_nb is not None and isinstance(array, np.ndarray) and array.ndim == 2:
        xs, ys, ptr = _pack_strokes_csr(strokes_list)
        _draw_strokes_csr_nb(
            array, xs, ys, ptr,
            bool(reverse_direction), bool(fade), bool(binary), bool(clamp_zero),
        )
        return
    for stroke_list in strokes_list:
        count = len(stroke_list)
        if count < 2:
            continue
        last_stroke = stroke_list[0]
        if clamp_zero:
            last_stroke = (max(0, last_stroke[0]), max(0, last_stroke[1]))
        for i in range(1, count):
            stroke = stroke_list[i]
            if clamp_zero:
                stroke = (max(0, stroke[0]), max(0, stroke[1]))
            if reverse_direction:
                x1, y1, x2, y2 = stroke[0], stroke[1], last_stroke[0], last_stroke[1]
            else:
                x1, y1, x2, y2 = last_stroke[0], last_stroke[1], stroke[0], stroke[1]
            if fade:
                if count == 2:
                    _fading_line_py(array, x1, y1, x2, y2, binary)
                else:
                    if reverse_direction:
                        pc = 1.0 - ((i - 1) / (count - 2))
                    else:
                        pc = (i - 1) / (count - 2)
                    _line_py(array, x1, y1, x2, y2, 0.2 + (1.0 - pc) * 0.8, binary)
            else:
                _line_py(array, x1, y1, x2, y2, 1.0, binary)
            last_stroke = stroke
