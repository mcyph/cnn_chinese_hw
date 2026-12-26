import numpy as np

from cnn_chinese_hw.stroke_tools.brensenham_line import (
    HAVE_NUMBA,
    _bresenham_csr_nb,
    brensenham_line,
)
from cnn_chinese_hw.stroke_tools.xiaolinwu import draw_strokes_xiaolinwu

if HAVE_NUMBA:
    from numba import njit as _njit

    @_njit(nogil=True, cache=True)
    def _draw_faded_bresenham_csr_nb(a, xs, ys, stroke_ptr):
        h = a.shape[0]
        w = a.shape[1]
        c = a.shape[2]
        if c < 3 or h <= 0 or w <= 0:
            return
        out_x, out_y, out_ptr = _bresenham_csr_nb(xs, ys, stroke_ptr)
        n_strokes = stroke_ptr.shape[0] - 1
        for j in range(n_strokes):
            start = out_ptr[j]
            end = out_ptr[j + 1]
            total = end - start
            strokes_pc = j / (n_strokes - 1) if n_strokes > 1 else 1.0
            v2 = (1.0 - strokes_pc) * 255.0
            if total <= 0:
                sa = stroke_ptr[j]
                sb = stroke_ptr[j + 1]
                if sb - sa == 1:
                    # Single-point dot: draw the point directly since Bresenham
                    # only emits pixels for point pairs.
                    v0 = 0.2 * 255.0
                    v1 = 255.0
                    x = xs[sa]
                    y = ys[sa]
                    if 0 <= x < w and 0 <= y < h:
                        if v0 > float(a[y, x, 0]):
                            a[y, x, 0] = v0
                        if v1 > float(a[y, x, 1]):
                            a[y, x, 1] = v1
                        if v2 > float(a[y, x, 2]):
                            a[y, x, 2] = v2
                continue
            for i in range(total):
                if total == 1:
                    stroke_pc = 1.0
                else:
                    stroke_pc = i / (total - 1)
                v0 = (0.2 + (1.0 - stroke_pc) * 0.8) * 255.0
                v1 = (0.2 + stroke_pc * 0.8) * 255.0
                x = out_x[start + i]
                y = out_y[start + i]
                if 0 <= x < w and 0 <= y < h:
                    if v0 > float(a[y, x, 0]):
                        a[y, x, 0] = v0
                    if v1 > float(a[y, x, 1]):
                        a[y, x, 1] = v1
                    if v2 > float(a[y, x, 2]):
                        a[y, x, 2] = v2
else:
    _draw_faded_bresenham_csr_nb = None


def _pack_strokes_int_csr(strokes_list):
    n_strokes = len(strokes_list)
    ptr = np.empty(n_strokes + 1, dtype=np.int64)
    ptr[0] = 0
    total = 0
    for s in strokes_list:
        total += len(s)
    xs = np.empty(total, dtype=np.int64)
    ys = np.empty(total, dtype=np.int64)
    pos = 0
    for idx, stroke in enumerate(strokes_list):
        for pt in stroke:
            xs[pos] = int(pt[0])
            ys[pos] = int(pt[1])
            pos += 1
        ptr[idx + 1] = pos
    return xs, ys, ptr


def points_to_plot(strokes_list):
    if _bresenham_csr_nb is not None and strokes_list:
        xs, ys, ptr = _pack_strokes_int_csr(strokes_list)
        out_x, out_y, out_ptr = _bresenham_csr_nb(xs, ys, ptr)
        out = []
        for j, stroke in enumerate(strokes_list):
            start, end = int(out_ptr[j]), int(out_ptr[j + 1])
            if end == start and len(stroke) == 1:
                out.append([(int(stroke[0][0]), int(stroke[0][1]))])
            else:
                out.append([(int(out_x[k]), int(out_y[k])) for k in range(start, end)])
        return out
    return_list = []

    for stroke_list in strokes_list:
        i = 0
        item_list = []
        last_stroke = None
        for stroke in stroke_list:
            if i > 0:
                LExtend = [(int(x), int(y)) for x, y in brensenham_line(
                    last_stroke[0],
                    last_stroke[1],
                    stroke[0],
                    stroke[1]
                )]
                item_list.extend(LExtend)

            last_stroke = stroke
            i += 1
        if len(stroke_list) == 1:
            item_list.append((int(stroke_list[0][0]), int(stroke_list[0][1])))
        return_list.append(item_list)

    return return_list


def draw_faded_brensenham_lines(a, strokes_list):
    if _draw_faded_bresenham_csr_nb is not None and isinstance(a, np.ndarray) and a.ndim == 3 and strokes_list:
        xs, ys, ptr = _pack_strokes_int_csr(strokes_list)
        _draw_faded_bresenham_csr_nb(a, xs, ys, ptr)
        return
    h, w, c = a.shape[0], a.shape[1], a.shape[2]
    if c < 3 or h <= 0 or w <= 0:
        return
    for j, stroke_list in enumerate(strokes_list):
        i = 0
        item_list = []
        last_stroke = None
        for stroke in stroke_list:
            if i > 0:
                LExtend = [(int(x), int(y)) for x, y in brensenham_line(
                    last_stroke[0],
                    last_stroke[1],
                    stroke[0],
                    stroke[1]
                )]
                item_list.extend(LExtend)

            last_stroke = stroke
            i += 1
        if len(stroke_list) == 1:
            item_list.append((int(stroke_list[0][0]), int(stroke_list[0][1])))

        for i, (x, y) in enumerate(item_list):
            if len(item_list) == 1:
                stroke_pc = 1.0
            else:
                stroke_pc = i / (len(item_list) - 1)

            # Output the start and end of the strokes respectively
            # as separate layers, so as to prioritize correct
            # stroke directions. It may pay to tune the 0.2/0.8
            # to either be more or less lenient, depending on purposes.
            opacity1 = 0.2 + (1.0 - stroke_pc) * 0.8
            opacity2 = 0.2 + stroke_pc * 0.8

            # For the third layer, output darker colours for the
            # first strokes so as to prioritize the correct stroke
            # order (to a degree)
            # I haven't added the inverse direction, as it might
            # be useful to allow predictions for a few less strokes.
            strokes_pc = (
                j / (len(strokes_list)-1)
                if len(strokes_list) > 1
                else 1.0
            )

            if 0 <= x < w and 0 <= y < h:
                a[y, x, 0] = max(a[y, x, 0], opacity1*255)
                a[y, x, 1] = max(a[y, x, 1], opacity2*255)
                a[y, x, 2] = max(a[y, x, 2], (1.0-strokes_pc)*255)


def draw_in_place(array, strokes_list, reverse_direction=False):
    draw_strokes_xiaolinwu(
        array,
        strokes_list,
        reverse_direction=reverse_direction,
        fade=True,
        binary=False,
        clamp_zero=False,
    )
