try:
    import numpy as _np
    from numba import njit as _njit

    HAVE_NUMBA = True
except Exception:  # noqa: BLE001 - optional accelerator (omitted in ci-backend)
    _np = None
    _njit = None
    HAVE_NUMBA = False


MAX_COORD_SPAN = 1 << 20
MAX_TOTAL_PIXELS = 1 << 24


if HAVE_NUMBA:
    @_njit(nogil=True, cache=True)
    def _safe_span_nb(a, b):
        if b >= a:
            if a < 0 and b >= 0:
                if b > MAX_COORD_SPAN or a < -MAX_COORD_SPAN:
                    return -1
            d = b - a
        else:
            if b < 0 and a >= 0:
                if a > MAX_COORD_SPAN or b < -MAX_COORD_SPAN:
                    return -1
            d = a - b
        if d < 0 or d > MAX_COORD_SPAN:
            return -1
        return d

    @_njit(nogil=True, cache=True)
    def _bresenham_len_nb(x, y, x2, y2):
        dx = _safe_span_nb(x, x2)
        if dx < 0:
            raise ValueError("Bresenham coordinate span exceeds MAX_COORD_SPAN")
        dy = _safe_span_nb(y, y2)
        if dy < 0:
            raise ValueError("Bresenham coordinate span exceeds MAX_COORD_SPAN")
        if dy > dx:
            dx = dy
        return dx + 1

    @_njit(nogil=True, cache=True)
    def _bresenham_write_nb(x0, y0, x2, y2, out_x, out_y, offset):
        """Write integer Bresenham line from (x0, y0) to (x2, y2) inclusive in
        exact requested direction, returning the next write offset."""
        dx = _safe_span_nb(x0, x2)
        dy = _safe_span_nb(y0, y2)
        if dx < 0 or dy < 0:
            raise ValueError("Bresenham coordinate span exceeds MAX_COORD_SPAN")
        n = (dy if dy > dx else dx) + 1
        if n > MAX_TOTAL_PIXELS or offset < 0 or offset + n > out_x.shape[0] or offset + n > out_y.shape[0]:
            raise ValueError("Bresenham output buffer exceeds bounds or MAX_TOTAL_PIXELS")
        steep = 0
        x = x0
        y = y0
        sx = 1 if (x2 - x) > 0 else -1
        sy = 1 if (y2 - y) > 0 else -1
        if dy > dx:
            steep = 1
            x, y = y, x
            dx, dy = dy, dx
            sx, sy = sy, sx
        d = (2 * dy) - dx
        pos = offset
        for _ in range(dx):
            if steep:
                out_x[pos] = y
                out_y[pos] = x
            else:
                out_x[pos] = x
                out_y[pos] = y
            pos += 1
            while d >= 0:
                y += sy
                d -= 2 * dx
            x += sx
            d += 2 * dy
        out_x[pos] = x2
        out_y[pos] = y2
        if out_x[offset] != x0 or out_y[offset] != y0:
            left = offset
            right = offset + n - 1
            while left < right:
                tx = out_x[left]
                ty = out_y[left]
                out_x[left] = out_x[right]
                out_y[left] = out_y[right]
                out_x[right] = tx
                out_y[right] = ty
                left += 1
                right -= 1
        return offset + n

    @_njit(nogil=True, cache=True)
    def _bresenham_csr_nb(xs, ys, stroke_ptr):
        """Expand a CSR batch of integer polylines into flat Bresenham pixels."""
        if stroke_ptr.shape[0] < 1:
            raise ValueError("Bresenham stroke_ptr must be non-empty")
        n_strokes = stroke_ptr.shape[0] - 1
        total = 0
        for s in range(n_strokes):
            a = stroke_ptr[s]
            b = stroke_ptr[s + 1]
            if a < 0 or b < a or b > xs.shape[0] or b > ys.shape[0]:
                raise ValueError("Bresenham stroke_ptr out of bounds")
            for i in range(a + 1, b):
                seg_len = _bresenham_len_nb(xs[i - 1], ys[i - 1], xs[i], ys[i])
                if seg_len < 0 or seg_len > MAX_TOTAL_PIXELS - total:
                    raise ValueError("Bresenham total pixels exceeds MAX_TOTAL_PIXELS")
                total += seg_len
        out_x = _np.empty(total, dtype=_np.int64)
        out_y = _np.empty(total, dtype=_np.int64)
        out_ptr = _np.empty(n_strokes + 1, dtype=_np.int64)
        out_ptr[0] = 0
        pos = 0
        for s in range(n_strokes):
            a = stroke_ptr[s]
            b = stroke_ptr[s + 1]
            for i in range(a + 1, b):
                pos = _bresenham_write_nb(xs[i - 1], ys[i - 1], xs[i], ys[i], out_x, out_y, pos)
            out_ptr[s + 1] = pos
        return out_x, out_y, out_ptr
else:
    _bresenham_len_nb = None
    _bresenham_write_nb = None
    _bresenham_csr_nb = None


def brensenham_line(x, y, x2, y2):
    """
    Brensenham line algorithm
    """
    dx = abs(x2 - x)
    dy = abs(y2 - y)
    if not (dx <= MAX_COORD_SPAN and dy <= MAX_COORD_SPAN):
        raise ValueError(f"coordinate span ({dx}, {dy}) exceeds MAX_COORD_SPAN={MAX_COORD_SPAN}")
    if max(dx, dy) + 1 > MAX_TOTAL_PIXELS:
        raise ValueError(f"total pixels exceeds MAX_TOTAL_PIXELS={MAX_TOTAL_PIXELS}")
    if (
        _bresenham_csr_nb is not None
        and isinstance(x, int) and isinstance(y, int)
        and isinstance(x2, int) and isinstance(y2, int)
        and not isinstance(x, bool) and not isinstance(y, bool)
        and not isinstance(x2, bool) and not isinstance(y2, bool)
    ):
        n = _bresenham_len_nb(x, y, x2, y2)
        ox = _np.empty(n, dtype=_np.int64)
        oy = _np.empty(n, dtype=_np.int64)
        _bresenham_write_nb(x, y, x2, y2, ox, oy, 0)
        return [(int(ox[i]), int(oy[i])) for i in range(n)]
    return_list = __brensenham_line(x, y, x2, y2)
    if return_list and return_list[0][0] != x or return_list[0][1] != y:
        # Reverse list if the brensenham algo
        # drew in the reverse order!
        return_list = return_list[::-1]
    return return_list


def __brensenham_line(x, y, x2, y2):
    """
    Brensenham line algorithm
    """
    steep = 0
    coords = []
    dx = abs(x2 - x)
    dy = abs(y2 - y)
    if not (dx <= MAX_COORD_SPAN and dy <= MAX_COORD_SPAN):
        raise ValueError(f"coordinate span ({dx}, {dy}) exceeds MAX_COORD_SPAN={MAX_COORD_SPAN}")
    if max(dx, dy) + 1 > MAX_TOTAL_PIXELS:
        raise ValueError(f"total pixels exceeds MAX_TOTAL_PIXELS={MAX_TOTAL_PIXELS}")
    
    if (x2 - x) > 0: 
        sx = 1
    else: 
        sx = -1
    
    if (y2 - y) > 0: 
        sy = 1
    else: 
        sy = -1
    
    if dy > dx:
        steep = 1
        x,y = y,x
        dx,dy = dy,dx
        sx,sy = sy,sx
    
    d = (2 * dy) - dx
    for i in range(0,dx):
        if steep: 
            coords.append((y,x))
        else: 
            coords.append((x,y))
        
        while d >= 0:
            y = y + sy
            d = d - (2 * dx)
        
        x = x + sx
        d = d + (2 * dy)
    
    coords.append((x2,y2))
    return coords

