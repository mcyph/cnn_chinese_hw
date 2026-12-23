try:
    import numpy as _np
    from numba import njit as _njit

    HAVE_NUMBA = True
except Exception:  # noqa: BLE001 - optional accelerator (omitted in ci-backend)
    _np = None
    _njit = None
    HAVE_NUMBA = False


if HAVE_NUMBA:
    @_njit(nogil=True, cache=True)
    def _bresenham_len_nb(x, y, x2, y2):
        dx = abs(x2 - x)
        dy = abs(y2 - y)
        if dy > dx:
            dx = dy
        return dx + 1

    @_njit(nogil=True, cache=True)
    def _bresenham_write_nb(x0, y0, x2, y2, out_x, out_y, offset):
        """Write integer Bresenham line from (x0, y0) to (x2, y2) inclusive in
        exact requested direction, returning the next write offset."""
        steep = 0
        x = x0
        y = y0
        dx = abs(x2 - x)
        sx = 1 if (x2 - x) > 0 else -1
        dy = abs(y2 - y)
        sy = 1 if (y2 - y) > 0 else -1
        if dy > dx:
            steep = 1
            x, y = y, x
            dx, dy = dy, dx
            sx, sy = sy, sx
        d = (2 * dy) - dx
        n = dx + 1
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
        n_strokes = stroke_ptr.shape[0] - 1
        total = 0
        for s in range(n_strokes):
            a = stroke_ptr[s]
            b = stroke_ptr[s + 1]
            for i in range(a + 1, b):
                total += _bresenham_len_nb(xs[i - 1], ys[i - 1], xs[i], ys[i])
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
    if (
        _bresenham_csr_nb is not None
        and isinstance(x, int) and isinstance(y, int)
        and isinstance(x2, int) and isinstance(y2, int)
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
    
    if (x2 - x) > 0: 
        sx = 1
    else: 
        sx = -1
    
    dy = abs(y2 - y)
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

