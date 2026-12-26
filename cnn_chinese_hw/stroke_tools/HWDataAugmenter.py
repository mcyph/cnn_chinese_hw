import math
import random
import numpy as np
from random import randint
from cnn_chinese_hw.stroke_tools.points_normalized import points_normalized
from cnn_chinese_hw.stroke_tools.points_to_plot import draw_faded_brensenham_lines
from cnn_chinese_hw.stroke_tools.brensenham_line import HAVE_NUMBA
from cnn_chinese_hw.stroke_tools.get_vertex import TOMOE_WRITING_WIDTH, get_vertex

if HAVE_NUMBA:
    from numba import njit as _njit

    @_njit(nogil=True, cache=True)
    def _normalize_points_nb(xs, ys, width, height):
        n = xs.shape[0]
        ox = np.empty(n, dtype=np.int64)
        oy = np.empty(n, dtype=np.int64)
        if n == 0:
            return ox, oy
        min_x = xs[0]
        max_x = xs[0]
        min_y = ys[0]
        max_y = ys[0]
        for i in range(1, n):
            xv = xs[i]
            yv = ys[i]
            if xv < min_x:
                min_x = xv
            if xv > max_x:
                max_x = xv
            if yv < min_y:
                min_y = yv
            if yv > max_y:
                max_y = yv
        dx = max_x - min_x
        dy = max_y - min_y
        sx = (float(width) / dx) if dx != 0.0 else 1.0
        sy = (float(height) / dy) if dy != 0.0 else 1.0
        for i in range(n):
            rx = int(round((xs[i] - min_x) * sx))
            ry = int(round((ys[i] - min_y) * sy))
            if rx < 0:
                rx = 0
            elif rx > width:
                rx = width
            if ry < 0:
                ry = 0
            elif ry > height:
                ry = height
            ox[i] = rx
            oy[i] = ry
        return ox, oy

    @_njit(nogil=True, cache=True)
    def _rdp_iterative_nb(xs, ys, start, end, error_thresh):
        count = end - start
        if count <= 1:
            out = np.empty(count, dtype=np.int64)
            if count == 1:
                out[0] = start
            return out
        # Explicit stack of (lo, hi) pairs; max depth is count.
        st_lo = np.empty(count * 2, dtype=np.int64)
        st_hi = np.empty(count * 2, dtype=np.int64)
        sp = 0
        st_lo[sp] = start
        st_hi[sp] = end - 1
        sp += 1
        kept = np.empty(count + 1, dtype=np.int64)
        k = 0
        while sp > 0:
            sp -= 1
            lo = st_lo[sp]
            hi = st_hi[sp]
            if lo == hi:
                dist = 0.0
                most = -1
            else:
                fx = xs[lo]
                fy = ys[lo]
                lx = xs[hi]
                ly = ys[hi]
                a = lx - fx
                b = ly - fy
                c = ly * fx - lx * fy
                if a == 0 and b == 0:
                    max_d = 0
                    most = -1
                    for idx in range(lo, hi + 1):
                        ddx = xs[idx] - fx
                        ddy = ys[idx] - fy
                        d = ddx * ddx + ddy * ddy
                        if d > max_d:
                            max_d = d
                            most = idx
                    dist = float(max_d)
                else:
                    max_d = 0.0
                    most = -1
                    fa = float(a)
                    fb = float(b)
                    fc = float(c)
                    for idx in range(lo, hi + 1):
                        d = abs(fa * float(ys[idx]) - fb * float(xs[idx]) + fc)
                        if d > max_d:
                            max_d = d
                            most = idx
                    denom = fa * fa + fb * fb
                    dist = (float(max_d) * float(max_d)) // denom if denom != 0.0 else 0.0
            if dist > error_thresh and most >= 0:
                st_lo[sp] = most
                st_hi[sp] = hi
                sp += 1
                st_lo[sp] = lo
                st_hi[sp] = most
                sp += 1
            else:
                kept[k] = hi
                k += 1
        # Match get_vertex: start with [nodes[0]], extend if first kept coord != start coord.
        out = np.empty(k + 1, dtype=np.int64)
        out[0] = start
        if k > 0 and (xs[kept[0]] != xs[start] or ys[kept[0]] != ys[start]):
            for i in range(k):
                out[i + 1] = kept[i]
            return out[:k + 1]
        return out[:1]
else:
    _normalize_points_nb = None
    _rdp_iterative_nb = None


def _fast_normalize_and_vertices(strokes, width=1000, height=1000, find_vertices=False, vertice_error_scale=1.0):
    if _normalize_points_nb is None or not strokes:
        out = points_normalized(strokes, width=width, height=height)
        if find_vertices:
            out = [get_vertex(stroke, vertice_error_scale) for stroke in out]
        return out
    n_strokes = len(strokes)
    ptr = np.empty(n_strokes + 1, dtype=np.int64)
    ptr[0] = 0
    total = 0
    for s in strokes:
        total += len(s)
    if total == 0:
        return [[] for _ in strokes]
    xs = np.empty(total, dtype=np.float64)
    ys = np.empty(total, dtype=np.float64)
    pos = 0
    for idx, stroke in enumerate(strokes):
        for x, y in stroke:
            xs[pos] = float(x)
            ys[pos] = float(y)
            pos += 1
        ptr[idx + 1] = pos
    nx, ny = _normalize_points_nb(xs, ys, int(width), int(height))
    if not find_vertices:
        return [
            [(int(nx[k]), int(ny[k])) for k in range(int(ptr[j]), int(ptr[j + 1]))]
            for j in range(n_strokes)
        ]
    err = float((TOMOE_WRITING_WIDTH * TOMOE_WRITING_WIDTH) // 4444) * float(vertice_error_scale)
    out = []
    for j in range(n_strokes):
        a = int(ptr[j])
        b = int(ptr[j + 1])
        if b <= a:
            out.append([])
            continue
        keep = _rdp_iterative_nb(nx, ny, a, b, err)
        out.append([(int(nx[idx]), int(ny[idx])) for idx in keep])
    return out


class HWStrokesAugmenter:
    """Turns a set of online strokes into a fixed-size multi-channel
    "directMap"-style raster, optionally applying random geometric
    augmentation first (rotation, scaling, displacement, point jitter and
    radial distortion). See ``raster_strokes`` for the output format."""

    def __init__(self, strokes, find_vertices=False, vertice_error_scale=1.0):
        self.strokes = _fast_normalize_and_vertices(
            strokes, width=1000, height=1000,
            find_vertices=find_vertices,
            vertice_error_scale=vertice_error_scale,
        )

    def augment_strokes(self):
        """

        :return:
        """

        out_strokes = []
        for points in self.strokes:
            points = self.__points_rotated(points)  # Rotate strokes individually
            points = self.__points_scaled(points)
            points = self.__points_displaced(points)
            points = self.__points_randomised(points)
            out_strokes.append(points)
        out_strokes = points_normalized(out_strokes)

        out_strokes = self.__strokes_distorted_from_center(out_strokes)
        out_strokes = points_normalized(out_strokes)
        out_strokes = self.strokes_rotated(out_strokes)  # Rotate the whole thing
        out_strokes = points_normalized(out_strokes)

        return out_strokes

    def raster_strokes(self, image_size=24, do_augment=True):
        """Render the strokes into an ``(image_size, image_size, 3)`` uint8
        directMap. The three channels encode, respectively, the start of each
        stroke, the end of each stroke, and the stroke order -- so that stroke
        direction and order remain recoverable from the static image. See
        ``points_to_plot.draw_faded_brensenham_lines`` for the channel maths.

        :param image_size: side length of the square output raster
        :param do_augment: apply random geometric augmentation first
        :return: numpy uint8 array of shape (image_size, image_size, 3)
        """
        if isinstance(image_size, bool) or int(image_size) < 1:
            raise ValueError(f"image_size must be >= 1, got {image_size!r}")
        image_size = int(image_size)
        if do_augment:
            strokes = self.augment_strokes()
        else:
            strokes = self.strokes[:]

        # Make the points in `strokes` not exceed the rastered image size
        strokes = _fast_normalize_and_vertices(strokes, image_size - 1, image_size - 1)

        r = np.zeros(shape=(image_size, image_size, 3), dtype=np.uint8)
        draw_faded_brensenham_lines(r, strokes)
        return r

    def raster_strokes_as_pil(self, myarray=None, image_size=48):
        """

        :return:
        """
        if myarray is None:
            myarray = self.raster_strokes(image_size=image_size)

        cmyk = np.zeros((len(myarray), len(myarray), 4),
                            dtype=np.uint8)
        cmyk[:, :, 0] = myarray[:, :, 0]
        cmyk[:, :, 1] = myarray[:, :, 1]
        cmyk[:, :, 2] = myarray[:, :, 2]
        #print(myarray)

        from PIL import Image
        im = Image.fromarray(cmyk, mode="CMYK")
        return im

    def __get_mid_coord(self, points):
        """

        :param points:
        :return:
        """
        x_starts = min([i[0] for i in points])
        y_starts = min([i[1] for i in points])
        x_ends = max([i[0] for i in points])
        y_ends = max([i[1] for i in points])
        x_mid = x_starts + (x_ends - x_starts) // 2
        y_mid = y_starts + (y_ends - y_starts) // 2
        return x_mid, y_mid

    def __get_rotated(self, origin, point, angle):
        """
        Rotate a point counterclockwise by a given angle around a given origin.

        The angle should be given in radians.
        """
        ox, oy = origin
        px, py = point

        qx = (
            ox +
            math.cos(angle) * (px - ox) -
            math.sin(angle) * (py - oy)
        )
        qy = (
            oy +
            math.sin(angle) * (px - ox) +
            math.cos(angle) * (py - oy)
        )
        return qx, qy

    def strokes_rotated(self, strokes, rotate_deg=None):
        """Rotate all strokes together around the canonical character centre.

        :param strokes:
        :param rotate_deg: optional explicit rotation angle in radians
        :return:
        """
        # Note that I'm assuming more people will be right handed than
        # left, and thus will be more likely to rotate to the right.
        if rotate_deg is None:
            rotate_deg = random.uniform(-0.2, 0.5)
        origin = (500.0, 500.0)
        out_strokes = []
        for points in strokes:
            if not points:
                out_strokes.append([])
                continue
            out_strokes.append([
                self.__get_rotated(origin, point, rotate_deg)
                for point in points
            ])
        return out_strokes

    def __points_rotated(self, points, rotate_deg=None):
        """

        :param points:
        :return:
        """
        if not points:
            return []
        out_points = []
        origin = self.__get_mid_coord(points)
        for point in points:
            if rotate_deg is None:
                rotate_deg = random.uniform(-0.05, 0.10) # Note this is in radians
            out_points.append(
                self.__get_rotated(origin, point, rotate_deg)
            )
        return out_points

    def __points_scaled(self, points):
        """

        :param points:
        :return:
        """
        if not points:
            return []
        xmid, ymid = self.__get_mid_coord(points)
        scale_by_x = random.uniform(0.8, 1.2)
        scale_by_y = random.uniform(0.8, 1.2)

        out_points = []
        for point in points:
            x = point[0]-xmid
            y = point[1]-ymid
            x *= scale_by_x
            y *= scale_by_y
            x += xmid
            y += ymid
            out_points.append((x, y))
        return out_points

    def __points_displaced(self, points):
        """

        :param points:
        :return:
        """
        xd = randint(-10, 10)  # ~1/10th the grid
        yd = randint(-10, 10)

        out_points = []
        for point in points:
            out_points.append((point[0]+xd, point[1]+yd))
        return out_points

    def __points_randomised(self, points):
        """

        :param points:
        :return:
        """
        out_points = []
        for point in points:
            xd = randint(-10, 10)  # 1/20th the grid
            yd = randint(-10, 10)
            out_points.append((point[0] + xd, point[1] + yd))
        return out_points

    def __strokes_distorted_from_center(self, strokes):
        # NOTE: I've made it max 1.3 as 2.0 can make things unrecognisably warped.
        # e.g. 30**1.3 = 83; 30**1.4 = 117
        # so even small changes can make a large difference
        # (1.2 may actually be better here!)
        x_sqrt = random.choice([False, True])
        x_pow = random.uniform(1.0, 1.25)
        y_sqrt = random.choice([False, True])
        y_pow = random.uniform(1.0, 1.25)

        out_list = []
        for points in strokes:
            out_list.append(self.__points_distorted_from_center(
                points, x_sqrt, x_pow, y_sqrt, y_pow
            ))
        return out_list

    def __points_distorted_from_center(self, points, x_sqrt, x_pow, y_sqrt, y_pow):
        """

        :param points:
        :return:
        """

        def randomise(x, use_sqrt, pow):
            if use_sqrt:
                # Square root (inverse on axis)
                # 1000x **
                return (1000*x ** (1.0 / pow)) / (1000 ** (1.0 / pow))
            else:
                # Square it
                # (1000x ** [2+]) / (1000 ** [2+])
                return (1000*x ** pow) / (1000 ** pow)

        out_points = []
        for point in points:
            i_point = (
                round(randomise(point[0], x_sqrt, x_pow)),
                round(randomise(point[1], y_sqrt, y_pow))
            )
            #print(point, i_point)
            out_points.append(i_point)
        return out_points


if __name__ == '__main__':
    def im_joined(images):
        widths, heights = zip(*(i.size for i in images))

        total_width = sum(widths)
        max_height = max(heights)

        from PIL import Image
        new_im = Image.new('RGB', (total_width, max_height))

        x_offset = 0
        for im in images:
            new_im.paste(im, (x_offset, 0))
            x_offset += im.size[0]
        return new_im


    import time
    from cnn_chinese_hw.parse_data.StrokeData import StrokeData
    sd = StrokeData()
    SKIP = 3000

    # TODO: Maybe should look at Handright -
    #  https://github.com/Gsllchb/Handright
    # This may be able to augment the dataset

    for ord_, strokes_list in sd.iter():
        if SKIP:
            SKIP -= 1
            continue

        for i_LStrokes in strokes_list:
            strokes = [i.LPoints for i in i_LStrokes]
            print(chr(ord_), ord_, strokes)
            aug = HWStrokesAugmenter(strokes)

            # Render on top lots of times, to give an idea
            # of where the lines will end up on average.
            LRastered = [
                aug.raster_strokes(image_size=48)
                for x in range(64)
            ]
            images = [aug.raster_strokes_as_pil(rastered)
                      for rastered in LRastered]
            im_joined(images).show()
            time.sleep(5)
    time.sleep(5)
