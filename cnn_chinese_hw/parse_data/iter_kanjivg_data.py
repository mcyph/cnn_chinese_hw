from svg.path import Move, CubicBezier, parse_path
from cnn_chinese_hw.get_package_dir import get_package_dir


def iter_kanjivg_data(path=f'{get_package_dir()}/'
                           f'data/validation/kanjivg.xml'):
    """
    Yields (character ordinal, [stroke as a list of x, y points, ...])
    for every character. Does not get all data from KanjiVG,
    like the radicals etc as I'm mainly using this for verification.
    """
    hex_ord = None
    strokes_list = []

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            if line.startswith('<kanji id="kvg:kanji_'):
                if hex_ord:
                    yield hex_ord, strokes_list

                hex_ord = int(line.partition(
                    '<kanji id="kvg:kanji_'
                )[-1].strip('">'), 16)
                strokes_list = []
            elif line.startswith('<path id="kvg:'):
                path = line.partition(' d="')[-1].strip('"/>')
                path = parse_path(path)
                path_list = _get_L_path(path)
                strokes_list.append(path_list)

    if hex_ord is not None:
        yield hex_ord, strokes_list


def _get_L_path(path, samples_per_segment=6):
    """Sample on-curve points along cubic Bezier segments of a KanjiVG path."""
    out_list = []
    for i_path in path:
        if isinstance(i_path, Move):
            pass
        elif isinstance(i_path, CubicBezier):
            if not out_list:
                pt = i_path.point(0.0)
                out_list.append((pt.real, pt.imag))
            for k in range(1, samples_per_segment + 1):
                pt = i_path.point(k / samples_per_segment)
                out_list.append((pt.real, pt.imag))
        else:
            raise Exception("Unsupported:", i_path)
    return out_list


if __name__ == '__main__':
    for ord_, LPaths in iter_kanjivg_data():
        print(ord_, LPaths)
