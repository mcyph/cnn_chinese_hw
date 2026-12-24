"""CPU-only unit tests for Workstream E handwriting CNN and stroke model optimizations."""

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from shapely.geometry import LineString, Point, Polygon

from cnn_chinese_hw.recognizer import config as rec_config
from cnn_chinese_hw.recognizer.model import build_model
from cnn_chinese_hw.recognizer.recognizer import HandwritingRecognizer
from cnn_chinese_hw.recognizer.train import ModelEMA, evaluate as rec_evaluate
from cnn_chinese_hw.stroke_model import representation as R
from cnn_chinese_hw.stroke_model import synthetic as S
from cnn_chinese_hw.stroke_model import train as sm_train
from cnn_chinese_hw.stroke_model.model import StrokeOutlineModel


def _naive_ema_update(ema_model, src_model, decay):
    alpha = 1.0 - decay
    with torch.no_grad():
        for ema_p, p in zip(ema_model.state_dict().values(), src_model.state_dict().values()):
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(decay).add_(p.detach(), alpha=alpha)
            else:
                ema_p.copy_(p)


# ---------------------------------------------------------------------------
# 1. synthetic.py: @njit vs pure-Python parity + adversarial inputs
# ---------------------------------------------------------------------------
def test_synthetic_rdp_parity():
    rng = np.random.default_rng(42)
    for n in (0, 1, 2, 3, 10, 80):
        pts = np.cumsum(rng.normal(0.0, 0.1, size=(n, 2)), axis=0) if n else np.empty((0, 2))
        for tol in (0.0, 0.02, 0.1, 1.0):
            got = S._rdp_nb(np.ascontiguousarray(pts, dtype=np.float64), float(tol))
            ref = S._rdp_py(np.ascontiguousarray(pts, dtype=np.float64), float(tol))
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
            wrap = S._rdp(pts, tol)
            np.testing.assert_allclose(wrap, ref, rtol=1e-12, atol=1e-12)


def test_synthetic_normalize_and_extend_parity():
    rng = np.random.default_rng(7)
    for n in (0, 1, 2, 6):
        s = rng.uniform(-50.0, 500.0, size=(n, 2)) if n else np.empty((0, 2))
        got = S._normalize_and_extend_nb(np.ascontiguousarray(s, dtype=np.float64), 0.0, 0.0, 500.0, 400.0, 0.02, 0.03)
        ref = S._normalize_and_extend_py(np.ascontiguousarray(s, dtype=np.float64), 0.0, 0.0, 500.0, 400.0, 0.02, 0.03)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_synthetic_adversarial_inputs():
    empty = np.empty((0, 2), dtype=np.float64)
    assert S._rdp(empty, 0.05).shape == (0, 2)
    assert S._rdp_nb(empty, 0.05).shape == (0, 2)
    assert S._rdp_py(empty, 0.05).shape == (0, 2)

    one_pt = np.array([[10.0, 20.0]], dtype=np.float64)
    np.testing.assert_allclose(S._rdp(one_pt, 0.05), one_pt)
    ext_one = S._normalize_and_extend_nb(one_pt, 0.0, 0.0, 0.0, 0.0, 0.02, 0.03)
    assert ext_one.shape == (2, 2) and np.all(np.isfinite(ext_one))

    # NaN/inf tolerance must not collapse polyline or hang.
    poly = np.array([[0.0, 0.0], [1.0, 5.0], [2.0, 0.0], [3.0, 4.0], [4.0, 0.0]], dtype=np.float64)
    for bad_tol in (math.nan, math.inf, -math.inf, -0.5):
        got = S._rdp_nb(poly, bad_tol)
        ref = S._rdp_py(poly, bad_tol)
        np.testing.assert_allclose(got, ref)
        assert got.shape == poly.shape

    # NaN/inf coordinates inside @njit match pure-Python and stay safe (no crash/OOB/loop).
    bad_pts = np.array([[0.0, 0.0], [math.nan, 1.0], [2.0, math.inf], [3.0, 0.0]], dtype=np.float64)
    got_bad = S._rdp_nb(bad_pts, 0.05)
    ref_bad = S._rdp_py(bad_pts, 0.05)
    np.testing.assert_equal(np.isnan(got_bad), np.isnan(ref_bad))
    np.testing.assert_equal(np.isinf(got_bad), np.isinf(ref_bad))
    finite_mask = np.isfinite(ref_bad)
    np.testing.assert_allclose(got_bad[finite_mask], ref_bad[finite_mask])

    # Non-finite span/lo/ext in _normalize_and_extend_nb must not propagate NaN.
    safe_ext = S._normalize_and_extend_nb(poly, math.nan, math.inf, math.nan, -1.0, math.nan, math.inf)
    assert np.all(np.isfinite(safe_ext))

    # Bad shape rejected by Python wrapper, safely empty inside @njit.
    bad_shape = np.zeros((4, 3), dtype=np.float64)
    assert S._rdp_nb(bad_shape, 0.05).shape == (0, 2)
    with pytest.raises(ValueError):
        S._rdp(bad_shape, 0.05)

    # tomoe_like handles empty, empty-stroke, 1-point stroke, and rejects NaN.
    assert S.tomoe_like([], np.random.default_rng(0)) == []
    assert S.tomoe_like([np.empty((0, 2))], np.random.default_rng(0)) == []
    out_one = S.tomoe_like([np.array([[100.0, 200.0]])], np.random.default_rng(0))
    assert len(out_one) == 1 and out_one[0].shape == (2, 2) and np.all(np.isfinite(out_one[0]))
    with pytest.raises(ValueError):
        S.tomoe_like([np.array([[0.0, 0.0], [math.nan, 1.0]])], np.random.default_rng(0))


def test_synthetic_tomoe_like_basic():
    medians = [
        np.array([[100.0, 100.0], [300.0, 120.0], [600.0, 110.0], [800.0, 105.0]]),
        np.array([[450.0, 50.0], [455.0, 400.0], [460.0, 800.0]]),
    ]
    out_a = S.tomoe_like(medians, np.random.default_rng(123))
    out_b = S.tomoe_like(medians, np.random.default_rng(123))
    assert len(out_a) == 2
    for a, b in zip(out_a, out_b):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        assert np.all(np.isfinite(a))


# ---------------------------------------------------------------------------
# 2. representation.py: @njit vs pure-Python + Shapely parity + adversarial
# ---------------------------------------------------------------------------
def test_representation_resample_and_tangents_parity():
    rng = np.random.default_rng(11)
    ts = R.cosine_spacing(R.N)
    for n in (0, 1, 2, 5, 20):
        pts = np.cumsum(rng.normal(0.0, 15.0, size=(n, 2)), axis=0) if n else np.empty((0, 2))
        got_r = R._resample_nb(np.ascontiguousarray(pts, dtype=np.float64), ts)
        ref_r = R._resample_py(np.ascontiguousarray(pts, dtype=np.float64), ts)
        np.testing.assert_allclose(got_r, ref_r, rtol=1e-12, atol=1e-12)

        got_t = R._tangents_nb(np.ascontiguousarray(pts, dtype=np.float64))
        ref_t = R._tangents_py(np.ascontiguousarray(pts, dtype=np.float64))
        np.testing.assert_allclose(got_t, ref_t, rtol=1e-12, atol=1e-12)


def test_representation_ray_casting_and_encode_parity():
    # Simple rectangle outline in screen coordinates.
    ring = np.array([[100.0, 200.0], [500.0, 200.0], [500.0, 280.0], [100.0, 280.0], [100.0, 200.0]])
    poly = Polygon(ring)
    median = np.array([[140.0, 240.0], [300.0, 240.0], [460.0, 240.0]])
    cos_ts = R.cosine_spacing(R.N)

    # Point-in-ring parity vs pure Python and Shapely.
    test_pts = [
        (300.0, 240.0), (140.0, 240.0), (50.0, 240.0), (300.0, 190.0),
        (300.0, 200.0), (100.0, 200.0), (499.9, 279.9),
    ]
    for px, py in test_pts:
        nb_in = R._point_in_ring_nb(ring, px, py)
        py_in = R._point_in_ring_py(ring, px, py)
        sh_in = bool(poly.contains(Point(px, py)))
        assert nb_in == py_in == sh_in

    # Ray-hit parity vs pure Python and Shapely LineString intersection.
    rays = [
        (300.0, 240.0, 0.0, 1.0, True),
        (300.0, 240.0, 0.0, -1.0, True),
        (300.0, 240.0, 1.0, 0.0, True),
        (300.0, 240.0, -1.0, 0.0, True),
        (520.0, 240.0, 1.0, 0.0, False),
        (80.0, 240.0, -1.0, 0.0, False),
        (300.0, 240.0, 0.6, 0.8, True),
    ]
    for ox, oy, dx, dy, inside in rays:
        nb_h = R._ray_hit_nb(ring, ox, oy, dx, dy, inside, R._RAY)
        py_h = R._ray_hit_py(ring, ox, oy, dx, dy, inside, R._RAY)
        o = np.array([ox, oy])
        d = np.array([dx, dy])
        line = LineString([tuple(o - d * R._RAY), tuple(o + d * R._RAY)])
        hits = line.intersection(poly.boundary)
        pts = [hits] if hits.geom_type == 'Point' else [g for g in getattr(hits, 'geoms', []) if g.geom_type == 'Point']
        ss = [float(np.dot(np.array(p.coords[0]) - o, d)) for p in pts]
        ahead = [v for v in ss if v > 0] if inside else [v for v in ss if v < 0]
        sh_h = (min(ahead) if inside else max(ahead)) if ahead else 0.0
        assert nb_h == pytest.approx(py_h, abs=1e-12)
        assert nb_h == pytest.approx(sh_h, abs=1e-9)

    # Full outline encode parity.
    c_nb, l_nb, r_nb = R._encode_outline_nb(ring, median, cos_ts, R._RAY)
    c_py, l_py, r_py = R._encode_outline_py(ring, median, cos_ts, R._RAY)
    np.testing.assert_allclose(c_nb, c_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(l_nb, l_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_nb, r_py, rtol=1e-12, atol=1e-12)

    # SVG encode() path end-to-end (font coords: y_font = 900 - y_screen).
    d_svg = "M 100 700 L 500 700 L 500 620 L 100 620 Z"
    med_font = [(140, 660), (300, 660), (460, 660)]
    c, l, r = R.encode(d_svg, med_font)
    assert c.shape == (R.N, 2) and l.shape == (R.N,) and r.shape == (R.N,)
    assert np.all(np.isfinite(c)) and np.all(np.isfinite(l)) and np.all(np.isfinite(r))
    assert np.all(l[2:-2] > 20.0) and np.all(r[2:-2] > 20.0)


def test_representation_adversarial_inputs():
    empty = np.empty((0, 2), dtype=np.float64)
    ts = R.cosine_spacing(R.N)
    assert R.resample(empty, ts).shape == (0, 2)
    assert R.resample(np.array([[1.0, 2.0]]), np.array([], dtype=np.float64)).shape == (0, 2)
    assert R._resample_nb(np.zeros((3, 3)), ts).shape == (0, 2)
    with pytest.raises(ValueError):
        R.resample(np.zeros((3, 3)), ts)
    with pytest.raises(ValueError):
        R.resample(np.array([[1.0, 2.0], [3.0, 4.0]]), np.zeros((2, 2)))

    # 1-point and duplicate-point polylines.
    one = np.array([[5.0, 6.0]], dtype=np.float64)
    np.testing.assert_allclose(R.resample(one, ts), np.repeat(one, len(ts), axis=0))
    dup = np.array([[5.0, 6.0], [5.0, 6.0], [5.0, 6.0]], dtype=np.float64)
    np.testing.assert_allclose(R.resample(dup, ts), np.repeat(one, len(ts), axis=0))

    # NaN in ts and points must not cause OOB or crash.
    bad_ts = np.array([math.nan, -1.0, 0.5, 2.0, math.inf], dtype=np.float64)
    bad_pts = np.array([[0.0, 0.0], [math.nan, 1.0], [2.0, 0.0]], dtype=np.float64)
    out_r = R._resample_nb(bad_pts, bad_ts)
    ref_r = R._resample_py(bad_pts, bad_ts)
    assert out_r.shape == (len(bad_ts), 2)
    np.testing.assert_equal(np.isnan(out_r), np.isnan(ref_r))

    # Degenerate/NaN ring & ray inputs.
    bad_ring = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    assert R._point_in_ring_nb(bad_ring, 0.5, 0.0) is False
    assert R._ray_hit_nb(bad_ring, 0.5, 0.0, 1.0, 0.0, True, 100.0) == 0.0
    assert R._ray_hit_nb(bad_ring, math.nan, 0.0, 1.0, 0.0, True, 100.0) == 0.0
    assert R._ray_hit_nb(bad_ring, 0.0, 0.0, 1.0, 0.0, True, -1.0) == 0.0

    c_zero, l_zero, r_zero = R._encode_outline_nb(bad_ring, bad_pts, ts, -5.0)
    assert np.all(c_zero == 0.0) and np.all(l_zero == 0.0) and np.all(r_zero == 0.0)

    # Empty median_font in encode() falls back cleanly to centroid.
    d_svg = "M 100 700 L 500 700 L 500 620 L 100 620 Z"
    c, l, r = R.encode(d_svg, [])
    assert c.shape == (R.N, 2) and np.all(np.isfinite(c))


# ---------------------------------------------------------------------------
# 3. ModelEMA _foreach_ update parity vs naive loop
# ---------------------------------------------------------------------------
def test_model_ema_foreach_parity():
    torch.manual_seed(0)
    cfg = rec_config.ModelConfig(num_classes=8, stage_channels=(16, 32), blocks_per_stage=(1, 1), stem_channels=16)
    model = build_model(cfg)
    ema = ModelEMA(model, decay=0.95, warmup=True)
    naive = copy.deepcopy(model).eval()

    for step in range(1, 5):
        # Perturb both floating parameters and integer BatchNorm counter.
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            for buf in model.buffers():
                if buf.dtype.is_floating_point:
                    buf.add_(torch.randn_like(buf) * 0.01)
                else:
                    buf.add_(1)
        ema.update(model)
        d = min(0.95, (1 + step) / (10 + step))
        _naive_ema_update(naive, model, d)

    for (k1, v1), (k2, v2) in zip(ema.ema.state_dict().items(), naive.state_dict().items()):
        assert k1 == k2
        if v1.dtype.is_floating_point:
            torch.testing.assert_close(v1, v2, rtol=1e-6, atol=1e-6)
        else:
            assert torch.equal(v1, v2)


# ---------------------------------------------------------------------------
# 4. DirectMapSENet channels_last + BF16 smoke test on CPU
# ---------------------------------------------------------------------------
def test_directmap_senet_channels_last_bf16_cpu_smoke():
    torch.manual_seed(0)
    cfg = rec_config.ModelConfig(num_classes=12, stage_channels=(16, 32), blocks_per_stage=(1, 1), stem_channels=16)
    model = build_model(cfg).to(memory_format=torch.channels_last)
    x = torch.randn(4, cfg.in_channels, rec_config.IMAGE_SIZE, rec_config.IMAGE_SIZE).to(memory_format=torch.channels_last)
    y = torch.randint(0, cfg.num_classes, (4,))
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        logits = model(x)
        loss = criterion(logits, y)
    assert logits.shape == (4, cfg.num_classes)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.classifier.weight.grad is not None

    # Sync-free evaluate() smoke test.
    loader = [(x, y)]
    top1, topk = rec_evaluate(model, loader, device='cpu', topk=5, channels_last=True)
    assert 0.0 <= top1 <= topk <= 1.0


# ---------------------------------------------------------------------------
# 5. StrokeOutlineModel single step + PrefetchedBatchIterator CPU smoke test
# ---------------------------------------------------------------------------
def test_stroke_outline_model_single_step_and_prefetch_cpu():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    glyphs = []
    for k in (2, 3, 4, 2, 5, 3):
        glyphs.append({
            'inputs': rng.uniform(0.0, 1.0, size=(k, R.N, 2)).astype(np.float32),
            'centre': rng.uniform(0.0, 1.0, size=(k, R.N, 2)).astype(np.float32),
            'left': rng.uniform(0.01, 0.05, size=(k, R.N)).astype(np.float32),
            'right': rng.uniform(0.01, 0.05, size=(k, R.N)).astype(np.float32),
        })

    model = StrokeOutlineModel(d_model=32, layers=1, heads=4, dropout=0.0)
    opt = sm_train._make_adamw(model.parameters(), lr=1e-3, weight_decay=0.01, device=torch.device('cpu'))
    chunks = [glyphs[:3], glyphs[3:]]

    for workers in (0, 2):
        it = sm_train.PrefetchedBatchIterator(chunks, 'cpu', jitter=0.004, num_workers=workers, prefetch=2)
        total_loss = torch.zeros((), dtype=torch.float32)
        seen = 0
        for n_items, (inputs, mask, centre, left, right) in it:
            opt.zero_grad(set_to_none=True)
            loss = sm_train.loss_fn(model(inputs, mask), mask, centre, left, right)[0]
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            total_loss += loss.detach().float() * n_items
            seen += n_items
        assert seen == len(glyphs)
        assert math.isfinite(total_loss.item())


# ---------------------------------------------------------------------------
# 6. HandwritingRecognizer.warmup() with tiny fake model & ONNX fallback
# ---------------------------------------------------------------------------
def test_handwriting_recognizer_warmup_with_fake_model():
    import threading

    seen_shapes = []

    class TinyFakeNet(torch.nn.Module):
        def forward(self, x):
            seen_shapes.append(tuple(x.shape))
            return torch.zeros(x.shape[0], 4, dtype=x.dtype, device=x.device)

    fake_loaded = SimpleNamespace(
        model=TinyFakeNet(),
        data_cfg=SimpleNamespace(channels=3, image_size=16),
        device=torch.device('cpu'),
    )
    rec = HandwritingRecognizer.__new__(HandwritingRecognizer)
    rec.device = torch.device('cpu')
    rec.models = [fake_loaded]
    rec.lock = threading.Lock()

    assert rec.warmup() == 1
    assert seen_shapes == [(1, 3, 16, 16)]
    assert rec.warmup(batch_size=2) == 1
    assert seen_shapes == [(1, 3, 16, 16), (2, 3, 16, 16)]


def test_recognizer_warmup_and_missing_onnx_fallback(tmp_path):
    classes = [ord(c) for c in "我成在"]
    model_cfg = rec_config.ModelConfig(num_classes=len(classes), stage_channels=(16, 32), blocks_per_stage=(1, 1), stem_channels=16)
    data_cfg = rec_config.DataConfig()
    model = build_model(model_cfg)
    ckpt_path = tmp_path / "hw_model.pt"
    torch.save({
        'model_state': model.state_dict(),
        'ema_state': model.state_dict(),
        'classes': classes,
        'model_cfg': rec_config.config_to_dict(model_cfg),
        'data_cfg': rec_config.config_to_dict(data_cfg),
        'temperature': 1.0,
        'format': 1,
    }, ckpt_path)

    # Providing a non-existent onnx_path cleanly falls back to PyTorch.
    rec = HandwritingRecognizer(
        checkpoint_path=str(ckpt_path),
        device='cpu',
        onnx_path=str(tmp_path / "does_not_exist.onnx"),
    )
    assert rec.models[0]._ort_session is None
    assert rec.warmup() == 1
