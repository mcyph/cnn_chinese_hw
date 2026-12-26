"""Train the stroke outline model and report held-out glyph IoU.

    python -m cnn_chinese_hw.stroke_model.train [--epochs 200] [--device cuda] [--synthetic]

``--synthetic`` adds, each epoch, freshly drawn Tomoe-style inputs made from
train-split outline glyphs (``stroke_model.synthetic``), ``--synthetic-ratio``
times as many as the real training pairs. Evaluation stays on real Tomoe.

The baseline is a uniform-width stroke along Tomoe's own points whose glyph box
is fitted to the true outline's box: today's renderer, generously given the
true proportions it cannot know. The model gets no such help.
"""
import argparse
import hashlib
import inspect
import json
import math
import queue
import random
import threading
import time

import numpy as np
import torch

from . import dataset as D
from . import representation as R
from . import synthetic as S
from .infer import CHECKPOINT
from .model import StrokeOutlineModel
BASELINE_HALF_WIDTH = 30 / 1024


def _adamw_supports_fused(device: torch.device) -> bool:
    if device.type != 'cuda' or getattr(torch.version, 'hip', None) is not None:
        return False
    try:
        return 'fused' in inspect.signature(torch.optim.AdamW).parameters
    except (TypeError, ValueError):
        return False


def _make_adamw(params, lr: float, weight_decay: float, device: torch.device):
    if _adamw_supports_fused(device):
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _select_amp(device: torch.device, enabled: bool = True):
    """Return ``(amp_enabled, amp_dtype, use_grad_scaler)``."""
    if not (enabled and device.type == 'cuda'):
        return False, torch.float32, False
    bf16_ok = False
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
    except Exception:
        bf16_ok = False
    if bf16_ok:
        return True, torch.bfloat16, False
    return True, torch.float16, True


def _apply_gpu_jitter(inputs: torch.Tensor, mask: torch.Tensor, jitter: float) -> torch.Tensor:
    if jitter <= 0.0:
        return inputs
    noise = torch.randn_like(inputs) * jitter
    return inputs + noise * mask[..., None, None].to(inputs.dtype)


def _pack_batch_cpu(glyphs, pin_memory: bool = False):
    s = max(len(g['inputs']) for g in glyphs)
    shape = (len(glyphs), s, R.N)
    inputs = np.zeros(shape + (2,), np.float32)
    centre = np.zeros(shape + (2,), np.float32)
    left = np.zeros(shape, np.float32)
    right = np.zeros(shape, np.float32)
    mask = np.zeros(shape[:2], bool)
    for i, g in enumerate(glyphs):
        k = len(g['inputs'])
        inputs[i, :k], centre[i, :k], left[i, :k], right[i, :k] = g['inputs'], g['centre'], g['left'], g['right']
        mask[i, :k] = True
    tensors = (
        torch.from_numpy(inputs),
        torch.from_numpy(mask),
        torch.from_numpy(centre),
        torch.from_numpy(left),
        torch.from_numpy(right),
    )
    if pin_memory:
        tensors = tuple(t.pin_memory() for t in tensors)
    return tensors


def batch(glyphs, device, jitter=0.0):
    dev = torch.device(device)
    pin = (dev.type == 'cuda')
    inputs, mask, centre, left, right = _pack_batch_cpu(glyphs, pin_memory=pin)
    inputs = inputs.to(dev, non_blocking=pin)
    mask = mask.to(dev, non_blocking=pin)
    centre = centre.to(dev, non_blocking=pin)
    left = left.to(dev, non_blocking=pin)
    right = right.to(dev, non_blocking=pin)
    if jitter:
        inputs = _apply_gpu_jitter(inputs, mask, float(jitter))
    return inputs, mask, centre, left, right


_SENTINEL = object()


class PrefetchedBatchIterator:
    """Background-threaded batch generator with bounded prefetch queue.

    Uses threads rather than forked processes so numba ``nogil=True`` kernels
    and in-memory glyph lists incur zero IPC pickling overhead.
    """

    def __init__(self, batch_items, device, jitter=0.0, num_workers: int = 1,
                 prefetch: int = 4, materialize_fn=None):
        self.batch_items = list(batch_items)
        self.device = torch.device(device)
        self.jitter = float(jitter)
        self.num_workers = max(0, int(num_workers))
        self.prefetch = max(1, int(prefetch))
        self.materialize_fn = materialize_fn

    def _build_cpu(self, item):
        glyphs = self.materialize_fn(item) if self.materialize_fn is not None else item
        return len(glyphs), _pack_batch_cpu(glyphs, pin_memory=(self.device.type == 'cuda'))

    def _to_device(self, n_items, cpu_tensors):
        non_blocking = (self.device.type == 'cuda')
        inputs, mask, centre, left, right = (
            t.to(self.device, non_blocking=non_blocking) for t in cpu_tensors
        )
        if self.jitter:
            inputs = _apply_gpu_jitter(inputs, mask, self.jitter)
        return n_items, (inputs, mask, centre, left, right)

    def __iter__(self):
        if self.num_workers == 0 or len(self.batch_items) <= 1:
            for item in self.batch_items:
                n_items, cpu_tensors = self._build_cpu(item)
                yield self._to_device(n_items, cpu_tensors)
            return

        work_q: queue.Queue = queue.Queue()
        out_q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop_event = threading.Event()
        errors = []
        err_lock = threading.Lock()
        for item in self.batch_items:
            work_q.put(item)

        def worker():
            while not stop_event.is_set():
                try:
                    item = work_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    result = self._build_cpu(item)
                except BaseException as exc:
                    with err_lock:
                        errors.append(exc)
                    stop_event.set()
                    return
                while not stop_event.is_set():
                    try:
                        out_q.put(result, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        def coordinator():
            threads = [threading.Thread(target=worker, daemon=True) for _ in range(self.num_workers)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            out_q.put(_SENTINEL)

        coord = threading.Thread(target=coordinator, daemon=True)
        coord.start()
        try:
            while True:
                item = out_q.get()
                if item is _SENTINEL:
                    break
                n_items, cpu_tensors = item
                yield self._to_device(n_items, cpu_tensors)
            with err_lock:
                if errors:
                    raise errors[0]
        finally:
            stop_event.set()
            # Drain to unblock any worker waiting on out_q.put before join.
            while coord.is_alive():
                try:
                    out_q.get(timeout=0.05)
                except queue.Empty:
                    continue
            coord.join(timeout=1.0)


def loss_fn(pred, mask, centre, left, right):
    pc, pl, pr = pred
    m = mask[..., None].float()
    n = (m.sum() * R.N).clamp_min(1.0)
    l_centre = ((pc - centre).abs().sum(-1) * m).sum() / n
    l_width = (((pl - left).abs() + (pr - right).abs()) * m).sum() / n
    return (l_centre + l_width) * 1024, l_centre * 1024, l_width * 1024


def glyph_polygons(centre, left, right):
    return [R.decode_polygon(c * 1024, l * 1024, r * 1024) for c, l, r in zip(centre, left, right)]


def baseline_polygons(g):
    """Uniform-width Tomoe strokes, glyph box fitted to the true outline's."""
    pts = np.concatenate(g['inputs'])
    lo, hi = pts.min(0), pts.max(0)
    gt = np.concatenate(g['centre'])
    glo, ghi = gt.min(0), gt.max(0)
    scale = (ghi - glo) / np.where(hi - lo < 1e-6, 1, hi - lo)
    out = []
    for s in g['inputs']:
        c = (s - lo) * scale + glo
        w = np.full(R.N, BASELINE_HALF_WIDTH)
        out.append(R.decode_polygon(c * 1024, w * 1024, w * 1024))
    return out


def _raster_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


@torch.inference_mode()
def evaluate(model, glyphs, device, amp_enabled=False, amp_dtype=torch.bfloat16,
             eval_cache=None):
    model.eval()
    dev = torch.device(device)
    ious, base = [], []
    loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
    for i in range(0, len(glyphs), 64):
        chunk = glyphs[i:i + 64]
        inputs, mask, centre, left, right = batch(chunk, dev)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_enabled and dev.type == 'cuda')):
            pred = model(inputs, mask)
        loss_sum += loss_fn(pred, mask, centre, left, right)[0].detach().float() * len(chunk)
        pc, pl, pr = (p.float().cpu().numpy() for p in pred)
        for j, g in enumerate(chunk):
            k = len(g['inputs'])
            cache_key = i + j
            cached = eval_cache.get(cache_key) if eval_cache is not None else None
            if cached is None:
                truth_raster = R.raster(glyph_polygons(g['centre'], g['left'], g['right']))
                base_iou = _raster_iou(truth_raster, R.raster(baseline_polygons(g)))
                cached = (truth_raster, base_iou)
                if eval_cache is not None:
                    eval_cache[cache_key] = cached
            truth_raster, base_iou = cached
            pred_raster = R.raster(glyph_polygons(pc[j, :k], pl[j, :k], pr[j, :k]))
            ious.append(_raster_iou(truth_raster, pred_raster))
            base.append(base_iou)
    model.train()
    return {'loss_em': loss_sum.item() / max(len(glyphs), 1),
            'iou': float(np.mean(ious)) if ious else 0.0,
            'baseline_iou': float(np.mean(base)) if base else 0.0,
            'iou_p10': float(np.percentile(ious, 10)) if ious else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=CHECKPOINT)
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--synthetic-ratio', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--prefetch', type=int, default=4)
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--no-amp', action='store_true')
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    dev = torch.device(args.device)
    if dev.type == 'cuda' and getattr(torch.version, 'hip', None) is not None:
        # Avoid ROCm gfx1100 SDPA hazard by keeping eager attention.
        if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
            torch.backends.cuda.enable_mem_efficient_sdp(False)

    glyphs = D.load()
    train = [g for g in glyphs if g['split'] == 'train']
    val = [g for g in glyphs if g['split'] == 'val']
    test = [g for g in glyphs if g['split'] == 'test']
    synth = S.load() if args.synthetic else []
    rng = np.random.default_rng(args.seed)
    print(f'pairs: train {len(train)}, val {len(val)}, test {len(test)}; synthetic glyphs {len(synth)}', flush=True)

    model = StrokeOutlineModel().to(dev)
    train_model = model
    if args.compile and hasattr(torch, 'compile'):
        try:
            train_model = torch.compile(model, dynamic=True)
            print("compiled StrokeOutlineModel with torch.compile(dynamic=True)", flush=True)
        except (RuntimeError, TypeError, NotImplementedError) as exc:
            print(f"torch.compile unavailable ({exc}); continuing eager", flush=True)
            train_model = model

    opt = _make_adamw(model.parameters(), lr=args.lr, weight_decay=0.01, device=dev)
    amp_enabled, amp_dtype, use_scaler = _select_amp(dev, enabled=not args.no_amp)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    if args.epochs <= 0:
        print("epochs <= 0; nothing to train.", flush=True)
        return

    n_synth = min(len(synth), int(len(train) * args.synthetic_ratio)) if synth else 0
    per_epoch = len(train) + n_synth
    steps = max(1, args.epochs * math.ceil(per_epoch / max(args.batch, 1)))
    warm = min(1000, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))

    def _materialize_batch(items):
        out = []
        for kind, payload in items:
            if kind == 'real':
                out.append(payload)
            else:
                idx, sample_seed = payload
                out.append(S.sample(synth[idx], np.random.default_rng(sample_seed)))
        return out

    val_cache = {}
    test_cache = {}
    best, history, t0 = None, [], time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_specs = [('real', g) for g in train]
        if n_synth > 0:
            picks = rng.choice(len(synth), n_synth, replace=False)
            seeds = rng.integers(0, 1 << 62, size=n_synth)
            epoch_specs += [('synth', (int(idx), int(sd))) for idx, sd in zip(picks, seeds)]
        # Similar stroke counts per batch keep padding low without running
        # S.sample() on the main thread.
        order = sorted(
            range(len(epoch_specs)),
            key=lambda i: (
                len(epoch_specs[i][1]['inputs'])
                if epoch_specs[i][0] == 'real'
                else len(synth[epoch_specs[i][1][0]]['medians'])
            ) + random.random() * 4,
        )
        batch_lists = [[epoch_specs[i] for i in order[j:j + args.batch]]
                       for j in range(0, len(order), args.batch)]
        random.shuffle(batch_lists)
        loader = PrefetchedBatchIterator(
            batch_lists, dev, jitter=0.004,
            num_workers=args.workers, prefetch=args.prefetch,
            materialize_fn=_materialize_batch,
        )
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        for n_items, (inputs, mask, centre, left, right) in loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                loss = loss_fn(train_model(inputs, mask), mask, centre, left, right)[0]
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            total_loss += loss.detach().float() * n_items
        if epoch % 20 == 0 or epoch == args.epochs:
            metrics = evaluate(
                train_model, val, dev,
                amp_enabled=amp_enabled, amp_dtype=amp_dtype, eval_cache=val_cache,
            )
            history.append({'epoch': epoch, 'train_loss_em': total_loss.item() / max(len(epoch_specs), 1), **metrics})
            print(json.dumps(history[-1]), f'{time.time() - t0:.0f}s', flush=True)
            if best is None or metrics['iou'] > best[0]:
                best = (metrics['iou'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)
    if best is None:
        print("No evaluation checkpoint recorded; skipping save.", flush=True)
        return
    model.load_state_dict(best[1])
    test_metrics = evaluate(
        model, test, dev,
        amp_enabled=amp_enabled, amp_dtype=amp_dtype, eval_cache=test_cache,
    )
    print('best epoch', best[2], 'test', json.dumps(test_metrics), flush=True)
    with open(D.CACHE, 'rb') as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()
    torch.save({'state_dict': best[1], 'epoch': best[2], 'val': history, 'test': test_metrics,
                'pairs_sha256': data_hash, 'args': vars(args), 'n': R.N}, args.out)
    print('saved', args.out)


if __name__ == '__main__':
    main()
