"""Train the DirectMap SE-ResNet handwriting recognizer (PyTorch).

Usage
-----
Full training run (produces data/hw_model.<group>.pt)::

    python -m cnn_chinese_hw.recognizer.train

Fast smoke test on a tiny subset (verifies the whole pipeline end to end;
writes data/hw_model.<group>.smoke.pt, never the served checkpoint)::

    python -m cnn_chinese_hw.recognizer.train --smoke

Common overrides::

    python -m cnn_chinese_hw.recognizer.train --epochs 200 --batch-size 384

Training recipe (see docs/ARCHITECTURE.md for citations):
  * AdamW with decoupled weight decay (Loshchilov & Hutter, ICLR 2019)
  * cosine learning-rate schedule with linear warm-up (Loshchilov & Hutter,
    SGDR, ICLR 2017)
  * label smoothing (Szegedy et al., CVPR 2016; Müller et al., NeurIPS 2019)
  * automatic mixed precision (torch.amp)
  * exponential moving average of the weights for the evaluated model
  * early stopping on validation accuracy
"""

import math
import copy
import time
import inspect
import torch
import random
import argparse
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset, TensorDataset

from cnn_chinese_hw.recognizer import config
from cnn_chinese_hw.recognizer.model import build_model
from cnn_chinese_hw.recognizer.dataset import build_datasets
from cnn_chinese_hw.recognizer.sam import SAM, disable_running_stats, enable_running_stats


def seed_everything(seed: int):
    """Seed Python, NumPy and torch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id):
    # Give every DataLoader worker a distinct but deterministic seed, so the
    # on-the-fly augmentation is varied across workers yet reproducible.
    base = torch.initial_seed() % 2 ** 31
    random.seed(base + worker_id)
    np.random.seed((base + worker_id) % 2 ** 31)


def mixup_cutmix(x, y, train_cfg):
    """Apply Mixup (Zhang et al., ICLR 2018) or CutMix (Yun et al., ICCV 2019)
    to a batch with probability ``mix_prob``. Returns ``(x, y_a, y_b, lam)``;
    the mixed loss is ``lam*loss(y_a) + (1-lam)*loss(y_b)``. With no mixing,
    ``y_a == y_b`` and ``lam == 1``."""
    if ((train_cfg.mixup_alpha <= 0 and train_cfg.cutmix_alpha <= 0)
            or random.random() >= train_cfg.mix_prob):
        return x, y, y, 1.0

    perm = torch.randperm(x.size(0), device=x.device)
    use_cutmix = train_cfg.cutmix_alpha > 0 and (
        train_cfg.mixup_alpha <= 0 or random.random() < 0.5)

    if use_cutmix:
        lam = float(np.random.beta(train_cfg.cutmix_alpha, train_cfg.cutmix_alpha))
        h, w = x.shape[2], x.shape[3]
        r = math.sqrt(1.0 - lam)
        cw, ch = int(w * r), int(h * r)
        cx, cy = int(np.random.randint(w)), int(np.random.randint(h))
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (w * h))  # true mixed-area ratio
    else:
        lam = float(np.random.beta(train_cfg.mixup_alpha, train_cfg.mixup_alpha))
        x = lam * x + (1.0 - lam) * x[perm]

    return x, y, y[perm], lam


def make_balanced_sampler(train_ds, class_counts, beta):
    """WeightedRandomSampler that re-weights by the inverse *effective number*
    of samples per class (Cui et al., CVPR 2019): ``(1 - beta) / (1 - beta**n)``.
    Counters the imbalance from characters that appear in multiple scripts or
    have several hand-drawn copies."""
    eff_num = [(1.0 - beta ** max(n, 1)) / (1.0 - beta) for n in class_counts]
    class_w = [(1.0 / e) if e > 0 else 0.0 for e in eff_num]
    weights = [class_w[label] for label in train_ds.labels()]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


class ModelEMA:
    """Exponential moving average of model weights (the evaluated/exported copy).

    The decay is optionally warmed up -- ``min(decay, (1 + step)/(10 + step))``
    -- so the averaged model tracks the (rapidly improving) net closely at the
    start and only smooths heavily once training stabilises. This avoids the
    averaged weights lagging near random initialisation for the first epochs
    (Tarvainen & Valpola, "Mean teachers are better role models", NeurIPS 2017,
    arXiv:1703.01780)."""

    def __init__(self, model, decay=0.999, warmup=True):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.warmup = warmup
        self.step = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1 + self.step) / (10 + self.step))
        alpha = 1.0 - d
        ema_vals = self.ema.state_dict().values()
        model_vals = model.state_dict().values()
        groups = {}
        non_floats = []
        for ema_p, p in zip(ema_vals, model_vals):
            p_det = p.detach()
            if ema_p.dtype.is_floating_point and p_det.dtype == ema_p.dtype and p_det.device == ema_p.device:
                key = (ema_p.device, ema_p.dtype)
                pair = groups.get(key)
                if pair is None:
                    pair = ([], [])
                    groups[key] = pair
                pair[0].append(ema_p)
                pair[1].append(p_det)
            else:
                non_floats.append((ema_p, p_det))

        use_foreach = hasattr(torch, '_foreach_mul_') and hasattr(torch, '_foreach_add_')
        for ema_list, src_list in groups.values():
            if use_foreach and len(ema_list) > 1:
                try:
                    torch._foreach_mul_(ema_list, d)
                    torch._foreach_add_(ema_list, src_list, alpha=alpha)
                    continue
                except (RuntimeError, NotImplementedError, TypeError):
                    pass
            for ema_p, p_det in zip(ema_list, src_list):
                ema_p.mul_(d).add_(p_det, alpha=alpha)

        for ema_p, p_det in non_floats:
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(d).add_(p_det, alpha=alpha)
            else:
                ema_p.copy_(p_det)


def _split_param_groups(model, weight_decay: float):
    """Apply zero weight decay to 1D/BN/norm/bias/GRN parameters."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or name.endswith('.bias')
            or '.bn' in name
            or 'norm' in name.lower()
            or '.grn.' in name
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({'params': decay, 'weight_decay': weight_decay})
    if no_decay:
        groups.append({'params': no_decay, 'weight_decay': 0.0})
    return groups


def _prerender_dataset(ds):
    """Materialize a deterministic dataset (e.g. val_ds) into RAM."""
    n = len(ds)
    if n == 0:
        return ds
    xs = torch.empty((n, ds.cfg.channels, ds.cfg.image_size, ds.cfg.image_size), dtype=torch.float32)
    ys = torch.empty(n, dtype=torch.long)
    for idx in range(n):
        x, y = ds[idx]
        xs[idx] = x
        ys[idx] = y
    return TensorDataset(xs, ys)


def _adamw_supports_fused(device: str) -> bool:
    if device != 'cuda' or getattr(torch.version, 'hip', None) is not None:
        return False
    try:
        return 'fused' in inspect.signature(torch.optim.AdamW).parameters
    except (TypeError, ValueError):
        return False


def _make_adamw(params, lr: float, weight_decay: float, device: str):
    if _adamw_supports_fused(device):
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _select_amp(device: str, enabled: bool):
    """Return ``(amp_enabled, amp_dtype, use_grad_scaler)``."""
    if not (enabled and device == 'cuda'):
        return False, torch.float32, False
    bf16_ok = False
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
    except Exception:
        bf16_ok = False
    if bf16_ok:
        return True, torch.bfloat16, False
    return True, torch.float16, True


def make_scheduler(optimizer, train_cfg, steps_per_epoch):
    warmup_steps = train_cfg.warmup_epochs * steps_per_epoch
    total_steps = train_cfg.epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, loader, device, topk=10, channels_last=False,
             amp_enabled=False, amp_dtype=torch.bfloat16):
    """Returns ``(top1, topk)`` accuracy with sync-free device accumulation."""
    model.eval()
    dev = torch.device(device)
    top1 = torch.zeros((), device=dev, dtype=torch.long)
    topk_correct = torch.zeros((), device=dev, dtype=torch.long)
    total = 0
    for x, y in loader:
        if channels_last and dev.type == 'cuda' and x.ndim == 4:
            x = x.to(dev, memory_format=torch.channels_last, non_blocking=True)
        else:
            x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_enabled and dev.type == 'cuda')):
            logits = model(x)
        k = min(topk, logits.shape[1])
        _, pred_k = logits.topk(k, dim=1)
        correct = pred_k == y[:, None]
        top1 += correct[:, 0].sum()
        topk_correct += correct.any(dim=1).sum()
        total += int(y.size(0))
    total = max(total, 1)
    return top1.item() / total, topk_correct.item() / total


def save_checkpoint(path, model, ema, store, model_cfg, data_cfg,
                    val_top1, val_topk, epoch):
    torch.save({
        'model_state': model.state_dict(),
        'ema_state': ema.ema.state_dict() if ema is not None else None,
        'classes': store.classes,
        'model_cfg': config.config_to_dict(model_cfg),
        'data_cfg': config.config_to_dict(data_cfg),
        'val_acc': val_top1,
        'val_topk': val_topk,
        'epoch': epoch,
        'temperature': 1.0,   # replaced by post-hoc calibration after training
        'format': 1,
    }, path)


def calibrate_checkpoint(path, val_loader, device, *, partition_metadata=None,
                         channels_last=False):
    """Post-hoc temperature scaling (Guo et al., "On Calibration of Modern
    Neural Networks", ICML 2017, arXiv:1706.04599). Fits a single scalar T that
    divides the logits and fits held-out negative log likelihood. A positive T
    preserves single-model candidate ordering. This does not establish writer,
    device or unfinished-prefix calibration; the partition scope is recorded.
    The fitted T is written back into the checkpoint."""
    import os
    if not os.path.exists(path):
        return
    dev = torch.device(device)
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    model = build_model(config.ModelConfig(**ckpt['model_cfg']))
    if channels_last and dev.type == 'cuda':
        model = model.to(dev, memory_format=torch.channels_last)
    else:
        model = model.to(dev)
    model.load_state_dict(ckpt.get('ema_state') or ckpt['model_state'])
    model.eval()

    logits_all, labels_all = [], []
    with torch.no_grad():
        for x, y in val_loader:
            if channels_last and dev.type == 'cuda' and x.ndim == 4:
                x = x.to(dev, memory_format=torch.channels_last, non_blocking=True)
            else:
                x = x.to(dev, non_blocking=True)
            logits_all.append(model(x).float().cpu())
            labels_all.append(y)
    if not logits_all:
        return
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)

    log_T = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS(
        [log_T], lr=0.1, max_iter=100, line_search_fn="strong_wolfe"
    )
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / log_T.exp().clamp(1e-3, 100.0), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    t = float(log_T.detach().exp().clamp(1e-3, 100.0))
    ckpt['temperature'] = t
    ckpt['temperature_calibration'] = {
        'method': 'temperature_nll',
        'scope': 'heldout_corpus' if partition_metadata else 'unverified_partition',
        'partition': partition_metadata,
        'sample_count': int(labels.numel()),
        'writer_independence': 'unavailable',
        'device_independence': 'unavailable',
    }
    torch.save(ckpt, path)
    print(f"Calibration: fitted temperature T={t:.3f}; updated checkpoint.")


def train(data_cfg, model_cfg, train_cfg, cache=True,
          channels_last=True, compile_model=False):
    seed_everything(train_cfg.seed)
    generator = torch.Generator().manual_seed(train_cfg.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_channels_last = bool(channels_last and device == 'cuda')
    print(f"Device: {device} (channels_last={use_channels_last})")

    # A small-sample (--smoke) run gets its own file: the toy model must never
    # replace the checkpoint the recognizer serves.
    ckpt_path = config.checkpoint_path_for(data_cfg.license_group,
                                           smoke=data_cfg.small_sample_only)
    store, train_ds, val_ds = build_datasets(data_cfg, cache=cache)
    from cnn_chinese_hw.recognizer.calibration import split_calibration_samples
    from dataclasses import asdict
    partitions = split_calibration_samples(store.train_samples, store.val_samples, seed=train_cfg.seed)
    model_cfg.num_classes = store.num_classes

    if train_cfg.balanced_sampling:
        sampler = make_balanced_sampler(train_ds, store.class_counts, train_cfg.cb_beta)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    pin = (device == 'cuda')
    persist = data_cfg.num_workers > 0
    val_ram_ds = _prerender_dataset(val_ds)
    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=shuffle,
        sampler=sampler, num_workers=data_cfg.num_workers,
        pin_memory=pin, drop_last=True,
        persistent_workers=persist,
        worker_init_fn=_worker_init_fn, generator=generator,
    )
    val_loader = DataLoader(
        Subset(val_ram_ds, partitions.selection), batch_size=train_cfg.batch_size,
        shuffle=False, num_workers=0, pin_memory=pin, persistent_workers=False,
    )
    calibration_loader = DataLoader(
        Subset(val_ram_ds, partitions.calibration), batch_size=train_cfg.batch_size,
        shuffle=False, num_workers=0, pin_memory=pin, persistent_workers=False,
    )
    test_loader = DataLoader(
        Subset(val_ram_ds, partitions.test), batch_size=train_cfg.batch_size,
        shuffle=False, num_workers=0, pin_memory=pin, persistent_workers=False,
    )
    print(f"Held-out corpus: selection={len(partitions.selection)} calibration={len(partitions.calibration)} "
          f"test={len(partitions.test)} training_duplicates_excluded={len(partitions.excluded_training_duplicates)}; "
          "writer/device independence unavailable")

    model = build_model(model_cfg)
    if use_channels_last:
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    print(f"Model: {model.num_parameters() / 1e6:.2f}M params, "
          f"{model_cfg.num_classes} classes")

    param_groups = _split_param_groups(model, train_cfg.weight_decay)
    amp_enabled, amp_dtype, use_scaler = _select_amp(device, train_cfg.amp)
    if train_cfg.sam:
        if amp_enabled and amp_dtype != torch.bfloat16:
            amp_enabled, amp_dtype, use_scaler = False, torch.float32, False
        optimizer = SAM(param_groups, torch.optim.AdamW,
                        rho=train_cfg.sam_rho, adaptive=train_cfg.sam_adaptive,
                        lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        print(f"Optimizer: SAM(AdamW) rho={train_cfg.sam_rho} "
              f"adaptive={train_cfg.sam_adaptive} "
              f"(amp={'bf16' if amp_enabled else 'off'})")
    else:
        optimizer = _make_adamw(
            param_groups, lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay, device=device,
        )

    scheduler = make_scheduler(optimizer, train_cfg, len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg.label_smoothing)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    ema = ModelEMA(model, train_cfg.ema_decay, warmup=train_cfg.ema_warmup)

    train_model = model
    if compile_model and hasattr(torch, 'compile'):
        try:
            train_model = torch.compile(model, mode="default")
            print("Compiled model with torch.compile(mode='default')")
        except (RuntimeError, TypeError, NotImplementedError) as exc:
            print(f"torch.compile unavailable ({exc}); continuing eager.")
            train_model = model

    def mixed_loss(out, y_a, y_b, lam):
        return lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)

    best_topk = 0.0
    epochs_no_improve = 0
    saved = False

    for epoch in range(train_cfg.epochs):
        train_model.train()
        t0 = time.time()
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        for i, (x, y) in enumerate(train_loader):
            if use_channels_last and x.ndim == 4:
                x = x.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            x, y_a, y_b, lam = mixup_cutmix(x, y, train_cfg)

            if train_cfg.sam:
                # Two passes: ascent to the worst-case nearby point, then the
                # real descent step computed there (Foret et al., ICLR 2021).
                enable_running_stats(model)
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                    loss = mixed_loss(train_model(x), y_a, y_b, lam)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optimizer.first_step(zero_grad=True)

                disable_running_stats(model)  # don't double-count BN stats
                try:
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                        mixed_loss(train_model(x), y_a, y_b, lam).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                    optimizer.second_step(zero_grad=True)
                finally:
                    enable_running_stats(model)
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                    loss = mixed_loss(train_model(x), y_a, y_b, lam)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                    optimizer.step()

            scheduler.step()
            ema.update(model)
            running_loss += loss.detach().float()

        epoch_loss = running_loss.item() / max(len(train_loader), 1)
        val_top1, val_topk = evaluate(
            ema.ema, val_loader, device, train_cfg.topk,
            channels_last=use_channels_last,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        lr_now = scheduler.get_last_lr()[0]
        print(f"epoch {epoch + 1:3d}/{train_cfg.epochs} "
              f"loss={epoch_loss:.4f} "
              f"val_top1={val_top1:.4f} val_top{train_cfg.topk}={val_topk:.4f} "
              f"lr={lr_now:.2e} ({time.time() - t0:.1f}s)")

        # Select on top-k: an IME is judged by whether the character is in the
        # candidate list, not only when it is ranked first.
        if val_topk > best_topk:
            best_topk = val_topk
            epochs_no_improve = 0
            save_checkpoint(ckpt_path, model, ema, store,
                            model_cfg, data_cfg, val_top1, val_topk, epoch)
            saved = True
            print(f"  -> saved checkpoint (val_top{train_cfg.topk}={val_topk:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= train_cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1} "
                      f"(best val_top{train_cfg.topk}={best_topk:.4f})")
                break

    # Only calibrate a checkpoint written by this run: a file already at
    # ckpt_path belongs to an earlier run with its own label space.
    if not saved:
        print(f"No checkpoint saved (val_top{train_cfg.topk} never rose above 0); "
              f"leaving {ckpt_path} untouched.")
        return best_topk

    # Never fit a temperature on checkpoint-selection observations. The test
    # partition is evaluated once, after both selection and calibration finish.
    calibrate_checkpoint(
        ckpt_path, calibration_loader, device,
        partition_metadata=asdict(partitions),
        channels_last=use_channels_last,
    )
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get('ema_state') or checkpoint['model_state'])
    test_top1, test_topk = evaluate(
        model, test_loader, device, train_cfg.topk,
        channels_last=use_channels_last,
        amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )
    checkpoint['heldout_test'] = {'top1': test_top1, 'topk': test_topk, 'k': train_cfg.topk,
        'sample_count': len(partitions.test), 'partition_sha256': partitions.partition_sha256,
        'writer_independence': 'unavailable', 'device_independence': 'unavailable'}
    torch.save(checkpoint, ckpt_path)
    print(f"Locked corpus test: top1={test_top1:.4f} top{train_cfg.topk}={test_topk:.4f}")

    print(f"Done. Best val_top{train_cfg.topk}={best_topk:.4f}. "
          f"Checkpoint: {ckpt_path}")
    return best_topk


def main():
    data_cfg, model_cfg, train_cfg = config.default_configs()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=train_cfg.epochs)
    p.add_argument('--batch-size', type=int, default=train_cfg.batch_size)
    p.add_argument('--lr', type=float, default=train_cfg.lr)
    p.add_argument('--workers', type=int, default=data_cfg.num_workers)
    p.add_argument('--license-group', choices=list(config.LICENSE_GROUPS),
                   default=data_cfg.license_group,
                   help="which license group to train into its own checkpoint "
                        "(permissive = Tomoe+MakeMeAHanzi; ccbysa = KanjiVG)")
    p.add_argument('--sam', action='store_true',
                   help="use Sharpness-Aware Minimization (slower, opt-in)")
    p.add_argument('--compile', action='store_true',
                   help="compile the model with torch.compile(mode='default')")
    p.add_argument('--no-channels-last', action='store_true',
                   help="disable channels_last memory format on GPU")
    p.add_argument('--no-cache', action='store_true',
                   help="don't read/write the parsed-stroke cache")
    p.add_argument('--smoke', action='store_true',
                   help="tiny subset + few epochs to verify the pipeline")
    args = p.parse_args()

    train_cfg.epochs = args.epochs
    train_cfg.batch_size = args.batch_size
    train_cfg.lr = args.lr
    train_cfg.sam = args.sam
    data_cfg.num_workers = args.workers
    data_cfg.license_group = args.license_group

    if args.smoke:
        data_cfg.small_sample_only = True
        data_cfg.small_sample_size = 60
        data_cfg.augmentations_per_sample = 4
        train_cfg.batch_size = min(train_cfg.batch_size, 16)
        train_cfg.epochs = 3
        train_cfg.warmup_epochs = 1
        train_cfg.early_stop_patience = 99

    train(data_cfg, model_cfg, train_cfg, cache=not args.no_cache,
          channels_last=not args.no_channels_last, compile_model=args.compile)


if __name__ == '__main__':
    main()
