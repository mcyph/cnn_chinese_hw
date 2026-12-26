"""Inference-time handwriting recognizer (PyTorch).

Loads one or more checkpoints produced by ``train.py`` and turns a list of
online strokes into ranked character candidates. This is the PyTorch
replacement for the old ``TFLiteRecognizer`` and keeps the same public method,
``get_candidates_list(strokes_list, n_cands) -> [(score, ordinal), ...]``.

Ensemble of license-separated models
-------------------------------------
To avoid co-mingling incompatibly-licensed training corpora in one set of
weights (see ``config.LICENSE_GROUPS`` and ``THIRD_PARTY_DATA.md``), the project
trains a separate checkpoint per license group. At inference those models are
combined here by **summing their temperature-calibrated probabilities** over the
union of their class sets, then renormalising. Because each model's softmax sums
to 1 and we divide by the model count, the combined scores still form a proper
distribution that sums to 1. Each weight file stays separately licensed; only
their numeric outputs meet, at runtime.

When constructed with an explicit ``checkpoint_path`` a single model is used
(the original behaviour). With no path, all available per-group checkpoints
(``hw_model.<group>.pt``) are discovered and ensembled, falling back to the
legacy single ``hw_model.pt`` if no split checkpoints exist.
"""

import os
import torch
import threading
import torch.nn.functional as F

from cnn_chinese_hw.recognizer import config
from cnn_chinese_hw.recognizer.model import build_model
from cnn_chinese_hw.recognizer.config import DataConfig, ModelConfig
from cnn_chinese_hw.stroke_tools.HWDataAugmenter import HWStrokesAugmenter


_MISSING_MODEL_MSG = (
    "No trained checkpoint found at {path}.\n"
    "Train one first with:\n"
    "    python -m cnn_chinese_hw.recognizer.train --license-group permissive\n"
    "    python -m cnn_chinese_hw.recognizer.train --license-group ccbysa\n"
    "(or `--smoke` for a quick pipeline check)."
)


def discover_checkpoints():
    """Existing per-group checkpoints, else the legacy single checkpoint."""
    paths = [config.checkpoint_path_for(g) for g in config.LICENSE_GROUPS]
    paths = [p for p in paths if os.path.exists(p)]
    if paths:
        return paths
    if os.path.exists(config.CHECKPOINT_PATH):
        return [config.CHECKPOINT_PATH]
    return []


class _LoadedModel:
    """One checkpoint: its network, class list and calibration temperature."""

    def __init__(self, path, device, use_ema=True, compile_model=False, onnx_path=None):
        self.path = path
        self.device = torch.device(device)
        self.use_channels_last = (self.device.type == 'cuda')
        self._compiled = False
        self._ort_session = None
        self._ort_input_name = None
        self._ort_output_name = None

        from iso_tools.inference.artifacts import LoadIdentity
        identity = LoadIdentity(path, 'torch')
        # The checkpoint contains only tensors + plain containers, so it loads
        # under the safe (weights_only) unpickler.
        ckpt = torch.load(path, map_location=self.device, weights_only=True)

        self.classes = list(ckpt['classes'])
        self.data_cfg = DataConfig(**ckpt['data_cfg'])
        model_cfg = ModelConfig(**ckpt['model_cfg'])

        model = build_model(model_cfg)
        if self.use_channels_last:
            model = model.to(self.device, memory_format=torch.channels_last)
        else:
            model = model.to(self.device)
        self.model = model
        state = ckpt.get('ema_state') if use_ema else None
        self.model.load_state_dict(state or ckpt['model_state'])
        self.model.eval()

        # Post-hoc calibration temperature (Guo et al., ICML 2017); 1.0 = none.
        self.temperature = float(ckpt.get('temperature', 1.0)) or 1.0
        self.inference_identity = identity.complete(self.model)

        if onnx_path is not None and self.device.type == 'cpu':
            self._init_onnx_session(onnx_path)

        if compile_model and self._ort_session is None and hasattr(torch, 'compile'):
            try:
                self.model = torch.compile(self.model, mode="default")
                self._compiled = True
            except (RuntimeError, TypeError, NotImplementedError):
                self._compiled = False

    def _init_onnx_session(self, onnx_path):
        if not os.path.exists(onnx_path):
            return False
        try:
            import onnxruntime as ort
        except ImportError:
            return False
        try:
            session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if not inputs or not outputs:
                return False
            self._ort_session = session
            self._ort_input_name = inputs[0].name
            self._ort_output_name = outputs[0].name
            # Release PyTorch weights once the ORT session takes over serving.
            self.model = None
            return True
        except Exception:
            self._ort_session = None
            return False

    @torch.inference_mode()
    def _forward_logits(self, x):
        if self._ort_session is not None:
            x_np = x.detach().cpu().contiguous().numpy().astype('float32', copy=False)
            out = self._ort_session.run([self._ort_output_name], {self._ort_input_name: x_np})[0]
            return torch.from_numpy(out)
        if self.use_channels_last and x.ndim == 4:
            x = x.to(self.device, memory_format=torch.channels_last)
        else:
            x = x.to(self.device)
        return self.model(x)

    @torch.inference_mode()
    def warmup(self, batch_size: int = 1):
        """Run one dummy forward pass to eliminate cold-start latency."""
        b = max(1, int(batch_size))
        channels = getattr(self.data_cfg, 'channels', config.CHANNELS)
        image_size = getattr(self.data_cfg, 'image_size', config.IMAGE_SIZE)
        dummy = torch.zeros((b, channels, image_size, image_size), dtype=torch.float32)
        return self._forward_logits(dummy)

    @torch.inference_mode()
    def probs(self, x):
        """Mean calibrated probability over the (possibly TTA-augmented) batch,
        one value per class in ``self.classes``."""
        logits = self._forward_logits(x)
        return F.softmax(logits / self.temperature, dim=1).mean(dim=0).cpu()


class HandwritingRecognizer:
    def __init__(self, checkpoint_path=None, device='cpu', use_ema=True,
                 compile_model: bool = False, onnx_path=None):
        if checkpoint_path is not None:
            paths = [checkpoint_path]
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    _MISSING_MODEL_MSG.format(path=checkpoint_path))
        else:
            paths = discover_checkpoints()
            if not paths:
                raise FileNotFoundError(
                    _MISSING_MODEL_MSG.format(path=config.CHECKPOINT_PATH))

        self.device = torch.device(device)

        def _onnx_for(idx, pt_path):
            if isinstance(onnx_path, dict):
                return onnx_path.get(pt_path)
            if isinstance(onnx_path, (list, tuple)):
                return onnx_path[idx] if idx < len(onnx_path) else None
            if onnx_path is not None:
                return onnx_path if len(paths) == 1 else None
            if pt_path.endswith('.pt'):
                sibling = pt_path[:-3] + '.onnx'
                if os.path.exists(sibling):
                    return sibling
            return None

        self.models = [
            _LoadedModel(p, device, use_ema, compile_model=compile_model,
                         onnx_path=_onnx_for(i, p))
            for i, p in enumerate(paths)
        ]

        # Global vocabulary = union of every model's classes, and, per model, a
        # tensor mapping its local class index -> global vocab index. Lets us
        # accumulate each model's probabilities with a single index_add_.
        ord_to_global = {}
        self.vocab = []
        for m in self.models:
            for o in m.classes:
                if o not in ord_to_global:
                    ord_to_global[o] = len(self.vocab)
                    self.vocab.append(o)
        for m in self.models:
            m.global_idx = torch.tensor([ord_to_global[o] for o in m.classes],
                                        dtype=torch.long)

        # Back-compat attribute (single-model callers read it); for an ensemble
        # it is the first model's temperature.
        self.temperature = self.models[0].temperature
        # Inference is single-instance and may be called from request threads.
        self.lock = threading.Lock()

    @torch.inference_mode()
    def warmup(self, batch_size: int = 1) -> int:
        """Execute one dummy forward pass per loaded model to avoid cold-start stalls."""
        b = max(1, int(batch_size))
        warmed = 0
        with self.lock:
            for loaded in self.models:
                if hasattr(loaded, 'warmup'):
                    loaded.warmup(batch_size=b)
                else:
                    data_cfg = getattr(loaded, 'data_cfg', None)
                    channels = getattr(data_cfg, 'channels', config.CHANNELS)
                    image_size = getattr(data_cfg, 'image_size', config.IMAGE_SIZE)
                    dev = torch.device(getattr(loaded, 'device', self.device))
                    dummy = torch.zeros((b, channels, image_size, image_size), dtype=torch.float32)
                    if dev.type == 'cuda':
                        dummy = dummy.to(dev, memory_format=torch.channels_last)
                    else:
                        dummy = dummy.to(dev)
                    loaded.model(dummy)
                warmed += 1
        return warmed

    @torch.inference_mode()
    def infer_logits(self, strokes_list):
        """Native per-checkpoint logits, before temperature scaling or ensembling.

        One deterministic render is used. Each checkpoint retains its own
        vocabulary; combining the distributions is a caller decision.
        """
        from iso_tools.inference.arrays import TensorOutput, tensor_spec
        from iso_tools.inference.types import ClassifierEvidence, ClassifierModel, Vocabulary, identity
        arrays, specs, models = {}, [], []
        strokes_list = [s for s in strokes_list if s]
        aug = HWStrokesAugmenter(strokes_list, find_vertices=True)
        renders = {}
        with self.lock:
            for index, loaded in enumerate(self.models):
                size = loaded.data_cfg.image_size
                if size not in renders:
                    renders[size] = self._encode(aug, size, do_augment=False)
                name = f"logits_{index}"
                values = loaded._forward_logits(renders[size])[0].float().cpu().numpy()
                arrays[name] = values
                specs.append(tensor_spec(name, values, ("vocabulary",), "native_logits"))
                models.append(ClassifierModel(loaded.inference_identity,
                    Vocabulary(tuple(chr(o) for o in loaded.classes)), name, loaded.temperature))
        return TensorOutput(ClassifierEvidence(tuple(models), tuple(specs),
            ("deterministic_stroke_raster", "divide_255", "no_tta")), arrays)

    @property
    def classes(self):
        return self.vocab

    def _encode(self, aug, image_size, do_augment):
        rastered = aug.raster_strokes(image_size=image_size, do_augment=do_augment)
        x = torch.from_numpy(rastered).permute(2, 0, 1).float().div_(255.0)
        return x.unsqueeze(0)

    @torch.inference_mode()
    def get_candidates_list(self, strokes_list, n_cands=20, tta=0):
        """Rank character candidates for a set of online strokes.

        :param strokes_list: ``[[(x, y), ...], ...]`` (one inner list per stroke)
        :param n_cands: number of candidates to return
        :param tta: number of extra randomly-augmented renders to average over
                    (test-time augmentation). 0 = a single clean render (fast,
                    the default for low-latency serving). Averaging the softmax
                    over augmented inputs is a long-standing accuracy trick
                    (Krizhevsky et al., NeurIPS 2012; Simonyan & Zisserman,
                    ICLR 2015) and mirrors what the original demo GUI did.
        :return: ``[(score, ordinal), ...]`` sorted by descending score.
                 Use ``chr(ordinal)`` to get the character. With multiple models
                 the score is the mean of their calibrated probabilities.
        """
        strokes_list = [s for s in strokes_list if s]
        if not strokes_list:
            return []
        aug = HWStrokesAugmenter(strokes_list, find_vertices=True)
        renders = {}

        acc = torch.zeros(len(self.vocab))
        counts = torch.zeros(len(self.vocab))
        with self.lock:
            for m in self.models:
                size = m.data_cfg.image_size
                if size not in renders:
                    batch = [self._encode(aug, size, do_augment=False)]
                    batch += [self._encode(aug, size, do_augment=True)
                              for _ in range(max(tta, 0))]
                    renders[size] = torch.cat(batch, dim=0)
                acc.index_add_(0, m.global_idx, m.probs(renders[size]))
                counts.index_add_(0, m.global_idx,
                                  torch.ones_like(m.global_idx, dtype=counts.dtype))
        # Divide each class by the number of models covering it so classes
        # present in only one checkpoint are not halved.
        acc /= counts.clamp_min(1.0)

        n = min(n_cands, acc.numel())
        scores, idx = torch.topk(acc, n)
        return [(float(s), self.vocab[int(i)]) for s, i in zip(scores, idx)]


if __name__ == '__main__':
    rec = HandwritingRecognizer()
    print(f"Loaded {len(rec.models)} model(s); {len(rec.vocab)} classes total.")
    # 我 (ord 25105)
    print(rec.get_candidates_list(
        [[(208, 0), (199, 119), (94, 341)],
         [(0, 461), (781, 520), (915, 520), (999, 479)],
         [(189, 167), (213, 209), (238, 826), (268, 934), (203, 910)],
         [(303, 514), (94, 766)],
         [(462, 17), (497, 586), (522, 688), (646, 886), (796, 1000)],
         [(716, 628), (462, 916)],
         [(696, 101), (771, 155), (835, 251)]]
    ))
