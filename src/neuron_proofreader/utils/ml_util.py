"""
Created on Sat November 04 15:30:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Helper routines for training and performing inference with machine learning
models.

"""

from collections.abc import Mapping
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve


# --- Architectures ---
class FeedForwardNet(nn.Module):
    """Stack MLP blocks, halving the width before the final projection."""

    def __init__(self, input_dim, output_dim, n_layers):
        """Build two or more blocks with Kaiming initialization."""
        super().__init__()
        assert n_layers > 1
        self.net = self.build_network(input_dim, output_dim, n_layers)

    def build_network(self, input_dim, output_dim, n_layers):
        """Keep intermediate widths at least four features wide."""
        layers = []
        for _ in range(n_layers - 1):
            width = max(input_dim // 2, 4)
            layers.append(init_mlp(input_dim, 2 * input_dim, width))
            input_dim = width
        layers.append(init_mlp(input_dim, 2 * input_dim, output_dim))
        return nn.Sequential(*layers).apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        """Initialize linear layers for leaky ReLU activations."""
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """Project the input features through the MLP stack."""
        return self.net(x)


def init_mlp(input_dim, hidden_dim, output_dim, dropout=0.1):
    """Build a two-layer MLP with leaky ReLU and dropout."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LeakyReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, output_dim),
    )


# --- Binary classification metrics ---
def _classification_metrics(tp, fp, fn):
    """Compute precision, recall and F1 from confusion counts."""
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {"precision": precision, "recall": recall, "f1": f1}


def _best_index(objective, constraint, minimum):
    """Maximize one PR metric subject to a floor on the other."""
    valid = (constraint >= minimum).nonzero()[0]
    if not valid.size:
        return None
    return valid[objective[valid].argmax()]


def _operating_point(objective, constraint, thresholds, minimum):
    """Return F1 and its cutoff, excluding the PR point with no threshold."""
    i = _best_index(objective[:-1], constraint[:-1], minimum)
    if i is None:
        return 0.0, None
    a, b = objective[i], constraint[i]
    return float(2 * a * b / (a + b + 1e-8)), float(thresholds[i])


class BinaryMetricAccumulator:
    """Accumulate batch counts, sample-weighted loss and optional scores."""

    def __init__(self):
        """Start an empty epoch."""
        self.tp = self.fp = self.fn = self.n = 0
        self.loss = 0.0
        self.all_scores = []
        self.all_labels = []

    @torch.no_grad()
    def update(self, pred, y, loss, scores=None):
        """Add binary predictions, targets, mean loss and optional scores."""
        # Transfer all three counts together rather than syncing per count.
        pred, y = pred.bool(), y.bool()
        counts = ((pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum())
        tp, fp, fn = torch.stack(counts).tolist()
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.update_loss(loss, y.numel())

        # Keep scores on the CPU for threshold calibration.
        if scores is not None:
            self.all_scores.append(scores.detach().float().cpu().flatten())
            self.all_labels.append(y.cpu().flatten())

    def update_loss(self, loss, count):
        """Record a batch mean without transferring training predictions."""
        self.loss += loss.item() * count
        self.n += count

    def _pr_curve(self):
        """Compute the PR curve only when both classes were observed."""
        if not self.all_labels:
            return None
        labels = torch.cat(self.all_labels).numpy()
        if not labels.any() or labels.all():
            return None
        return precision_recall_curve(
            labels, torch.cat(self.all_scores).numpy()
        )

    def compute(self, min_recall=None, min_precision=None):
        """Report constrained F1 and, for one feasible floor, its cutoff."""
        # Metrics at the predictions' original threshold.
        stats = _classification_metrics(self.tp, self.fp, self.fn)
        tn = self.n - self.tp - self.fp - self.fn
        specificity = tn / (tn + self.fp + 1e-8)
        stats["informedness"] = stats["recall"] + specificity - 1
        stats["loss"] = self.loss / max(self.n, 1)

        # Evaluate both constraints on a single precision-recall curve.
        if min_recall is None and min_precision is None:
            return stats
        curve = self._pr_curve()
        if curve is None:
            return stats
        precision, recall, thresholds = curve
        threshold = None
        if min_recall is not None:
            stats["f1_at_recall"], threshold = _operating_point(
                precision, recall, thresholds, min_recall
            )
        if min_precision is not None:
            stats["f1_at_precision"], threshold = _operating_point(
                recall, precision, thresholds, min_precision
            )
        # Two independent constraints describe two different cutoffs.
        if threshold is not None and (
            min_recall is None or min_precision is None
        ):
            stats["threshold"] = threshold
        return stats

    def threshold_at_recall(self, min_recall):
        """Return the highest-precision threshold meeting the recall floor."""
        curve = self._pr_curve()
        if curve is None:
            return 0.5

        # The final PR point has no corresponding score threshold.
        precision, recall, thresholds = curve
        i = _best_index(precision[:-1], recall[:-1], min_recall)
        return 0.0 if i is None else float(thresholds[i])

    def metrics_at_threshold(self, threshold):
        """Evaluate stored scores at a fixed, inclusive threshold."""
        if not self.all_scores:
            return _classification_metrics(0, 0, 0)
        pred = torch.cat(self.all_scores).numpy() >= threshold
        labels = torch.cat(self.all_labels).numpy()
        return _classification_metrics(
            int((pred & labels).sum()),
            int((pred & ~labels).sum()),
            int((~pred & labels).sum()),
        )


# --- Data Structures ---
_LEGACY_GRAPH_KEYS = ("tree_sample", "tree_samples")


def graph_input(inputs):
    """Read graph-only lists or batches from current and older loaders."""
    if not isinstance(inputs, Mapping):
        return inputs
    if "graph" not in inputs:
        for key in _LEGACY_GRAPH_KEYS:
            if key in inputs:
                return inputs[key]
    return inputs["graph"]


class TensorDict(dict):
    """Model inputs with tensor transfer and pinning for nested values."""

    def __missing__(self, key):
        """Allow older capsules to index graph data without duplicate keys."""
        if key in _LEGACY_GRAPH_KEYS and "graph" in self:
            return self["graph"]
        raise KeyError(key)

    def to(self, device, non_blocking=False):
        """Return a new input dictionary on the requested device."""
        return TensorDict(
            {
                k: self.move(v, device, non_blocking=non_blocking)
                for k, v in self.items()
            }
        )

    @classmethod
    def move(cls, v, device, non_blocking=False):
        """Move tensors and graphs, leaving TreeSample lists on the CPU."""
        if torch.is_tensor(v):
            if v.dtype == torch.float64:
                v = v.float()
            return v.to(device, non_blocking=non_blocking)
        if hasattr(v, "to"):
            v = v.to(device)
            pos = getattr(v, "pos", None)
            if torch.is_tensor(pos) and pos.dtype == torch.float64:
                v.pos = pos.float()
            return v
        if isinstance(v, dict):
            return {
                kk: cls.move(vv, device, non_blocking=non_blocking)
                for kk, vv in v.items()
            }
        if isinstance(v, tuple):
            return tuple(
                cls.move(vv, device, non_blocking=non_blocking) for vv in v
            )
        return v

    def pin_memory(self):
        """Pins CPU tensors while preserving the TensorDict wrapper."""
        return TensorDict({k: _pin_value(v) for k, v in self.items()})


def _pin_value(v):
    """Recursively pins CPU tensors inside nested dicts and tuples."""
    if torch.is_tensor(v):
        return v.pin_memory() if v.device.type == "cpu" else v
    if isinstance(v, dict):
        return {kk: _pin_value(vv) for kk, vv in v.items()}
    if isinstance(v, tuple):
        return tuple(_pin_value(vv) for vv in v)
    return v


# --- Inference Optimization Helpers ---
def inference_autocast(device="cuda"):
    """Use bfloat16 or float16 on CUDA, and full precision on the CPU."""
    if torch.device(device).type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def prepare_inference_model(model):
    """Sets eval mode, cuDNN autotuning, and channels_last_3d on Conv3d."""
    model.eval()
    torch.backends.cudnn.benchmark = True
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            module.to(memory_format=torch.channels_last_3d)
    return model


def to_channels_last_3d(x):
    """Converts a 5D tensor (or TensorDict['img']) to channels_last_3d."""
    if torch.is_tensor(x):
        return x.contiguous(memory_format=torch.channels_last_3d)
    if isinstance(x, dict) and "img" in x:
        x["img"] = x["img"].contiguous(memory_format=torch.channels_last_3d)
    return x


# --- Miscellaneous ---
def find_max_eval_batch_size(
    model, input_shape, device="cuda", start_batch_size=1, max_batch_size=128
):
    """Find the largest fitting evaluation batch up to max_batch_size.

    The model must already be in eval mode on the requested device.
    Return zero if the starting batch does not fit.
    """

    dtype = next(model.parameters()).dtype

    def fits(batch_size):
        """Probe one forward pass, propagating non-memory failures."""
        try:
            x = torch.zeros(
                (batch_size, *input_shape), device=device, dtype=dtype
            )
            with torch.no_grad():
                model(x)
            del x
            torch.cuda.empty_cache()
            return True
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            return False

    # Exponential search for an upper bound that fails
    lo, hi = 0, start_batch_size
    while hi <= max_batch_size and fits(hi):
        lo = hi
        hi *= 2
    hi = min(hi, max_batch_size + 1)

    if lo == 0:
        return 0

    # Binary search between last success (lo) and first failure (hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def find_max_train_batch_size(
    model,
    input_shape,
    optimizer_cls,
    device="cuda",
    start=1,
    max_bs=32,
    use_amp=True,
):
    """Find a fitting batch size by running real optimizer steps.

    This probe modifies model weights. Use a disposable model instance.
    """
    model.to(device)
    lo, hi = start, max_bs
    best = 0
    while lo <= hi:
        bs = (lo + hi) // 2
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, *input_shape, device=device)
            y = torch.randn(bs, 1, device=device)
            opt = optimizer_cls(model.parameters())
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                out = model(x)
                loss = F.mse_loss(out, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            best = bs
            lo = bs + 1
            del x, y, out, loss, opt
        except torch.cuda.OutOfMemoryError:
            hi = bs - 1
        finally:
            torch.cuda.empty_cache()
    return best


def load_model(model, model_path, device="cuda"):
    """Load a state dict, move the model to the device and set eval mode."""
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()


def tensor_to_list(tensor):
    """Return the flattened tensor values as a Python list."""
    return to_cpu(tensor).flatten().tolist()


def to_cpu(tensor, to_numpy=False):
    """Detach a tensor and return it on the CPU, optionally as NumPy."""
    cpu = tensor.detach().cpu()
    return cpu.numpy() if to_numpy else cpu


def to_tensor(arr):
    """Copy values into a float32 tensor."""
    return torch.tensor(arr, dtype=torch.float32)
