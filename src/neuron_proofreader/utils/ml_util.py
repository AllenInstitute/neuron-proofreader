"""
Created on Sat November 04 15:30:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Helper routines for training and performing inference with machine learning
models.

"""

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve


# --- Architectures ---
class FeedForwardNet(nn.Module):
    """
    A class that implements a feed forward neural network.
    """

    def __init__(self, input_dim, output_dim, n_layers):
        """
        Instantiates a FeedFowardNet object.

        Parameters
        ----------
        input_dim : int
            Dimension of the input.
        output_dim : int
            Dimension of the output of the network.
        n_layers : int
            Number of layers in the network.
        """
        # Call parent class
        super().__init__()

        # Instance attributes
        assert n_layers > 1
        self.net = self.build_network(input_dim, output_dim, n_layers)

    def build_network(self, input_dim, output_dim, n_layers):
        # Set input/output dimensions
        input_dim_i = input_dim
        output_dim_i = max(input_dim // 2, 4)

        # Build architecture
        layers = []
        for i in range(n_layers):
            mlp = init_mlp(input_dim_i, input_dim_i * 2, output_dim_i)
            layers.append(mlp)

            input_dim_i = output_dim_i
            output_dim_i = (
                max(output_dim_i // 2, 4) if i < n_layers - 2 else output_dim
            )

        # Initialize weights
        net = nn.Sequential(*layers)
        net.apply(self._init_weights)
        return net

    @staticmethod
    def _init_weights(m):
        """
        Initializes weights for linear layers using Kaiming initialization.

        Parameters
        ----------
        m : torch.nn.Module
            Module to initialize.
        """
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Passes the given input through this neural network.

        Parameters
        ----------
        x : torch.Tensor
            Input vector of features.

        Returns
        -------
        x : torch.Tensor
            Output of the neural network.
        """
        return self.net(x)


def init_mlp(input_dim, hidden_dim, output_dim, dropout=0.1):
    """
    Initializes a multi-layer perceptron (MLP).

    Parameters
    ----------
    input_dim : int
        Dimension of input.
    hidden_dim : int
        Dimension of the hidden layer.
    output_dim : int
        Dimension of output.
    dropout : float, optional
        Fraction of values to randomly drop during training. Default is 0.1.

    Returns
    -------
    mlp : nn.Sequential
        Multi-layer perception network.
    """
    mlp = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LeakyReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, output_dim),
    )
    return mlp


# --- Performance Metric Class ---
class BinaryMetricAccumulator:

    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.loss = 0.0
        self.n = 0
        self.all_scores = []
        self.all_labels = []

    @torch.no_grad()
    def update(self, pred, y, loss, scores=None):
        pred = pred.bool()
        y = y.bool()

        self.tp += (pred & y).sum().item()
        self.fp += (pred & ~y).sum().item()
        self.fn += (~pred & y).sum().item()

        self.loss += loss.item() * y.numel()
        self.n += y.numel()

        if scores is not None:
            self.all_scores.append(scores.float().cpu().flatten())
            self.all_labels.append(y.cpu().flatten())

        del pred, y, loss

    def compute(self, min_recall=None, min_precision=None):
        precision = self.tp / (self.tp + self.fp + 1e-8)
        recall = self.tp / (self.tp + self.fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        tn = self.n - self.tp - self.fp - self.fn
        specificity = tn / (tn + self.fp + 1e-8)
        informedness = recall + specificity - 1

        stats = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "informedness": informedness,
            "loss": self.loss / max(self.n, 1),
        }

        if self.all_scores and (min_recall is not None or min_precision is not None):
            scores = torch.cat(self.all_scores).numpy()
            labels = torch.cat(self.all_labels).numpy()
            if labels.min() < labels.max():
                prec_curve, rec_curve, _ = precision_recall_curve(labels, scores)
                if min_recall is not None:
                    mask = rec_curve >= min_recall
                    if mask.any():
                        idx = prec_curve[mask].argmax()
                        p, r = prec_curve[mask][idx], rec_curve[mask][idx]
                        stats["f1_at_recall"] = float(2 * p * r / (p + r + 1e-8))
                    else:
                        stats["f1_at_recall"] = 0.0
                if min_precision is not None:
                    mask = prec_curve >= min_precision
                    if mask.any():
                        idx = rec_curve[mask].argmax()
                        p, r = prec_curve[mask][idx], rec_curve[mask][idx]
                        stats["f1_at_precision"] = float(2 * p * r / (p + r + 1e-8))
                    else:
                        stats["f1_at_precision"] = 0.0

        return stats

    def threshold_at_recall(self, min_recall):
        """Highest-precision score threshold achieving recall >= min_recall."""
        # Collect scores and guard against empty or single-class accumulators
        if not self.all_scores:
            return 0.5
        scores = torch.cat(self.all_scores).numpy()
        labels = torch.cat(self.all_labels).numpy()
        if labels.min() == labels.max():
            return 0.5

        # Find PR curve points meeting the minimum recall constraint
        prec_curve, rec_curve, thresholds = precision_recall_curve(labels, scores)
        mask = rec_curve[:-1] >= min_recall
        if not mask.any():
            return 0.0

        # Return the threshold with maximum precision among valid points
        idxs = mask.nonzero()[0]
        return float(thresholds[idxs[prec_curve[:-1][mask].argmax()]])

    def metrics_at_threshold(self, threshold):
        """Precision, recall, and F1 evaluated at a fixed score threshold."""
        # Guard against an empty accumulator
        if not self.all_scores:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        # Apply threshold and tally confusion counts
        scores = torch.cat(self.all_scores).numpy()
        labels = torch.cat(self.all_labels).numpy().astype(bool)
        pred = scores >= threshold
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())

        # Compute precision, recall, and F1
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        return {"precision": precision, "recall": recall, "f1": f1}


# --- Data Structures ---
class TensorDict(dict):
    """
    A class for model inputs in a dictionary.
    """

    def to(self, device, non_blocking=False):
        """
        Moves dictionary values to the specified device.

        Parameters
        ----------
        device : str or torch.device
            Target device to move inputs to.
        non_blocking : bool, optional
            If True, performs asynchronous host-to-device copies for pinned
            tensors. Default is False.

        Returns
        -------
        TensorDict
            Dictionary with values moved to the specified device.
        """
        return TensorDict(
            {
                k: self.move(v, device, non_blocking=non_blocking)
                for k, v in self.items()
            }
        )

    def move(self, v, device, non_blocking=False):
        """
        Moves the given dictionary value to the specified device.

        Parameters
        ----------
        v : object
            Value to be moved to device.
        device : str or torch.device
            Target device to move value to.
        non_blocking : bool, optional
            If True, performs asynchronous copies when supported. Default is
            False.

        Returns
        -------
        object
            Value moved to the specified device.
        """
        if torch.is_tensor(v):
            if v.dtype == torch.float64:
                v = v.float()
            return v.to(device, non_blocking=non_blocking)
        elif hasattr(v, "to"):
            v = v.to(device)
            if hasattr(v, "pos") and isinstance(v.pos, torch.Tensor):
                if v.pos.dtype == torch.float64:
                    v.pos = v.pos.float()
            return v
        elif isinstance(v, dict):
            return {
                kk: self.move(vv, device, non_blocking=non_blocking)
                for kk, vv in v.items()
            }
        elif isinstance(v, tuple):
            return tuple(
                self.move(vv, device, non_blocking=non_blocking) for vv in v
            )
        else:
            return v

    def pin_memory(self):
        """
        Pins CPU tensor values in-place so DataLoader(pin_memory=True) keeps
        the TensorDict wrapper instead of demoting it to a plain dict.

        Returns
        -------
        TensorDict
            New TensorDict with pinned CPU tensors.
        """
        return TensorDict({k: _pin_value(v) for k, v in self.items()})


def _pin_cpu_tensor(tensor):
    """Pins a single CPU tensor into page-locked host memory."""
    return tensor.pin_memory() if tensor.device.type == "cpu" else tensor


def _pin_value(v):
    """Recursively pins CPU tensors inside nested dicts and tuples."""
    if torch.is_tensor(v):
        return _pin_cpu_tensor(v)
    if isinstance(v, dict):
        return {kk: _pin_value(vv) for kk, vv in v.items()}
    if isinstance(v, tuple):
        return tuple(_pin_value(vv) for vv in v)
    return v


# --- Inference Optimization Helpers ---
def is_cuda_device(device):
    """
    Checks whether a device specification targets CUDA.

    Parameters
    ----------
    device : str or torch.device
        Device specification.

    Returns
    -------
    bool
        True if the device type is CUDA.
    """
    return torch.device(device).type == "cuda"


def inference_amp_dtype(device):
    """
    Selects the preferred mixed-precision dtype for CUDA inference.

    Parameters
    ----------
    device : str or torch.device
        Target inference device.

    Returns
    -------
    torch.dtype or None
        bfloat16 on Ampere+ GPUs, float16 on older CUDA GPUs, or None on CPU.
    """
    if not is_cuda_device(device):
        return None
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def inference_autocast(device):
    """
    Returns an autocast context manager for CUDA inference or a nullcontext
    on CPU.

    Parameters
    ----------
    device : str or torch.device
        Target inference device.

    Returns
    -------
    contextlib.AbstractContextManager
        Mixed-precision context manager.
    """
    dtype = inference_amp_dtype(device)
    if dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast("cuda", dtype=dtype)


def prepare_inference_model(model, device="cuda", use_channels_last=None):
    """
    Configures a proofreading model for fast inference: sets eval mode,
    enables cuDNN autotuning on CUDA, and converts all Conv3d weights to
    channels_last_3d layout.

    Parameters
    ----------
    model : torch.nn.Module
        Model to configure (e.g. CNN3D, MergeModel, SplitModel).
    device : str or torch.device, optional
        Target inference device. Default is "cuda".
    use_channels_last : bool, optional
        Whether to convert Conv3d layers to channels_last_3d. Defaults to
        True when targeting CUDA and False on CPU.

    Returns
    -------
    torch.nn.Module
        The configured model.
    """
    # Put model in eval mode and enable cuDNN autotuner on CUDA
    model.eval()
    cuda = is_cuda_device(device)
    if cuda:
        torch.backends.cudnn.benchmark = True

    # Convert every Conv3d layer to channels_last_3d regardless of nesting
    if use_channels_last is None:
        use_channels_last = cuda
    if use_channels_last:
        for module in model.modules():
            if isinstance(module, nn.Conv3d):
                module.to(memory_format=torch.channels_last_3d)
    return model


def to_channels_last_3d(x):
    """
    Converts a 5D image tensor (or the "img" entry of a TensorDict/dict) to
    channels_last_3d memory format.

    Parameters
    ----------
    x : torch.Tensor or dict
        Model input tensor or batch mapping containing an "img" tensor.

    Returns
    -------
    torch.Tensor or dict
        Input with 5D image tensor in channels_last_3d layout.
    """
    if torch.is_tensor(x):
        if x.ndim == 5:
            return x.contiguous(memory_format=torch.channels_last_3d)
        return x
    if isinstance(x, dict) and "img" in x and torch.is_tensor(x["img"]):
        if x["img"].ndim == 5:
            x["img"] = x["img"].contiguous(
                memory_format=torch.channels_last_3d
            )
    return x


# --- Miscellaneous ---
def find_max_eval_batch_size(
    model, input_shape, device="cuda", start_batch_size=1, max_batch_size=128
):
    """
    Finds the largest batch size that fits in GPU memory for a forward
    pass of "model" on inputs of "input_shape", via binary search.

    Parameters
    ----------
    model : torch.nn.Module
        Model to run inference with. Assumed to already be on "device" and
        in eval mode.
    input_shape : Tuple[int]
        Shape of a single input sample, excluding the batch dimension.
    device : str, optional
        Device to run inference on. Default is "cuda".
    start_batch_size : int, optional
        Initial batch size to test. Default is 1.
    max_batch_size : int, optional
        Upper bound on batch size to consider. Default is 4096.

    Returns
    -------
    max_batch_size : int
        Largest batch size that ran successfully.
    """

    dtype = next(model.parameters()).dtype

    def fits(batch_size):
        try:
            x = torch.zeros((batch_size, *input_shape), device=device, dtype=dtype)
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
    model, input_shape, optimizer_cls, device="cuda", start=1, max_bs=32, use_amp=True
):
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

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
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
    """
    Loads a PyTorch model checkpoint, moves the model to the speficied device,
    and sets it to evaluation mode.

    Parameters
    ----------
    model : torch.nn.Module
        Instantiated model architecture into which the weights will be loaded.
    model_path : str
        Path to the saved PyTorch checkpoint.
    device : str, optional
        Device to load the model onto. Default is "cuda".
    """
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()


def tensor_to_list(tensor):
    """
    Converts the given tensor to a list.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor with shape Nx1 to be converted.

    Returns
    -------
    tensor : List[float]
         Tensor converted to a list.
    """
    return to_cpu(tensor).flatten().tolist()


def to_cpu(tensor, to_numpy=False):
    """
    Moves PyTorch tensor to CPU and optionally converts it to a NumPy array.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to be moved to CPU.
    to_numpy : bool, optional
        If True, converts the tensor to a NumPy array. Default is False.

    Returns
    -------
    torch.Tensor or np.ndarray
        Tensor or array on CPU.
    """
    if to_numpy:
        return tensor.detach().cpu().numpy()
    else:
        return tensor.detach().cpu()


def to_tensor(arr):
    """
    Converts a NumPy array to a tensor.

    Parameters
    ----------
    arr : numpy.ndarray
        Array to be converted.

    Returns
    -------
    torch.Tensor
        Array converted to tensor.
    """
    return torch.tensor(arr, dtype=torch.float32)
