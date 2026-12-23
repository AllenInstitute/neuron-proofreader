"""
Created on Wed July 25 16:00:00 2025

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Shared optimization, training and validation for proofreading classifiers.

"""

import json
import random

from datetime import datetime
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    SequentialLR,
)
from torch.utils.data.distributed import DistributedSampler

import os
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim

from neuron_proofreader.utils import ml_util


# --- Shared optimization and epoch routines ---
# Loaders yield (inputs, targets). Each task's forward pass handles device
# transfer and returns (targets, logits, loss), including auxiliary losses.
def adamw_with_warmup(model, epochs, *, min_lr, fine_tune=False):
    """Use a lower LR for pretrained weights, then decay both rates."""
    params = model.parameters()
    if fine_tune:
        params = [
            {"params": model.fusion_parameters()},
            {"params": model.backbone_parameters(), "lr": 1e-5},
        ]
    optimizer = optim.AdamW(params, lr=1e-4, weight_decay=0.01)

    # Short runs use the full cosine schedule without warmup.
    warmup = 5 if epochs > 5 else 0
    cosine = CosineAnnealingLR(
        optimizer, T_max=epochs - warmup, eta_min=min_lr
    )
    if not warmup:
        return optimizer, cosine
    linear = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    return optimizer, SequentialLR(
        optimizer, [linear, cosine], milestones=[warmup]
    )


def train_epoch(
    model, loader, forward_pass, optimizer, scaler, *, collect_scores=True
):
    """Update once per batch and optionally collect training predictions."""
    model.train()
    metrics = ml_util.BinaryMetricAccumulator()
    for inputs, targets in loader:
        # Unscale before clipping so the bound is independent of AMP.
        optimizer.zero_grad(set_to_none=True)
        labels, logits, loss = forward_pass(inputs, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        # Skip transferring scores to the CPU for loss-only training.
        if collect_scores:
            scores = logits.detach().sigmoid()
            metrics.update(scores >= 0.5, labels, loss, scores=scores)
        else:
            metrics.update_loss(loss, labels.numel())
    return metrics


def validate(model, loader, forward_pass, on_batch=None):
    """Accumulate validation scores in loader order for calibration."""
    model.eval()
    metrics = ml_util.BinaryMetricAccumulator()
    for inputs, targets in loader:
        with torch.inference_mode():
            labels, logits, loss = forward_pass(inputs, targets)
        scores = logits.sigmoid()
        metrics.update(scores >= 0.5, labels, loss, scores=scores)
        if on_batch is not None:
            on_batch(inputs, labels, logits, metrics.n - len(labels))
    return metrics


# --- TensorBoard trainers ---
class Trainer:
    """
    Train a binary classifier and log statistics and MIPs to TensorBoard.

    Attributes
    ----------
    best_f1 : float
        Best F1 score achieved so far on the validation dataset.
    criterion : torch.nn.BCEWithLogitsLoss
        Loss function used during training.
    device : str, optional
        Device that model is run on.
    log_dir : str
        Path to directory that tensorboard and checkpoints are saved to.
    max_epochs : int
        Maximum number of training epochs.
    min_recall : float, optional
        Minimum recall required for model checkpoints to be saved.
    model : torch.nn.Module
        Model that is trained to perform binary classification.
    model_name : str
        Name of model used for logging and checkpointing.
    optimizer : torch.optim.AdamW
        Optimizer that is used during training.
    save_mistake_mips : bool, optional
        Indication of whether to save MIPs of mistakes.
    scheduler : torch.optim.lr_scheduler.CosineAnnealingWarmRestarts
        Scheduler used to adjust the learning rate.
    writer : torch.utils.tensorboard.SummaryWriter
        Writer object that writes to a tensorboard.
    """

    def __init__(
        self,
        model,
        model_name,
        output_dir,
        device="cuda",
        enforced_recall=None,
        enforced_precision=None,
        exp_name=None,
        lr=1e-4,
        max_epochs=200,
        pos_weight=None,
        n_mips=0,
        n_mistake_mips=64,
        use_amp=True,
    ):
        """
        Instantiates a Trainer object.

        Parameters
        ----------
        model : torch.nn.Module
            Model that is trained to perform binary classification.
        model_name : str
            Name of model used for logging and checkpointing.
        output_dir : str
            Directory that tensorboard and model checkpoints are written to.
        enforced_recall : float or None, optional
            If set, checkpointing optimizes precision_at_recall subject to
            recall >= this value. If None, checkpointing optimizes F1.
            Default is None.
        enforced_precision : float or None, optional
            If set, checkpointing optimizes recall subject to precision >= this
            value. Default is None.
        lr : float, optional
            Learning rate. Default is 1e-4.
        max_epochs : int, optional
            Maximum number of training epochs. Default is 200.
        pos_weight : float or None, optional
            Weight applied to the positive class in BCEWithLogitsLoss. Values
            greater than 1 increase recall at the cost of precision. Default
            is None (no reweighting).
        n_mips : int, optional
            Number of randomly sampled validation predictions to save as MIPs
            each epoch, named by outcome (e.g. "false_positive{idx}.png").
            Default is 0 (disabled).
        n_mistake_mips : int, optional
            Number of mistake MIPs (false positives and false negatives) to
            save per epoch via reservoir sampling. Saved under
            mistake_mips/epoch_NNN/ in the log directory. Default is 64.
        use_amp : bool, optional
            If True, enables automatic mixed precision (float16) training.
            Default is True.
        """
        # Standalone epoch helpers do not require TensorBoard or cloud I/O.
        from torch.utils.tensorboard import SummaryWriter
        from neuron_proofreader.utils import io_util

        # Set experiment name
        if exp_name is None:
            exp_name = "session-" + datetime.today().strftime("%Y%m%d_%H%M")
        log_dir = os.path.join(output_dir, exp_name)
        io_util.mkdir(log_dir)

        # Instance attributes
        self.best_f1 = 0
        self.device = device
        self.enforced_recall = enforced_recall
        self.enforced_precision = enforced_precision
        self.log_dir = log_dir
        self.max_epochs = max_epochs
        self.mips_dir = os.path.join(log_dir, "mips")
        self.mistake_mips_dir = os.path.join(log_dir, "mistake_mips")
        self.model_name = model_name
        self.n_mips = n_mips
        self.n_mistake_mips = n_mistake_mips

        pw = (
            torch.tensor([pos_weight], device=device)
            if pos_weight is not None
            else None
        )
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.model = model.to(device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer, T_0=20, T_mult=2
        )
        self.writer = SummaryWriter(log_dir=log_dir)

    # --- Core Routines ---
    def run(self, train_dataloader, val_dataloader):
        """
        Runs the full training and validation loop.

        Parameters
        ----------
        train_dataloader : torch.utils.data.Dataset
            Dataloader used for training.
        val_dataloader : torch.utils.data.Dataset
            Dataloader used for validation.
        """
        exp_name = os.path.basename(os.path.normpath(self.log_dir))
        dataset = getattr(val_dataloader, "dataset", None)
        if hasattr(dataset, "save_val_summary"):
            dataset.save_val_summary(self.log_dir)
        print("\nExperiment:", exp_name)
        for epoch in range(self.max_epochs):
            # Train-Validate
            train_stats = self.train_step(train_dataloader, epoch)
            val_stats = self.validate_step(val_dataloader, epoch)
            new_best = self.check_model_performance(val_stats, epoch)

            # Report results
            print(f"\nEpoch {epoch}", ("- New Best!" if new_best else " "))
            self.report_stats(train_stats, is_train=True)
            self.report_stats(val_stats, is_train=False)

            # Step scheduler
            self.scheduler.step()

    def train_step(self, dataloader, epoch):
        """Optimize one epoch and report the training metrics."""
        metrics = train_epoch(
            self.model,
            dataloader,
            self.forward_pass,
            self.optimizer,
            self.scaler,
        )
        return self._report_epoch(metrics, epoch, "train_")

    def validate_step(self, dataloader, epoch):
        """Evaluate the model and optionally sample projections for review."""
        if self.n_mips > 0:
            from neuron_proofreader.utils import io_util

            io_util.mkdir(self.mips_dir, True)
            n = len(dataloader.dataset)
            self._mip_idxs = set(random.sample(range(n), min(self.n_mips, n)))
        if self.n_mistake_mips > 0:
            self._mistake_buf = []
            self._mistake_seen = 0

        # Collect projections from the same pass as the validation metrics.
        metrics = validate(
            self.model, dataloader, self.forward_pass, self._collect_mips
        )
        stats = self._report_epoch(metrics, epoch, "val_")
        if self.n_mistake_mips > 0:
            self._flush_mistake_mips(epoch)
        return stats

    def _collect_mips(self, x, y, logits, offset):
        """Record sampled examples and a reservoir of mistakes."""
        self._save_mips(x, y, logits, offset)
        self._collect_mistakes(x, y, logits)

    def _report_epoch(self, metrics, epoch, prefix):
        """Apply the configured operating point and log the result."""
        stats = metrics.compute(
            min_recall=self.enforced_recall,
            min_precision=self.enforced_precision,
        )
        self.update_tensorboard(stats, epoch, prefix)
        return stats

    def forward_pass(self, x, y):
        """
        Performs a forward pass through the model and computes loss.

        Parameters
        ----------
        x : torch.Tensor, dict or list
            A tensor of shape (B, 2, D, H, W), a dict of model inputs (nested
            dicts are moved too), or a list such as TreeSamples, which is
            passed through for the model to handle.
        y : torch.Tensor
            Ground truth labels with shape (B, 1).

        Returns
        -------
        y : torch.Tensor
            Targets on the training device.
        y_pred : torch.Tensor
            Model predictions.
        loss : torch.Tensor
            Computed loss value.
        """
        x = self.to_device(x)
        y = y.to(self.device)
        with torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.use_amp
        ):
            y_pred = self.model(x)
            loss = self.criterion(y_pred, y)
        return y, y_pred, loss

    # --- Helpers ---
    def to_device(self, x):
        """
        Moves model inputs to the training device: anything with a "to"
        method, and the values of (nested) dicts. Other values, such as
        lists of TreeSamples, are returned unchanged.
        """
        if hasattr(x, "to"):
            return x.to(self.device)
        if isinstance(x, dict):
            return {k: self.to_device(v) for k, v in x.items()}
        return x

    @staticmethod
    def report_stats(stats, is_train=True):
        """
        Prints a summary of training or validation statistics.

        Parameters
        ----------
        stats : Dict[str, float]
            Dictionary of metric names to values.
        is_train : bool, optional
            Indication of whether stats were computed during training.
        """
        summary = "   Train: " if is_train else "   Val: "
        for key, value in stats.items():
            summary += f"{key}={value:.4f}, "
        print(summary)

    def check_model_performance(self, stats, epoch):
        """
        Checks whether the current model's performance (based on F1 score)
        surpasses the previous best, and saves the model if it does.

        Parameters
        ----------
        stats : Dict[str, float]
            Dictionary of evaluation metrics from the current epoch.
            Must contain the key "f1" representing the F1 score.
        epoch : int
            Current training epoch.

        Returns
        -------
        bool
            True if the model achieved a new best F1 score and was saved.
            False otherwise.
        """
        f1 = stats.get("f1_at_recall")
        if f1 is None:
            f1 = stats.get("f1_at_precision", stats["f1"])
        if f1 > self.best_f1:
            self.best_f1 = f1
            self.save_model(epoch)
            return True
        return False

    def load_pretrained_weights(self, model_path):
        """
        Loads a pretrained model weights from a checkpoint file.

        Parameters
        ----------
        model_path : str
            Path to the checkpoint file containing the saved weights.
        """
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

    def _save_mips(self, x, y, y_pred, idx_offset):
        """
        Saves MIPs of the sampled validation predictions in this batch, with
        the outcome (e.g. false_positive) in the filename.

        Parameters
        ----------
        x : torch.Tensor or dict
            Input tensor with shape (B, 2, D, H, W), or dict with "img" key.
        y : torch.Tensor
            Ground truth labels with shape (B, 1).
        y_pred : torch.Tensor
            Predicted logits with shape (B, 1).
        """
        if self.n_mips == 0:
            return

        batch_idxs = [
            i for i in range(len(y)) if i + idx_offset in self._mip_idxs
        ]
        if not batch_idxs:
            return

        from neuron_proofreader.utils import img_util

        x = x["img"] if isinstance(x, dict) else x
        x = ml_util.to_cpu(x, True)
        for i in batch_idxs:
            outcome = classify_prediction(y[i], y_pred[i])
            filename = f"{outcome}{i + idx_offset}.png"
            output_path = os.path.join(self.mips_dir, filename)
            img_util.plot_image_and_segmentation_mips(
                x[i, 0], 2 * x[i, 1], output_path
            )

    def _collect_mistakes(self, x, y, y_pred):
        """
        Adds false positives and false negatives from this batch to a
        reservoir-sampled buffer capped at n_mistake_mips images.
        """
        if self.n_mistake_mips == 0:
            return
        imgs = ml_util.to_cpu(x["img"] if isinstance(x, dict) else x, True)
        for i in range(len(y)):
            outcome = classify_prediction(y[i], y_pred[i])
            if outcome not in ("false_positive", "false_negative"):
                continue
            self._mistake_seen += 1
            item = (imgs[i], outcome)
            if len(self._mistake_buf) < self.n_mistake_mips:
                self._mistake_buf.append(item)
            else:
                j = random.randint(0, self._mistake_seen - 1)
                if j < self.n_mistake_mips:
                    self._mistake_buf[j] = item

    def _flush_mistake_mips(self, epoch):
        """
        Saves the buffered mistake MIPs for this epoch to disk.
        """
        from neuron_proofreader.utils import img_util, io_util

        epoch_dir = os.path.join(self.mistake_mips_dir, f"epoch_{epoch:03d}")
        io_util.mkdir(epoch_dir)
        for i, (img, outcome) in enumerate(self._mistake_buf):
            path = os.path.join(epoch_dir, f"{outcome}_{i:02d}.png")
            img_util.plot_image_and_segmentation_mips(img[0], 2 * img[1], path)

    def save_config(self):
        """
        Saves trainer configuration to a JSON file in the log directory.
        """
        config = {
            "enforced_recall": self.enforced_recall,
            "max_epochs": self.max_epochs,
            "model_name": self.model_name,
        }
        path = os.path.join(self.log_dir, "trainer_config.json")
        with open(path, "w") as f:
            json.dump(config, f, indent=4)

    def save_model(self, epoch):
        """
        Saves the current model state to a file.

        Parameters
        ----------
        epoch : int
            Current training epoch.
        """
        date = datetime.today().strftime("%Y%m%d")
        metric_val = self.best_f1
        filename = f"{self.model_name}-{date}-{epoch}-{metric_val:.4f}.pth"
        path = os.path.join(self.log_dir, filename)
        torch.save(
            {
                "config": self.model.config,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    def update_tensorboard(self, stats, epoch, prefix):
        """
        Logs scalar statistics to TensorBoard.

        Parameters
        ----------
        stats : Dict[str, float]
            Dictionary of metric names to lists of values.
        epoch : int
            Current training epoch.
        prefix : str
            Prefix to prepend to each metric name when logging.
        """
        for key, value in stats.items():
            self.writer.add_scalar(prefix + key, value, epoch)


class DistributedTrainer(Trainer):
    """
    A subclass of Trainer that uses DistributedDataParallel to train a model.
    """

    def __init__(
        self,
        model,
        model_name,
        output_dir,
        device="cuda",
        lr=1e-3,
        max_epochs=200,
        pos_weight=None,
        n_mips=0,
        n_mistake_mips=64,
    ):
        """
        Instantiates a DistributedTrainer object.

        Parameters
        ----------
        model : torch.nn.Module
            Model that is trained to perform binary classification.
        model_name : str
            Name of model used for logging and checkpointing.
        output_dir : str
            Directory that tensorboard and model checkpoints are written to.
        lr : float, optional
            Learning rate. Default is 1e-3.
        max_epochs : int, optional
            Maximum number of training epochs. Default is 200.
        pos_weight : float or None, optional
            Weight applied to the positive class in BCEWithLogitsLoss. Default
            is None (no reweighting).
        n_mistake_mips : int, optional
            Number of mistake MIPs to save per epoch. Default is 64.
        """
        # Call parent class
        super().__init__(
            model,
            model_name,
            output_dir,
            device=device,
            lr=lr,
            max_epochs=max_epochs,
            pos_weight=pos_weight,
            n_mips=n_mips,
            n_mistake_mips=n_mistake_mips,
        )

        # Check that multiple GPUs are available
        msg = "Error: only a single GPU detected in environment!"
        assert "RANK" in os.environ and "WORLD_SIZE" in os.environ, msg

        # Instance attributes
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.rank = int(os.environ["RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])

        # Set up DDP
        self._setup_ddp()

    def _setup_ddp(self):
        """
        Initialize torch.distributed and wrap model in DDP.
        """
        # Set device
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device(f"cuda:{self.local_rank}")

        # Initialize process group
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=self.world_size,
            rank=self.rank,
        )

        # Move model to local rank device
        self.model = self.model.to(self.device)
        self.set_contiguous_model()

        # Wrap model in DDP
        self.model = DistributedDataParallel(
            self.model,
            device_ids=[self.local_rank],
            output_device=self.local_rank,
            find_unused_parameters=False,
        )
        print(f"Initialized rank {self.rank}/{self.world_size}")

    def set_contiguous_model(self):
        """
        Ensures all model parameters are stored in contiguous memory.
        """
        for p in self.model.parameters():
            if not p.is_contiguous():
                p.data = p.contiguous()

    def run(self, train_dataloader, val_dataloader):
        """
        Runs the full training and validation loop.
        Works for both single-GPU and DDP.

        Parameters
        ----------
        train_dataloader : torch.utils.data.DataLoader
            Dataloader used for training.
        val_dataloader : torch.utils.data.DataLoader
            Dataloader used for validation.
        """
        # Report experiment name
        rank = getattr(self, "rank", 0)
        if rank == 0:
            exp_name = os.path.basename(os.path.normpath(self.log_dir))
            print("\nExperiment:", exp_name)

        # Main
        for epoch in range(self.max_epochs):
            # Set epoch
            train_sampler = getattr(train_dataloader, "sampler", None)
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch)

            # Train-Validate
            train_stats = self.train_step(train_dataloader, epoch)
            val_stats = self.validate_step(val_dataloader, epoch)

            # Report results
            if rank == 0:
                new_best = self.check_model_performance(val_stats, epoch)
                print(f"Epoch {epoch}: ", "New Best!" if new_best else "")
                self.report_stats(train_stats, is_train=True)
                self.report_stats(val_stats, is_train=False)

            # Step scheduler
            self.scheduler.step()


# --- Helpers ---
def classify_prediction(y_i, y_pred_i):
    """
    Classify the outcome of a single prediction.

    Parameters
    ----------
    y_i : int
        Ground truth label.
    y_pred_i : float
        Predicted logit.

    Returns
    -------
    str
        One of "true_positive", "true_negative", "false_positive",
        "false_negative".
    """
    is_pos = y_i == 1
    pred_pos = y_pred_i > 0
    if is_pos and pred_pos:
        return "true_positive"
    if is_pos:
        return "false_negative"
    if pred_pos:
        return "false_positive"
    return "true_negative"
