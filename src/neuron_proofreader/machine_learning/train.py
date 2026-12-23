"""
Created on Wed July 25 16:00:00 2025

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Shared optimization, training and validation for proofreading classifiers.

"""

from datetime import datetime
from functools import cached_property
import json
import logging
import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    SequentialLR,
)
from torch.utils.data.distributed import DistributedSampler

from neuron_proofreader.utils import ml_util


def adamw_with_warmup(model, epochs, *, min_lr, fine_tune=False, lr=1e-4):
    """Use a lower LR for pretrained weights, then decay both rates."""
    params = model.parameters()
    if fine_tune:
        params = [
            {"params": model.fusion_parameters()},
            {"params": model.backbone_parameters(), "lr": lr / 10},
        ]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=0.01)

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


class Trainer:
    """Train a binary classifier with optional precision or recall floors.

    Each epoch returns a metric accumulator. ``run`` handles reporting and
    checkpointing, so other training schedules can reuse the same loops.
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
            Maximize validation precision at this recall floor. Set only
            one floor; with neither, use F1 at the default cutoff.
        enforced_precision : float or None, optional
            Maximize validation recall at this precision floor. Skip
            checkpointing when no score threshold meets it.
        lr : float, optional
            Learning rate. Default is 1e-4.
        max_epochs : int, optional
            Maximum number of training epochs. Default is 200.
        use_amp : bool, optional
            If True, enables automatic mixed precision (float16) training.
            Default is True.
        """
        # One constraint defines one validation threshold per checkpoint.
        if enforced_recall is not None and enforced_precision is not None:
            raise ValueError(
                "Specify either enforced_recall or enforced_precision"
            )
        for floor in (enforced_recall, enforced_precision):
            if floor is not None and not 0 < floor <= 1:
                raise ValueError(
                    "Recall and precision floors must be in (0, 1]"
                )
        self.val_threshold = None

        # Set up the run directory and checkpoint criteria.
        if exp_name is None:
            exp_name = "session-" + datetime.today().strftime("%Y%m%d_%H%M")
        self.log_dir = os.path.join(output_dir, exp_name)
        os.makedirs(self.log_dir, exist_ok=True)
        self.model_name = model_name
        self.max_epochs = max_epochs
        self.enforced_recall = enforced_recall
        self.enforced_precision = enforced_precision
        self.best_f1 = 0

        # Configure the model, loss and optimizer on the training device.
        self.device = device
        self.model = model.to(device)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer, self.scheduler = self.configure_optimizers(lr)
        self.use_amp = use_amp and torch.device(device).type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def configure_optimizers(self, lr):
        """Use AdamW with cosine restarts unless a task overrides it."""
        optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)
        return optimizer, scheduler

    @cached_property
    def writer(self):
        """Only create a TensorBoard writer when logging scalar metrics."""
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=self.log_dir)

    # --- Training and validation ---
    def run(self, train_dataloader, val_dataloader):
        """Train and validate each epoch, reporting only on the main rank."""
        main_rank = getattr(self, "rank", 0) == 0
        if main_rank:
            print(
                "\nExperiment:",
                os.path.basename(os.path.normpath(self.log_dir)),
            )
            dataset = getattr(val_dataloader, "dataset", None)
            if hasattr(dataset, "save_val_summary"):
                dataset.save_val_summary(self.log_dir)

        # Distributed samplers need a fresh shuffle on each epoch.
        sampler = getattr(train_dataloader, "sampler", None)
        for epoch in range(self.max_epochs):
            if isinstance(sampler, DistributedSampler):
                sampler.set_epoch(epoch)
            training = self.train_epoch(train_dataloader)
            validation = self.validate_epoch(val_dataloader)
            if main_rank:
                self._report_epoch(training, validation, epoch)
            self.scheduler.step()

    def train_epoch(
        self, dataloader, *, collect_scores=True
    ) -> ml_util.BinaryMetricAccumulator:
        """Optimize once per batch and accumulate metrics or just loss."""
        self.model.train()
        metrics = ml_util.BinaryMetricAccumulator()
        for inputs, targets in dataloader:
            # Unscale before clipping so the bound is independent of AMP.
            self.optimizer.zero_grad(set_to_none=True)
            labels, logits, loss = self.forward_pass(inputs, targets)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Loss-only training skips transferring predictions to the CPU.
            if collect_scores:
                scores = logits.detach().sigmoid()
                metrics.update(scores >= 0.5, labels, loss, scores=scores)
            else:
                metrics.update_loss(loss, labels.numel())
        return metrics

    def validate_epoch(self, dataloader) -> ml_util.BinaryMetricAccumulator:
        """Accumulate validation scores for reporting and calibration."""
        self.model.eval()
        metrics = ml_util.BinaryMetricAccumulator()
        for inputs, targets in dataloader:
            with torch.inference_mode():
                labels, logits, loss = self.forward_pass(inputs, targets)
            scores = logits.sigmoid()
            metrics.update(scores >= 0.5, labels, loss, scores=scores)
        return metrics

    def _report_epoch(self, training, validation, epoch):
        """Log both splits and select checkpoints on validation only."""
        train_stats = training.compute(
            min_recall=self.enforced_recall,
            min_precision=self.enforced_precision,
        )
        val_stats = validation.compute(
            min_recall=self.enforced_recall,
            min_precision=self.enforced_precision,
        )
        self.update_tensorboard(train_stats, epoch, "train_")
        self.update_tensorboard(val_stats, epoch, "val_")
        new_best = self.check_model_performance(val_stats, epoch)
        print(f"\nEpoch {epoch}", ("- New Best!" if new_best else " "))
        self.report_stats(train_stats, is_train=True)
        self.report_stats(val_stats, is_train=False)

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
        constrained = (
            self.enforced_recall is not None
            or self.enforced_precision is not None
        )
        if constrained and "threshold" not in stats:
            logging.warning(
                "Epoch %d: no feasible validation cutoff; skipping checkpoint",
                epoch,
            )
            return False
        if self.enforced_recall is not None:
            f1 = stats["f1_at_recall"]
        elif self.enforced_precision is not None:
            f1 = stats["f1_at_precision"]
        else:
            f1 = stats["f1"]
        if f1 > self.best_f1:
            self.best_f1 = f1
            self.val_threshold = stats.get("threshold")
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

    def save_config(self):
        """
        Saves trainer configuration to a JSON file in the log directory.
        """
        config = {
            "enforced_recall": self.enforced_recall,
            "enforced_precision": self.enforced_precision,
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
        state = {
            "config": self.model.config,
            "state_dict": self.model.state_dict(),
        }
        if self.val_threshold is not None:
            state["val_threshold"] = self.val_threshold
            if self.enforced_precision is not None:
                state["enforced_precision"] = self.enforced_precision
            else:
                state["enforced_recall"] = self.enforced_recall
        torch.save(state, path)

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
        """
        # Call parent class
        super().__init__(
            model,
            model_name,
            output_dir,
            device=device,
            lr=lr,
            max_epochs=max_epochs,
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
