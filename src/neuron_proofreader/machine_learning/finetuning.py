"""Unimodal pretraining and staged fine-tuning for merge and split models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
from pathlib import Path

import torch

from neuron_proofreader.machine_learning.train import (
    Trainer,
    adamw_with_warmup,
)
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.multimodal_arborist import MultimodalArborist
from neuron_proofreader.models.proofreading_models import (
    MergeHead,
    MergeModel,
    ProofreadingModel,
    SplitModel,
)
from neuron_proofreader.models.vision_models import ResNet3D18, VisionModel
from neuron_proofreader.utils.ml_util import inference_autocast


def warm_start(
    model_factory: Callable[..., ProofreadingModel],
    vision: dict,
    morphology: dict,
) -> ProofreadingModel:
    """Build either task from pretrained ResNet and Arborist classifiers.

    Pass MergeModel, SplitModel or a constructor with head settings bound.
    Only a merge head can reuse the two binary readouts. The split graph
    head starts fresh and learns to score proposals in context.
    """
    backbone = ResNet3D18.from_config(
        {**vision["config"], "include_head": False}
    )
    encoder = MultimodalArborist(
        backbone, arborist_kwargs=morphology["config"]["arborist"]
    )
    model = model_factory(encoder=encoder)

    # Transfer readouts only if the chosen head uses unimodal logits.
    img_head = tree_head = None
    if isinstance(model.head, MergeHead):
        img_head, tree_head = model.head.img_head, model.head.tree_head
    backbone.load_classifier_weights(vision["state_dict"], img_head)
    ArboristClassifier.load_classifier_weights(
        encoder.arborist, tree_head, morphology["state_dict"]
    )
    return model


def load_detector(path: Path, device="cpu", *, vision_factory=None):
    """Restore a classifier or proofreading model and its calibration."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = detector_from_checkpoint(state, vision_factory=vision_factory)
    del state["state_dict"]
    return model.to(device).eval(), state


def detector_from_checkpoint(state: Mapping, *, vision_factory=None):
    """Build a native detector from an already loaded training checkpoint."""
    cfg = state["config"]
    kind = cfg.get("model_type")
    if kind == "GraphOnly":
        model = ArboristClassifier.from_checkpoint(state)
    elif kind == "resnet3d":
        model = ResNet3D18.from_config(cfg)
        model.load_state_dict(state["state_dict"])
    else:
        # Older split checkpoints only tagged the graph head settings.
        split = kind == SplitModel.model_type or (
            kind is None and "gnn_hidden_dim" in cfg
        )
        cls = SplitModel if split else MergeModel
        model = cls.from_checkpoint(state, vision_factory=vision_factory)
    return model


def _batches(loader):
    """Normalize proposal graphs and collated batches to (inputs, labels)."""
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            yield batch
        else:
            yield batch.get_inputs(), batch.get_targets()


class StagedTrainer(Trainer):
    """Fit one stage with a validation recall or precision floor.

    Use enforced_recall for merge detection or enforced_precision for split
    correction. Set freeze_epochs when fine-tuning pretrained backbones.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        directory: Path,
        *,
        epochs: int,
        patience: int,
        device="cuda",
        freeze_epochs: int = 0,
        enforced_recall: float | None = None,
        enforced_precision: float | None = None,
    ):
        """Configure optimization and one validation operating point."""
        if epochs < 1 or patience < 1 or freeze_epochs < 0:
            raise ValueError(
                "Invalid epoch count, patience or freeze duration"
            )
        if enforced_recall is None and enforced_precision is None:
            raise ValueError("Specify enforced_recall or enforced_precision")
        if freeze_epochs and not isinstance(model, ProofreadingModel):
            raise ValueError(
                "Freezing requires a multimodal proofreading model"
            )

        # Use the same operating point for calibration and model selection.
        self.constraint = (
            "recall" if enforced_recall is not None else "precision"
        )
        self.metric = f"f1_at_{self.constraint}"
        self.freeze_epochs = freeze_epochs
        self.patience = patience
        self.directory = Path(directory)
        self.has_aux_heads = isinstance(model, MergeModel) and isinstance(
            model.head, MergeHead
        )

        # CUDA bfloat16 doesn't need gradient scaling.
        scale = (
            torch.device(device).type == "cuda"
            and not torch.cuda.is_bf16_supported()
        )
        super().__init__(
            model,
            self.directory.name,
            self.directory.parent,
            exp_name=self.directory.name,
            device=device,
            max_epochs=epochs,
            enforced_recall=enforced_recall,
            enforced_precision=enforced_precision,
            use_amp=scale,
        )

    def configure_optimizers(self, lr):
        """Fine-tune pretrained backbones at a lower learning rate."""
        return adamw_with_warmup(
            self.model,
            self.max_epochs,
            lr=lr,
            min_lr=0 if isinstance(self.model, ArboristClassifier) else 1e-6,
            fine_tune=self.freeze_epochs > 0,
        )

    # --- Training schedule ---
    def run(self, train_loader, val_loader, *, run_metadata=None) -> dict:
        """Keep the best feasible checkpoint and stop after stale epochs."""
        # Only the pretrained merge readouts form a usable initial detector.
        first_epoch = -1 if self.freeze_epochs and self.has_aux_heads else 0
        self.best_epoch = None
        with (self.directory / "metrics.jsonl").open("w") as log:
            for epoch in range(first_epoch, self.max_epochs):
                metrics = {"epoch": epoch}
                if epoch >= 0:
                    metrics.update(self.train_step(train_loader, epoch))
                metrics.update(self.val_step(val_loader, epoch))
                self._log_epoch(log, metrics)

                # Patience starts only after the first feasible checkpoint.
                self._save_if_improved(metrics, run_metadata)
                if self.best_epoch is None:
                    continue
                if epoch - self.best_epoch >= self.patience:
                    break

        if self.best_epoch is None:
            raise RuntimeError("No validation cutoff met the requested floor")
        return {"epoch": self.best_epoch, self.metric: self.best_f1}

    def train_step(self, loader, epoch: int) -> dict:
        """Train for one epoch, advance the scheduler and report mean loss."""
        if self.freeze_epochs:
            self.model.set_backbones_frozen(epoch < self.freeze_epochs)
        accumulator = self.train_epoch(_batches(loader), collect_scores=False)
        if not accumulator.n:
            raise ValueError("Training loader yielded no examples")
        self.scheduler.step()
        return {"train_loss": accumulator.loss / accumulator.n}

    def val_step(self, loader, epoch: int) -> dict:
        """Calibrate a cutoff and score it using validation data alone."""
        accumulator = self.val_epoch(_batches(loader))
        stats = accumulator.compute(
            min_recall=self.enforced_recall,
            min_precision=self.enforced_precision,
        )
        if self.metric not in stats:
            raise ValueError(
                "Validation requires both positive and negative labels"
            )

        # Infeasible floors have no threshold and cannot win.
        score = self._checkpoint_f1(stats, epoch)
        metrics = {"val_loss": stats["loss"], self.metric: score}
        if self.enforced_recall is not None:
            metrics["enforced_recall"] = self.enforced_recall
        else:
            metrics["enforced_precision"] = self.enforced_precision
        if score is not None:
            metrics["val_threshold"] = stats["threshold"]
        return metrics

    # --- Model inputs and losses ---
    def _model_inputs(self, inputs):
        """Select the needed modality before moving a batch to the GPU."""
        if not isinstance(inputs, Mapping):
            return inputs
        if isinstance(self.model, VisionModel):
            return inputs["img"]
        if isinstance(self.model, ArboristClassifier):
            if "tree_samples" in inputs:
                return inputs["tree_samples"]
            return inputs["tree_sample"]
        return inputs

    def forward_pass(self, inputs, labels):
        """Compute BCE, adding auxiliary losses only for trainable readouts."""
        inputs = self.to_device(self._model_inputs(inputs))
        labels = labels.to(self.device)
        with inference_autocast(self.device):
            if self.has_aux_heads and self.model.head.img_head.training:
                logits, loss = self._merge_loss_with_aux(inputs, labels)
            else:
                # Split patches are stored in half precision, even on CPU.
                if torch.is_tensor(inputs) and not torch.is_autocast_enabled():
                    inputs = inputs.float()
                logits = self.model(inputs).float()
                loss = self.criterion(logits, labels)
        return labels, logits, loss

    def _merge_loss_with_aux(self, inputs, labels):
        """Give each unimodal classifier half the weight of the fused one."""
        logits, img_logits, tree_logits = self.model.forward_with_aux(
            inputs["img"], inputs["tree_sample"]
        )
        img_loss = self.criterion(img_logits, labels)
        tree_loss = self.criterion(tree_logits, labels)
        loss = self.criterion(logits, labels) + 0.5 * (img_loss + tree_loss)
        return logits, loss

    # --- Reporting and checkpoints ---
    def _log_epoch(self, log, metrics):
        """Log the epoch metrics and print the selection score."""
        print(json.dumps(metrics), file=log, flush=True)
        print(
            f"{self.model_name} epoch {metrics['epoch']}: "
            f"val {self.metric}={metrics[self.metric]}",
            flush=True,
        )

    def _save_if_improved(self, metrics, run_metadata):
        """Save the first feasible epoch and any strict F1 improvements."""
        score = metrics[self.metric]
        if score is None:
            return
        if self.best_epoch is not None and score <= self.best_f1:
            return

        # Keep the previous checkpoint until the write succeeds.
        state = dict(
            metrics,
            config=self.model.config,
            state_dict=self.model.state_dict(),
        )
        if run_metadata is not None:
            state["run"] = run_metadata
        tmp = self.directory / "best.tmp"
        torch.save(state, tmp)
        tmp.replace(self.directory / "best.pth")

        self.best_epoch = metrics["epoch"]
        self.best_f1 = score
        self.val_threshold = metrics["val_threshold"]
