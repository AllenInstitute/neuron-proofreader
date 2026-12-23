"""Pretrain single modalities or fine-tune a merge classifier.

Loaders yield (inputs, labels) for live or packed sites. Dataset splits,
experiment names, and sweeps belong to the caller.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from neuron_proofreader.machine_learning.train import (
    Trainer,
    adamw_with_warmup,
)
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.multimodal_arborist import MultimodalArborist
from neuron_proofreader.models.proofreading_models import MergeHead, MergeModel
from neuron_proofreader.models.vision_models import ResNet3D18
from neuron_proofreader.utils.ml_util import inference_autocast

DEFAULT_RECALL = 0.95


def warm_start(vision: dict, morphology: dict) -> MergeModel:
    """Initialize a detector at the mean of two pretrained logits."""
    backbone = ResNet3D18.from_config(
        {**vision["config"], "include_head": False}
    )
    encoder = MultimodalArborist(
        backbone, arborist_kwargs=morphology["config"]["arborist"]
    )
    model = MergeModel(encoder=encoder)
    backbone.load_classifier_weights(vision["state_dict"], model.head.img_head)
    ArboristClassifier.load_classifier_weights(
        encoder.arborist, model.head.tree_head, morphology["state_dict"]
    )
    return model


def load_detector(path: Path, device="cpu", *, vision_factory=None):
    """Restore a detector and its calibration metadata in one read."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = state["config"]
    if cfg.get("model_type") == "GraphOnly":
        model = ArboristClassifier.from_checkpoint(state)
    elif cfg.get("model_type") == "resnet3d":
        model = ResNet3D18.from_config(cfg)
        model.load_state_dict(state["state_dict"])
    else:
        model = MergeModel.from_checkpoint(
            state, vision_factory=vision_factory
        )
    del state["state_dict"]
    return model.to(device).eval(), state


class MergeTrainer(Trainer):
    """Use the shared epoch loops with staged unfreezing and auxiliary BCE."""

    def __init__(
        self,
        model,
        directory,
        epochs,
        device,
        freeze_epochs,
        *,
        enforced_recall=DEFAULT_RECALL,
    ):
        """Configure one pretraining or fine-tuning stage."""
        self.freeze_epochs = freeze_epochs
        self.has_aux_heads = isinstance(model, MergeModel) and isinstance(
            model.head, MergeHead
        )
        if freeze_epochs and not self.has_aux_heads:
            raise ValueError("Freezing requires a pretrained merge model")

        # CUDA bfloat16 doesn't need gradient scaling.
        scale = (
            torch.device(device).type == "cuda"
            and not torch.cuda.is_bf16_supported()
        )
        super().__init__(
            model,
            directory.name,
            directory.parent,
            exp_name=directory.name,
            device=device,
            max_epochs=epochs,
            enforced_recall=enforced_recall,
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

    def forward_pass(self, inputs, labels):
        """Apply auxiliary losses only when the unimodal heads are training."""
        inputs = self.to_device(inputs)
        labels = labels.to(self.device)
        with inference_autocast(self.device):
            if self.has_aux_heads and self.model.head.img_head.training:
                logits, img, tree = self.model.forward_with_aux(
                    inputs["img"], inputs["tree_sample"]
                )
                loss = self.criterion(logits, labels) + 0.5 * (
                    self.criterion(img, labels) + self.criterion(tree, labels)
                )
            else:
                logits = self.model(inputs).float()
                loss = self.criterion(logits, labels)
        return labels, logits, loss

    def _validation_metrics(self, loader):
        """Calibrate the cutoff at the same recall floor used for selection."""
        metrics = self.validate_epoch(loader)
        stats = metrics.compute(min_recall=self.enforced_recall)
        if "f1_at_recall" not in stats:
            raise ValueError(
                "Validation requires both merge and non-merge labels"
            )
        return {
            "val_loss": stats["loss"],
            "f1_at_recall": stats["f1_at_recall"],
            "enforced_recall": self.enforced_recall,
            "val_threshold": stats["threshold"],
        }

    def epochs(self, train_loader, val_loader):
        """Yield metrics for the initial detector and each training epoch."""
        # Score the two pretrained classifiers before any updates.
        if self.freeze_epochs:
            yield {"epoch": -1, **self._validation_metrics(val_loader)}

        # Unfreeze the backbones and their readouts together.
        for epoch in range(self.max_epochs):
            if self.freeze_epochs:
                self.model.set_backbones_frozen(epoch < self.freeze_epochs)
            metrics = self.train_epoch(train_loader, collect_scores=False)
            if not metrics.n:
                raise ValueError("Training loader yielded no examples")
            self.scheduler.step()
            yield {
                "epoch": epoch,
                "train_loss": metrics.loss / metrics.n,
                **self._validation_metrics(val_loader),
            }


def _save_best(directory, model, row, run):
    """Keep the previous best checkpoint intact until the write succeeds."""
    state = dict(row, config=model.config, state_dict=model.state_dict())
    if run is not None:
        state["run"] = run
    tmp = directory / "best.tmp"
    torch.save(state, tmp)
    tmp.replace(directory / "best.pth")


def fit(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    directory: Path,
    *,
    epochs: int,
    patience: int,
    device="cuda",
    run: dict | None = None,
    freeze_epochs: int = 0,
    enforced_recall: float = DEFAULT_RECALL,
) -> dict:
    """Fit one stage. Use freeze_epochs for pretrained multimodal runs.

    The loaders must be re-iterable. At each epoch, maximize precision at
    validation recall >= enforced_recall. Keep the best F1 at that cutoff.
    """
    if epochs < 1 or patience < 1 or freeze_epochs < 0:
        raise ValueError("Invalid epoch count, patience or freeze duration")
    directory = Path(directory)
    trainer = MergeTrainer(
        model,
        directory,
        epochs,
        device,
        freeze_epochs,
        enforced_recall=enforced_recall,
    )

    # Keep the weights and cutoff from the same validation epoch.
    best, best_epoch = -1.0, -1
    with (directory / "metrics.jsonl").open("w") as log:
        for row in trainer.epochs(train_loader, val_loader):
            epoch = row["epoch"]
            print(json.dumps(row), file=log, flush=True)
            score = row["f1_at_recall"]
            print(
                f"{directory.name} epoch {epoch}: "
                f"val F1@{100 * enforced_recall:g}={score:.4f}",
                flush=True,
            )
            if score > best:
                best, best_epoch = score, epoch
                _save_best(directory, model, row, run)
            if epoch - best_epoch >= patience:
                break
    return {"epoch": best_epoch, "f1_at_recall": best}
