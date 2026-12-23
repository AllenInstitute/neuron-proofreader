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
    del state["state_dict"]
    return model.to(device).eval(), state


def _batches(loader, model):
    """Accept native proposal graphs or already collated (inputs, labels)."""
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            inputs, labels = batch
        else:
            inputs, labels = batch.get_inputs(), batch.get_targets()

        # Select only the required modality before moving data to the GPU.
        if isinstance(inputs, Mapping):
            if isinstance(model, VisionModel):
                inputs = inputs["img"]
            elif isinstance(model, ArboristClassifier):
                key = (
                    "tree_samples"
                    if "tree_samples" in inputs
                    else "tree_sample"
                )
                inputs = inputs[key]
        yield inputs, labels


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
        self.constraint = (
            "recall" if enforced_recall is not None else "precision"
        )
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

    def forward_pass(self, inputs, labels):
        """Use auxiliary BCE only when the two merge readouts are training."""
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
                # Split patches are stored in half precision, even on CPU.
                if torch.is_tensor(inputs) and not torch.is_autocast_enabled():
                    inputs = inputs.float()
                logits = self.model(inputs).float()
                loss = self.criterion(logits, labels)
        return labels, logits, loss

    def _epoch(self, epoch, train_loader, val_loader):
        """Train once, then calibrate one cutoff using validation only."""
        row = {"epoch": epoch}
        if epoch >= 0:
            if self.freeze_epochs:
                self.model.set_backbones_frozen(epoch < self.freeze_epochs)
            metrics = self.train_epoch(
                _batches(train_loader, self.model), collect_scores=False
            )
            if not metrics.n:
                raise ValueError("Training loader yielded no examples")
            self.scheduler.step()
            row["train_loss"] = metrics.loss / metrics.n

        # Infeasible precision targets have no cutoff and cannot win.
        metrics = self.validate_epoch(_batches(val_loader, self.model))
        stats = metrics.compute(
            min_recall=self.enforced_recall,
            min_precision=self.enforced_precision,
        )
        metric = f"f1_at_{self.constraint}"
        if metric not in stats:
            raise ValueError(
                "Validation requires both positive and negative labels"
            )
        row["val_loss"] = stats["loss"]
        row[metric] = self._checkpoint_f1(stats, epoch)
        row[f"enforced_{self.constraint}"] = (
            self.enforced_recall or self.enforced_precision
        )
        if row[metric] is not None:
            row["val_threshold"] = stats["threshold"]
        return row

    def _save_best(self, row, run):
        """Replace the previous checkpoint only after a successful write."""
        state = dict(
            row, config=self.model.config, state_dict=self.model.state_dict()
        )
        if run is not None:
            state["run"] = run
        tmp = self.directory / "best.tmp"
        torch.save(state, tmp)
        tmp.replace(self.directory / "best.pth")

    def run(self, train_loader, val_loader, *, run_metadata=None) -> dict:
        """Keep the best feasible F1 and its threshold from the same epoch."""
        # Only the pretrained merge readouts form a usable initial detector.
        first = -1 if self.freeze_epochs and self.has_aux_heads else 0
        metric = f"f1_at_{self.constraint}"
        best = None
        with (self.directory / "metrics.jsonl").open("w") as log:
            for epoch in range(first, self.max_epochs):
                row = self._epoch(epoch, train_loader, val_loader)
                score = row[metric]
                print(json.dumps(row), file=log, flush=True)
                print(
                    f"{self.model_name} epoch {epoch}: val {metric}={score}",
                    flush=True,
                )

                # Wait for the first feasible epoch before counting patience.
                if score is not None and (
                    best is None or score > self.best_f1
                ):
                    self.best_f1 = score
                    self.val_threshold = row["val_threshold"]
                    best = {"epoch": epoch, metric: score}
                    self._save_best(row, run_metadata)
                if best is not None and epoch - best["epoch"] >= self.patience:
                    break
        if best is None:
            raise RuntimeError("No validation cutoff met the requested floor")
        return best
