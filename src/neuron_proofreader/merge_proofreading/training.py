"""Pretrain single modalities or fine-tune a merge classifier.

Loaders yield (inputs, labels) for live or packed sites. Dataset splits,
experiment names, and sweeps belong to the caller.
"""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from neuron_proofreader.machine_learning import optimization
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.multimodal_arborist import MultimodalArborist
from neuron_proofreader.models.proofreading_models import MergeHead, MergeModel
from neuron_proofreader.models.vision_models import ResNet3D18
from neuron_proofreader.utils.ml_util import TensorDict, inference_autocast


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


def _forward_pass(model, device, inputs, labels, *, auxiliary=False):
    """Apply the auxiliary BCE terms only during joint fine-tuning."""
    inputs = TensorDict.move(inputs, device)
    labels = labels.to(device)
    with inference_autocast(device):
        if auxiliary:
            logits, img, tree = model.forward_with_aux(
                inputs["img"], inputs["tree_sample"]
            )
            loss = bce(logits, labels) + 0.5 * (
                bce(img, labels) + bce(tree, labels)
            )
        else:
            logits = model(inputs).float()
            loss = bce(logits, labels)
    return labels, logits, loss


def _validation_metrics(model, loader, forward_pass):
    """Select at 95% recall and calibrate both thresholds on the same pass."""
    metrics = optimization.validate(model, loader, forward_pass)
    stats = metrics.compute(min_recall=0.95)
    if "f1_at_recall" not in stats:
        raise ValueError("Validation requires both merge and non-merge labels")
    return {
        "val_loss": stats["loss"],
        "f1_at_recall": stats["f1_at_recall"],
        "val_threshold_95": metrics.threshold_at_recall(0.95),
        "val_threshold_96": metrics.threshold_at_recall(0.96),
    }


def _save_best(directory, model, row, run):
    """Keep the previous best checkpoint intact until the write succeeds."""
    state = dict(row, config=model.config, state_dict=model.state_dict())
    if run is not None:
        state["run"] = run
    tmp = directory / "best.tmp"
    torch.save(state, tmp)
    tmp.replace(directory / "best.pth")


def _epochs(model, train_loader, val_loader, device, epochs, freeze_epochs):
    """Report one set of training and validation metrics per epoch."""
    # Set up optimization for either a fresh or a pretrained model.
    fine_tune = freeze_epochs > 0
    auxiliary = isinstance(model, MergeModel) and isinstance(
        model.head, MergeHead
    )
    if fine_tune and not auxiliary:
        raise ValueError("Freezing requires a pretrained merge model")
    forward = partial(_forward_pass, model, device)
    optimizer, scheduler = optimization.adamw_with_warmup(
        model,
        epochs,
        fine_tune=fine_tune,
        min_lr=0 if isinstance(model, ArboristClassifier) else 1e-6,
    )
    scale = (
        torch.device(device).type == "cuda"
        and not torch.cuda.is_bf16_supported()
    )
    scaler = torch.amp.GradScaler("cuda", enabled=scale)

    # Score pretrained classifiers once before any updates.
    if fine_tune:
        yield {"epoch": -1, **_validation_metrics(model, val_loader, forward)}

    # Unfreeze both backbones and enable their losses together.
    for epoch in range(epochs):
        frozen = epoch < freeze_epochs
        if fine_tune:
            model.set_backbones_frozen(frozen)
        train_forward = partial(forward, auxiliary=auxiliary and not frozen)
        metrics = optimization.train_epoch(
            model,
            train_loader,
            train_forward,
            optimizer,
            scaler,
            collect_scores=False,
        )
        if not metrics.n:
            raise ValueError("Training loader yielded no examples")
        scheduler.step()
        yield {
            "epoch": epoch,
            "train_loss": metrics.loss / metrics.n,
            **_validation_metrics(model, val_loader, forward),
        }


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
) -> dict:
    """Fit one stage. Use freeze_epochs for pretrained multimodal runs.

    The two loaders must be re-iterable. The optional run metadata is stored
    in the checkpoint without requiring experiment-specific classes.
    """
    if epochs < 1 or patience < 1 or freeze_epochs < 0:
        raise ValueError("Invalid epoch count, patience or freeze duration")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.to(device)
    rows = _epochs(
        model, train_loader, val_loader, device, epochs, freeze_epochs
    )

    # Select only on validation, keeping both thresholds from one epoch.
    best, best_epoch = -1.0, -1
    with (directory / "metrics.jsonl").open("w") as log:
        for row in rows:
            epoch = row["epoch"]
            print(json.dumps(row), file=log, flush=True)
            score = row["f1_at_recall"]
            print(
                f"{directory.name} epoch {epoch}: val F1@95={score:.4f}",
                flush=True,
            )
            if score > best:
                best, best_epoch = score, epoch
                _save_best(directory, model, row, run)
            if epoch - best_epoch >= patience:
                break
    return {"epoch": best_epoch, "f1_at_recall": best}
