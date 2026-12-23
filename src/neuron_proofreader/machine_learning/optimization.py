"""Shared gradient updates, validation and scheduling for binary classifiers.

Loaders yield (inputs, targets). The task's forward pass moves the batch to
its device and returns (targets, logits, loss), including any auxiliary loss.
"""

import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)

from neuron_proofreader.utils.ml_util import BinaryMetricAccumulator


def adamw_with_warmup(model, epochs, *, min_lr, fine_tune=False):
    """Use a lower LR for pretrained weights, then decay both rates."""
    params = model.parameters()
    if fine_tune:
        params = [
            {"params": model.fusion_parameters()},
            {"params": model.backbone_parameters(), "lr": 1e-5},
        ]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)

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
    metrics = BinaryMetricAccumulator()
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
    metrics = BinaryMetricAccumulator()
    for inputs, targets in loader:
        with torch.inference_mode():
            labels, logits, loss = forward_pass(inputs, targets)
        scores = logits.sigmoid()
        metrics.update(scores >= 0.5, labels, loss, scores=scores)
        if on_batch is not None:
            on_batch(inputs, labels, logits, metrics.n - len(labels))
    return metrics
