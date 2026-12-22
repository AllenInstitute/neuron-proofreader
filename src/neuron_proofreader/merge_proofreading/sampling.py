"""Per-brain sampling shared by live datasets and frozen site packs."""

import numpy as np


def cap_class_counts(n_pos, n_neg, limit):
    """Preserve the requested class ratio under a per-brain example cap."""
    if limit is None or n_pos + n_neg <= limit:
        return n_pos, n_neg
    scale = limit / (n_pos + n_neg)
    n_pos = max(1, int(n_pos * scale))
    return n_pos, limit - n_pos


def sample_negatives(annotated, random_pool, count, rng, annotated_frac=0.7):
    """Draw without replacement, filling shortages from the other pool."""
    n_ann = min(len(annotated), round(annotated_frac * count))
    n_rand = min(len(random_pool), count - n_ann)
    n_ann = min(len(annotated), count - n_rand)

    chosen = []
    if n_ann:
        chosen.append(rng.choice(annotated, size=n_ann, replace=False))
    if n_rand:
        chosen.append(rng.choice(random_pool, size=n_rand, replace=False))
    return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
