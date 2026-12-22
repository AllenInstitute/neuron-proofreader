"""Select one brain's merge and nonmerge sites for a training epoch.

Live datasets may generate negatives on demand. Staged packs already contain
all their candidates. Both use the same cap and annotated-negative mix.
This module does not need the graph, image reader or training framework.
"""

import numpy as np


def cap_class_counts(n_pos, n_neg, limit):
    """Preserve the requested class ratio under a per-brain example cap."""
    if limit is None or n_pos + n_neg <= limit:
        return n_pos, n_neg
    scale = limit / (n_pos + n_neg)
    n_pos = max(1, int(n_pos * scale))
    return n_pos, limit - n_pos


def _sample_negatives(annotated, generated, count, rng):
    """Aim for 70% annotated negatives and fill shortages from either pool."""
    n_ann = min(len(annotated), round(0.7 * count))
    n_generated = min(len(generated), count - n_ann)
    n_ann = count - n_generated

    chosen = []
    if n_ann:
        chosen.append(rng.choice(annotated, size=n_ann, replace=False))
    if n_generated:
        chosen.append(rng.choice(generated, size=n_generated, replace=False))
    return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)


def sample_live_sites(merges, nonmerges, n_pos, n_neg, available):
    """Sample signed indices into separate merge and nonmerge tables.

    Nonmerge row i is encoded as -(i + 1). Indices beyond the nonmerge
    table request a fresh negative from the graph at retrieval time.
    """
    pos = np.random.choice(len(merges), size=n_pos, replace=False)
    if not len(nonmerges) or n_neg >= available:
        neg = np.random.choice(available, size=n_neg, replace=False)
    else:
        # Include both cached random rows and on-demand slots.
        annotated = (nonmerges["filename"] != "random").to_numpy()
        generated = np.concatenate(
            (np.flatnonzero(~annotated), np.arange(len(nonmerges), available))
        )
        neg = _sample_negatives(
            np.flatnonzero(annotated), generated, n_neg, np.random
        )
    return np.concatenate((-neg - 1, pos))


def sample_packed_sites(sites, rng, max_examples):
    """Draw balanced row indices from an ordered pack of labeled sites."""
    positives, annotated, generated = [], [], []
    for i, site in enumerate(sites):
        if site["label"] == 1:
            positives.append(i)
        elif site.get("is_annotated", True):
            annotated.append(i)
        else:
            generated.append(i)

    # Keep positive rows first; the caller shuffles across brains.
    available = min(len(positives), len(annotated) + len(generated))
    n_pos, n_neg = cap_class_counts(len(positives), available, max_examples)
    pos = rng.choice(positives, size=n_pos, replace=False)
    neg = _sample_negatives(annotated, generated, n_neg, rng)
    return np.concatenate((pos, neg))
