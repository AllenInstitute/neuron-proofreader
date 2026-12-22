"""
Created on Fri May 8 11:00:00 2024

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Helper routines for reading and processing images.

"""

from functools import lru_cache
from matplotlib.colors import ListedColormap

import json
import matplotlib.pyplot as plt
import numpy as np
import tensorstore as ts
import torch
import torch.nn.functional as F

from neuron_proofreader.utils import io_util


# --- Visualization ---
def make_segmentation_colormap(mask, seed=42):
    """Assign black to background and reproducible colors to other labels."""
    rng = np.random.default_rng(seed)
    colors = np.zeros((int(mask.max()) + 1, 3))
    colors[1:] = rng.uniform(0.2, 1.0, size=colors[1:].shape)
    return ListedColormap(colors)


def _plot_mip_row(axes, volume, *, vmax=None, cmap=None):
    """Draw XY, XZ and YZ projections of a ZYX volume without ticks."""
    interpolation = "none" if cmap is not None else None
    for axis, (ax, title) in enumerate(zip(axes, ("XY", "XZ", "YZ"))):
        ax.imshow(
            np.max(volume, axis=axis),
            vmax=vmax,
            cmap=cmap,
            interpolation=interpolation,
            aspect="equal",
        )
        ax.set_title(title, fontsize=16)
        ax.set_xticks([])
        ax.set_yticks([])


def plot_image_and_segmentation_mips(img, segmentation, output_path=None):
    """Plot image and segmentation projections as two aligned rows."""
    img = np.asarray(img, dtype=np.float32)
    fig, axes = plt.subplots(2, 3)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    _plot_mip_row(axes[0], img, vmax=np.percentile(img, 99.9))
    _plot_mip_row(
        axes[1], segmentation, cmap=make_segmentation_colormap(segmentation)
    )
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=200)
    else:
        plt.show()
    plt.close(fig)


def plot_mips(img, vmax=None, output_path=None):
    """Show or save the three maximum-intensity projections of an image."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    _plot_mip_row(axes, img, vmax=vmax or np.percentile(img, 99.9))
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_segmentation_mips(segmentation):
    """Plot three maximum-label projections using a common colormap."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    _plot_mip_row(
        axes, segmentation, cmap=make_segmentation_colormap(segmentation)
    )
    fig.tight_layout()


# --- Helpers ---
@lru_cache(maxsize=None)
def _kernel_offsets(kernel_size):
    """Returns cached (1, k**3, 3) voxel offsets for a cubic fill kernel."""
    offsets = np.arange(kernel_size, dtype=np.int64) - kernel_size // 2
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), -1)
    return grid.reshape(1, -1, 3)


def annotate_voxels(img, voxels, kernel_size=3, fill_val=1):
    """Fill a cube around each in-bounds center in the image, in place."""
    voxels = np.asarray(voxels, dtype=np.int64).reshape(-1, 3)
    if len(voxels) == 0:
        return

    # Keep centers whose entire kernel fits, including asymmetric even sizes.
    lower = kernel_size // 2
    upper = np.asarray(img.shape) - (kernel_size - 1 - lower)
    voxels = voxels[np.all((voxels >= lower) & (voxels < upper), axis=1)]
    if len(voxels) == 0:
        return

    # Fill all kernels in one indexed assignment.
    idx = (voxels[:, None, :] + _kernel_offsets(kernel_size)).reshape(-1, 3)
    img[idx[:, 0], idx[:, 1], idx[:, 2]] = fill_val


def compute_iou3d(c1, c2, s1, s2):
    """Return the IoU of two axis-aligned boxes given centers and sizes."""
    # Extract shapes
    c1, s1, c2, s2 = map(np.asarray, (c1, s1, c2, s2))
    min1, max1 = c1 - s1 / 2, c1 + s1 / 2
    min2, max2 = c2 - s2 / 2, c2 + s2 / 2

    # Compute overlap
    overlap_min = np.maximum(min1, min2)
    overlap_max = np.minimum(max1, max2)
    overlap = np.maximum(overlap_max - overlap_min, 0)
    intersection = np.prod(overlap)
    union = np.prod(s1) + np.prod(s2) - intersection
    return intersection / union if union > 0 else 0


def find_img_path(root_prefix, brain_id):
    """Find the fused Zarr image for a brain under a GCS prefix."""
    bucket_name, _ = io_util.parse_cloud_path(root_prefix)
    for prefix in io_util.list_gcs_subprefixes(root_prefix):
        if brain_id in prefix:
            return f"gs://{bucket_name}/{prefix}whole-brain/fused.zarr"
    raise FileNotFoundError(f"Brain {brain_id} not found in {root_prefix}")


def get_contained_voxels(voxels, shape, buffer=0):
    """Keep voxels at least buffer voxels from the image boundary."""
    return [v for v in voxels if is_contained(v, shape, buffer)]


def get_driver(img_path):
    """Return the TensorStore format driver for a supported volume."""
    if ".zarr" in img_path:
        return "zarr"
    if is_precomputed(img_path):
        return "neuroglancer_precomputed"
    raise ValueError(f"Invalid image path at {img_path}")


def get_offset(center, shape):
    """Return the unclipped origin of a centered patch in voxel coordinates."""
    return tuple(c - s // 2 for c, s in zip(center, shape))


def get_slices(center, shape, img_shape=None):
    """Return crop slices, clipping at image boundaries when shape is known.

    If img_shape is omitted, shift the patch to avoid negative starts.
    Otherwise keep the original end so padding can restore alignment.
    """
    origin = map(int, get_offset(center, shape))
    if img_shape is None:
        starts = (max(0, i) for i in origin)
        return tuple(slice(i, i + size) for i, size in zip(starts, shape))
    return tuple(
        slice(max(0, i), min(i + size, int(limit)))
        for i, size, limit in zip(origin, shape, img_shape)
    )


def get_storage_driver(img_path):
    """Return the TensorStore storage driver for a cloud path."""
    if io_util.is_s3_path(img_path):
        return "s3"
    if io_util.is_gcs_path(img_path):
        return "gcs"
    raise ValueError(f"Unsupported path type: {img_path}")


def is_contained(voxel, shape, buffer=0):
    """Check the voxel and its margin against all spatial bounds."""
    margin = abs(buffer)
    return all(margin <= v < size - margin for v, size in zip(voxel, shape))


def is_patch_contained(center, patch_shape, image_shape):
    """Check whether a centered patch fits entirely inside the image."""
    start = np.asarray(get_offset(center, patch_shape))
    return np.all(start >= 0) and np.all(start + patch_shape <= image_shape)


def is_precomputed(img_path):
    """Check for Neuroglancer image or segmentation metadata."""
    try:
        # Build kvstore spec
        bucket_name, path = io_util.parse_cloud_path(img_path)
        driver = "s3" if io_util.is_s3_path(img_path) else "gcs"
        kv = {"driver": driver, "bucket": bucket_name, "path": path}

        # Open the info file
        store = ts.KvStore.open(kv).result()
        raw = store.read(b"info").result()

        if raw.state == "missing" or not raw.value:
            return False
        info = json.loads(raw.value)
        return (
            isinstance(info, dict)
            and info.get("type") in ("image", "segmentation")
            and "scales" in info
        )
    except Exception:
        return False


def normalize(img, percentiles=(1, 99.5)):
    """Scale between two percentiles and clip to [0, 1] in float32."""
    mn, mx = np.percentile(img, percentiles)
    out = img.astype(np.float32)
    out -= np.float32(mn)
    out /= np.float32(mx - mn + 1e-5)
    return np.clip(out, 0, 1, out=out)


def normalize_lut(img, clip, percentiles=(1, 99.5)):
    """Normalize a uint8 or uint16 patch via its clipped histogram.

    Compute percentiles with NumPy's linear interpolation and gather the
    float32 result without creating a clipped copy of the input volume.
    """
    # Count only observed levels and fold the bright tail into the clip bin.
    if not img.size:
        return img.astype(np.float32)
    hist = np.bincount(img.ravel())
    n_levels = min(int(clip) + 1, len(hist))
    cdf = hist[:n_levels].cumsum()
    cdf[-1] = img.size

    # Interpolate the two histogram percentiles at fractional ranks.
    ranks = np.asarray(percentiles, dtype=float) / 100 * (img.size - 1)
    lo = np.floor(ranks).astype(int)
    hi = np.ceil(ranks).astype(int)
    left = cdf.searchsorted(lo + 1)
    right = cdf.searchsorted(hi + 1)
    mn, mx = left + (right - left) * (ranks - lo)

    # Only calculate the stretch up to the clip level.
    levels = np.arange(n_levels, dtype=np.float64)
    lut = np.empty(len(hist), dtype=np.float32)
    lut[:n_levels] = np.clip((levels - mn) / (mx - mn + 1e-5), 0, 1)
    lut[n_levels:] = lut[n_levels - 1]
    return lut[img]


def pad_to_shape(img, target_shape, pad_value=0):
    """Pad symmetrically, placing any odd extra voxel on the high side."""
    widths = np.subtract(target_shape, img.shape)
    pads = [(n // 2, (n + 1) // 2) for n in widths]
    return np.pad(img, pads, mode="constant", constant_values=pad_value)


def resize(img, new_shape):
    """Resize a 3D intensity image to float32 with trilinear interpolation.

    Match scipy.ndimage.zoom(order=1) used in split training, including
    zero-filled trailing planes when rounding maps the last sample just
    past the input boundary.
    """
    new_shape = tuple(int(s) for s in new_shape)
    if tuple(img.shape) == new_shape:
        return np.array(img, dtype=np.float32, copy=True)

    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))
    out = F.interpolate(
        x[None, None], size=new_shape, mode="trilinear", align_corners=True
    )[0, 0].numpy()

    # Preserve the training-time SciPy border convention.
    for axis, (n_in, n_out) in enumerate(zip(img.shape, new_shape)):
        if n_out > 1:
            zoom_factor = np.float64(n_in - 1) / np.float64(n_out - 1)
            if np.float64(n_out - 1) * zoom_factor > n_in - 1:
                idx = [slice(None)] * 3
                idx[axis] = -1
                out[tuple(idx)] = 0
    return out


def resize_nearest(mask, new_shape):
    """Resize labels with nearest-exact sampling, preserving their dtype.

    This matches the pixel-center convention of skimage resize(order=0).
    """
    new_shape = tuple(int(s) for s in new_shape)
    if tuple(mask.shape) == new_shape:
        return np.array(mask, copy=True)
    x = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
    out = F.interpolate(x[None, None], size=new_shape, mode="nearest-exact")
    return out[0, 0].numpy().astype(mask.dtype, copy=False)


def to_physical(voxel, anisotropy, offset=(0, 0, 0)):
    """Map ZYX voxels to physical XYZ coordinates, then subtract the offset."""
    voxel = voxel[::-1]
    return tuple(v * a - o for v, a, o in zip(voxel, anisotropy, offset))


def to_voxels(xyz, anisotropy):
    """Map physical XYZ to ZYX voxel indices by truncating toward zero."""
    return tuple(int(xyz[i] / anisotropy[i]) for i in (2, 1, 0))
