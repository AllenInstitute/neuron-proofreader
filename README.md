# Neuron Proofreader

[![License](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
![Code Style](https://img.shields.io/badge/code%20style-black-black)
[![semantic-release: angular](https://img.shields.io/badge/semantic--release-angular-e10079?logo=semantic-release)](https://github.com/semantic-release/semantic-release)
![Interrogate](https://img.shields.io/badge/interrogate-79.3%25-yellow)
![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen?logo=codecov)
![Python](https://img.shields.io/badge/python->=3.7-blue?logo=python)


<b> NeuronProofreader</b> is a Python library for automated proofreading of neuron reconstructions. It corrects both <b>split</b>  (over-fragmented neurons) and <b>merge</b>  (erroneously joined neurons) errors in large-scale connectomics datasets. The library processes neuron fragments in SWC format using a multimodal pipeline that identifies and corrects topological errors in whole-brain reconstructions.

<p>
  <img src="imgs/result.png" width="900" alt="">
  <br>
   <b> Figure: </b>NeuronProofreader reconnects fragmented neuron segments into coherent traces.
</p>

## Split Proofreading

The split correction proofreading pipeline consists of three main steps:

<blockquote>
  <p>a. <strong>Graph Construction</strong>: Reads neuron fragments stored as SWC files and loads them into a Networkx graph.</p>
  <p>b. <strong>Proposal Generation</strong>: Generates potential connections between nearby fragments.</p>
  <p>c. <strong>GNN-Based Inference</strong>: Predicts whether to accept or reject proposals based on the geometric and image-based features.</p>
</blockquote>
<br>

<p align="center">
  <img src="imgs/pipeline.png" width="800" alt="pipeline">
    <br>
  <b> Figure: </b>Visualization of split correction pipeline.
</p>


## Merge Proofreading

To prepare raw ZYX microscopy windows and matching skeleton masks for an
adaptive-asinh model, use `PatchTransform` from
[`machine_learning/patch_transforms.py`](src/neuron_proofreader/machine_learning/patch_transforms.py).
The same transform works on cached arrays and live patches:

```python
import numpy as np
from neuron_proofreader.machine_learning.patch_transforms import PatchTransform

# loader is a DetectionPatchLoader backed by local, S3 or GCS image data.
center, raw, mask = loader.read_raw_patch(node, (106, 106, 106))
transform = PatchTransform((96, 96, 96))
eval_patch = transform(raw, mask)
train_patch = transform(raw, mask, rng=np.random.default_rng(42))
```

The transform applies one spatial view to both channels, then estimates
background from positive image intensities only. `AdaptiveAsinh` also works
on a raw image without a mask. Existing percentile-based loaders keep their
original normalization and augmentation; do not normalize a patch twice.

## Installation
To use the software, in the root directory, run
```bash
pip install -e .
```

## Usage

To do...

## Contact Information
For any inquiries, feedback, or contributions, please do not hesitate to contact us. You can reach us via email at anna.grim@alleninstitute.org or connect on [LinkedIn](https://www.linkedin.com/in/anna-m-grim/).

## License
NeuronProofer is licensed under the MIT License.
