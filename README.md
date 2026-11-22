# FoSA: Fovea-anchored Spatial Adaptation

Implementation of FoSA, a spatial adaptation method that represents vision-transformer token positions in an image-specific retinal coordinate frame. The fovea is the origin, the optic disc defines the positive x-axis, and distances are expressed in fovea-disc units.

FoSA adapts a `timm` vision-transformer backbone through three components:

1. Frame-aware rotary position embeddings.
2. Two learned landmark tokens for the fovea and optic disc.
3. Gaussian radial pooling of patch tokens followed by a linear classifier.

## Repository layout

| Path | Contents |
|---|---|
| `src/j3x/` | FoSA model, data handling, training, metrics, and statistical utilities |
| `src/zovnet/` | retinal-frame geometry and shared image utilities |
| `scripts/` | data preparation, training, prediction, and model-weight utilities |
| `tests/` | unit and synthetic-data tests |
| `configs/` | model and training configurations |
| `third_party/` | small adapters from the authors' earlier projects |
| `data/models/pretrained/MANIFEST_SHA256_pretrained.tsv` | source revisions and SHA-256 hashes for pretrained weights |

## Data and model weights

Images, diagnosis labels, pretrained weights, trained checkpoints, and individual predictions are not distributed in this repository. Obtain every dataset from its provider and comply with its licence. The repository includes image identifiers, fold/group assignments, landmark coordinates, fixed shift transforms, derived item metadata, duplicate decisions, exclusion lists, and original-image hashes needed to reproduce the evaluated populations.

The two CANet model modules used by C1 are included under `third_party/canet/models/`, with the upstream README and attribution. Other CANet training code is not required by this implementation. RETFound comparators use `timm` implementations with the published weights; the original repository is linked for reference:

- CANet: <https://github.com/xmengli999/CANet>
- RETFound: <https://github.com/rmaphoh/RETFound>

## Environment

Use Python 3.12 and install the dependencies in `requirements.txt`. Install a compatible PyTorch and torchvision build for your CUDA or CPU environment before installing the remaining packages.

```bash
python -m pip install -r requirements.txt
pytest -q tests
```

See [REPRODUCING.md](REPRODUCING.md) for the input layout, label preparation, fresh-replication commands, external model requirements, and verification limits. [COPY_PROVENANCE.tsv](COPY_PROVENANCE.tsv) records the sources and hashes of restored files.

## Licence

Licence information will be added before public release.
