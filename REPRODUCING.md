# Reproducing FoSA

Run commands from the repository root with Python 3.12. Install PyTorch/torchvision for your hardware, then `python -m pip install -r requirements.txt`. Training defaults to CUDA; use the training entry point's `--device cpu` for CPU checks.

## Included inputs

| Files | Purpose |
|---|---|
| `data/dme/dme_process_list.csv` | Original image IDs and required relative paths |
| `data/external/DME_originals/MANIFEST_SHA256_dme_originals.tsv` | Original-image content verification |
| `data/dme/dme_partition_v1.csv` | Exact fold and duplicate-group assignments |
| `data/dme/shift_draws_v1.csv` | Exact affine transforms for the three shifted copies |
| `data/dme/a22f_items.csv`, `j3x_items.csv` | Derived item metadata and landmark readings; the FoSA table omits lesion features |
| `data/external/j3x_items_*.csv` | External evaluation item metadata |
| `data/audit/j3x_*.csv` | Duplicate review, groups, and exclusion decisions |
| `configs/*.yaml`, `configs/s0.json` | Training recipe, run plans, selected learning rates, and coordinate scale |
| `audit/*.py` | Independent result and duplicate checks |
| `ref_J3/code/scripts/a18_premise.py` | Reference target definition used by the FGADR differential test |

These tables contain derived per-image research metadata, including identifiers and landmarks. They contain no image pixels or diagnosis labels. Use the released folds and exclusion decisions when reproducing the reported evaluation population. Excluding cross-fold duplicates from evaluation does not imply that the original models were retrained with reconstructed folds.

## Prepare images and labels

1. Obtain Messidor-1 and IDRiD grading images and annotations from their providers. Place originals at the relative paths in `dme_process_list.csv`, below `data/external/DME_originals/`. The hash manifest identifies the required image versions. The process list records the exact subset; do not silently substitute another dataset version.
2. Place Messidor `Annotation_Base*.xls` files in `data/dme_raw/messidor/` and IDRiD training annotations at `data/dme_raw/idrid/aIDRiD_Disease Grading_Training_Labels.csv`. Do not place annotation tables inside `DME_originals/`, because the image preprocessing check rejects them.
3. Build pool labels and process the originals and shifted copies:

```bash
python scripts/build_dme_labels.py
python scripts/build_dr_labels.py
python scripts/prepare_dme_a22.py process
python scripts/prepare_dme_a22_shift.py render
```

The label scripts restrict output to the released training pool. External test labels remain separate. The original J3 target-column parsing functions are reused by `build_dme_labels.py`.

`j3x_items.csv` can be used directly; it already includes the measured landmarks. To rebuild it from the released upstream table, use `python scripts/build_items.py dme --force`. This also recalculates `configs/s0.json`; preserve an original copy if comparing the released hash. To obtain new landmark readings, run the external VASCX provider, generate provider lists using the preparation scripts, and use `scripts/convert_vascx.py`. `scripts/run_vascx_server.sh` requires `VASCX_BIN` pointing to your own VASCX installation.

For FGADR, OEFI, SUSTech-SYSU, Messidor-2, IDRiD test, and RFMiD, obtain images and official annotations separately. The external item tables specify processed-image paths. Use `prepare_external.py --help`, `geom_params.py --help`, `fgadr_targets.py --help`, and `sustech_targets.py --help` for preprocessing and target generation. FGADR mask targets require the matching preprocessing geometry; do not apply raw masks to processed images without the transform.

## Model weights and external tools

Use `python scripts/fetch_weights.py --help` to acquire the supported pretrained backbones and inspect `data/models/pretrained/MANIFEST_SHA256_pretrained.tsv` for source revisions and hashes. The downloader resolves the current remote revision; for an exact historical replication, download the recorded revisions and verify hashes against a preserved copy of the released manifest before training. Some model downloads require provider access. Trained FoSA checkpoints are not bundled; train the models to create them.

C1 uses the included CANet `resnet50.py` and `cbam.py`. Attribution is preserved in `third_party/canet/README.md`; upstream CBAM attribution is also retained there. RETFound S1/S2 are built through `timm` and require their published checkpoints. S5 requires the FLAIR checkpoint.

R0, teacher distillation, and lesion-based comparisons additionally require the authors' J2 detector checkpoint at `data/models/j2/fasterrcnn_best_map50.pt`, with SHA-256 `608ed345203b2d29364a8c4966e2d18f37bda23bebbcb1b01befbb114ed34b29`. That trained checkpoint is not present in this release. The detector sentinel also needs its original evaluation data. Reproducing R0/distillation end to end therefore requires these external assets; passing unit tests does not establish their availability. VASCX is an external installation, not an included Python module.

## Run a fresh replication

Historical protocol locks and gate outputs belong to the original experiment and are not copied into a new run. Use the wrapper below to disable only checks for historical protocol marker/hash files. It does not create fake lock records. It preserves image/checkpoint hashes, the B1 statistical gate, duplicate/exclusion checks, and existing-result overwrite guards. Run in a separate checkout for each new replication.

```bash
python scripts/reproduce.py scripts/train_j3x.py --help
python scripts/reproduce.py scripts/run_j3x.py b1 --dry-run
python scripts/reproduce.py scripts/run_j3x.py b1
python scripts/reproduce.py scripts/read_j3x.py gate
python scripts/reproduce.py scripts/run_j3x.py b2
python scripts/reproduce.py scripts/read_j3x.py run
```

B1 needs data and weights for every selected arm. B2 requires the newly computed B1 gate to pass. The released selected learning rates are in `configs/lr_selected.yaml`. Additional evaluation entry points (`run_a2.py`, `run_a4.py`, `run_a5.py`, `run_a6.py`, `read_a*.py`, and `premise*.py`) use the same wrapper. Their plan files and input requirements remain applicable; A5/P6 are exploratory extensions rather than confirmed paper results.

Use `audit/audit_j3x.py`, `audit/audit_a4.py`, `audit/audit_a6.py`, and `audit/audit_leak.py` to inspect newly generated results. `python scripts/audit_contract.py` runs the released architecture tests for frame geometry, rotary embeddings, pooling heads, and FoSA invariants. It does not require the absent historical architecture document or a prior mutation PASS log. `tests/mut_j3x.py` remains an optional development tool; its mutation results must be generated on the current code.

## Verify

```bash
python -m pytest -q -p no:cacheprovider
```

The suite combines synthetic tests and tests that require real datasets or weights. Missing external assets may cause skips. Full training and replication of manuscript values require data, trained auxiliary assets, compatible GPU resources, and all prediction runs; synthetic test success alone does not reproduce those values.
