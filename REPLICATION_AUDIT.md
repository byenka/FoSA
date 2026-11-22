# Release dependency audit

Comparison source: the local `Code` tree. All adaptations were made in this release tree. `COPY_PROVENANCE.tsv` lists the 39 copied files, source SHA-256, release SHA-256, and adaptation. The 15 copied Python files retain the source AST after removing docstrings and normalizing the model name to FoSA; 24 other files are byte-identical copies.

## Restored

- Ten independent audit/duplicate-check scripts and their two test modules.
- The J3 reference module required by differential tests.
- The two CANet model modules actually imported by C1, with the upstream README/attribution.
- The exact development partition, processing list, affine shift draws, upstream/derived item tables, external item tables, and duplicate/exclusion decisions.
- Original-image content manifests for DME, Messidor-2, RFMiD, FGADR, OEFI, and SUSTech-SYSU.

## Added or repaired

- `build_dme_labels.py` reuses the label-column parsing and DME-grade functions from `Code/ref_J3/results/a22_design/a22_real.py`, including whitespace normalization. Its output was compared read-only against the original pool table: all 1,411 grades matched. Diagnosis label tables are not redistributed.
- `reproduce.py` runs fresh replications with `FOSA_REPRODUCE=1`. The release scripts honor this only for historical protocol lock checks. Existing default lock behavior remains available for tests and archival use. Newly computed B1 gates, hash validation of images/checkpoints, and result overwrite guards remain active.
- `.gitignore` now allows the restored metadata and CANet source files to be included in a Git upload.
- Missing runtime dependencies `xlrd` and `networkx` are declared.
- The VASCX shell entry point now points to the provider-list generators that are actually present.
- `audit_contract.py` now runs the released architecture tests instead of depending on an absent internal contract document and a historical mutation PASS log. The separate mutation runner remains available for development.

## Deliberately not copied

| Source category | Reason / replacement |
|---|---|
| Raw images, official diagnosis labels | Obtain from dataset providers; pool labels can be regenerated locally |
| Pretrained and trained model files | External model assets; paths, hashes and requirements documented in `REPRODUCING.md` |
| J2 detector checkpoint (165,794,238 bytes) | Required for R0/teacher runs, distributed separately from this source package |
| Historical `LOCKED*`, hash locks and gate outputs | They certify the original experiment; modified public code cannot truthfully reuse their hashes |
| Ledger snapshots, result JSON, prediction files, logs | Prior results are not prerequisites for generating a new run |
| Upload scripts, server session scripts and machine environment freezes | Machine-specific operations; portable entry points and dependency requirements are supplied |
| X1 and posthoc landmark experiments | Separate exploratory workflows outside the released FoSA run plans |
| Full RETFound repository | Comparators instantiate `timm` models and load official weights directly |
| Full J3 project | Only the reference module used by the FoSA tests is restored |

Historical contract documents and mutation logs are not prerequisites for the release architecture check. No historical PASS logs or locks are fabricated to satisfy it.

## Verification boundary

Local verification on 2026-11-23:

- All 119 Python files parsed successfully.
- All 39 copied source files retained their source SHA-256 in `Code` after the work.
- The 15 copied Python files contain no residual comments or docstrings and are AST-equivalent after terminology normalization.
- Reconstructed DME grades matched all 1,411 original pool labels.
- The full 178-test run produced 166 passed, 11 skipped, and one smoke-test failure caused by requiring real images after item metadata became available.
- That smoke test was changed to use temporary synthetic images/item metadata. The complete training test module then produced 9 passed and 1 skipped.
- The public architecture entry point produced 35 passed and 1 skipped.
- The independent A6 audit regression and all FGADR target tests produced 5 passed.
- The full suite was not repeated after the synthetic smoke-fixture correction; the affected module and architecture/previous-missing-dependency checks were rerun successfully.
- Fresh-replication CLI dry runs worked, and a missing B1 statistical gate was still rejected.
- Git ignore checks confirmed restored metadata/CANet source are included while images, diagnosis labels and checkpoints remain ignored.

Python syntax, copied-code equivalence, metadata hashes, label reconstruction, entry-point dry runs, default guard tests, and synthetic functional tests can be verified locally. They do not establish that full training or manuscript numerical results have been reproduced. Those require dataset acquisition, all external checkpoints, and actual training/prediction runs.
