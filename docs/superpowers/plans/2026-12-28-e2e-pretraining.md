# E2E Driving Model Pre-Training Implementation Plan

> **For agentic workers:** Per `GEMINI.md`, this plan is executed via two parallel terminal `Claude Code` workers using `TASK_1.md` (Dataset Importer & Catalog) and `TASK_2.md` (E2E Pre-training/Fine-tuning Pipeline & Colab Notebook), with strictly disjoint file ownership, followed by Neon review against `git diff` and full `pytest`. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a verified Donkey Car public dataset importer, transfer-learning & domain-augmentation upgrades to `autocar_delivery.e2e`, and a ready-to-run Google Colab GPU notebook so the team can pre-train a `resnet18` E2E driving model before Day 1 and rapidly fine-tune it on real AutoCar3G frames.

**Architecture:** Split into two non-overlapping packages: `dataset/donkey.py` downloads, safely extracts, filters, and converts public Donkey Car Tub v4 and Tub v2/v3 datasets into the repository's existing 5-column `manifest.csv` (`session_id` schema) plus `dataset_summary.json` and `verify_sign.jpg`. `e2e/` adds ImageNet-pretrained `resnet18`, `init_checkpoint` fine-tuning with backbone freezing/differential LR, OpenCV photometric/blur/vertical-ROI augmentation, `session_id`-level train/val splitting with train-only straight-frame balancing, CLI entrypoints, and a 6-cell Colab notebook.

**Tech Stack:** Python 3.10+, NumPy, OpenCV (`cv2`), PyYAML, PyTorch, torchvision, ONNX / ONNXRuntime, pytest, Google Colab (T4/L4 GPU).

**Spec:** [docs/superpowers/specs/2026-12-28-e2e-pretraining-design.md](file:///c:/Users/sokgu/Desktop/ART/자율주행경진대회/docs/superpowers/specs/2026-12-28-e2e-pretraining-design.md)

## Global Constraints

- `dataset/` must remain **torch-free** (only stdlib + `numpy`, `cv2`, `PyYAML`, existing `dataset` modules).
- Standard manifest schema is `("image_path", "steering", "throttle", "timestamp_s", "session_id")` from `autocar_delivery.dataset.recorder.MANIFEST_COLUMNS`.
- Never use `cv2.imread` or `cv2.imwrite` (Windows fails on non-ASCII repo path `자율주행경진대회`); always use `np.fromfile` + `cv2.imdecode` and `cv2.imencode` + `Path.write_bytes`.
- Default `pretrained=False` and pure synthetic fixtures so `pytest` always runs offline, fast, and deterministically on CPU.
- Keep `resnet18`'s head layout unchanged (`nn.Sequential(nn.Linear(in_features, 2), _ControlActivation())`, `fc.0.*`) and keep checkpoints `torch.load(..., weights_only=True)` compatible.
- Never apply uncorrected horizontal translation/rotation augmentation; only horizontal flip with steering negation and mild vertical ROI jitter are permitted.
- Never commit downloaded archives, datasets, `.pt`, or `.onnx` files to Git.
- Never touch `configs/default.yaml`, `control/`, `detect/`, `safety.py`, `config.py`, `preprocessing.py`, or official competition PDFs.

## Review Focus

1. **Nested directories & path traversal in `.tar.gz` archives:** Real Donkey Car tarballs often wrap `manifest.json`/`record_*.json` inside an extra folder, and untrusted tarballs may contain `../` or symlinks; safe extraction must reject traversal/links and auto-discover the nested tub root. (Pinned in Task 1 tests.)
2. **Corrupt/0-byte JPEGs & non-ASCII paths in real tubs:** A single unreadable image in a multi-thousand-frame tub must be skipped and counted in `skipped`, not crash the import, and `verify_sign.jpg` must write cleanly under Korean paths. (Pinned in Task 1 tests.)
3. **Invalid or degenerate `val_sessions` selection:** Unknown `session_id` names in `val_sessions`, or a split that leaves zero training samples, must raise a clear `ValueError` instead of silently ignoring typos or crashing inside `DataLoader`. (Pinned in Task 2 tests.)
4. **Backbone unfreezing after `freeze_backbone_epochs`:** Frozen backbone parameters must actually receive gradient updates once `epoch > freeze_backbone_epochs` (not remain stuck with `requires_grad=False` or omitted from the optimizer). (Pinned in Task 2 tests.)
5. **Multi-worker `DataLoader` augmentation RNG divergence:** When `num_workers > 0` on Colab/Linux, a deterministic `worker_init_fn` must re-seed each worker's dataset RNG so workers do not generate duplicate augmentations. (Pinned in Task 2 tests.)

---

## File Structure

| Owner | Path | Responsibility |
|---|---|---|
| Task 1 (`TASK_1.md`) | `configs/pretrain_datasets.yaml` | Verified catalog of 11 public Donkey Car tubs (9 train, 2 held-out val venues) |
| Task 1 (`TASK_1.md`) | `src/autocar_delivery/dataset/donkey.py` | Safe tar extraction, Tub v4 & v2/v3 parsing, filtering, train-only capping, `verify_sign.jpg`, `dataset_summary.json`, CLI (`python -m autocar_delivery.dataset.donkey`) |
| Task 1 (`TASK_1.md`) | `src/autocar_delivery/dataset/__init__.py` | Re-export public Donkey importer symbols |
| Task 1 (`TASK_1.md`) | `tests/test_donkey_importer.py` | Unit tests for Task 1 (offline synthetic Tub v4/v3 archives & folders) |
| Task 2 (`TASK_2.md`) | `src/autocar_delivery/e2e/model.py` | `pretrained: bool = False` for `resnet18`, `split_backbone_and_head_params(model)` |
| Task 2 (`TASK_2.md`) | `src/autocar_delivery/e2e/augment.py` | `AugmentConfig` + OpenCV/NumPy photometric, blur, and vertical ROI jitter helpers |
| Task 2 (`TASK_2.md`) | `src/autocar_delivery/e2e/dataset.py` | Optional `session_id` on `DrivingSample` + `augment_cfg` hook in `E2EDrivingDataset` |
| Task 2 (`TASK_2.md`) | `src/autocar_delivery/e2e/train.py` | `init_checkpoint`, freeze/differential LR, `session_id` split, train-only straight balancing, AdamW/CosineLR/EarlyStopping, steering MAE/RMSE, CLI (`python -m autocar_delivery.e2e.train`) |
| Task 2 (`TASK_2.md`) | `src/autocar_delivery/e2e/export.py` | CLI (`python -m autocar_delivery.e2e.export`) |
| Task 2 (`TASK_2.md`) | `src/autocar_delivery/e2e/__init__.py` | Re-export new E2E public symbols |
| Task 2 (`TASK_2.md`) | `configs/pretrain_colab.yaml` | Stage-1 Colab GPU pre-training preset (`resnet18`, `pretrained: true`, `throttle_loss_weight: 0.0`, augmentations) |
| Task 2 (`TASK_2.md`) | `configs/finetune_day1.yaml` | Stage-2 Day-1 AutoCar3G fine-tuning preset (`freeze_backbone_epochs: 2`, `backbone_lr_scale: 0.1`, `throttle_loss_weight: 0.5`) |
| Task 2 (`TASK_2.md`) | `notebooks/pretrain_e2e_colab.ipynb` | 6-cell Colab GPU workflow from download to Google Drive export |
| Task 2 (`TASK_2.md`) | `tests/test_e2e_pipeline.py` | Extended unit tests covering all new E2E features + backward compatibility |

---

### Task 1: Donkey Car Public Dataset Importer & Catalog (`TASK_1.md`)

**Files:**
- Create: `configs/pretrain_datasets.yaml`
- Create: `src/autocar_delivery/dataset/donkey.py`
- Modify: `src/autocar_delivery/dataset/__init__.py`
- Create: `tests/test_donkey_importer.py`

**Interfaces:**
- Consumes: `ManifestRow`, `inspect_manifest`, `format_report`, `write_manifest_rows` from `autocar_delivery.dataset.inspector`; `write_image` from `autocar_delivery.dataset.recorder`.
- Produces:
  - `DonkeySourceSpec(name: str, url: str, format: str = "auto", split_hint: str = "train", invert_steering: bool = False, min_throttle: float = 0.05)`
  - `DonkeyCatalog(sources: tuple[DonkeySourceSpec, ...], max_frames_per_train_session: int | None = None)`
  - `load_donkey_catalog(yaml_path: str | Path) -> DonkeyCatalog`
  - `extract_archive_safely(archive_path: str | Path, dest_dir: str | Path) -> Path`
  - `parse_donkey_tub(tub_dir: str | Path, session_id: str, fmt: str = "auto", min_throttle: float = 0.05, invert_steering: bool = False, max_frames: int | None = None) -> tuple[list[ManifestRow], dict[str, int]]`
  - `save_steering_sign_sheet(rows: Sequence[ManifestRow], output_path: str | Path) -> Path`
  - `build_pretrain_dataset(catalog: DonkeyCatalog, output_dir: str | Path, cache_dir: str | Path | None = None, only_names: Sequence[str] | None = None, overwrite: bool = False, local_tub_dirs: Mapping[str, Path] | None = None) -> dict[str, Any]`
  - CLI: `python -m autocar_delivery.dataset.donkey --catalog <yaml> --output-dir <dir> [--cache-dir <dir>] [--only <name> ...] [--max-frames-per-train-session <int>] [--overwrite]`
  - `dataset_summary.json` keys consumed by Task 2: `manifest_path`, `val_sessions`, `train_sessions`, `total_samples`, `per_session`, `report`.

- [ ] **Step 1: Write failing tests in `tests/test_donkey_importer.py`**
  - Cover: loading `configs/pretrain_datasets.yaml` (verifies ≥10 sources, ≥2 `val` sources, valid `split_hint`/`format`), `extract_archive_safely` (valid nested `.tar.gz`, rejects `../evil.txt`, rejects absolute path, rejects symlink), `parse_donkey_tub` for Tub v4 (`manifest.json` JSON Lines with `deleted_indexes`, `catalog_0.catalog`, `images/*.jpg`, skipping deleted/low-throttle/non-finite/corrupt-0-byte images, clamping steering to `[-1, 1]` and throttle to `[0, 1]`, `invert_steering=True`, `max_frames` uniform subsampling), `parse_donkey_tub` for Tub v2/v3 (`record_*.json` + images in tub root or nested dir), `save_steering_sign_sheet` creating a valid decodable BGR image under a Korean non-ASCII path, and `build_pretrain_dataset` writing standard 5-column `manifest.csv` (loadable by `inspect_manifest` and `e2e.dataset.load_driving_manifest`) + `dataset_summary.json` with `val_sessions` (verifying `max_frames_per_train_session` caps `train` sessions only and NEVER caps `val` sessions).
- [ ] **Step 2: Run test to verify failure**
  - Run: `pytest -v tests/test_donkey_importer.py --basetemp=.pytest_tmp_1`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'autocar_delivery.dataset.donkey'`).
- [ ] **Step 3: Create `configs/pretrain_datasets.yaml`**
  - Include the 11 HTTP-200-verified URLs (9 `train` tubs from `autorope/donkey_datasets` + 2 `val` tubs: `ucsd_morn` from `autorope/donkey_datasets` and `jordan_valley_hk` from `robocarstore/donkeycar-dataset`).
- [ ] **Step 4: Implement `src/autocar_delivery/dataset/donkey.py` and export in `src/autocar_delivery/dataset/__init__.py`**
  - Keep completely torch-free; use `urllib.request` streaming download to `.part` then atomic rename (skip if cached); check `tarfile` members for traversal/absolute/link/device before extraction; auto-discover nested tub root (`manifest.json` / `catalog_*.catalog` / `record_*.json`); use `np.fromfile` + `cv2.imdecode` to verify readability and `write_image` for `verify_sign.jpg`.
- [ ] **Step 5: Run tests to verify pass**
  - Run: `pytest -v tests/test_donkey_importer.py tests/test_dataset_tools.py --basetemp=.pytest_tmp_1`
  - Expected: 0 failures, 0 errors; delete `.pytest_tmp_1`.

---

### Task 2: E2E Transfer Learning, Augmentation, Session Split, CLI & Colab Notebook (`TASK_2.md`)

**Files:**
- Modify: `src/autocar_delivery/e2e/model.py`
- Create: `src/autocar_delivery/e2e/augment.py`
- Modify: `src/autocar_delivery/e2e/dataset.py`
- Modify: `src/autocar_delivery/e2e/train.py`
- Modify: `src/autocar_delivery/e2e/export.py`
- Modify: `src/autocar_delivery/e2e/__init__.py`
- Create: `configs/pretrain_colab.yaml`
- Create: `configs/finetune_day1.yaml`
- Create: `notebooks/pretrain_e2e_colab.ipynb`
- Modify: `tests/test_e2e_pipeline.py`

**Interfaces:**
- Consumes: `dataset_summary.json` (`val_sessions` list) produced by Task 1; standard 5-column `manifest.csv` (`session_id` column); `balance_steering_samples` concept (or pure helper on `DrivingSample` without mutating val).
- Produces:
  - `build_e2e_model(model_name: str = "pilotnet_lite", dropout: float = 0.1, pretrained: bool = False) -> nn.Module`
  - `split_backbone_and_head_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]`
  - `AugmentConfig(brightness_delta: float = 0.0, contrast_delta: float = 0.0, saturation_delta: float = 0.0, hue_delta: float = 0.0, blur_prob: float = 0.0, roi_vertical_jitter_ratio: float = 0.0)`
  - `apply_image_augmentations(image_bgr: np.ndarray, cfg: AugmentConfig, rng: random.Random) -> np.ndarray`
  - `jitter_roi_config(preprocess_cfg: E2EPreprocessConfig, max_vertical_delta: float, rng: random.Random) -> E2EPreprocessConfig`
  - `DrivingSample(image_path: Path, steering: float, throttle: float, session_id: str | None = None)`
  - `load_train_config(yaml_path: str | Path) -> TrainConfig`
  - Extended `TrainConfig` (all new fields default-compatible), `TrainSummary` (adds `best_val_steering_mae: float | None = None`, `best_val_steering_rmse: float | None = None`), `train_e2e_model(...)`
  - CLIs: `python -m autocar_delivery.e2e.train` and `python -m autocar_delivery.e2e.export`
  - Colab notebook: `notebooks/pretrain_e2e_colab.ipynb`

- [ ] **Step 1: Add failing unit tests in `tests/test_e2e_pipeline.py`**
  - Cover:
    - `build_e2e_model("pilotnet_lite", pretrained=True)` raises `ValueError`; `build_e2e_model("resnet18", pretrained=True)` calls `resnet18(weights=ResNet18_Weights.DEFAULT)` (tested via `monkeypatch`, no network!); `split_backbone_and_head_params` partitions 100% of parameters with no overlap for both `pilotnet_lite` and `resnet18`.
    - `AugmentConfig` validation (reject negative deltas, `blur_prob` outside `[0, 1]`, `roi_vertical_jitter_ratio >= 0.5`); `apply_image_augmentations` is an exact no-op when all deltas are `0.0`, deterministic with fixed `rng`, preserves HWC `uint8` shape; `jitter_roi_config` stays strictly inside `[0.0, 1.0]` with `top < bottom`.
    - `load_driving_manifest` reads optional `session_id` (3-column legacy manifests yield `session_id=None`; 5-column manifests preserve `session_id`).
    - Session-level train/val split: multi-session manifest keeps every session wholly on one side (zero session overlap); explicit `val_sessions` holds out exact sessions; unknown `val_sessions` or all-val split raises `ValueError`.
    - `max_train_straight_ratio` drops excess straight frames from **train only** and leaves **val** count untouched.
    - `init_checkpoint` fine-tuning: rejects `pretrained=True` + `init_checkpoint`; rejects `model_name`, `target_color_order`, `mean`, `std` mismatches; allows ROI / resolution changes with warning and saves new `preprocess_config` in output checkpoint (loadable by `PyTorchE2EPredictor` with new config and `weights_only=True`).
    - `freeze_backbone_epochs=1` over 2 epochs: verifies backbone weights do NOT change in epoch 1 and DO change in epoch 2, while head weights change in both; verifies `backbone_lr_scale` creates two param groups with scaled LR.
    - `early_stopping_patience`, `use_cosine_lr`, `weight_decay`, and `best_val_steering_mae` / `best_val_steering_rmse` finite reporting.
    - `load_train_config` loads both `configs/pretrain_colab.yaml` and `configs/finetune_day1.yaml` cleanly; `notebooks/pretrain_e2e_colab.ipynb` parses as valid JSON notebook referencing exact CLI module paths and config filenames.
- [ ] **Step 2: Run test to verify failure**
  - Run: `pytest -v tests/test_e2e_pipeline.py --basetemp=.pytest_tmp_2`
  - Expected: New tests FAIL while existing 51 tests still pass.
- [ ] **Step 3: Implement `model.py`, `augment.py`, `dataset.py`, `train.py`, `export.py`, `__init__.py`**
  - Preserve exact backward compatibility for all existing calls & tests.
  - Ensure `worker_init_fn` reseeds `dataset.rng` per worker when `num_workers > 0`.
  - Ensure checkpoint `train_config` dict serializes `AugmentConfig` and `tuple` fields as plain built-in dicts/lists so `torch.load(..., weights_only=True)` always succeeds.
- [ ] **Step 4: Create `configs/pretrain_colab.yaml`, `configs/finetune_day1.yaml`, and `notebooks/pretrain_e2e_colab.ipynb`**
  - Wire exact CLI flags (`--catalog`, `--output-dir`, `--overwrite`, `--config`, `--train-config`, `--manifest`, `--summary-json`, `--output`, `--device cuda`, `--verify`).
- [ ] **Step 5: Run tests to verify pass**
  - Run: `pytest -v tests/test_e2e_pipeline.py --basetemp=.pytest_tmp_2`
  - Expected: All tests pass (only `test_onnx_export_roundtrip` skipped if `onnx` not installed); delete `.pytest_tmp_2`.

---

## Self-Review Checklist (Completed)

- **Spec coverage:** Every requirement in Sections 3, 4, 5, and 6 of the spec maps directly to Task 1 or Task 2 (Tub v4 + v2/v3, `deleted_indexes`, `verify_sign.jpg`, `session_id` parity, `pretrained=True`, `init_checkpoint` strict/allowed preprocess check, freeze/diff LR, photometric/blur/vertical-ROI augmentation, train-only balancing/capping, Colab notebook + presets, ONNX export CLI).
- **Type consistency:** `dataset_summary.json` (`val_sessions`), 5-column `manifest.csv` (`session_id`), and all CLI flags match identically between Task 1, Task 2, and `notebooks/pretrain_e2e_colab.ipynb`.
- **Review Focus:** All 5 high-risk failure modes have dedicated assertions in Task 1 / Task 2 tests.
