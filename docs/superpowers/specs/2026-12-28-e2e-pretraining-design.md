# E2E Driving Model Pre-Training Design (Approach A — Colab GPU)

- **Date:** 2026-12-28
- **Status:** Ready for user approval (builder check completed)
- **Competition:** AICOSS 자율주행 경진대회 (AutoCar3G Autonomous Delivery, 2027-01-06 – 2027-01-08)
- **Chosen Approach:** Approach A — Multi-track public Donkey Car datasets + domain-generalization augmentation + ImageNet-initialized `resnet18` pre-training on Google Colab GPU + Day-1 rapid fine-tuning pipeline.

---

## 1. Intent & Why

The competition track layout, floor/lane appearance, lighting, and Pickup/Delivery zone visuals are not disclosed until Day 1 (2027-01-06 12:00), and physical track reservation time is scarce.

Pre-training an End-to-End (E2E) vision-to-control model **before the event** on publicly available 1/10–1/16 scale RC-car wide-angle camera driving datasets lets the team arrive with a backbone that already understands corridor/lane geometry, curve anticipation, and steering regression under RC-car camera perspective. On Day 1, instead of training from scratch on 2,000+ frames, the team can fine-tune from the pre-trained checkpoint on a smaller real-track dataset (e.g., 500–1,000 frames) and converge faster with better generalization.

---

## 2. Approaches Considered

1. **Approach A (Selected): Multi-track Donkey Car pre-training on Colab GPU + ImageNet `resnet18` + Day-1 fine-tuning**
   - Combines multiple indoor/outdoor RC-car tracks (`autorope/donkey_datasets` + `robocarstore/donkeycar-dataset`) with strong photometric/blur domain augmentation, ImageNet-initialized `resnet18`, steering-dominant pre-training loss, and checkpoint fine-tuning support.
   - *Trade-off:* Requires Google Colab GPU (local laptop has no NVIDIA GPU) and still requires brief Day-1 fine-tuning on real track frames rather than zero-shot racing.
2. **Approach B (Rejected): Local CPU-only `PilotNetLite` pre-training on a small subset**
   - Avoids Colab setup and runs fastest on Jetson, but `PilotNetLite` (~70K params, scratch init) has limited capacity to absorb multi-track visual invariance, weakening transfer benefit.
3. **Approach C (Deferred to follow-up): Full E2E pre-training + synthetic lane data + YOLOv8n (`detect/`) offline setup**
   - Valuable overall, but spans two independent sub-missions (`e2e` and `detect`). Note that `src/autocar_delivery/detect/` already has YOLO ONNX detector scaffolding (`92e1b61`); any further `detect/` pre-work stays a separate task.

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
1. **Public RC-car dataset importer (`autocar_delivery.dataset.donkey`):**
   - Download (from curated URL list) and convert Donkey Car Tub v4 (`manifest.json` + `catalog_*.catalog` + `images/`) and Tub v2/v3 (`record_*.json` + `<id>_cam-image_array_.jpg`) archives/directories into the repository's existing 5-column manifest schema (`MANIFEST_COLUMNS = ("image_path", "steering", "throttle", "timestamp_s", "session_id")`), reusing `ManifestRow`, `write_manifest_rows`, `inspect_manifest`, and `format_report` from `autocar_delivery.dataset.inspector`.
   - Use each dataset source's `name` as `session_id` so Donkey manifests work identically with `dataset.inspector`, `dataset.augment`, and Day-1 `DrivingSessionRecorder` manifests.
   - Filter out invalid frames: `deleted_indexes`, missing/corrupt images, non-finite values, stopped/reverse frames (`throttle < min_throttle`, configurable), and extreme out-of-range labels.
   - Generate a visual steering-sign verification image (`verify_sign.jpg`: left-turn, straight, and right-turn sample frames annotated with steering values) so the team confirms left=`-`, right=`+` matches AutoCar3G (`a = -0.5`, `d = +0.5` in `hanback-lab/Autocar3G`) before full training.
2. **Transfer-learning & domain-generalization upgrades (`autocar_delivery.e2e`):**
   - **Pretrained backbone option:** Add `pretrained: bool = False` to `build_e2e_model(...)` for `resnet18` (using `ResNet18_Weights.DEFAULT` when `True`, keeping `weights=None` default so unit tests never access the network). Keep `resnet18`'s head layout unchanged (`nn.Sequential(nn.Linear(in_features, 2), _ControlActivation())`, `fc.0.*`) to preserve 100% `state_dict` compatibility with legacy checkpoints. *(Architect call)*
   - **Checkpoint fine-tuning:** Add `init_checkpoint: str | None = None`, `freeze_backbone_epochs: int = 0`, and `backbone_lr_scale: float = 1.0` to `TrainConfig` / `train_e2e_model(...)`. Loading `init_checkpoint` strictly enforces matching `model_name`, `target_color_order`, `mean`, and `std` (raising `ValueError` on mismatch), while allowing Day-1 changes to ROI ratios and input resolution with a logged warning *(Architect call)*. The newly saved checkpoint records the new runtime `preprocess_config` and provenance metadata (`init_checkpoint`, `stage`).
   - **Session-aware validation split:** Add optional `session_id: str | None = None` to `DrivingSample` (reading the `session_id` column if present in `manifest.csv`). When `val_sessions` is configured in `TrainConfig`, hold out those exact sessions for validation; otherwise, when loaded samples contain ≥2 distinct non-empty `session_id` values and `val_ratio > 0`, deterministically split train/val at the **session level** (holding out whole sessions/tracks for validation). Fall back to existing deterministic random split when `session_id` is absent or single-valued.
   - **Train-only balancing & capping:** Keep validation sessions completely unmodified (no capping, no straight-frame dropping) so validation steering MAE/RMSE always measures the real driving distribution. Apply optional `max_frames_per_session` only to training sessions in `donkey.py`, and apply optional straight-frame balancing (`balance_straight_ratio`, using `dataset.augment.balance_steering_samples` logic) only to the training split inside `train_e2e_model` post-split *(Architect call)*.
   - **Domain-generalization training augmentations:** Add configurable training-only augmentations applied in `E2EDrivingDataset` (default off when all parameters are `0.0`, keeping existing parity tests untouched):
     - Photometric jitter: brightness, contrast, saturation, hue shift (reduces overfitting to one floor/tape color or hall lighting).
     - Optical/sensor jitter: mild Gaussian blur (bridges camera sharpness differences between Donkey Car cameras and AutoCar3G MIPI wide-angle camera).
     - Safe vertical ROI jitter: small random vertical crop offset (`±roi_vertical_jitter_ratio`, e.g. `0.03`) to tolerate small camera pitch/mount height differences between Donkey Car and AutoCar3G.
   - **Training loop improvements for GPU pre-training:** Optional `weight_decay`, cosine LR schedule (`use_cosine_lr`), early stopping (`early_stopping_patience`), `num_workers` / `pin_memory`, per-epoch steering MAE/RMSE metrics, and steering-dominant loss (`throttle_loss_weight=0.0` during public pre-training so foreign ESC throttle scales do not distort visual features; restored during Day-1 fine-tuning).
3. **Curated public dataset manifest & Colab GPU workflow:**
   - Commit a lightweight dataset catalog (`configs/pretrain_datasets.yaml`) listing verified, directly downloadable public tubs from `autorope/donkey_datasets` (via GitHub LFS media URLs) and `robocarstore/donkeycar-dataset`, covering diverse indoor/outdoor tracks.
   - Commit a pre-training hyperparameter preset (`configs/pretrain_colab.yaml`) and Day-1 fine-tuning preset (`configs/finetune_day1.yaml`).
   - Provide CLI entrypoints (`python -m autocar_delivery.dataset.donkey`, `python -m autocar_delivery.e2e.train`, `python -m autocar_delivery.e2e.export`) and a ready-to-run Colab notebook (`notebooks/pretrain_e2e_colab.ipynb`) that downloads data to Colab SSD, converts + displays the steering-sign check, trains `resnet18`, reports validation steering MAE/RMSE, exports & parity-checks ONNX, and saves artifacts to Google Drive.

### Non-Goals
- No changes to `control/` (`mission_fsm.py`, `stop_controller.py`), `safety.py`, or `detect/`.
- No changes to `configs/default.yaml` required schema (keep existing `load_config()` strict validation and all existing tests passing unchanged).
- No committing of downloaded datasets, extracted frames, `.pt` checkpoints, or `.onnx` files to Git (`.gitignore` already excludes `/data/*`, `/weights/`, `/runs/`, `*.pt`, `*.onnx`).
- No AutoCar3G live hardware / ROS2 / `Pop` integration in this task (reserved for Day-1 integration once hardware is briefed).

### Anti-Goals (Failure Modes to Explicitly Avoid)
- **Uncorrected horizontal geometric augmentation:** Never apply random horizontal translation or rotation without mathematically adjusting steering labels — doing so injects contradictory steering supervision. Only horizontal flip *with* steering sign negation (`flip_frame_and_steering`) and small vertical ROI shift are allowed.
- **Temporal leakage in validation:** Never evaluate pre-training generalization solely on a random frame-level split across continuous video tubs.
- **Schema split between `dataset/` and `e2e/`:** Never introduce a second session column name (`session` vs `session_id`); both `dataset/` and `e2e/` use `session_id`.
- **Implicit network access in tests:** Default `pretrained=False` and pure synthetic fixtures in `tests/` so `pytest` always passes offline and fast on CPU.
- **Silent steering-sign inversion:** Never train on an external dataset without a deterministic override (`invert_steering` per source if needed) and visual sample sheet (`verify_sign.jpg`).

---

## 4. Constraints & Compatibility

- **AutoCar3G reference specs** (from `hanback-lab/Autocar3G`, Day-1 tunable):
  - Front wide-angle MIPI camera (official recording example: `400×275` BGR, lower road crop `[120:270, :]` ≈ `roi_top_ratio: 0.44`).
  - Logical steering range `[-1.0, 1.0]` with left `< 0`, right `> 0`.
  - Edge target: NVIDIA Jetson (PyTorch / ONNX / TensorRT). `resnet18` at `224×224` runs in real time with TensorRT FP16 on Jetson while giving strong transfer features.
- **Backward compatibility:**
  - `DrivingSample` gains an optional `session_id: str | None = None` field with default `None`, so existing 3-argument constructions (`DrivingSample(path, steering, throttle)`) and 3-column CSV manifests continue to work unchanged.
  - `TrainConfig` keeps all existing defaults so existing tests (`TrainConfig(epochs=1, batch_size=4)`) remain deterministic and fast on CPU.
  - `load_e2e_checkpoint()` and `PyTorchE2EPredictor` remain 100% compatible with both legacy checkpoints and newly saved checkpoints (extra metadata keys are additive and built-in types/tensors only so `torch.load(..., weights_only=True)` keeps working).
  - `dataset/` continues to have **zero `torch` dependency** (preserving the existing module boundary noted in `dataset/__init__.py`).
- **Workflow & repository rules (`AGENTS.md` / `GEMINI.md`):**
  - Keep changes scoped cleanly to `src/autocar_delivery/dataset/`, `src/autocar_delivery/e2e/`, `configs/`, `notebooks/`, and `tests/`.
  - Implementation will be delegated to Claude Code via `TASK.md` after design approval and planning, then reviewed against `git diff` and tests.

---

## 5. High-Level Architecture & Data Flow

```
[configs/pretrain_datasets.yaml]
        │ (Curated autorope/donkey_datasets + robocarstore URLs + split_hint)
        ▼
[autocar_delivery.dataset.donkey]  ──► verify_sign.jpg (manual left/right sanity check)
  • Download .tar.gz (streaming, skip if cached)
  • Safe extract (path-traversal check) & parse Tub v4 (manifest.json + catalog_*.catalog)
    and Tub v2/v3 (record_*.json)
  • Filter deleted_indexes / stopped / reverse / corrupt / NaN
  • Cap max_frames_per_session on train sessions only (val sessions stay untouched)
  • Write standard 5-col manifest.csv (via write_manifest_rows) + dataset_summary.json
    (including resolved val_sessions and inspect_manifest stats)
        │
        ▼
[autocar_delivery.e2e.train]  (Stage 1: Colab GPU Pre-training)
  • Session-level train/val split (uses val_sessions from CLI/config or session_id split)
  • Optional train-only straight-frame balancing (val split untouched)
  • E2EDrivingDataset + AugmentConfig (photometric jitter, blur, mild vertical ROI jitter, h-flip)
  • resnet18(pretrained=True) + steering-dominant SmoothL1 loss (throttle_loss_weight=0.0)
  • AdamW / weight_decay + Cosine LR + EarlyStopping + val steering MAE/RMSE metrics
  • Save weights/pretrained_resnet18.pt (weights_only=True safe)
        │
        ├──► [autocar_delivery.e2e.export] -> ONNX export + verify_onnx_parity
        │
        ▼ (On Day 1 with real AutoCar3G track frames from DrivingSessionRecorder)
[autocar_delivery.e2e.train]  (Stage 2: Day-1 Fine-tuning)
  • init_checkpoint=weights/pretrained_resnet18.pt
  • Validates model_name + target_color_order + mean + std; warns if ROI/resolution changed
  • Optional freeze_backbone_epochs + backbone_lr_scale=0.1
  • Real AutoCar3G manifest (with session_id) + Day-1 config (tuned ROI/camera/throttle_loss_weight)
  • Save weights/day1_finetuned.pt -> ONNX/TensorRT -> AutoCar3G
```

---

## 6. Key Design Details

### 6.1 Curated Public Dataset Selection (`configs/pretrain_datasets.yaml`)
To maximize visual diversity while keeping Colab download/training time practical (~10–25 minutes on T4 GPU, ~1–2 GB total):
- **Primary pool (`autorope/donkey_datasets`, Tub v4, via `media.githubusercontent.com`):**
  - Indoor track circuits (e.g., `circuit_launch_20210716_1611`, `circuit_launch_20210716_1715`, `circuit_launch_ed_1`)
  - Fast lane / indoor hall tracks (e.g., `hive_fast_driving`, `hive_left_lane_driving`, `hive_right_lane_driving`, `aws_reinvient_adam`)
  - Different lighting / camera FOV / simulated warehouse (e.g., `driveway_120fov_leftlane`, `sim_warehouse_manual`, `ucsd_morn`)
- **Secondary pool (`robocarstore/donkeycar-dataset`, Tub v2/v3):**
  - `Hong Kong/Jordan Valley/tub_49_19-12-10.tar.gz` (semi-indoor mini-RC circuit, fluorescent lighting, 160×120)
- Each entry in `configs/pretrain_datasets.yaml` specifies: `name` (becomes `session_id`), `url`, `format` (`auto` | `tub_v4` | `tub_v3`), `split_hint` (`train` | `val`), `invert_steering` (`false` by default), and `min_throttle` (`0.05` by default).
- At least 2 distinct venues/tracks (e.g., `robocarstore` Jordan Valley + one `autorope` track not in `train`) are marked `split_hint: val` so validation MAE genuinely reflects unseen-track generalization.

### 6.2 Donkey Car Importer (`src/autocar_delivery/dataset/donkey.py`)
- Supports both local already-extracted tub folders and `.tar.gz` archives (safely validating tar member paths against path traversal / symlinks before extraction).
- **Tub v4 parser:** reads `manifest.json` (JSON Lines; collects `deleted_indexes` and catalog paths if present, or falls back to sorted `catalog_*.catalog`), iterates JSON-line records, resolves `cam/image_array` under `images/` (or tub root), reads `user/angle`, `user/throttle`, and optional `_timestamp_ms` (converted to seconds, or `None`).
- **Tub v2/v3 parser:** discovers `record_*.json` sorted by record index, resolves `cam/image_array` in the tub directory (or `images/`), reads `user/angle`, `user/throttle`, and optional `milliseconds` / timestamp.
- **Filtering & normalization:**
  - Skip deleted indexes, missing fields, non-finite values, missing/unreadable images.
  - Skip frames where `throttle < min_throttle` (stationary/reverse frames where steering is meaningless).
  - Clamp `steering` to `[-1.0, 1.0]` (applying `-steering` if `invert_steering=True`) and `throttle` to `[0.0, 1.0]`.
  - Apply optional `max_frames_per_session` uniform stride subsampling **only to `split_hint == "train"` sessions** (never truncating `val` sessions).
- **Outputs:**
  - Single standard 5-column `manifest.csv` written via `write_manifest_rows` (if `--overwrite` is passed, replaces an existing manifest explicitly; otherwise follows safe non-overwrite behavior).
  - `dataset_summary.json` containing `val_sessions` (list of `session_id`s with `split_hint: val`), per-session kept/skipped counts, and `DatasetReport` metrics from `inspect_manifest`.
  - `verify_sign.jpg`: 3×3 visual grid showing 3 strong-left (`steering < -0.35`), 3 straight (`|steering| < 0.08`), and 3 strong-right (`steering > 0.35`) frames with steering values & `session_id` drawn on each tile.

### 6.3 Model, Augmentation & Training (`src/autocar_delivery/e2e/`)
- **`model.py`:**
  - `build_e2e_model(model_name="pilotnet_lite", dropout=0.1, pretrained=False)`:
    - When `model_name == "resnet18"` and `pretrained=True`, initializes `resnet18(weights=ResNet18_Weights.DEFAULT)` and replaces `model.fc` with `nn.Sequential(nn.Linear(model.fc.in_features, 2), _ControlActivation())` — preserving exact `fc.0.*` `state_dict` keys for full legacy checkpoint compatibility.
    - `pretrained=True` with `pilotnet_lite` raises a clear `ValueError` (no ImageNet weights exist for `PilotNetLite`).
    - Provide helper `split_backbone_and_head_params(model)` so `train.py` can cleanly freeze/unfreeze backbone parameters and apply `backbone_lr_scale`.
- **`e2e/augment.py`:**
  - `AugmentConfig` frozen dataclass with safe disabled defaults (`0.0`):
    - `brightness_delta: float = 0.0` (e.g. `0.3` for pre-training)
    - `contrast_delta: float = 0.0` (e.g. `0.3`)
    - `saturation_delta: float = 0.0` (e.g. `0.3`)
    - `hue_delta: float = 0.0` (e.g. `0.08` fraction of OpenCV 180-degree hue wheel)
    - `blur_prob: float = 0.0` (e.g. `0.2`, 3×3 or 5×5 Gaussian blur)
    - `roi_vertical_jitter_ratio: float = 0.0` (e.g. `0.03`, shifts `[roi_top_ratio, roi_bottom_ratio]` slightly within `[0, 1]` while preserving valid non-empty crop)
  - Implemented using OpenCV/NumPy only (no heavy new dependencies), deterministic with the dataset's `rng`.
- **`e2e/train.py`:**
  - Extend `TrainConfig` with backward-compatible defaults:
    - `pretrained: bool = False`
    - `init_checkpoint: str | None = None`
    - `freeze_backbone_epochs: int = 0`
    - `backbone_lr_scale: float = 1.0`
    - `weight_decay: float = 0.0` (e.g. `1e-4` for Colab pre-training via `AdamW` when `weight_decay > 0`, or `Adam` when `0.0` to preserve exact existing determinism)
    - `use_cosine_lr: bool = False`
    - `early_stopping_patience: int = 0` (`0` = disabled)
    - `num_workers: int = 0`
    - `augment: AugmentConfig = AugmentConfig()`
    - `val_sessions: tuple[str, ...] = ()` (explicit held-out `session_id`s; if empty and samples have ≥2 distinct non-empty `session_id`s and `val_ratio > 0`, deterministically hold out ~`val_ratio` of sessions)
    - `max_train_straight_ratio: float = 1.0` (`1.0` = disabled; e.g. `0.45` in pre-training to prevent straight frames from dominating, applied **post-split to training samples only**)
  - When `init_checkpoint` is set:
    - Loads checkpoint with `weights_only=True`; cannot be combined with `pretrained=True` (raises `ValueError`).
    - Strictly validates `model_name`, `target_color_order`, `mean`, and `std` (raises `ValueError` on mismatch).
    - Allows ROI ratio and `input_width`/`input_height` changes with a logged warning (for Day-1 camera mount tuning), saving the new `app_cfg.e2e_preprocess` into the output checkpoint.
  - Extend `TrainSummary` with optional `best_val_steering_mae: float | None = None` and `best_val_steering_rmse: float | None = None` (default `None` for compatibility).
  - Checkpoint dict remains `weights_only=True` safe (plain Python dicts/primitives + tensor `state_dict`).

### 6.4 Colab Notebook (`notebooks/pretrain_e2e_colab.ipynb`)
- Clean, minimal 6-cell workflow:
  1. Check GPU (`nvidia-smi`), mount Google Drive, clone/pull repo & `pip install -e .` (plus `onnx`, `onnxruntime`).
  2. Download & convert curated tubs from `configs/pretrain_datasets.yaml` into `/content/data/pretrain/` via `python -m autocar_delivery.dataset.donkey`.
  3. Display `verify_sign.jpg` and `dataset_summary.json` inline so the user visually confirms left/right steering labels and session balance before training.
  4. Run Stage-1 pre-training (`python -m autocar_delivery.e2e.train --config configs/default.yaml --train-config configs/pretrain_colab.yaml --manifest /content/data/pretrain/manifest.csv --summary-json /content/data/pretrain/dataset_summary.json --output /content/weights/pretrained_resnet18.pt`) on CUDA GPU.
  5. Export to ONNX & run `verify_onnx_parity`, plus print validation steering MAE/RMSE & per-session breakdown.
  6. Copy final `pretrained_resnet18.pt`, `pretrained_resnet18.onnx`, and `train_summary.json` to Google Drive (`/content/drive/MyDrive/autocar3g_pretrain/`).

---

## 7. Left to the Builder

- Exact helper function decomposition within `dataset/donkey.py` and `e2e/augment.py`.
- Exact CLI argument flag names as long as they are clean, documented, and wired identically in `notebooks/pretrain_e2e_colab.ipynb`.
- Exact subset of ~6–10 tubs from `autorope/donkey_datasets` selected in `configs/pretrain_datasets.yaml` (must verify all URLs return HTTP 200 and represent diverse tracks/lighting, including at least 2 held-out `val` tracks including `robocarstore` Jordan Valley).
- Unit test coverage details (must cover Tub v4 + Tub v3 parsing, `deleted_indexes`, path-traversal safety in tar extraction, `session_id`-level val split, train-only straight balancing, augmentation determinism & bounds, `init_checkpoint` strict vs allowed preprocess validation, backbone freeze/unfreeze, `weights_only=True` load, and backward compatibility with all existing tests).
