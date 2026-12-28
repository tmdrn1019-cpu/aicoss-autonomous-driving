# Detect Colab Training & Integration/Replay Implementation Plan

> **For agentic workers:** Per `GEMINI.md`, this plan is executed via two parallel `claude -p` background workers (`TASK_1.md` and `TASK_2.md`) with strictly disjoint file ownership, followed by Neon code review and full `pytest` verification.

**Goal:** Deliver a Day-1 YOLO dataset preparation/Colab training pipeline (`detect/`) and a hardware-agnostic unified autonomous delivery pipeline + offline replay validator (`integration/`).

**Architecture:** `detect/prepare.py` validates and splits YOLO datasets without `torch`/`ultralytics` and feeds `notebooks/train_detect_colab.ipynb`, which exports `yolov8n` ONNX with `nms=None` and verifies it through `OnnxZoneDetector`. `integration/pipeline.py` wraps `e2e`, `detect`, `MissionStateMachine`, and `to_actuator_command` with duplicate-frame and exception fail-safes, and `integration/replay.py` drives offline manifest/video verification.

**Tech Stack:** Python 3.10+, NumPy, OpenCV (`cv2`), PyYAML, Ultralytics (Colab only), ONNX / ONNXRuntime, pytest.

**Spec:** [docs/superpowers/specs/2026-12-28-detect-colab-and-integration-design.md](file:///c:/Users/sokgu/Desktop/ART/자율주행경진대회/docs/superpowers/specs/2026-12-28-detect-colab-and-integration-design.md)

## Global Constraints

- `detect/prepare.py` and `integration/{pipeline,replay}.py` must NOT import `torch` or `ultralytics` at module import time.
- Never use `cv2.imread`/`cv2.imwrite` (non-ASCII Windows path `자율주행경진대회`).
- Never overwrite raw datasets or non-empty output directories unless `overwrite=True`.
- Never commit datasets, videos, `.pt`, or `.onnx` files to Git.
- Never modify `configs/default.yaml`, `control/`, `e2e/`, `safety.py`, `detect/{detector,postprocess,dataset_yaml}.py`, or official PDFs.

## Review Focus

1. **YOLO label validation & background images (`detect/prepare.py`):** Missing `.txt` for an image is a valid background (negative) sample (must create an empty `.txt` in output `labels/`), while an existing `.txt` with unknown `class_id`, wrong column count, non-finite numbers, or boxes outside `[0, 1]` / `w <= 0` / `h <= 0` must raise `ValueError` citing file & line. (Pinned in Task 1 tests.)
2. **ONNX `nms=None` contract in Colab (`notebooks/train_detect_colab.ipynb`):** Exporting with `nms=True` or `nms=False` silently corrupts `decode_yolo_output` for 2 classes; Cell 4 must export with default raw output (never `nms=True`/`nms=False`) and Cell 5 must verify via `OnnxZoneDetector`. (Pinned in Task 1 tests.)
3. **Duplicate-frame hold vs camera freeze timeout (`integration/pipeline.py`):** Repeated `frame_id`/`timestamp_s` while fresh must NOT increment `confirm_frames` in `DRIVING_TO_PICKUP`/`DRIVING_TO_DELIVERY`, YET once `now_s - frame.timestamp_s > frame_timeout_s`, it MUST trigger `failsafe_frame_timeout` stop. (Pinned in Task 2 tests.)
4. **Inference exception fail-safe (`integration/pipeline.py`):** An exception in either `e2e_predictor.predict` or `zone_detector.detect` must NEVER propagate into an uncontrolled vehicle state or allow continued driving; both must produce a braking stop command (`steering=0.0, throttle=0.0, brake=True`) with clear `reason` and `error`. (Pinned in Task 2 tests.)
5. **Single `steering_sign` application & Windows non-ASCII video output (`integration/pipeline.py`, `integration/replay.py`):** `logical_command` stays in logical frame while `actuator_command` applies `steering_sign` once via `to_actuator_command`; `--output-video` under a Korean folder path must write a valid decodable video file cleanly. (Pinned in Task 2 tests.)

---

### Task 1: Day-1 Detect Dataset Prep & Colab Training Notebook (`TASK_1.md`)

**Files:**
- Create: `src/autocar_delivery/detect/prepare.py`
- Modify: `src/autocar_delivery/detect/__init__.py`
- Create: `notebooks/train_detect_colab.ipynb`
- Create: `tests/test_detect_prepare.py`

**Interfaces:**
- Consumes: `AppConfig`, `MissionConfig`, `load_config` (`autocar_delivery.config`); `mission_class_names`, `write_yolo_dataset_yaml` (`autocar_delivery.detect`).
- Produces: `PrepareSummary`, `validate_yolo_label_file`, `prepare_yolo_dataset`, CLI `python -m autocar_delivery.detect.prepare`, Colab notebook `notebooks/train_detect_colab.ipynb`.

- [ ] **Step 1:** Write failing unit tests in `tests/test_detect_prepare.py` covering label validation (valid, empty background, unknown class ID, out-of-range/non-finite/zero-size bbox, malformed column count), flat-folder 80/20 split, already-split folder validation & copy, non-empty output protection (`overwrite=False` vs `True`), Korean non-ASCII paths, `data.yaml` + `prepare_summary.json` outputs, and notebook JSON structure + `nms=None` / `OnnxZoneDetector` verification.
- [ ] **Step 2:** Implement `src/autocar_delivery/detect/prepare.py`, re-export in `detect/__init__.py`, and create `notebooks/train_detect_colab.ipynb`.
- [ ] **Step 3:** Run `pytest -v tests/test_detect_prepare.py tests/test_detect_pipeline.py --basetemp=.pytest_tmp_1` and delete `.pytest_tmp_1`.

---

### Task 2: Unified Integration Pipeline & Offline Replay Validator (`TASK_2.md`)

**Files:**
- Create: `src/autocar_delivery/integration/pipeline.py`
- Create: `src/autocar_delivery/integration/replay.py`
- Modify: `src/autocar_delivery/integration/__init__.py`
- Create: `tests/test_integration_pipeline.py`

**Interfaces:**
- Consumes: `AppConfig`, `load_config`; `ControlCommand`, `Detection`, `Frame`, `MissionState`; `is_frame_fresh`, `make_stop_command`; `MissionStateMachine`, `StepResult`, `to_actuator_command`; `ZoneDetector`, `StubZoneDetector`; `read_manifest_rows` (`dataset.inspector`).
- Produces: `E2EPredictor`, `PipelineTickResult`, `AutonomousDeliveryPipeline`, `StateTransition`, `ReplayReport`, `replay_manifest`, `replay_video`, CLI `python -m autocar_delivery.integration.replay`.

- [ ] **Step 1:** Write failing unit tests in `tests/test_integration_pipeline.py` covering full 3-delivery mission + `FREE_RUN` + `trigger_finish` through `AutonomousDeliveryPipeline`, `steering_sign=-1` single application, `frame=None` timeout stop, duplicate-frame hold + frozen-camera timeout transition, E2E exception fail-safe stop, detector exception fail-safe stop, `replay_manifest` (steering/throttle MAE/RMSE, transition log, latency metrics, JSON report), and `replay_video` (real synthetic `.mp4` under Korean path + optional annotated `--output-video` roundtrip).
- [ ] **Step 2:** Implement `src/autocar_delivery/integration/pipeline.py`, `src/autocar_delivery/integration/replay.py`, and export in `integration/__init__.py`.
- [ ] **Step 3:** Run `pytest -v tests/test_integration_pipeline.py --basetemp=.pytest_tmp_2` and delete `.pytest_tmp_2`.
