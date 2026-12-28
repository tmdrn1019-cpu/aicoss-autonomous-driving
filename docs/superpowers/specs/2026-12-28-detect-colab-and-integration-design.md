# Detect Colab Training Pipeline & Integration/Replay Design

- **Date:** 2026-12-28
- **Status:** Approved
- **Competition:** AICOSS 자율주행 경진대회 (AutoCar3G Autonomous Delivery, 2027-01-06 – 2027-01-08)

## 1. Intent & Why

With Stage-1 E2E pre-training complete, two high-leverage components remain before Day 1:
1. **`detect/` Day-1 rapid fine-tuning pipeline**: Pickup/Delivery zone visuals are revealed on Day 1. We need a validated dataset preparation helper and a 1-click Colab GPU notebook (`yolov8n.pt` -> ONNX with `nms=None`) that strictly satisfies `OnnxZoneDetector`'s contract (`640×640` RGB letterbox, raw `(1, 4+C, N)` output).
2. **`integration/` unified driving pipeline & offline replay**: Track reservation time is scarce. We need a hardware-agnostic `AutonomousDeliveryPipeline` combining `e2e`, `detect`, `MissionStateMachine`, and `to_actuator_command` (with duplicate-frame protection and inference-error fail-safes), plus a headless offline replay runner (`manifest.csv` or `.mp4`) to validate full missions before running on AutoCar3G.

## 2. Approaches Considered

- **Selected**: Pure-Python `detect/prepare.py` + `notebooks/train_detect_colab.ipynb` (enforcing `nms=None` + live `OnnxZoneDetector` verification) paired with hardware-agnostic `integration/{pipeline,replay}.py` using `Protocol` interfaces.
- **Why alternatives don't fit**:
  - Exporting YOLO with `nms=True`/`nms=False` produces `(1, N, 6)` boxes which silently corrupt `decode_yolo_output` for 2 classes (`4 + 2 == 6`).
  - Hard-coding AutoCar3G `Pop`/ROS2 APIs inside `integration/` before the Day-1 equipment briefing violates `AGENTS.md` and prevents host offline replay testing.

## 3. Scope

### Workstream 1 (`detect/`)
- `src/autocar_delivery/detect/prepare.py` (torch/ultralytics-free, CLI: `python -m autocar_delivery.detect.prepare`):
  - Validates YOLO label files against `MissionConfig` (`pickup_class_id`, `delivery_class_id`, finite `[0, 1]` `cx cy w h`, `w > 0`, `h > 0`), checks image readability (`np.fromfile` + `cv2.imdecode`), supports both flat (`*.jpg` + `*.txt`) and already-split (`images/{train,val}`) inputs, copies without modifying raw inputs into `output_dir/{images,labels}/{train,val}` (refusing non-empty `output_dir` unless `overwrite=True`), generates `data.yaml` via `write_yolo_dataset_yaml`, and writes `prepare_summary.json` with per-split/per-class counts.
- `notebooks/train_detect_colab.ipynb`: 6-cell Colab GPU workflow (`nvidia-smi`/clone/`ultralytics onnx onnxruntime` -> Drive zip extract + `detect.prepare` -> `yolov8n.pt` training -> ONNX export with default `nms=None` -> `OnnxZoneDetector` end-to-end validation & latency benchmark -> Google Drive backup).

### Workstream 2 (`integration/`)
- `src/autocar_delivery/integration/pipeline.py` (torch-free at import time):
  - `E2EPredictor` Protocol, `PipelineTickResult` frozen dataclass, `AutonomousDeliveryPipeline` class.
  - Enforces: `frame is None` timeout stop; still-fresh duplicate-frame hold in detection-confirming states (no double-counting `confirm_frames`) while still triggering `failsafe_frame_timeout` when frozen past `frame_timeout_s`; immediate fail-safe stop on any exception in E2E or ZoneDetector; single `to_actuator_command` call at the actuator boundary; per-stage latency measurements (ms).
- `src/autocar_delivery/integration/replay.py` (CLI: `python -m autocar_delivery.integration.replay`):
  - Replays `manifest.csv` (computing steering/throttle MAE & RMSE vs ground truth) or `.mp4`/`.avi` video headlessly through `AutonomousDeliveryPipeline`.
  - Produces structured JSON summary (`ReplayReport`: frame counts, state transition log, `completed_deliveries`, brake/error counts, latency p50/p95/mean & FPS, optional steering/throttle MAE/RMSE) and optional annotated debug video (`--output-video`).

## 4. Constraints & Non-Goals

- Never modify raw datasets, `configs/default.yaml`, `control/`, `safety.py`, `e2e/`, or official competition PDFs.
- Keep `detect/prepare.py` and `integration/` free of hard `torch`/`ultralytics`/`Pop`/`rclpy` imports at module load time.
- Avoid `cv2.imread`/`cv2.imwrite` (non-ASCII Windows path safety); handle `cv2.VideoWriter` non-ASCII paths safely.
- All unit tests run offline and fast on host CPU.
