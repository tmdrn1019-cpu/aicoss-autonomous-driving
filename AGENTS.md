# Project Rules

Read by Claude Code (via CLAUDE.md), Antigravity (AGENTS.md), and Orca workers.
This file is the single source of truth for this project, combining competition-specific setup, multi-model role rules, and shared-team Git/engineering standards.

## Project

- Name: AICOSS 자율주행 경진대회 — AutoCar3G Autonomous Delivery
- Host & Schedule: 경북대학교 인공지능 혁신융합대학사업단 | 2027-01-06 (Wed) – 2027-01-08 (Fri), 2박 3일 (호텔라온제나 르미에르홀, 대구 수성구 범어천로 73)
- Team: 4-person shared team repository (`4인 1팀`)
- Purpose / Final Mission: Autonomous Delivery time-attack (`Autonomous Delivery 타임어택 과제 수행`) — depart from the start point, complete 3 Delivery tasks (recognizing Pickup zone & Delivery zone and executing stop control), pass through the free-run section, and reach the finish line in minimum time while avoiding track-departure and failed-delivery penalties.
- Sub-missions:
  1. Vision-based E2E driving dataset construction (`Vision based E2E driving dataset 구축`)
  2. Autonomous driving (E2E) model training & Edge AI optimization (`자율주행 모델 학습`)
  3. Object detection model training for Pickup zone & Delivery zone recognition (`객체 인식 모델 학습`)
  4. Stop control algorithm & integrated autonomous driving pipeline (`정지 제어 알고리즘 구현 및 모델 통합 구현`)
- Target Hardware: Hanback Electronics `AutoCar3G` (AutoCAR Ⅲ G) — Reference: https://github.com/hanback-lab/Autocar3G (NVIDIA Edge AI platform / JetPack, CAN FD MCU controller, wide-angle camera, 9-axis IMU, encoder DC motors, serial servo steering; confirm exact sensor/firmware setup during Day-1 equipment briefing).
- Stack: Ubuntu / NVIDIA JetPack, Python, ROS2 & Hanback `Pop` library (confirm exact versions from `hanback-lab/Autocar3G` and Day-1 environment), OpenCV, PyTorch, ONNX / TensorRT (edge optimization), YOLO / CNN vision models.
- Install / run / test commands: TBD — update this section as soon as the repository environment, AutoCar3G SDK/ROS2 packages, training scripts, and on-vehicle launch commands are initialized.
- Folders that must not be edited by agents:
  - `[붙임1] AICOSS 자율주행 경진대회 안내문.pdf` and any official competition handouts or rulebooks (e.g., `docs/official/`)
  - Unmodified upstream vendor or reference code (e.g., `vendor/`, `third_party/`, cloned `Autocar3G` reference repos)
  - Raw track-collected datasets (`data/raw/`) and archived/final competition weights or run logs (`weights/final/`, `runs/archive/`) unless explicitly requested

## Role split

- Implementer and reviewer must be different models. The same model must not approve code it wrote.
- Claude designs, writes task specs, and makes the final call.
- Default implementer: Gemini 4 Neon, high effort. Use it for repo-level edits, debugging, refactoring, and everyday features.
- Complex architecture, security review, and cross-module investigation: Gemini 4 Neon, Xhigh effort.
- Fast iteration on a clear task, adding tests, and conversion scripts: Gemini 4 Hydrogen.
- Security, auth, payment, and data-deletion changes (as well as safety-critical vehicle actuator/override changes or raw-dataset deletion): Claude Opus 5.5 at high effort implements, and a human approves.
- Free-model output is not merged until verified by tests or by a review from another model.
- Only one worker may hold write access to a given set of files at a time.
- Every task spec states: goal, files that may be edited, constraints, completion evidence, and the assigned model with the reason.
- Gemini 4 Argon has been removed. Do not assign it.

## When quota runs out

- If a worker stops because of quota or an interruption, retry the same task with another model using `--retry-of`.
- Every worker writes a progress file in the workspace (done, remaining, next step). A replacement worker reads that file first.
- Do not repeat the same retry for the same cause. After 3 failed attempts, report to the user.

## Project and collaboration principles

- Treat the repository as a shared 4-person team competition project (`4인 1팀`).
- Preserve each contributor's actual authorship. Do not attribute work to someone who did not create it.
- Follow the project's existing license and copyright notices (including Hanback `Autocar3G` and third-party model/library licenses). Do not change them without explicit authorization.
- Do not add AI attribution to commits, pull requests, or project metadata unless the user or project policy explicitly requests it.
- Do not add AI tools, bots, apps, or external collaborators to the repository or connected services without explicit approval.
- Before making broad changes, inspect the existing structure, conventions, and relevant documentation.

## Git workflow

- Prefer a separate feature or fix branch for each independent change; isolate parallel team work by sub-mission (`dataset`, `e2e`, `detect`, `control`, `integration`) to minimize merge conflicts during the 2박 3일 sprint.
- Open pull requests into the repository's designated primary branch.
- Do not assume that a `develop` branch or any particular branching model exists; inspect the repository first.
- Do not push changes, create or update pull requests, or publish releases unless explicitly requested.
- Do not merge pull requests on the user's behalf unless explicitly authorized.
- Never force-push or amend commits that have already been pushed to a shared branch or open pull request.
- Preserve the repository's established merge strategy. If no strategy is documented, use the least disruptive approach and ask before changing repository-wide policy.
- Do not bypass branch protection, required reviews, or other repository safeguards.

## Contribution conventions

- Follow the repository's existing commit-message and branch-naming conventions.
- If no commit convention exists, use Conventional Commits:
  `type(scope): subject`
- Common types include: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`, `ci`, and `revert`.
- Recommended scopes for this project: `dataset`, `e2e`, `detect`, `control`, `integration`, `edge`, `calib`, `docs`, and `ci`; omit a scope when it adds no useful information.
- Keep commit subjects concise, descriptive, and consistent with the repository's language and style.
- Pull request descriptions should explain:
  1. The problem or motivation.
  2. The changes made.
  3. How the changes were validated (unit tests, offline replay metrics, and/or on-track AutoCar3G results).
- Include or update relevant tests for features and bug fixes.
- Document setup, training, export (ONNX/TensorRT), and vehicle run commands when introducing or changing implementation workflows.

## Competition architecture and experiment discipline

- Detailed track layout, exact Pickup/Delivery zone visuals, and scoring/penalty rules are released on Day 1 (2027-01-06 12:00). Never hard-code unconfirmed track assumptions — keep thresholds, class names, ROI crops, and timers configurable.
- Structure code cleanly across the 4 sub-missions: data capture/labeling, E2E steering/speed driving model, Pickup/Delivery zone object detector, and stop-control + mission state machine (Start -> 3x Delivery [Pickup + Delivery] -> Free Run -> Finish).
- Preserve strict train-to-inference parity (camera resolution, FPS, RGB/BGR channel order, ROI crop, normalization, steering/throttle scaling, and class ID mappings) in shared config and utility modules.
- Treat physical track reservation time as scarce: validate pipelines offline on recorded frames/videos before running on the track, and log experiment metadata (dataset version, config, checkpoint, metrics, on-device FPS, and track-run outcome).
- If a lightweight monitoring/debugging UI or visualization tool is added later, keep it optional and decoupled from the on-vehicle control loop so it never degrades real-time inference FPS or blocks actuation.

## Engineering and vehicle safety principles

- Understand the existing architecture before changing it.
- Prefer small, focused, reviewable changes over unrelated refactoring.
- Reuse established patterns, utilities, and dependencies where practical.
- Avoid introducing unnecessary new dependencies, especially heavy packages that bloat the AutoCar3G Edge AI environment.
- Do not silently change public interfaces, ROS2 topics/messages, CAN/Pop control ranges, steering sign conventions, image formats, label maps, state-machine transitions, or expected behavior.
- Enforce hardware safety: clamp steering and throttle commands to safe configured bounds, support immediate manual override / emergency stop, and fail safe (stop the vehicle) on camera frame timeout, inference failure, or invalid control outputs rather than hiding failures with broad exception handling or silent fallbacks.
- Target real-time Edge AI performance on AutoCar3G; distinguish host/GPU benchmarks from actual on-device measurements.
- Keep code identifiers, file names, and user-facing text consistent with the project's existing conventions.
- Do not claim that a model, controller, or integrated run works, is accurate, or meets latency targets unless the relevant implementation and tests/runs support that claim.
- Clearly distinguish implemented and verified behavior from prototypes, assumptions, mock inputs, and unverified behavior.

## Data, models, privacy, and security

- Never commit credentials, API keys, Wi-Fi passwords, SSH keys, device tokens, access tokens, passwords, private keys, or other secrets.
- Use environment variables or local gitignored configuration for sensitive settings.
- Never commit raw driving datasets, recorded videos, rosbags, or large binary model weights (`.pt`, `.pth`, `.onnx`, `.engine`, `.trt`) directly to regular Git history; keep them gitignored and share via agreed storage or Git LFS, committing only lightweight schemas, manifests, configs, and scripts.
- Never overwrite or delete raw track-collected datasets without explicit human confirmation.
- Do not commit personal information, private user content, or sensitive data unless explicitly authorized and appropriate.
- Validate and sanitize untrusted inputs at appropriate system boundaries.
- Do not weaken authentication, authorization, encryption, or other security controls to make a feature easier to implement.
- Never force-add ignored files or directories without explicit authorization.

## Documentation and project organization

- Follow the repository's existing documentation structure.
- Keep official competition materials (`[붙임1] AICOSS 자율주행 경진대회 안내문.pdf`, Day-1 problem specs), experiment logs, architecture/runbook docs, and source code clearly separated.
- Update relevant documentation when behavior, setup, hardware calibration, training/export commands, architecture, or run procedures change.
- Do not move, rename, delete, or overwrite existing project materials or historical experiment records unless required for the task.
- Preserve historical or archived materials unless the user explicitly requests their removal.
- Prefer descriptive file names and maintain existing index or table-of-contents files.

## Testing and validation

- Identify the project's existing lint, unit test, offline replay, build/export, and end-to-end commands before making changes.
- Run the most relevant checks after implementation.
- Add tests for mission state-machine transitions (3x Delivery completion, Pickup/Delivery debounce/false-positive filtering, stop-duration & resume logic, Free Run transition, fail-safe stop), preprocessing/postprocessing parity, and actuator command clamping.
- Measure and report real on-device inference latency/FPS when changing models or TensorRT/ONNX export settings.
- Do not report a check as passed unless it was actually run and completed successfully.
- Report skipped checks, hardware-unavailable limitations, and failures clearly.
- Review the final diff for accidental changes, large binaries, generated artifacts, secrets, debug code, and unrelated modifications.
- Do not deliver a build or competition run configuration that fails required validation checks.

## Working with AI coding tools

- Treat repository instructions, official competition rules, user requests, and established project conventions as the source of truth.
- Do not invent track rules, competition constraints, APIs, sensor specs, metrics, or test results.
- Ask before performing destructive actions, changing repository-wide settings, deleting datasets/checkpoints, altering licensing, pushing/merging, publishing, deploying, or modifying external services.
- When requirements are ambiguous, inspect the code and documentation first; ask a focused question only if the ambiguity materially affects the implementation.
- Make changes only within the requested scope.
- At the end of a task, summarize what changed, what was tested, and anything that remains incomplete.
