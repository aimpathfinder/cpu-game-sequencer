# CPU game sequencer

A CPU-only recorded-video prototype combining sparse optical flow, lightweight object detection and compact procedural instructions. The engine tracks screen-space motion every source frame and updates instructions and evidence-based descriptions at 5 Hz.

## Instruction disclaimer

**The instructions are experimental procedural suggestions, not trained or distilled neural weights.** This release is a research prototype, not a complete game-playing AI. Object labels and track identities can be wrong; false labels and tracking drift were observed in the initial replay. Guard identity, enemy aim, walkability, usable cover and 3D geometry are not established by these instructions.

The program does not capture a live game, execute keyboard/mouse controls, train a model, or call an LLM. A path closing on the screen center is not proof of an attack. Apparent feature growth is not a distance measurement. Calibrated alert, obstacle, cover and objective facts must come from independently verified application-specific evidence; the replay supplies none of them.

Benchmarks measure recorded-video processing, not performance alongside an active game or accuracy. Use your own lawfully obtained recordings and trusted model helpers. Respect the rules of the games and services you use. No accuracy, fitness-for-purpose or performance guarantee is provided. The same disclaimer is included in `instructions.json`.

## Install and run

Python 3.10 or newer is required. The verified environment used NumPy 2.2.6 and OpenCV 5.1.0.95 on Windows. The dependency pins are in `requirements.txt`.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe sequencer.py --video "your-recording.mp4" --out runs/motion
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python sequencer.py --video your-recording.mp4 --out runs/motion
```

The shown Windows setup was tested with an existing environment. Linux/macOS installation is provided as standard Python setup guidance and has not been verified in this release.

### Original synthetic smoke test

No gameplay recording is needed to check the motion-only pipeline. Using your virtual-environment Python executable, run:

```bash
python make_demo_video.py
python sequencer.py --video runs/synthetic-demo.avi --max-frames 120 --out runs/synthetic-smoke
```

This generates 120 original frames with moving texture and a rectangle, then replays them. It is a plumbing test, not gameplay or semantic-accuracy evidence. Generated recordings and run outputs are ignored by Git.

### Optional object detector

Obtain `nanodet.py` and `object_detection_nanodet_2022nov.onnx` from the [official OpenCV Zoo NanoDet model directory](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet). Place them together in `models/nanodet`, or supply their directory using `--model-dir`. Do not execute helpers from untrusted sources. The model and helper are not bundled.

```bash
python sequencer.py --video your-recording.mp4 --detect --pace --model-dir models/nanodet --out runs/semantic
```

Use the appropriate virtual-environment Python executable for your platform. On Windows, `Run-CPU-Sequencer.cmd "your-recording.mp4" --detect --pace` runs the same command, using `.venv` if present or `python` on PATH. Detection requires `--pace` so asynchronous result freshness follows source timestamps.

The CLI requires your video path; no recordings are included. By default it processes up to 900 frames. Adjust `--max-frames`, `--width`, `--strategy-hz` or `--semantic-hz` as needed.

## Processing and outputs

Sparse Lucasâ€“Kanade flow uses forward/backward validation. RANSAC estimates background image translation, rotation and apparent scale. Entity flow is compared against that transform. The optional COCO detector runs through OpenCV DNN on CPU. The wrapper normalizes NanoDet output-head ordering for OpenCV 5.

The asynchronous detector has one pending frame and one output slot, preventing an unbounded backlog. Stale or wrong-sequence results are rejected. Tracks expire after one second without a fresh detection. Sequence identities reset on long frame gaps, resolution changes or large image transitions.

Each track records an object-label hypothesis, bounding box, flow confidence, relative screen velocity, turn estimates, feature-extent changes and a screen-center closest-approach estimate. A bounded 32-point trajectory is sampled at about 5 Hz, retaining roughly six seconds when tracking remains valid. Recent events and camera transforms are bounded too.

`benchmark.json` reports timings, completion counts, freshness, errors and the final state. `states.jsonl` contains state snapshots on strategy ticks. Descriptions are cached between ticks; `strategy_updated` indicates a new instruction update. Event counts are repeated event observations, not unique-event totals.

OpenCV is configured for one native processing thread and FFmpeg for one decoder thread. Asynchronous detection adds a Python worker. This is not one total operating-system thread. The library changes OpenCV's process-wide thread/OpenCL settings; use an isolated process if integrating it with another application.

## Initial measured results

A 15-second Hitman 3 recording supplied 900 frames at 59.94 FPS. Tracking used 320Ã—180 images and NanoDet used 416-pixel letterboxed input. The original local replay completed on 17 December 2026.

| Measurement | Measured result |
|---|---:|
| Motion-only offline replay, including decoding | 157.23 FPS |
| Paced replay with asynchronous object detection | 59.67 FPS |
| Frames processed per run | 900 / 900 |
| Detection requests completed | 75 / 75 |
| Detector latency, median / p95 | 38.70 / 49.45 ms |
| Accepted detection age, median / p95 | 50.05 / 66.73 ms |
| Motion/state latency with detector, median / p95 | 2.29 / 5.68 ms |
| Instruction/description latency, median / p95 | 0.401 / 0.548 ms |
| Late frame deadlines | 2 / 900 |
| Detector errors | 0 |
| Initial regression suite | 20 passed |

The paced replay used 9.72 CPU-seconds across all process threads over 15.08 wall-seconds. Model initialization was measured separately at 27.53 ms. Offline FPS is processing throughput, not fresh 100-FPS input; fresh 100-FPS capture was not tested.

The sanitized original reports are in `benchmarks/`. They are historical measurements of the local prototype, not a new benchmark of this public copy. Private source paths were replaced, and no gameplay footage, screenshots, model weights, environment credentials or raw state logs are included. Verification of the public copy is recorded separately in `VERIFICATION.md`.

## Editing the instructions

`instructions.json` contains ordered rules. Each `when` list requires all named facts to be explicitly true. The first matching rule wins, with 200-ms hysteresis for nonurgent changes. Calibrated combat/reset suggestions can override immediately. Keep the empty-condition fallback last.

Available facts are `reset`, `combat_confirmed`, `blocked_confirmed`, `cover_confirmed`, `center_closing`, `person_visible` and `goal_known`. Editing rules does not train the detector or teach new skills. For actual instruction distillation, collect validated state/action pairs from human play or a competent teacher, train a small policy and evaluate on held-out clips and levels.

## Roadmap

Game-specific HUD calibration and role examples come next. Guard/civilian/player recognition, reliable cover and traversability checks, weapon/animation recognition, objective progression, 3D mapping and movement controls are not implemented. The current memory is a screen sequence, not a world map.

## Credits and rights

- [OpenCV](https://github.com/opencv/opencv) and its [optical-flow documentation](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html), Apache-2.0.
- [OpenCV Zoo NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet), Apache-2.0; model and helper obtained separately.
- The private benchmark used [MKIceAndFire's Hitman 3 recording](https://www.youtube.com/watch?v=GOfz8Ri3o5Y), section 600â€“615 seconds. The recording and screenshots are not distributed here. HITMAN and its associated marks belong to their respective owners; this project is not affiliated with or endorsed by the game publisher.

No license for the original project code has been selected for this initial public release. Public visibility alone does not grant a reuse license. Upstream dependencies retain their own licenses.
