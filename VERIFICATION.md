# Public release verification

Verified on Windows, 17 December 2026, using Python 3.10 with NumPy 2.2.6 and OpenCV 5.1.0.95. An existing working environment was used; a fresh dependency installation was not tested.

## Executed checks

```bash
python -m unittest discover -v
python make_demo_video.py
python sequencer.py --video runs/synthetic-demo.avi --max-frames 120 --out runs/synthetic-smoke
```

All **23 tests passed**: 20 motion/policy/detector-queue regression tests and three public-release checks. The additional tests verify the instruction disclaimer, portable model defaults and COCO labels, and the required user-supplied video argument.

The synthetic end-to-end smoke test processed **120 / 120 frames**, emitted ten strategy snapshots and completed with `error: null`. It used CPU only and reported one OpenCV processing thread and one decoder thread. No detector, game control or copyrighted recording was used in that smoke test.

The earlier real-video benchmark used the already installed NanoDet model and processed 900 frames. Its sanitized historical reports are in `benchmarks/`. It is not a fresh benchmark of this portable public copy. No claim of detection accuracy, gameplay skill or fresh 100-FPS capture is made.

## Release contents

Only source code, procedural instructions, dependency pins, a portable launcher, documentation, tests and sanitized benchmark JSON are included. Footage, screenshots, ONNX/GGUF weights, virtual environments, credentials, private filesystem paths and raw state logs are excluded. The original local prototype remains unchanged.
