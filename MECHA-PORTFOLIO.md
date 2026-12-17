# Mecha: composite game perception and strategy

Mecha combines fast programs with intermittent AI specialists, shared scene memory and strategic commentary. The useful unit is a small observation task: update motion, check a weapon state, refresh a surface map, or explain the latest tactical change. Each result updates shared context instead of making one model reinterpret the entire game continuously.

The current foundation is the [CPU game sequencer](https://github.com/aimpathfinder/cpu-game-sequencer). It already runs CPU motion tracking, intermittent NanoDet detection, procedural instruction rules and a separately packaged CSV observation extension. The broader Mecha system below is its architecture and implementation backlog; its specialist models and game controls are not integrated yet.

## Portfolio instead of installing everything

This folder is a lightweight knowledge portfolio: software and installation notes (local bundle), a sortable software catalog (local bundle), prompt programs (local bundle), entity contract (local bundle), mindmaps and processing diagrams (local bundle), and resumption state (local bundle). The local portfolio program (local bundle) supports catalog sorting and prompt assembly without loading AI models.

Keep large weights, games, clips and virtual environments outside this repository. Record their official source, version, checksum, local installation status and restoration command. A portfolio preserves project knowledge and makes resumption simpler; running a component still requires its actual dependencies and weights.

## Processing lanes

| Lane | Work | Intended cadence | Present status |
|---|---|---|---|
| Fast motion | Bounded optical flow, camera compensation, track updates | Every available frame; target 50 or 100 FPS | Implemented; real clip is approximately 60 FPS |
| Objects | Person and generic object candidates | Around 5 Hz, asynchronous | Implemented with NanoDet |
| Geometry | Surface/obstacle grid and changed-cell updates | Event-triggered, at most 5 Hz | Implemented in local extension |
| Visual semantics | Weapons, posture, coarse role, cover and aim cues | Changed tracks or view; selected requests | Prompt contracts prepared |
| Context and policy | Fresh facts, events, objective and procedural priorities | Around 5 Hz or urgent events | Basic policy implemented; richer fusion planned |
| Commentary | Explain the most important supported change | Event-driven with a cooldown | Planned |

A 50 FPS lane has a 20 ms frame budget; a 100 FPS lane has 10 ms. The existing combined recorded replay processed 900 frames at 59.64 FPS with one missed frame deadline. Spatial scans averaged 2.97 ms. It generated eight visual prompts, but made no visual-model calls. Offline motion plus the CSV observer reached 136.57 FPS; that is processing throughput, not proof of live 100 FPS capture or gameplay.

CSV snapshots and image encoding are deferred until after the recorded replay. Live state is available in memory. Live periodic disk export should use a separate bounded writer rather than moving file writes back into the motion lane.

## One shared scene state

Store `sequence_id`, `view_id`, timestamp, camera state, objective, player state, entity tracks, surface cells, cover candidates and recent events. Every semantic fact carries a source, evidence, observation timestamp and expiry. `unknown` differs from a negative observation.

A specialist returns a small patch for one track or region. Validate its schema, sequence, view, track identity and freshness before merging. Motion changes must not erase a still-valid appearance attribute; disappearance or a scene cut must not preserve a stale aiming or weapon-state claim. Conflicting evidence generates a recheck rather than silently selecting the most confident model.

Use one pending request per specialist and initially one active expensive inference job overall. Drop superseded jobs. Reuse an existing worker where possible; extra processes can increase memory use and CPU contention rather than make inference faster. Enable additional models only after measuring their total effect on frame deadlines.

Mecha is an application composed of models and programs. A GGUF model is one possible component, not a container that automatically combines all those programs into a new trained network. A compact learned classifier or later distilled model could replace particular tasks after collecting labeled examples.

## Hitman entity checks

| Observation | Preferred evidence | Handling |
|---|---|---|
| Person / coarse role | Detection plus visible outfit or supplied game data | Start with person, security candidate, civilian candidate or unknown |
| Uniform | Focused appearance observation across frames | Keep descriptive appearance separate from confirmed faction |
| Standing / walking / running | Posture and camera-compensated motion | Distinguish screen speed from physical speed |
| Moving toward player | Relative motion, apparent size change and player reference | Store a screen-approach candidate unless calibrated position is available |
| Weapon visible / held / holstered | Object crop, hands and holster region | Occlusion yields unknown, not unarmed |
| Weapon used | Visible firing/recoil, calibrated HUD or supported audio evidence | Weapon held alone does not establish firing |
| Aim / aim target | Weapon/arm orientation and supported player reference | Store aim cues separately from `aiming_at_player` |
| Cover | Persistent surface geometry, player position and visibility | Keep cover candidate, tested cover and reachable route as separate states |

Prioritize a firing event or fresh, supported aim-at-player cue first. Next check armed approaching entities, calibrated detection/combat alerts and nearby usable cover. Idle people and fine outfit distinctions get less frequent observations. A false guard label should not decide every other field.

Cover observations should retain an anchor frame, screen region, camera reference, last confirmation and occlusion status. Reobserve after camera movement or lost visibility. A screen grid cannot preserve a reliable world position through an untracked camera move or teleport; a later navigation/SLAM or game-state adapter would supply that capability.

## Camera, ADS and scene transitions

Track image translation, rotation and scale continuously. Keep observed zoom separate from calibrated field-of-view degrees. Confirm aim-down-sights using game-specific visual/HUD evidence rather than scale change alone.

Loading, cuts and possible warps suspend old screen geometry and active trajectory claims. Resume with a new sequence/view and reacquire nearby entities. Permanent objective notes can survive; screen positions cannot. Track identity across these resets requires a separate validated reidentification method.

## Strategic commentary

Commentary reads the compact context, not every raw frame. It should state an important change, the evidence and one useful suggestion. For example, an approaching armed-person candidate can trigger a request to check the latest weapon and aim cues; it does not automatically establish hostility.

Keep commentary from blocking tracking. Maintain a small event history and suppress repeated lines until the situation changes. Voice synthesis is optional and outside the fast processing lane.

## Simple interface

The supplied local portfolio interface has Software, Prompt programs, Diagrams and Resume tabs. It lets you sort software, read installation notes and assemble a focused prompt from a JSON context. It does not call a model, capture a game or control inputs.

The later runtime interface can add Video, Map, Entities and Strategy tabs. A map selection should request only that region; an entity selection should expose fresh facts and evidence. Show lane latency, queue drops and observation age beside the output.

## Next implementation

Connect one visual specialist to the existing request/response API first. Evaluate weapon/posture/coarse-role prompts on the actual clip before enabling strategic commentary. Then add per-field expiry and temporal evidence fusion. Benchmark those additions together, including frame deadlines, CPU time, queue drops and model response age.

For learning, retain consented clips, annotations, accepted/rejected observations and action outcomes outside the public portfolio. Build an evaluation set with missed people, hidden weapons, similar outfits, camera turns and scene cuts. Improve one specialist or procedural rule at a time instead of treating a larger model as the only route to improvement.

## Instruction disclaimer

The prompts and procedural strategies are experimental suggestions. Generic object detections and visual hypotheses are not validated Hitman role, aim, physical walkability or cover labels. The portfolio's fit ratings are architectural judgments, not measured accuracy or speed scores. No new GPU session, model installation or game-control service is started by this portfolio.


# Mecha software portfolio

Use OpenCV and the existing NanoDet path as the CPU foundation; add one visual specialist only when a focused observation needs semantic interpretation. Keep other runtimes optional, and use Markdown plus Mermaid for project knowledge rather than installing every tool.

Checked 17 December 2026. Ratings are **subjective fit for the assigned role**, from 1 poor fit to 5 direct fit. They are not speed, accuracy or overall model rankings. Installation notes describe restoration options; this portfolio installs none of them.

## Catalog

| Software | Role | Fit | Project status | Description and source |
|---|---|---:|---|---|
| OpenCV | Continuous CPU vision | 5/5 | Integrated foundation | Image/video primitives, optical flow and camera/object-motion tracking; CPU and Windows support. [1] |
| Mermaid | Mindmaps and diagrams | 5/5 | Diagram sources supplied | Text-defined diagrams rendered in GitHub Markdown. [2] [3] |
| NanoDet / NanoDet-Plus | Intermittent object detection | 4/5 | Integrated foundation | Lightweight generic detector with CPU deployment routes and OpenCV Zoo ONNX examples. [4] [5] |
| ONNX Runtime | Optional model portability | 4/5 | Optional adapter | CPU inference runtime for exported ONNX graphs; Python and native/.NET packages. [6] |
| llama.cpp | Optional GGUF serving | 4/5 | Mecha adapter pending | C/C++ inference with CPU support, quantized models, local HTTP serving and structured-output features. [7] [8] |
| MiniCPM-V 4.7 1B variant | Intermittent visual semantics | 4/5 | Candidate; not Mecha-tested | Official multimodal GGUF variant with a Windows llama.cpp route and a required vision projector. [9] [10] |

OpenCV directly fits the existing deterministic tracking lane. NanoDet is useful for generic object boxes but still needs a specialist to distinguish a guard's uniform, a weapon state or aim cues. ONNX Runtime could simplify later model adapters without replacing those models.

llama.cpp provides a serving boundary for a selected GGUF model. MiniCPM-V is a candidate for selected crops and scene checks; its speed and accuracy on this computer have not been measured. The official model name uses the 1B designation; this catalog does not infer an exact total parameter count from it. The official GGUF card lists Q4_K_M at 672 MB, excluding the separate projector and runtime memory. [10]

Mermaid has a direct documentation role rather than a perception role. GitHub renders supported Mermaid fenced blocks, so the portfolio's diagrams can be edited and versioned alongside project notes. [3]

## Restore only the component you need

**OpenCV:** the existing lightweight Python environment already contains the working OpenCV/NumPy foundation. A separate environment can install `opencv-python` and `numpy` through pip; native source-build and Windows binary options are described by OpenCV. Preserve a known-working version when restoring the sequencer. [1] [11]

**NanoDet:** use the official [OpenCV Zoo NanoDet directory](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) for its helper and ONNX model. Point the sequencer's `--model-dir` at that directory. The broader NanoDet training setup is heavier and is not required by the existing CPU inference path. Native Windows NCNN guidance is available separately. [4] [5] [12]

**ONNX Runtime:** the documented Python CPU installation is `python -m pip install onnxruntime`. Windows builds require the Visual C++ runtime. Check the chosen graph's operators, preprocessing and output layout when adding an adapter. [6]

**llama.cpp:** use a prebuilt official release or its documented CPU CMake build, `cmake -B build` followed by `cmake --build build --config Release`. Windows source-build guidance uses Visual Studio/CMake. Select the model and compatible chat template separately. [7] [13]

**MiniCPM-V:** the official GGUF card documents `winget install llama.cpp` and `llama serve -hf openbmb/MiniCPM-V-4.7-1B-gguf:Q4_K_M`. That command may download model assets; it has not been executed here. Local vision inference also needs the matching `mmproj` and image input. Start with bounded still-image requests, not every video frame. [10]

**Mermaid:** GitHub Markdown rendering needs no local Mermaid installation. For local JavaScript usage, the official quickstart gives `npm install mermaid`. This portfolio's desktop program displays the editable source; GitHub provides the rendered view. [2] [3]

## Sorting and model records

`software.csv` preserves category, name, fit rating, runtime cost, integration status, description, source and installation method. Use the desktop catalog's headers or CLI sorting rather than rewriting the notes to reorder them:

```bash
python portfolio.py --sort fit_rating --descending
python portfolio.py --category inference
python portfolio.py --gui
```

For each installed model, add a separate manifest with repository/revision, weight file, SHA-256, quantization, projector, chat template, runtime version, actual RAM and tested latency. These records should distinguish “downloaded,” “can load,” “evaluated” and “integrated.” A license belongs to its software or model, not automatically to the entire composite system.

## References

[1]: https://docs.opencv.org/5.0/ "OpenCV documentation"
[2]: https://mermaid.js.org/intro/ "Mermaid quickstart"
[3]: https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams "GitHub diagram rendering"
[4]: https://github.com/RangiLyu/nanodet "NanoDet official repository"
[5]: https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet "OpenCV Zoo NanoDet model and examples"
[6]: https://onnxruntime.ai/docs/install/ "ONNX Runtime installation"
[7]: https://github.com/ggml-org/llama.cpp "llama.cpp official repository"
[8]: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md "llama.cpp server documentation"
[9]: https://github.com/OpenBMB/MiniCPM-V "MiniCPM-V official repository"
[10]: https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf "MiniCPM-V official GGUF vision model"
[11]: https://docs.opencv.org/4.13.0/d0/d3d/tutorial_general_install.html "OpenCV installation overview"
[12]: https://github.com/RangiLyu/nanodet/blob/main/demo_ncnn/README.md "NanoDet native NCNN setup"
[13]: https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md "llama.cpp build guide"


# Mecha diagrams

These diagrams describe the target architecture. Only motion, generic detection, basic procedural rules and the local CSV observation extension are implemented today. The other nodes represent planned integrations.

## Composite processing

```mermaid
flowchart LR
    V[Video frames] --> F[Fast motion and camera tracking]
    V --> D[Intermittent object detector]
    F --> G[Triggered geometry grid]
    D --> G
    F --> C[Shared context and expiry]
    G --> C
    D --> C
    C --> Q[Bounded specialist scheduler]
    Q --> W[Weapon and posture observer]
    Q --> M[Surface and cover observer]
    Q --> R[Coarse role observer]
    W --> A[Validate fresh patches]
    M --> A
    R --> A
    A --> C
    C --> P[Procedural priorities]
    P --> S[Strategic commentary]
    C --> E[CSV snapshots and project memory]
    E --> K[GitHub knowledge portfolio]
```

## Project mindmap

```mermaid
mindmap
  root((Mecha))
    Fast perception
      Camera motion
      Entity trajectories
      Bounded tracking
      50 FPS target
      100 FPS target
    Small observations
      Generic detection at 5 Hz
      Surface grid
      Weapon state
      Posture
      Uniform and coarse role
      Aim cues
      Cover persistence
    Shared context
      Sequences and views
      Evidence and expiry
      Partial patches
      Objective memory
      Camera resets
    Strategy
      Urgent threat checks
      Cover rechecks
      Route constraints
      Event-driven commentary
    Portfolio
      Software catalog
      Fit ratings
      Installation sources
      Model manifests
      Prompt versions
      Resume checkpoints
```

## One observation lifecycle

```mermaid
sequenceDiagram
    participant T as Fast tracker
    participant C as Context
    participant Q as Scheduler
    participant O as Specialist
    participant P as Policy
    T->>C: Motion and view update
    C->>Q: Changed entity or expired region
    Q->>O: One focused request and metadata
    Note over T,C: Fast tracking continues without waiting
    O->>C: Small evidence-backed patch
    alt Same identity, view and valid timestamp
        C->>C: Validate and merge changed fields
        C->>P: Fresh facts and event delta
    else Superseded or stale result
        C->>C: Discard patch
    end
```


## Local bundle verification

The separately delivered local bundle contains the desktop viewer, seven prompt programs, entity schema and resumption record. Its 20 tests and Tkinter construction check passed. This public page is documentation only; executable code and companion data are not uploaded by this update.
