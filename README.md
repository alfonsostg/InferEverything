# InferEverything

A webcam app that estimates age, gender, emotion, ethnicity, BMI, body pose and head pose for every person in view. All models are pretrained. Everything runs locally on the Mac. No frame leaves the machine.

## Requirements

- macOS on Apple silicon. Development and tests ran on an M5 Pro. Linux or Windows with an NVIDIA GPU should work through `--device cuda` but has not been tried.
- [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every dependency.
- About 2.2 GB of disk space, 1.4 GB for the environment and 0.8 GB for the model weights.

## Setup

```bash
uv sync
uv run python -m infer_everything.download
```

The first command builds the environment. The second fetches the model weights into `models/`. Running it again skips files that are already there.

## Run

```bash
uv run infer-everything
```

Start it from Terminal.app or iTerm, or double-click `run.command` in Finder. macOS grants camera access per app. On the first run it asks whether Terminal may use the camera. The app waits 20 seconds for the answer. Commands started from inside the Claude app did not get camera access in December 2026. The app that macOS asks on their behalf (`com.anthropic.claude-code`) declares no camera use, so no dialog appears. If you clicked "Don't Allow", switch Terminal on under System Settings > Privacy & Security > Camera and restart Terminal.

Other sources and outputs:

```bash
uv run infer-everything --source 1                                  # second camera
uv run infer-everything --source clip.mp4 --save annotated.mp4      # video file
uv run infer-everything --source photo.jpg --headless --save out.jpg --report
uv run infer-everything --log people.jsonl                          # one JSON line per person per second
uv run infer-everything --off bmi ethnicity                         # switch models off
```

### Keys in the window

| Key | Action |
|---|---|
| q or Esc | quit |
| p | body skeleton on/off |
| m | face mesh on/off |
| b | BMI line on/off |
| e | ethnicity line on/off |
| t | timing of each model |
| s | save a snapshot (`snapshot_<time>.jpg`) |
| h | key help on/off |

### Options

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | camera index, video file or image |
| `--width`, `--height` | `1280`, `720` | requested camera resolution |
| `--device` | `auto` | `mps`, `cuda` or `cpu`. `auto` picks MPS on a Mac. |
| `--pose-model` | `yolo11s-pose.pt` | YOLO pose weights inside `models/` |
| `--imgsz` | `640` | input size of the pose model. Smaller is faster and misses small people. |
| `--off` | none | models to switch off: `age_gender`, `emotion`, `ethnicity`, `bmi`, `mesh` |
| `--no-mirror` | off | show the camera image unmirrored |
| `--save` | none | annotated output, `.mp4` for cameras and videos, `.jpg` or `.png` for an image |
| `--headless` | off | no window |
| `--max-frames` | `0` | stop after this many frames (0 means never) |
| `--image-frames` | `24` | frames to run on a still image, so the averages fill up |
| `--threaded` | `auto` | attribute models in a worker thread. `auto` uses it for cameras only. |
| `--log` | none | append one JSON line per person per second to this file |
| `--report` | off | print a JSON summary per person at the end |
| `--verbose` | off | show the library log output that is hidden while the models load |

## Output

Each person gets a coloured box, a skeleton and a panel with up to five lines:

```
#3  female 97%  age 34 +/-2
Happiness 81%  val +0.62  aro +0.21
East Asian 64%
BMI~24 normal (zero-shot)
yaw -12  pitch +5  looking  14 blinks/min
```

The percentages are the averaged probabilities of the top class. "+/-2" is half the interquartile range of the recent age estimates. Valence and arousal run from about -1 to +1. "looking" appears when yaw and pitch are both within 15 degrees. The blink rate appears after 10 seconds in view. A grey box marks a face that could not be matched to a person.

With `--log` or `--report` each person becomes one JSON object:

| Field | Meaning |
|---|---|
| `t` | time of the line in seconds since the start (`--log` only) |
| `id` | track ID. It changes when a person is out of view for more than 2 seconds. |
| `seconds_in_view` | time since the person was first seen |
| `age`, `age_iqr_half` | median age in years and half the interquartile range |
| `gender`, `gender_conf` | `male` or `female`, and the averaged probability |
| `emotion`, `emotion_conf` | top expression out of Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise |
| `valence`, `arousal` | smoothed valence and arousal |
| `ethnicity`, `ethnicity_conf` | top FairFace group and its averaged probability |
| `bmi_zero_shot`, `build` | CLIP-based BMI estimate and its WHO class |
| `yaw`, `pitch` | head rotation in degrees |
| `blinks_per_min` | blinks per minute over the last 60 seconds |
| `samples` | number of estimates behind age/gender, ethnicity and BMI |

A field is `null` until its model has run, for instance when the face is not visible.

## Models

| Output | Model | Licence |
|---|---|---|
| People, 17 body keypoints, track IDs | YOLO11s-pose with ByteTrack (Ultralytics) | AGPL-3.0 |
| Faces and 5 facial landmarks | YuNet (OpenCV Zoo) | MIT |
| Age, gender | MiVOLO v2, from the face and the body together (`iitolstykh/mivolo_v2`) | CC BY-NC 4.0 |
| 8 emotions, valence, arousal | HSEmotion `enet_b0_8_va_mtl`, trained on AffectNet | Apache-2.0 |
| Ethnicity (7 groups) | FairFace ResNet-34 | CC BY 4.0 |
| BMI | CLIP ViT-B/32 (LAION-2B), zero-shot | MIT |
| Head pose, blinks, gaze at the camera | MediaPipe Face Landmarker | Apache-2.0 |

The FairFace README links its weights on Google Drive. That folder returned 404 in December 2026. The download script therefore takes the same file from the Hugging Face mirror `anning01/fairface` and checks its SHA-256. The file is loaded with `weights_only=True`, which cannot run code hidden in a pickle. Its keys match a ResNet-34 with an 18-way head exactly.

## How it works

Two threads share the work. The main thread reads the camera and runs YOLO pose with ByteTrack and the YuNet face detector on every frame. It then gives each tracked person at most one face, the one closest to the nose and eye keypoints. Drawing also happens there. The attribute models run in a worker thread on the newest frame. Frames that arrive while the worker is busy are skipped by the worker. As a result the video stays smooth while the attributes update about 25 to 38 times per second.

On each step the worker runs the emotion model and the face mesh for every visible face. Age/gender, ethnicity and BMI change slowly. One of them runs per step on at most two people. Each person gets a new estimate from them every 0.4, 0.5 and 1.0 seconds. They always run with batch size 1, because a new batch size makes MPS recompile and stall.

MediaPipe's own face detector misses faces that fill less than about a fifth of the frame. The face mesh therefore runs on a square crop around each face that YuNet found. FairFace gets an aligned face chip. Its five reference points come from dlib's `get_face_chip` with padding 0.25, which the FairFace authors used for training.

Single frames are noisy. To steady them, every estimate is pooled over the time a person stays in view (`tracks.py`):

- age is the median of the last 40 estimates, shown with half the interquartile range,
- gender and ethnicity are the mean probabilities of the last 40 estimates,
- emotion, valence and arousal are exponentially smoothed with weight 0.35 for the newest frame,
- a blink is counted when the eye-closure score of the face mesh rises above 0.5 after being below 0.3.

Video files and photos run without the worker thread. Because each frame is processed completely before the next one, the results do not depend on the speed of the machine.

## Performance

Measured on an M5 Pro (December 2026), with each model run alone on one person:

| Model | Device | Time per call |
|---|---|---|
| YOLO11s-pose, 640 px | MPS | 9 ms |
| YuNet, longest side 480 px | CPU | 6 ms |
| HSEmotion, per face | CPU, 6 threads | 6 ms |
| MediaPipe face mesh, per face | CPU | 5 ms |
| MiVOLO v2, 384 px, fp16 | MPS | 16 ms |
| FairFace ResNet-34 | MPS | 6 ms |
| CLIP ViT-B/32 | MPS | 13 ms |

On a 6-second test video with two people the display ran at 34 to 42 fps without a window and at 27 fps with one. The worker completed 36 to 38 attribute steps per second. Loading takes about 5 to 12 seconds, most of it for MiVOLO and CLIP.

## Accuracy and caveats

**Age and gender.** MiVOLO reports a mean age error of about 4 years on its benchmarks. With face and body together it still works when the face is turned away, less accurately.

**Emotion.** AffectNet contains mostly clear expressions. Subtle ones are often read as neutral or as the nearest strong expression.

**Ethnicity and gender.** Both models output a perceived category from appearance, chosen from fixed label sets (two genders, seven FairFace groups). Their error rates differ between groups. Profile views and sunglasses are hard for FairFace.

**BMI.** No BMI model with openly licensed, downloadable weights existed when this was built. FaceSaysBMI is proprietary. The DigitalScale weights (ETH Zurich, Apache-2.0 code) are available from the authors on request. The BMI line is a stand-in. CLIP compares the body crop with text prompts for four weight classes. The app shows the BMI of each class weighted by its probability. The estimate is uncalibrated. On the test photos it underestimated the BMI of men in suits.

**Head pose and blinks.** These need a face that YuNet detected. MediaPipe gives up on strong profile views. The signs of yaw and pitch follow MediaPipe's face transform and have not been checked against a reference.

**Testing.** The app was tested on four photos and on a video made by panning over two of them. It has not yet been tested on a live camera.

**Licences.** The MiVOLO weights are for non-commercial use only. Ultralytics is AGPL-3.0. Both matter if this code is used beyond research.

**Consent.** Run the app on yourself or on people who agreed to it. Ethnicity and biometric data are special categories under the GDPR. The EU AI Act prohibits inferring race from biometric data, as well as emotion recognition at work and in schools. In the US, Illinois' BIPA covers face geometry.

## Adding a model

To add an attribute, touch four files:

1. `heads.py`. Write a class that loads the weights in `__init__` and takes a list of crops in `predict`. Use batch size 1 on MPS.
2. `pipeline.py`. Load the class in `Pipeline.__init__` under a new name in `self.models`. Give it an interval in `INTERVALS`, add a runner method like `_bmi` and register it in `_run_one_slow_head`.
3. `tracks.py`. Add a history field and an `add_...` method to `Track`, a summary property and a field in `summary()`.
4. `overlay.py`. Add a line in `track_lines`.

To replace the BMI stand-in, keep the interface of `BodyBuild.predict(bodies) -> (probs, bmi)` or change `_bmi` in `pipeline.py` to match the new model.

## Troubleshooting

**"Could not open camera 0".** The app that started the command has no camera access. See [Run](#run).

**The wrong camera opens.** Try `--source 1`. External cameras and iPhone Continuity cameras get their own index.

**Low frame rate.** Switch models off with `--off bmi ethnicity`, or lower the pose input size with `--imgsz 480`. Press `t` in the window to see which model takes the time.

**Nobody is detected.** People need to be at least partly visible as a body. A face that fills the whole frame can be missed by the pose model. Step back a little.

**Errors while loading.** Run with `--verbose` to see the library output. If weights are missing, run `uv run python -m infer_everything.download` again.

## Code

| File | Content |
|---|---|
| `infer_everything/__main__.py` | command line, sources, main loop, window |
| `infer_everything/pipeline.py` | scheduling of the models, worker thread |
| `infer_everything/detect.py` | YOLO pose tracker, YuNet, face-to-person matching |
| `infer_everything/heads.py` | wrappers of the attribute models |
| `infer_everything/tracks.py` | per-person state and smoothing |
| `infer_everything/overlay.py` | drawing |
| `infer_everything/download.py` | model download |
| `infer_everything/util.py` | crops, face alignment, device choice |
| `run.command` | starts the app in Terminal from Finder |

MiVOLO's own package pins `ultralytics==8.1.0`. Only its model code is used here, so `pyproject.toml` overrides that pin. The package also needs `setuptools<81` to build.

## Browser version

`web/` holds a version that runs in the browser, live at <https://alfonsosantiago.me/InferEverything/>. It uses the same models without ethnicity, which is left out on purpose. Camera frames, photos and videos stay on the device. It needs WebGPU with 16-bit floats, which recent Chrome, Edge and Safari have.

The page splits the work as the app does. A detection worker runs YOLO11s-pose (WebGPU) and YuNet on every frame it can, tracks people and matches faces. An attribute worker runs emotion and the MediaPipe face mesh for every face, and one slow model (age and gender, or the optional BMI guess) per step for at most two people. The page keeps the per-person state and draws. A photo runs as 24 frames on a 15 fps clock, each fully processed, like `--source photo.jpg`.

| File | Content |
|---|---|
| `web/app/core.js` | image preparation, decoding, matching, tracking and smoothing, ported from the Python files |
| `web/app/detect-worker.js`, `web/app/attr-worker.js` | the two workers |
| `web/app/app.js`, `web/app/index.html` | sources, scheduling, drawing, page |
| `web/app/models.js` | downloads checked against `manifest.json` (SHA-256), ONNX Runtime set-up |
| `web/export.py` | ONNX export of YOLO, MiVOLO and CLIP, each checked against PyTorch |
| `web/fetch_vendor.py` | ONNX Runtime Web 1.31.1 and MediaPipe Tasks Vision 1.2.3 from npm, integrity-checked |
| `web/push_models.py`, `web/publish_site.py` | upload of the models to Hugging Face, copy of the page to the website |

To check it against the Python app:

```bash
uv run python web/export.py            # web/dist/models/
uv run python web/make_reference.py    # web/parity/: crops and outputs of the Python models
uv run python web/make_fixtures.py     # the exact model inputs Python builds
python3 web/fetch_vendor.py            # web/app/vendor/
node web/test_core.mjs                 # image preparation against Python
python3 -m http.server -d web 8766     # then open http://localhost:8766/app/parity.html
```

Results on Ultralytics' two sample photos (December 2026, Chrome's WebGPU on an M5 Pro):

- The model inputs match Python's within one grey level. YuNet's input has 0.02% of values off by two, from OpenCV's fixed-point resize.
- Given the same crops, ages are within 0.3 years, P(female) within 0.01, emotion probabilities within 0.01, BMI within 0.3, and yaw and pitch within 0.2 degrees.
- Detection finds the same 6 people and 4 faces. Boxes are within 2.3 px. One keypoint moved 12 px when NMS kept a neighbouring anchor whose score differed in the third decimal.
- In a full photo run with the browser's own detections, ages stay within 0.7 years. Yaw and pitch of a small face moved by up to 4 degrees, because the face mesh reacts to a one-pixel shift of its crop.
- On a 1280 × 720 video the page drew 26 to 32 frames per second and ran 16 attribute steps per second.

Differences from the app: MiVOLO's `F.fold` is exported as an equivalent transposed convolution. The tracker is a simplified ByteTrack (constant-velocity prediction instead of a Kalman filter). Videos play in real time instead of frame by frame. YOLO, MiVOLO and CLIP run in float16 and emotion in float32 on WebGPU.

## Licence

The code in this repository is licensed under the GNU Affero General Public License, version 3 or later (see `LICENSE`). AGPL matches Ultralytics, which the app imports. The model weights are not part of the repository and keep their own licences, listed under [Models](#models). The MiVOLO weights in particular allow non-commercial use only.

## Credits

- YOLO11 and the Ultralytics tracker integration. [Ultralytics](https://github.com/ultralytics/ultralytics).
- ByteTrack. Zhang et al., ECCV 2022. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864).
- YuNet. Wu et al., Machine Intelligence Research 2023. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
- MiVOLO. Kuprashevich and Tolstykh, 2023, [arXiv:2307.04616](https://arxiv.org/abs/2307.04616), and Kuprashevich et al., 2024, [arXiv:2403.02302](https://arxiv.org/abs/2403.02302). [Code](https://github.com/WildChlamydia/MiVOLO).
- HSEmotion. Savchenko. [face-emotion-recognition](https://github.com/HSE-asavchenko/face-emotion-recognition).
- FairFace. Kärkkäinen and Joo, WACV 2021. [Code](https://github.com/dchen236/FairFace).
- CLIP. Radford et al., ICML 2021. LAION-2B weights from [OpenCLIP](https://github.com/mlfoundations/open_clip).
- MediaPipe Face Landmarker. [Google AI Edge](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
