<div align="center">

# Airspace Detection Monitor

**Detect and track birds and drones in images and video with YOLO and BoT-SORT.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ultralytics](https://img.shields.io/badge/Detection-Ultralytics%20YOLO-111F68)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/Video-OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

</div>

Upload an image for a one-off detection or a video for persistent object
tracking. The Streamlit app annotates detections, summarizes track behavior,
and provides downloadable reports. It runs locally and uses the included
trained checkpoint.

> **Model note:** Despite the repository's dataset-export name, the included
> checkpoint is a standard YOLO **detection** model. It returns axis-aligned
> boxes; it is not an oriented bounding-box (OBB) model.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Reports](#reports)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Model, dataset, and evaluation](#model-dataset-and-evaluation)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

## Features

- Detects the `bird` and `drone` classes in uploaded images and videos.
- Tracks video detections across frames using BoT-SORT persistent IDs.
- Applies confidence-weighted temporal class consensus to reduce label
  flicker.
- Suppresses highly overlapping, same-class duplicate boxes.
- Reports track duration, confidence, image-space path length, and speed.
- Displays an annotated video and supports CSV and JSON report downloads.
- Caches video results for the current Streamlit session when the input,
  confidence threshold, model, and tracker settings have not changed.

## How it works

```text
Image upload ──> YOLO prediction ──> Annotated image

Video upload ──> OpenCV frame reader ──> YOLO + BoT-SORT
                                           │
                              class consensus and summaries
                                           │
                         annotated MP4 + CSV/JSON reports
```

Video frames are processed sequentially. The app writes a temporary annotated
MP4, checks that it can be decoded, then displays it and makes it available for
download.

## Requirements

- Python 3.10 or later
- The Python packages listed in [`requirements.txt`](requirements.txt)
- The included model checkpoint and BoT-SORT configuration
- A CPU-compatible environment; a CUDA-enabled PyTorch setup may be used for
  GPU inference

The repository includes the trained checkpoint, so you do not need to train a
model to run the app. Training data and evaluation artifacts are kept outside
this code-and-model release.

## Quick start

Open PowerShell in the project directory:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (typically `http://localhost:8501`). Open it in a
browser to use the app.

To leave the virtual environment:

```powershell
deactivate
```

## Using the app

1. Start the app with `streamlit run app.py`.
2. Set the detection confidence threshold in the sidebar.
3. Upload a `.jpg`, `.jpeg`, or `.png` image for image detection, or an `.mp4`,
   `.avi`, `.mov`, or `.mkv` file for video tracking.
4. Review the annotated result and track summary.
5. Download the annotated image/video and any reports you need.

The default confidence threshold is `0.25`. Lower thresholds may return more
detections, including false positives; higher thresholds may miss weak or small
objects.

## Reports

### Annotated image

The image workflow returns an annotated JPEG and the number of detected
objects.

### Annotated video

Video annotations show the predicted class, persistent track ID, and detection
confidence. The app attempts to write an `avc1` MP4 and falls back to `mp4v` if
that codec is unavailable.

### Track CSV

The CSV contains one row per historical track:

| Column | Description |
|---|---|
| `Track ID` | Tracker identity assigned during the video |
| `Class` | Stable class selected from the track's observations |
| `Frames tracked` | Number of frames in which the track was observed |
| `Average confidence` | Mean confidence across observations |
| `Maximum confidence` | Highest confidence across observations |
| `Class agreement` | Share of weighted class evidence for the selected class |
| `Track quality` | `confirmed` for tracks with at least three observations; otherwise `short` |
| `Duration (s)` | Estimated track duration from video FPS and observed frames |
| `Path (px)` | Cumulative center-point movement in image pixels |
| `Max speed (px/s)` | Maximum observed center-point speed in image pixels per second |
| `Motion` | `moving` or `stationary`, based on image-space path per second |

Track IDs represent identities over the whole video, not simultaneous object
counts. IDs may change after missed detections or occlusions. The dashboard
also reports peak visible tracks, the maximum number of tracked objects
observed in a single frame.

### Run JSON

The JSON download contains a `metadata` object and a `tracks` array. Metadata
includes the selected model and tracker, input properties, processing
statistics, and confidence threshold.

## Configuration

### Model

The app loads [`best (3).pt`](<best (3).pt>) from the project directory. It
expects a standard Ultralytics detection checkpoint with the `bird` and
`drone` classes.

### Tracker

[`airspace_botsort.yaml`](airspace_botsort.yaml) configures BoT-SORT. Notable
settings include:

| Setting | Value |
|---|---:|
| `track_high_thresh` | `0.25` |
| `track_low_thresh` | `0.1` |
| `new_track_thresh` | `0.25` |
| `track_buffer` | `45` |
| `match_thresh` | `0.9` |
| `gmc_method` | `sparseOptFlow` |
| `with_reid` | `False` |

### Dataset configuration

[`data.yaml`](data.yaml) defines the training, validation, and test paths and
the two class names. It is for dataset/training workflows; the Streamlit app
uses the checkpoint and tracker configuration directly. The referenced image
and label directories are not included in this code-and-model release.

## Project structure

```text
.
├── app.py                     # Streamlit app and inference pipeline
├── best (3).pt                # Trained YOLO detection checkpoint
├── airspace_botsort.yaml      # BoT-SORT tracker settings
├── data.yaml                  # Dataset paths and class names (training only)
└── requirements.txt           # Python dependencies
```

The local `train/`, `valid/`, `test/`, and `evaluation/` directories are not
included in this release. They are excluded by [`.gitignore`](.gitignore),
along with generated videos, Python environments, bytecode, and local cache
files.

## Model, dataset, and evaluation

The checkpoint is used as a standard detection model with two classes:

| ID | Class |
|---:|---|
| `0` | bird |
| `1` | drone |

The dataset export is in YOLOv8 OBB annotation format, while the app's included
checkpoint is a detection model. Do not interpret the app's axis-aligned
predictions as oriented boxes.

Training data and evaluation outputs are not included in this release. No
reproducible, versioned metrics report for the shipped checkpoint is provided;
avoid presenting numerical accuracy claims as benchmark results until the
evaluation split, command, model version, and metrics are recorded together.

## Known limitations

- Small, distant, blurred, or occluded objects may be missed or misclassified.
- Track identities can fragment when an object is missed for a long interval.
- Motion measurements are in pixels and pixels per second, not real-world
  speed; camera calibration and scene geometry are not available.
- The `moving`/`stationary` label is a simple image-space heuristic.
- Processing speed depends on input resolution, hardware, and video length;
  CPU processing may be slower than real time.
- Video output depends on the codecs available in the local OpenCV/FFmpeg
  environment.

## Troubleshooting

| Issue | What to check |
|---|---|
| Model or tracker not found | Keep `best (3).pt` and `airspace_botsort.yaml` beside `app.py`. |
| Package import error | Activate the virtual environment and run `pip install -r requirements.txt`. |
| Input video cannot be opened | Try a supported format and verify the file plays locally. |
| MP4 writer/codec error | Install an OpenCV build with a supported MP4 codec or FFmpeg, then restart the app. |
| No detections | Confirm the video contains visible birds/drones and try adjusting the confidence threshold. |

## Credits

The dataset was exported from
[Roboflow Universe](https://universe.roboflow.com/object-detection-k1oya/droneand-birds)
and is attributed there to a Roboflow user under the **CC BY 4.0** license.
Review the dataset's attribution and license terms when redistributing it.

The repository's application code and trained model do not currently declare a
separate license. Add an appropriate project license before treating either as
open-source or redistributing them.
