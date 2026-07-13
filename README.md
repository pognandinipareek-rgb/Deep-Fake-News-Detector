# Deepfake / AI-Generated Image Detector

A CNN-based binary classifier that predicts whether an image, or the frames
of a video, are **REAL** or **FAKE** (AI-generated / deepfaked). Built with
PyTorch, using transfer learning (ResNet18) with a from-scratch CNN fallback,
plus Grad-CAM explanations, face-crop preprocessing, robust video ensembling,
and an optional web UI.

## Features

- **Transfer learning** on a pretrained ResNet18 backbone, or a **from-scratch
  CNN** (`--scratch_cnn`) if you want to see/teach the core conv → relu → pool
  pattern without pretrained weights
- **Automatic fallback**: if pretrained ImageNet weights can't be downloaded
  (no internet access), the model falls back to a randomly-initialized
  backbone with a warning, instead of crashing
- **Data augmentation** (flips, color jitter, rotation) during training
- **Face-crop preprocessing** (`--use_face_crop`): auto-detects and crops the
  largest face in an image before classification — useful for face-swap
  style deepfakes; safely falls back to the full image if no face is found
- **Grad-CAM heatmaps** (`--gradcam`): visualize *which pixels* drove the
  model's prediction
- **Full metrics**: precision / recall / F1 / confusion matrix, not just
  accuracy (important since real/fake datasets are often imbalanced)
- **Video support**: samples frames across a video and ensembles predictions
  using a weighted mean *and* median, and flags high frame-to-frame
  disagreement (a sign of partial manipulation or scene cuts)
- **Demo mode**: generates a synthetic dataset so you can verify the whole
  pipeline works with zero setup
- **Web UI** (`webapp.py`): a Gradio app for uploading images/videos and
  seeing predictions + Grad-CAM in the browser

## Requirements

```bash
pip install torch torchvision pillow numpy scikit-learn opencv-python-headless matplotlib
# optional, for the web UI:
pip install gradio
```

Python 3.9+ recommended. GPU is optional — the code auto-detects CUDA and
falls back to CPU.

## Quick Start (no dataset needed)

Run the whole pipeline end-to-end on auto-generated synthetic data to make
sure everything is working:

```bash
python deepfake_detector.py --mode demo
```

This creates a synthetic dataset, trains a small model on it, evaluates it,
and runs a sample prediction — all in about a minute on CPU.

## Preparing a Real Dataset

Organize your images like this:

```
dataset/
    train/
        real/   <- real photos (.jpg / .png)
        fake/   <- deepfake / AI-generated images
    val/
        real/
        fake/
```

Good public datasets to start with: **FaceForensics++**, the Kaggle
**Deepfake Detection Challenge** dataset, and **"140k Real and Fake Faces"**
on Kaggle.

If you only have one flat folder of `real/` and `fake/` (no train/val split),
that's fine too — the script will automatically split it 80/20.

## Usage

### Train

```bash
python deepfake_detector.py --mode train --data_dir dataset --epochs 10
```

Add `--use_face_crop` if your dataset is face-centric (recommended for
face-swap deepfakes). Add `--scratch_cnn` to train the from-scratch CNN
instead of the ResNet18 transfer-learning model.

The best checkpoint (by validation accuracy) is saved to `deepfake_model.pth`,
along with metadata (architecture, face-crop setting) so you don't need to
re-specify those flags at prediction time.

### Evaluate

```bash
python deepfake_detector.py --mode eval --data_dir dataset
```

Prints precision, recall, F1-score per class, and a confusion matrix.

### Predict on a single image

```bash
python deepfake_detector.py --mode predict --image path/to/image.jpg
```

Add `--gradcam` to also save a heatmap image (`<name>_gradcam.png`) showing
which regions of the image most influenced the prediction:

```bash
python deepfake_detector.py --mode predict --image path/to/image.jpg --gradcam
```

### Predict on a video

```bash
python deepfake_detector.py --mode predict_video --video path/to/video.mp4
```

Samples 16 frames evenly across the video and reports:

- **Weighted mean** fake probability (overall verdict)
- **Median** fake probability (robust to a few outlier frames)
- **Frame-to-frame standard deviation** — a high value is flagged, since it
  suggests the video may only be partially manipulated or contains multiple
  scenes/cuts worth inspecting individually

### Web UI

```bash
python webapp.py
```

Opens a local Gradio app (usually `http://127.0.0.1:7860`) with tabs for
image and video analysis, a face-crop toggle, and Grad-CAM display. Requires
a trained model checkpoint (`deepfake_model.pth`) to already exist — run
`--mode train` or `--mode demo` first.

## CLI Reference

| Flag | Applies to | Description |
|---|---|---|
| `--mode` | all | `train`, `eval`, `predict`, `predict_video`, or `demo` |
| `--data_dir` | train, eval | Path to dataset folder (default: `dataset`) |
| `--image` | predict | Path to an image file |
| `--video` | predict_video | Path to a video file |
| `--epochs` | train | Number of training epochs (default: 10) |
| `--scratch_cnn` | train | Use the from-scratch CNN instead of ResNet18 transfer learning |
| `--use_face_crop` | train, eval, predict, predict_video | Auto-crop the largest detected face before classification |
| `--gradcam` | predict | Save a Grad-CAM heatmap explaining the prediction |
| `--model_path` | eval | Path to a checkpoint (default: `deepfake_model.pth`) |

## How It Works

1. **Preprocessing**: images are resized to 224×224 and normalized with
   ImageNet statistics; training images also get random flips, color jitter,
   and rotation for augmentation.
2. **Model**: a ResNet18 pretrained on ImageNet has its final layer replaced
   with a small classification head (`Linear → ReLU → Dropout → Linear`) that
   outputs 2 logits (real / fake). Only the head is trained by default
   (backbone frozen) for fast, data-efficient training.
3. **Grad-CAM**: hooks capture the activations and gradients of the last
   convolutional layer during a forward+backward pass; a weighted sum of
   activation maps (weighted by average gradient) produces a heatmap showing
   which regions most affected the prediction.
4. **Video inference**: frames are sampled evenly across the video's
   duration, each is classified independently, and the per-frame fake
   probabilities are combined into a single verdict.

## Known Limitations

- The from-scratch CNN and small custom head are lightweight — for
  production-grade accuracy, use a large, diverse, real-world labeled dataset
  and enough epochs to converge, ideally with the pretrained backbone
  unfrozen for fine-tuning in later epochs.
- Face-crop uses OpenCV's Haar cascade, which is fast but less accurate than
  modern face detectors (e.g. MTCNN, RetinaFace) — swap it in if you need
  higher recall on difficult angles/lighting.
- No deepfake/AI-image detector is perfect against continually evolving
  generation techniques; treat predictions as one signal among several, not
  a definitive verdict.
