<p align="center">
  <img src="assets/logo.svg" width="140" alt="LiteMatte logo">
</p>

<h1 align="center">LiteMatte</h1>

<p align="center">
  <b>Tiny, fast, real-time person segmentation for video calls and live streaming.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/params-756K-F08A6C" alt="756K parameters">
  <img src="https://img.shields.io/badge/weights-3%20MB-F08A6C" alt="3 MB weights">
  <img src="https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black" alt="ruff">
</p>

---

LiteMatte separates people from their background in live video. It blurs or replaces the background in real time. The whole model is **756K parameters and 3 MB**, and it was designed around webcam streams, so it is temporally stable.

## Highlights

- **Small.** Two MobileNetV2-style networks with 756K parameters in total, in a single 3 MB file.
- **Stable on video.** Every frame reuses the previous mask, and temporal smoothing keeps edges from flickering.
- **Adaptive.** Region-of-interest tracking focuses compute on the subject and switches to higher resolution when the subject gets small.
- **Scene-aware.** A lightweight mapping network reads the whole frame and adapts the segmenter to the current lighting and scene.
- **Ready to use.** Background blur and image replacement are built in, along with a live webcam app and a training pipeline.

## Installation

Tested with Python 3.10, PyTorch 2.6.0 (CUDA 12.4), NumPy 2.2.6, Pillow 12.0, OpenCV 4.13 and PyYAML 6.0.3.

```bash
git clone <repo-url> LiteMatte && cd LiteMatte
```

**conda**

```bash
conda env create -f environment.yml
conda activate litematte
pip install -e ".[demo]"
```

**uv**

```bash
uv venv --python 3.10
source .venv/bin/activate            # Windows: .venv\Scripts\activate
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[demo]"
```

Put the weights at `model/litematte.pt`, or set `LITEMATTE_WEIGHTS=/path/to/weights.pt`.

## Quick start

### Webcam demo

```bash
python -m litematte.cli.demo                         # blurred background
python -m litematte.cli.demo --background beach.jpg  # replaced background
```

`src/litematte/cli/demo.py` is a complete example of running the pipeline on a live camera. Keys: `q` quit · `m` show camera and mask · `b` toggle blur/image · `r` reset

### Python

```python
from litematte import load_pretrained
from litematte.compositor import composite, upscale
from litematte.pipeline import FramePipeline

pipeline = FramePipeline(load_pretrained())

for frame in video:  # (H, W, 3) uint8 RGB, consecutive frames
    mask, _ = pipeline(frame)
    alpha = upscale(mask, frame.shape[1], frame.shape[0])  # full-size alpha, (1, 1, H, W) in 0-255
    out = composite(frame, mask)  # or composite(frame, mask, background=image)
```

## How it works

```
frame ──► grid sampler ──┬──► MappingNet ──► scene vector mm_w ─┐   (refreshed every 150 frames)
                         │                                      ▼
                         └──► ROI crop ⊕ previous mask ──► SegmentationNet ──► mask
                                                                                │
                              temporal smoothing ◄──────────────────────────────┘
                                     │
                                     ▼
                     compositor (blur or replace) ──► output frame
```

1. **Grid sampling.** The frame is downsampled to a small model grid, such as 176×96 for 16:9 video.
2. **MappingNet.** Reads the full frame and produces a 208-channel vector that modulates the segmenter's features.
3. **SegmentationNet.** A U-Net-style encoder–decoder. Its input is the region of interest plus the previous mask, given as a 4th channel.
4. **SmartROI.** Tracks the subject, crops to it, and moves between normal and hi-res grids.
5. **Smoothing.** A change-aware exponential moving average and a 3×3 blur stabilise the mask over time.
6. **Compositing.** The mask is upscaled with a contrast boost and combined with a blurred or replaced background.

## Training

Fine-tune the pretrained model, or train from scratch, on image and alpha pairs:

```
DATA/
├── images/<stem>.jpg
└── alphas/<stem>.png       # 0–255 alpha matte
```

```bash
python -m litematte.cli.train --config configs/finetune.yaml --data DATA --out runs/finetune
python -m litematte.cli.train --config configs/scratch.yaml  --data DATA --out runs/scratch
python -m litematte.cli.train --config configs/finetune.yaml --data DATA --resume runs/finetune/last.pt --steps 40000
```

Settings live in `configs/` and command-line flags override them. Use `--backgrounds DIR` to train on foreground images composited onto your own backgrounds. Checkpoints written to `--out` load directly with `load_pretrained(path)`.

## Project structure

```
assets/                  logo
configs/                 training configs
environment.yml          conda environment
model/                   weights (not tracked)
src/litematte/
├── models.py            MappingNet, SegmentationNet, LiteMatte
├── pipeline.py          FramePipeline: sampling, SmartROI, smoothing
├── compositor.py        mask upscaling, background blur and replacement
├── data.py              datasets and augmentation
├── losses.py            matte loss
├── training.py          TrainConfig and training loop
└── cli/                 train.py · demo.py
```

## Development

```bash
pip install -e ".[dev]"
pre-commit install
ruff check . && ruff format .
```