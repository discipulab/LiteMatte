<p align="center">
  <img src="assets/logo.svg" width="140" alt="LiteMatte logo">
</p>

<h1 align="center">LiteMatte</h1>

<p align="center">
  <b>Tiny, fast, real-time person segmentation for video calls and live streaming.</b>
</p>

<p align="center">
  <a href="https://discipulab.github.io/LiteMatte/"><b>Try the live demo</b></a> &nbsp;·&nbsp; runs in your browser with WebAssembly
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/params-756K-F08A6C" alt="756K parameters">
  <img src="https://img.shields.io/badge/weights-3%20MB-F08A6C" alt="3 MB weights">
  <img src="https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black" alt="ruff">
</p>

---

Add real-time person segmentation and background replacement to a web app with LiteMatte’s npm package. The package includes the browser-ready model and WASM frame sampler; TensorFlow.js runs inference with WebAssembly, and WebGL composites the result. A Python API is also available for webcam demos, frame-by-frame inference, and training.

## Highlights

- **Small.** Two MobileNetV2-style networks with 756K parameters in total, in a single 3 MB file.
- **Stable on video.** Every frame reuses the previous mask, and temporal smoothing keeps edges from flickering.
- **Adaptive.** Region-of-interest tracking focuses compute on the subject and switches to higher resolution when the subject gets small.
- **Easy to integrate.** Install [`litematte` from npm](https://www.npmjs.com/package/litematte) and use the included model, WASM sampler, and WebGL compositor in your browser app.
- **Scene-aware.** A lightweight mapping network reads the whole frame and adapts the segmenter to the current lighting and scene.
- **Ready to use.** Background blur and image replacement are built in, along with a live webcam app and a training pipeline.

## Web app integration

Install LiteMatte and its TensorFlow.js peer dependencies:

```bash
npm install litematte @tensorflow/tfjs-core @tensorflow/tfjs-converter @tensorflow/tfjs-backend-wasm
```

The npm package includes the exported model and frame sampler. Inference uses the TensorFlow.js WebAssembly backend, and the compositor uses WebGL. See the [web package guide](web/README.md) for options, self-hosting, and use without a bundler.

Add a canvas to your page, then run this in a browser-only module:

```html
<canvas id="output"></canvas>
```

```js
import { createCompositor, createLiteMatte } from "litematte";

const matte = await createLiteMatte();
const compositor = createCompositor(document.querySelector("#output"));
const video = document.createElement("video");
const frame = document.createElement("canvas");
const context = frame.getContext("2d", { willReadFrequently: true });

video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
video.muted = true;
await video.play();
frame.width = video.videoWidth;
frame.height = video.videoHeight;

async function tick() {
  context.drawImage(video, 0, 0);
  const { data } = context.getImageData(0, 0, frame.width, frame.height);
  const { mask, width, height } = await matte.segment(data, frame.width, frame.height);
  compositor.render(frame, mask, width, height);
  requestAnimationFrame(tick);
}
tick();
```

Camera access requires HTTPS or `localhost`. To run the included webcam demo from the repository, use `cd web && npm install && npm run dev`. The [live demo](https://discipulab.github.io/LiteMatte/) shows the browser version running.

## Python

### Install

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

The pretrained weights are included at `model/litematte.pt`. To use other weights, set `LITEMATTE_WEIGHTS=/path/to/weights.pt`.

### Webcam demo

```bash
python -m litematte.cli.demo                         # blurred background
python -m litematte.cli.demo --background beach.jpg  # replaced background
```

`src/litematte/cli/demo.py` is a complete example of running the pipeline on a live camera. Keys: `q` quit · `m` show camera and mask · `b` toggle blur/image · `r` reset

### Frame-by-frame inference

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

<p align="center">
  <img src="assets/pipeline.svg" alt="LiteMatte pipeline" width="100%">
</p>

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

Settings live in `configs/` and command-line flags override them. Use `--backgrounds DIR` to train on foreground images composited onto your own backgrounds. Checkpoints written to `--out` load directly with `load_pretrained(path)`, and `python -m litematte.cli.export --weights <checkpoint>` exports them to the web runtime.

## Project structure

```
assets/                  logo
configs/                 training configs
environment.yml          conda environment
model/                   pretrained weights
src/litematte/
├── models.py            MappingNet, SegmentationNet, LiteMatte
├── pipeline.py          FramePipeline: sampling, SmartROI, smoothing
├── compositor.py        mask upscaling, background blur and replacement
├── data.py              datasets and augmentation
├── losses.py            matte loss
├── training.py          TrainConfig and training loop
├── export.py            TF.js graph export for the web runtime
└── cli/                 train.py · export.py · demo.py
web/
├── src/                 createLiteMatte, segmenter, pipeline, WASM sampler, WebGL compositor
├── wasm/                sampler.c and build script
├── demo/                browser webcam demo
├── test/                node tests
├── vendor/              TF.js 4.22.0 runtime files used by the demo build
└── model/               exported web models
```

## Development

```bash
pip install -e ".[dev]"
pre-commit install
ruff check . && ruff format .

cd web
npm test                 # sampler, pipeline and model tests
npm run build:wasm       # rebuild src/sampler.wasm (needs clang with the wasm32 target)
```

