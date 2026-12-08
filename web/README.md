# litematte

Real-time person segmentation for the browser. Blurs or replaces the background of a video stream using a 756K-parameter model, TF.js on WebAssembly and a WebGL compositor.

**[Live demo](https://discipulab.github.io/LiteMatte/)**

## Install

```bash
npm install litematte @tensorflow/tfjs-core @tensorflow/tfjs-converter @tensorflow/tfjs-backend-wasm
```

The TF.js packages are peer dependencies so your app keeps a single copy. `pnpm add`, `yarn add` and `bun add` work the same way.

## Usage

```js
import { createCompositor, createLiteMatte } from "litematte";

const matte = await createLiteMatte();
const compositor = createCompositor(document.querySelector("canvas"));

const frame = document.createElement("canvas");
const context = frame.getContext("2d", { willReadFrequently: true });

async function tick(video) {
  frame.width = video.videoWidth;
  frame.height = video.videoHeight;
  context.drawImage(video, 0, 0);
  const { data } = context.getImageData(0, 0, frame.width, frame.height);

  const { mask, width, height } = await matte.segment(data, frame.width, frame.height);
  compositor.render(frame, mask, width, height); // pass an ImageBitmap as 5th argument to replace the background
  requestAnimationFrame(() => tick(video));
}
```

Browser only: with Next.js or other SSR frameworks, call it from a client component or a dynamic import.

## Options

`createLiteMatte({ modelUrl, wasmPaths, threads, sampler })`

| Option | Default | |
| --- | --- | --- |
| `modelUrl` | the models bundled in this package, served from jsDelivr | Directory with `mapping/` and `segmentation/`. |
| `wasmPaths` | matching `@tensorflow/tfjs-backend-wasm` release on jsDelivr | Directory URL, or a map from file name to URL. |
| `threads` | `1` | TF.js WASM threads. |
| `sampler` | resolved by your bundler | URL or bytes of `sampler.wasm`. |

To serve everything from your own origin, copy `node_modules/litematte/model/` and `node_modules/@tensorflow/tfjs-backend-wasm/dist/*.wasm` into your public folder and pass `modelUrl` and `wasmPaths`.

## Without a bundler

```html
<script type="importmap">
{ "imports": {
  "litematte": "https://cdn.jsdelivr.net/npm/litematte/src/index.js",
  "@tensorflow/tfjs-core": "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-core@4.22.0/+esm",
  "@tensorflow/tfjs-converter": "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-converter@4.22.0/+esm",
  "@tensorflow/tfjs-backend-wasm": "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/+esm"
} }
</script>
```

## API

- `createLiteMatte(options)` returns `{ segment(rgba, width, height), reset(), dispose(), state }`. `segment` resolves to `{ mask, width, height }`, a one-byte-per-pixel alpha mask on the model grid.
- `createCompositor(canvas)` returns `{ beginFrame(frame), render(frame, mask, width, height, background?), dispose() }`.

Camera access requires HTTPS or `localhost`. Source, training code and model export: [github.com/discipulab/LiteMatte](https://github.com/discipulab/LiteMatte).
