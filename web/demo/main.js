import wasmPlain from "../vendor/tfjs-4.22.0/tfjs-backend-wasm.wasm?url";
import wasmSimd from "../vendor/tfjs-4.22.0/tfjs-backend-wasm-simd.wasm?url";
import wasmThreadedSimd from "../vendor/tfjs-4.22.0/tfjs-backend-wasm-threaded-simd.wasm?url";
import { createCompositor, createLiteMatte } from "../src/index.js";

const $ = id => document.getElementById(id);
const ui = {
  output: $("output"), input: $("input"), placeholder: $("placeholder"), status: $("status"),
  toggle: $("toggle"), blur: $("blur"), image: $("image"), picker: $("background"), resolution: $("resolution"),
  fps: $("fps"), ms: $("ms"), grid: $("grid"), roi: $("roi"),
};

const frame = document.createElement("canvas");
const frameContext = frame.getContext("2d");
let matte, compositor, stream, background, generation = 0, pending = Promise.resolve();

function setStatus(text) {
  ui.status.textContent = text;
  ui.placeholder.hidden = !text;
  ui.output.parentElement.classList.toggle("live", !text);
}

function setBackground(image) {
  background?.close();
  background = image;
  ui.blur.classList.toggle("active", !image);
  ui.image.classList.toggle("active", !!image);
}

function stop() {
  generation++;
  stream?.getTracks().forEach(track => track.stop());
  stream = ui.input.srcObject = null;
  ui.toggle.textContent = "Start camera";
  ui.toggle.classList.remove("running");
  ui.toggle.disabled = !matte;
  ui.resolution.disabled = false;
  for (const key of ["fps", "ms", "grid", "roi"]) ui[key].textContent = "–";
  if (matte) setStatus("Camera stopped.");
}

function fail(error) {
  stop();
  setStatus(error instanceof Error ? error.message : String(error));
  console.error(error);
}

async function processFrame() {
  const { width, height } = frame;
  frameContext.drawImage(ui.input, 0, 0, width, height);
  const pixels = frameContext.getImageData(0, 0, width, height).data;
  compositor.beginFrame(frame); // upload to the GPU while the model runs
  const t0 = performance.now();
  const { mask, width: gw, height: gh } = await matte.segment(pixels, width, height);
  const modelMs = performance.now() - t0;
  compositor.render(frame, mask, gw, gh, background);
  return { modelMs, grid: `${gw}×${gh}` };
}

async function run(token) {
  let fresh = true, frames = 0, modelMs = 0, windowStart = performance.now();
  const onFrame = () => {
    if (token !== generation) return;
    fresh = true;
    ui.input.requestVideoFrameCallback(onFrame);
  };
  ui.input.requestVideoFrameCallback(onFrame);
  while (token === generation) {
    if (!fresh) {
      await new Promise(resolve => requestAnimationFrame(resolve));
      continue;
    }
    fresh = false;
    pending = processFrame();
    const result = await pending;
    if (token !== generation) return;
    frames++;
    modelMs += result.modelMs;
    const elapsed = performance.now() - windowStart;
    if (elapsed >= 1000) {
      ui.fps.textContent = ((frames * 1000) / elapsed).toFixed(1);
      ui.ms.textContent = (modelMs / frames).toFixed(1);
      ui.grid.textContent = result.grid;
      ui.roi.textContent = matte.state;
      frames = modelMs = 0;
      windowStart = performance.now();
    }
  }
}

async function start() {
  stop();
  const token = generation;
  ui.toggle.textContent = "Stop";
  ui.toggle.classList.add("running");
  ui.resolution.disabled = true;
  setStatus("Starting camera…");
  try {
    if (!window.isSecureContext) throw new Error("Camera access requires HTTPS or localhost.");
    await pending;
    matte.reset();
    const [width, height] = ui.resolution.value.split("x").map(Number);
    const source = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: 30 } },
      audio: false,
    });
    if (token !== generation) return source.getTracks().forEach(track => track.stop());
    stream = ui.input.srcObject = source;
    await ui.input.play();
    frame.width = ui.input.videoWidth;
    frame.height = ui.input.videoHeight;
    setStatus("");
    await run(token);
  } catch (error) {
    if (token === generation) fail(error);
  }
}

ui.toggle.addEventListener("click", () => (stream ? stop() : start()));
ui.blur.addEventListener("click", () => {
  setBackground(undefined);
  ui.picker.value = "";
});
ui.image.addEventListener("click", () => ui.picker.click());
ui.picker.addEventListener("change", async () => {
  const file = ui.picker.files[0];
  if (!file) return;
  try {
    setBackground(await createImageBitmap(file));
  } catch {
    setStatus("Could not read that image.");
  }
});
window.addEventListener("pagehide", () => {
  stop();
  pending.finally(() => {
    matte?.dispose();
    compositor?.dispose();
    background?.close();
  });
});

async function initialize() {
  compositor = createCompositor(ui.output);
  matte = await createLiteMatte({
    modelUrl: import.meta.env.BASE_URL,
    wasmPaths: {
      "tfjs-backend-wasm.wasm": wasmPlain,
      "tfjs-backend-wasm-simd.wasm": wasmSimd,
      "tfjs-backend-wasm-threaded-simd.wasm": wasmThreadedSimd,
    },
  });
  setStatus("Ready. Start the camera to begin.");
  ui.toggle.disabled = ui.blur.disabled = ui.image.disabled = false;
}

initialize().catch(fail);
