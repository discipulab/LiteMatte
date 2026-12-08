import * as tf from "@tensorflow/tfjs-core";
import { loadGraphModel } from "@tensorflow/tfjs-converter";
import { setThreadsCount, setWasmPaths } from "@tensorflow/tfjs-backend-wasm";
import { createSampler } from "./sampler.js";
import { createSegmenter } from "./segmenter.js";

export { createCompositor } from "./compositor.js";
export { createSampler } from "./sampler.js";
export { createSegmenter } from "./segmenter.js";
export { alignRoi, createMaskProcessor, createSmartRoi, gridSize, measureMask } from "./pipeline.js";

/**
 * Loads the models and WASM runtime.
 *
 * @param {object} options
 * @param {string | URL} options.modelUrl Directory containing mapping/ and segmentation/ (exported by litematte.cli.export).
 * @param {string | Record<string, string>} [options.wasmPaths] Location of the TF.js WASM binaries.
 * @param {number} [options.threads=1] TF.js WASM threads.
 * @param {URL | string | BufferSource} [options.sampler] sampler.wasm URL or bytes.
 */
export async function createLiteMatte({ modelUrl, wasmPaths, threads = 1, sampler: samplerSource } = {}) {
  if (!modelUrl) throw new Error("modelUrl is required");
  if (wasmPaths) setWasmPaths(wasmPaths);
  setThreadsCount(threads);
  if (!(await tf.setBackend("wasm"))) throw new Error("TF.js WASM backend unavailable");
  await tf.ready();

  const base = String(modelUrl).replace(/\/?$/, "/");
  const [mapping, segmentation, sampler] = await Promise.all([
    loadGraphModel(`${base}mapping/model.json`),
    loadGraphModel(`${base}segmentation/model.json`),
    createSampler(samplerSource),
  ]);
  const segmenter = createSegmenter(tf, mapping, segmentation);

  return {
    get state() {
      return segmenter.state;
    },
    /**
     * Segments the next video frame.
     * @param {Uint8Array | Uint8ClampedArray} rgba Frame pixels, e.g. ImageData.data.
     * @returns {Promise<{ mask: Uint8Array, width: number, height: number }>} u8 grid mask.
     */
    segment(rgba, width, height) {
      sampler.setFrame(rgba, width, height);
      return segmenter.segment((w, h) => sampler.sample(w, h), width, height);
    },
    reset: () => segmenter.reset(),
    dispose: () => segmenter.dispose(),
  };
}
