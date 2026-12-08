import { readFileSync } from "node:fs";

// Node's fetch does not read file: URLs; TF.js and the sampler load assets through fetch.
const nodeFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const href = String(url);
  if (href.startsWith("file:")) return new Response(readFileSync(new URL(href)));
  return nodeFetch(url, init);
};

export const wasmPaths = new URL("../node_modules/@tensorflow/tfjs-backend-wasm/dist/", import.meta.url).pathname;
export const modelUrl = new URL("../model/", import.meta.url).href;

/** Deterministic test frame: noisy background with a lighter ellipse that moves with `t`. */
export function testFrame(width, height, t = 0) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  let seed = 42 + t;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const k = 4 * (y * width + x);
      const inside = ((x - width * 0.47 - 5 * t) / (width * 0.19)) ** 2 + ((y - height * 0.61) / (height * 0.44)) ** 2 < 1;
      for (let c = 0; c < 3; c++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        rgba[k + c] = inside ? [200, 160, 140][c] : 90 + (seed >>> 26);
      }
      rgba[k + 3] = 255;
    }
  }
  return rgba;
}
