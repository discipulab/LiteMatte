import assert from "node:assert/strict";
import { test } from "node:test";
import "./helpers.js";
import { createSampler } from "../src/sampler.js";

// Independent scalar reference with float32 sample coordinates.
function reference(rgba, w, h, gw, gh) {
  const out = new Float32Array(gw * gh * 4), f = Math.fround;
  const pixel = (x, y) => 4 * (Math.max(0, Math.min(h - 1, y)) * w + Math.max(0, Math.min(w - 1, x)));
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const sum = [0, 0, 0];
      for (let j = 0; j < 3; j++) {
        for (let i = 0; i < 3; i++) {
          const px = Math.floor(f(f(x + f((i + 0.5) / 3)) * f(w / gw)));
          const py = Math.floor(f(f(y + f((j + 0.5) / 3)) * f(h / gh)));
          const k = pixel(px, py), c = [0, 0, 0];
          for (let dy = 0; dy < 2; dy++) {
            for (let dx = 0; dx < 2; dx++) {
              const q = pixel(Math.floor(px / 2) * 2 + dx, Math.floor(py / 2) * 2 + dy);
              for (let ch = 0; ch < 3; ch++) c[ch] += rgba[q + ch];
            }
          }
          sum[0] += Math.floor((66 * rgba[k] + 129 * rgba[k + 1] + 25 * rgba[k + 2] + 128) / 256) + 16;
          sum[1] += Math.floor((-38 * c[0] - 74 * c[1] + 112 * c[2] + 512) / 1024) + 128;
          sum[2] += Math.floor((112 * c[0] - 94 * c[1] - 18 * c[2] + 512) / 1024) + 128;
        }
      }
      const l = (sum[0] / 9) * 1.1636 - 18.6176, u = sum[1] / 9 - 128, v = sum[2] / 9 - 128;
      out.set([l - 0.0027 * u + 1.5991 * v, l - 0.3913 * u - 0.8185 * v, l + 2.0263 * u + 0.0018 * v, 1], 4 * (y * gw + x));
    }
  }
  return out;
}

function pattern(name, w, h) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  let seed = 42;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = 4 * (y * w + x);
      for (let c = 0; c < 3; c++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        rgba[k + c] =
          name === "black" ? 0
          : name === "white" ? 255
          : name === "color" ? [17, 211, 63][c]
          : name === "orientation" ? (c === 0 ? (y < h / 2 ? 255 : 0) : c === 2 ? (y >= h / 2 ? 255 : 0) : x % 256)
          : seed >>> 24;
      }
      rgba[k + 3] = 255;
    }
  }
  return rgba;
}

const CASES = [
  [1, 1, [[1, 1], [3, 5]]],
  [7, 5, [[1, 1], [4, 3], [11, 9]]],
  [640, 360, [[176, 96], [256, 144]]],
  [1280, 720, [[176, 96], [256, 144]]],
];

test("WASM sampler matches the scalar reference", async () => {
  const sampler = await createSampler();
  let fractional = false;
  for (const [w, h, grids] of CASES) {
    for (const name of ["black", "white", "color", "orientation", "noise"]) {
      const rgba = pattern(name, w, h);
      sampler.setFrame(rgba, w, h);
      for (const [gw, gh] of grids) {
        const got = sampler.sample(gw, gh), want = reference(rgba, w, h, gw, gh);
        for (let i = 0; i < got.length; i++) {
          assert.ok(Math.abs(got[i] - want[i]) < 1e-3, `${w}x${h} -> ${gw}x${gh} (${name}) at ${i}: ${got[i]} vs ${want[i]}`);
          if (i % 4 !== 3 && Math.abs(got[i] - Math.round(got[i])) > 0.01) fractional = true;
        }
      }
    }
  }
  assert.ok(fractional, "fractional RGB values were lost");
});

test("WASM sampler rejects invalid input", async () => {
  const sampler = await createSampler();
  assert.throws(() => sampler.sample(1, 1));
  assert.throws(() => sampler.setFrame(new Uint8Array(1), 1, 1));
  sampler.setFrame(new Uint8Array(4), 1, 1);
  assert.throws(() => sampler.sample(0, 96));
  assert.throws(() => sampler.sample(176, 4097));
});
