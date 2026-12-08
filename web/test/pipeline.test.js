import assert from "node:assert/strict";
import { test } from "node:test";
import { alignRoi, createMaskProcessor, createSmartRoi, gridSize, measureMask } from "../src/pipeline.js";

test("gridSize", () => {
  assert.deepEqual(gridSize(1280, 720), [176, 96]);
  assert.deepEqual(gridSize(640, 360), [176, 96]);
  assert.deepEqual(gridSize(640, 480), [144, 112]);
  assert.deepEqual(gridSize(1280, 720, 2), [256, 144]);
});

test("alignRoi returns 16-aligned regions inside the grid", () => {
  for (const rect of [[0, 0, 640, 360], [300, 100, 50, 50], [600, 340, 40, 20], [0, 0, 1, 1]]) {
    const [x, y, w, h] = alignRoi(rect, 176, 96, 640, 360);
    for (const v of [x, y, w, h]) assert.equal(v % 16, 0);
    assert.ok(w >= 32 && h >= 32 && x + w <= 176 && y + h <= 96);
  }
});

test("measureMask counts cells above 32 and expands the bbox by one cell", () => {
  const mask = new Uint8Array(16 * 8);
  mask[3 * 16 + 5] = mask[4 * 16 + 6] = 200;
  mask[0] = 32;
  const { count, bbox } = measureMask(mask, 16, 8, 160, 80);
  assert.equal(count, 200);
  assert.deepEqual(bbox, [40, 20, 40, 40]);
  assert.deepEqual(measureMask(new Uint8Array(16 * 8), 16, 8, 160, 80), { count: 0, bbox: undefined });
});

test("mask processor keeps a constant mask and smooths over time", () => {
  const processor = createMaskProcessor();
  const ones = new Float32Array(32 * 32).fill(1);
  assert.ok(processor.process(ones, 32, 32).every(v => v === 255));
  const next = processor.process(new Float32Array(32 * 32), 32, 32);
  assert.ok(next.every(v => v === next[0]) && next[0] < 255);
  assert.throws(() => processor.process(new Float32Array([NaN]), 1, 1));
});

test("SmartROI moves from full frame to tracking when a subject is found", () => {
  const roi = createSmartRoi();
  assert.equal(roi.plan(640, 360).rect, null);
  roi.update({ count: 50000, bbox: [200, 60, 240, 300] }, 640, 360);
  assert.equal(roi.state, 2);
  const plan = roi.plan(640, 360);
  assert.ok(plan.rect && plan.rect[0] < 200 && plan.rect[2] > 240);
});
