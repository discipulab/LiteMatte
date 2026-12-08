import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";
import { modelUrl, testFrame, wasmPaths } from "./helpers.js";
import { createLiteMatte } from "../src/index.js";

const exported = existsSync(new URL("mapping/model.json", modelUrl));

async function run(matte, frames) {
  const masks = [];
  for (let t = 0; t < frames; t++) {
    const { mask, width, height } = await matte.segment(testFrame(640, 360, t), 640, 360);
    assert.equal(mask.length, width * height);
    assert.ok(width % 16 === 0 && height % 16 === 0);
    masks.push(mask);
  }
  return masks;
}

test("segments a frame sequence deterministically", { skip: !exported && "run `python -m litematte.cli.export` first" }, async () => {
  const matte = await createLiteMatte({ modelUrl, wasmPaths });
  try {
    const first = await run(matte, 4);
    matte.reset();
    const second = await run(matte, 4);
    assert.deepEqual(second, first);
  } finally {
    matte.dispose();
  }
});
