import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";

import { VERSION } from "../src/version.js";

const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));

test("VERSION matches package.json", () => {
  assert.equal(VERSION, pkg.version);
});

test("peer dependencies are the TF.js packages the runtime imports", () => {
  assert.deepEqual(Object.keys(pkg.peerDependencies).sort(), [
    "@tensorflow/tfjs-backend-wasm",
    "@tensorflow/tfjs-converter",
    "@tensorflow/tfjs-core",
  ]);
});

test("published entry points exist", () => {
  for (const path of [pkg.main, pkg.types, "./src/sampler.wasm", "./model/mapping/model.json", "./model/segmentation/model.json"]) {
    assert.ok(existsSync(new URL(`../${path}`, import.meta.url)), path);
  }
});

test("inlined sampler matches sampler.wasm", async () => {
  const { default: inlined } = await import("../src/sampler-wasm.js");
  const file = readFileSync(new URL("../src/sampler.wasm", import.meta.url));
  assert.equal(inlined, file.toString("base64"));
});
