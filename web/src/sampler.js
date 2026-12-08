import samplerBase64 from "./sampler-wasm.js";

const MAX_SIZE = 4096;

const isDimension = n => Number.isInteger(n) && n > 0 && n <= MAX_SIZE;

/**
 * Loads the WASM grid sampler.
 * @param {URL | string | BufferSource} [source] URL of sampler.wasm, or its bytes. Defaults to the inlined binary.
 */
export async function createSampler(source = decodeBase64(samplerBase64)) {
  let bytes = source;
  if (source instanceof URL || typeof source === "string") {
    const response = await fetch(source);
    if (!response.ok) throw new Error(`Could not load ${source}: HTTP ${response.status}`);
    bytes = await response.arrayBuffer();
  }
  const { instance } = await WebAssembly.instantiate(bytes);
  const { memory, sample, __heap_base } = instance.exports;
  const base = Math.ceil(Number(__heap_base.value) / 16) * 16;
  let width = 0, height = 0, outputOffset = base, output;

  const reserve = bytes => {
    const missing = bytes - memory.buffer.byteLength;
    if (missing > 0) memory.grow(Math.ceil(missing / 65536));
  };

  return {
    /** Copies an RGBA frame (top row first) into WASM memory. */
    setFrame(rgba, w, h) {
      if (!isDimension(w) || !isDimension(h) || rgba.length !== w * h * 4) {
        throw new Error(`Expected RGBA data for a frame of at most ${MAX_SIZE}x${MAX_SIZE}.`);
      }
      outputOffset = base + rgba.byteLength;
      reserve(outputOffset);
      new Uint8Array(memory.buffer, base, rgba.byteLength).set(rgba);
      width = w;
      height = h;
    },
    /**
     * Samples the current frame onto a w x h grid.
     * Returns a view into WASM memory (RGBA float32), valid until the next call.
     */
    sample(w, h) {
      if (!width) throw new Error("Call setFrame before sample.");
      if (!isDimension(w) || !isDimension(h)) throw new Error("Invalid grid size.");
      reserve(outputOffset + w * h * 16);
      if (output?.buffer !== memory.buffer || output.byteOffset !== outputOffset || output.length !== w * h * 4) {
        output = new Float32Array(memory.buffer, outputOffset, w * h * 4);
      }
      sample(base, width, height, outputOffset, w, h);
      return output;
    },
  };
}

function decodeBase64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
