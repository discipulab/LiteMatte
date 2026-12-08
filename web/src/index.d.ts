export interface LiteMatteOptions {
  /** Directory containing `mapping/` and `segmentation/`. Defaults to the copy bundled with this package, served from jsDelivr. */
  modelUrl?: string | URL;
  /** Location of the TF.js WASM binaries: a directory URL, or a map from file name to URL. Defaults to jsDelivr. */
  wasmPaths?: string | Record<string, string>;
  /** TF.js WASM threads. */
  threads?: number;
  /** `sampler.wasm` URL or bytes. The binary is inlined in the package by default. */
  sampler?: URL | string | BufferSource;
}

export interface SegmentResult {
  /** Alpha mask on the model grid, one byte per pixel, top row first. */
  mask: Uint8Array;
  width: number;
  height: number;
}

export interface LiteMatte {
  /** SmartROI state of the last frame. */
  readonly state: number;
  /** Segments the next video frame. `rgba` is e.g. `ImageData.data`. */
  segment(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): Promise<SegmentResult>;
  /** Clears temporal state, e.g. after switching cameras. */
  reset(): void;
  dispose(): void;
}

export interface Compositor {
  /** Uploads the frame to the GPU ahead of `render`. */
  beginFrame(frame: TexImageSource): void;
  /** Draws the frame with the background blurred, or replaced when `background` is given. */
  render(frame: TexImageSource, mask: Uint8Array, width: number, height: number, background?: ImageBitmap): void;
  dispose(): void;
}

export const VERSION: string;
export function createLiteMatte(options?: LiteMatteOptions): Promise<LiteMatte>;
export function createCompositor(canvas: HTMLCanvasElement | OffscreenCanvas): Compositor;
