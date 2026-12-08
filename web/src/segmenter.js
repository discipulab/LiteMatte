import { alignRoi, createMaskProcessor, createSmartRoi, gridSize, measureMask } from "./pipeline.js";

const MAPPING_REFRESH = 150;

/**
 * Stateful per-frame segmentation with SmartROI, mask feedback and temporal smoothing.
 * Mirrors litematte.pipeline.FramePipeline.
 *
 * @param tf TF.js namespace (tfjs-core).
 * @param mapping Loaded mapping GraphModel: mm_bgr -> mm_w.
 * @param segmentation Loaded segmentation GraphModel: (bgrm, mm_w) -> mask.
 */
export function createSegmenter(tf, mapping, segmentation) {
  const processor = createMaskProcessor();
  const smartRoi = createSmartRoi();
  let previous, modulation, passes = 0, lastRoi, disposed = false;

  function reset() {
    previous?.tensor.dispose();
    modulation?.dispose();
    previous = modulation = undefined;
    processor.reset();
    smartRoi.reset();
    passes = 0;
  }

  function pass(bgr, [x, y, width, height], gridWidth, gridHeight) {
    const output = tf.tidy(() => {
      // A grid size change (hi-res switch) restarts from an empty prior.
      const prior =
        previous?.width === gridWidth && previous.height === gridHeight
          ? previous.tensor
          : tf.zeros([1, gridHeight, gridWidth, 1]);
      const bgrm = tf.slice(tf.concat([bgr, prior], 3), [0, y, x, 0], [1, height, width, 4]);
      const mask = segmentation.predict({ bgrm, mm_w: modulation });
      return tf.pad(mask, [[0, 0], [y, gridHeight - y - height], [x, gridWidth - x - width], [0, 0]]);
    });
    return output.data().then(
      values => {
        output.dispose();
        const mask = processor.process(values, gridWidth, gridHeight);
        previous?.tensor.dispose();
        previous = {
          width: gridWidth,
          height: gridHeight,
          mask,
          tensor: tf.tensor4d(Float32Array.from(mask, v => v / 255), [1, gridHeight, gridWidth, 1]),
        };
        return mask;
      },
      error => {
        output.dispose();
        throw error;
      },
    );
  }

  return {
    get state() {
      return smartRoi.state;
    },
    get lastRoi() {
      return lastRoi;
    },
    /**
     * Segments one frame.
     * @param sample (width, height) => Float32Array of RGBA samples on the model grid (values 0-255).
     * @returns {{ mask: Uint8Array, width: number, height: number }} u8 grid mask, top row first.
     */
    async segment(sample, frameWidth, frameHeight) {
      if (disposed) throw new Error("Segmenter has been disposed");
      const inputs = new Map();
      const bgrAt = (width, height) => {
        const key = `${width}x${height}`;
        if (!inputs.has(key)) {
          const rgba = sample(width, height);
          // RGB in [0, 255] -> BGR in [-1, 1]
          inputs.set(
            key,
            tf.tidy(() => {
              const rgb = tf.slice(tf.tensor3d(rgba, [height, width, 4]), [0, 0, 0], [height, width, 3]);
              return tf.expandDims(tf.reverse(tf.sub(tf.div(rgb, 128), 1), -1), 0);
            }),
          );
        }
        return inputs.get(key);
      };
      try {
        for (let rerun = true; rerun; ) {
          const plan = smartRoi.plan(frameWidth, frameHeight);
          if (passes++ % MAPPING_REFRESH === 0) {
            const next = mapping.predict(bgrAt(...gridSize(frameWidth, frameHeight)));
            modulation?.dispose();
            modulation = next;
          }
          if (plan.skip) {
            rerun = smartRoi.update({ skipped: true }, frameWidth, frameHeight);
            continue;
          }
          const [gridWidth, gridHeight] = gridSize(frameWidth, frameHeight, plan.scale);
          lastRoi = plan.rect ? alignRoi(plan.rect, gridWidth, gridHeight, frameWidth, frameHeight) : [0, 0, gridWidth, gridHeight];
          const mask = await pass(bgrAt(gridWidth, gridHeight), lastRoi, gridWidth, gridHeight);
          rerun = smartRoi.update(measureMask(mask, gridWidth, gridHeight, frameWidth, frameHeight), frameWidth, frameHeight, plan.rerun);
        }
        return { mask: previous.mask, width: previous.width, height: previous.height };
      } finally {
        for (const tensor of inputs.values()) tensor.dispose();
      }
    },
    reset,
    dispose() {
      if (disposed) return;
      reset();
      mapping.dispose();
      segmentation.dispose();
      disposed = true;
    },
  };
}
