// Grid sizing, SmartROI tracking and temporal mask smoothing. Mirrors litematte/pipeline.py.

/** Model grid [width, height] for a frame, e.g. 1280x720 -> [176, 96]. Hi-res states use scale 2. */
export function gridSize(frameWidth, frameHeight, scale = 1) {
  let height = Math.round(Math.sqrt(Math.trunc(scale * 176 * 96) * frameHeight / frameWidth));
  height = Math.max(32, height + 8 - (height + 8) % 16);
  const width = 8 + Math.trunc(frameWidth * height / frameHeight);
  return [Math.max(32, width - width % 16), height];
}

/** Frame-pixel rect -> 16-aligned grid ROI [x, y, width, height] (min 32), clamped to the grid. */
export function alignRoi(rect, gridWidth, gridHeight, frameWidth, frameHeight) {
  const axis = (start, size, grid, frame) => {
    const end = Math.max(0, Math.min(grid, Math.floor((15 + Math.floor((start + size) * grid / frame)) / 16) * 16));
    const low = Math.max(0, Math.min(grid - 1, Math.floor(Math.floor(grid * start / frame) / 16) * 16));
    const length = Math.max(Math.min(end - low, grid), 32);
    return [low + length > grid ? grid - length : low, length];
  };
  const [x, width] = axis(rect[0], rect[2], gridWidth, frameWidth);
  const [y, height] = axis(rect[1], rect[3], gridHeight, frameHeight);
  return [x, y, width, height];
}

/** Foreground cell count (> 32) scaled to frame pixels, and its one-cell-expanded bbox in frame pixels. */
export function measureMask(mask, gridWidth, gridHeight, frameWidth, frameHeight) {
  let left = gridWidth, top = gridHeight, right = -1, bottom = -1, count = 0;
  for (let y = 0; y < gridHeight; y++) {
    for (let x = 0; x < gridWidth; x++) {
      if (mask[y * gridWidth + x] <= 32) continue;
      count++;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
  }
  if (!count) return { count: 0, bbox: undefined };
  left = Math.max(0, left - 1);
  top = Math.max(0, top - 1);
  right = Math.min(gridWidth, right + 2);
  bottom = Math.min(gridHeight, bottom + 2);
  const sx = frameWidth / gridWidth, sy = frameHeight / gridHeight;
  return {
    count: Math.trunc(count * frameWidth * frameHeight / (gridWidth * gridHeight)),
    bbox: [Math.floor(left * sx), Math.floor(top * sy), Math.trunc((right - left) * sx), Math.trunc((bottom - top) * sy)],
  };
}

/**
 * Region-of-interest tracker with resolution switching.
 * States: 0 full frame, 1 full frame hi-res, 2 track, 3 track hi-res,
 * 4/5 one-frame trials of the other resolution, 6 reuse the previous mask once.
 */
export function createSmartRoi() {
  let state, bbox, count, inState, countdown, ring, lastUnion, dims;
  const reset = () => {
    state = 0;
    bbox = undefined;
    count = 0;
    inState = 0;
    countdown = 150;
    ring = [];
    lastUnion = undefined;
    dims = undefined;
  };
  reset();

  return {
    reset,
    get state() {
      return state;
    },
    /** Returns { scale, rect (frame px, or null for the full frame), skip, rerun }. */
    plan(frameWidth, frameHeight) {
      if (dims !== `${frameWidth}x${frameHeight}`) {
        reset();
        dims = `${frameWidth}x${frameHeight}`;
      }
      const scale = state === 1 || state === 3 || state === 5 ? 2 : 1;
      if (state === 6) return { scale, skip: true };
      if ((state !== 2 && state !== 3) || !bbox || bbox[2] <= 0 || bbox[3] <= 0) {
        countdown = 150;
        ring = [];
        lastUnion = undefined;
        return { scale, rect: null };
      }
      const [bx, by, bw, bh] = bbox;
      if (countdown-- <= 1 && 0.75 * frameWidth * frameHeight > bw * bh) {
        countdown = 150;
        return { scale, rect: null, rerun: true };
      }
      const margin = Math.floor((bw + bh) / 20) + 1;
      const x0 = Math.max(0, bx - margin), y0 = Math.max(0, by - margin);
      const rect = [x0, y0, Math.min(margin + bx - x0 + bw, frameWidth - x0), Math.min(margin + by - y0 + bh, frameHeight - y0)];
      const push = r => {
        ring.push(r);
        if (ring.length > 50) ring.shift();
      };
      push(rect);
      let left = Infinity, top = Infinity, right = 0, bottom = 0;
      for (const [x, y, w, h] of ring) {
        left = Math.min(left, x);
        top = Math.min(top, y);
        right = Math.max(right, x + w);
        bottom = Math.max(bottom, y + h);
      }
      const union = [left, top, right - left, bottom - top];
      if (String(union) !== String(lastUnion)) {
        push(union);
        lastUnion = union;
      }
      return { scale, rect: [left, top, right - left, frameHeight - top] };
    },
    /** Commits a pass's foreground count and bbox. Returns true when the frame must be re-run. */
    update(next, frameWidth, frameHeight, rerun = false) {
      const area = frameWidth * frameHeight, c = next.count ?? 0, previous = count;
      const lost = Math.trunc(area * 0.001), grew = c > previous * 1.05;
      switch (state) {
        case 0:
          state = c <= lost ? 1 : 2;
          break;
        case 1:
          state = c > lost ? 3 : 6;
          break;
        case 2:
          if (c < Math.trunc(area * 0.15) && inState >= 151) {
            inState = 0;
            state = 5;
          } else if (c <= lost) state = 0;
          break;
        case 3:
          if ((c > Math.trunc(area * 0.25) || c <= lost) && inState >= 151) {
            inState = 0;
            state = 4;
          } else if (c <= lost) state = 1;
          break;
        case 4:
          rerun = true;
          state = grew || c > Math.trunc(area * 0.35) ? 2 : c <= lost && previous <= lost ? 1 : 3;
          break;
        case 5:
          rerun = true;
          state = grew || (c < Math.trunc(area * 0.05) && c > lost) ? 3 : c <= lost && previous <= lost ? 0 : 2;
          break;
        case 6:
          state = 0;
          break;
      }
      if (!next.skipped) {
        count = c;
        bbox = next.bbox;
      }
      inState++;
      return rerun;
    },
  };
}

/** Temporal EMA (weighted by binary change) followed by a 3x3 binomial blur of the u8 grid mask. */
export function createMaskProcessor() {
  let temporal;
  return {
    reset() {
      temporal = undefined;
    },
    process(values, width, height) {
      if (values.length !== width * height) throw new Error("Wrong mask dimensions");
      if (temporal?.length !== values.length) temporal = undefined;
      const current = Uint8Array.from(values, value => {
        if (!Number.isFinite(value)) throw new Error("Non-finite model mask");
        return Math.trunc(Math.max(0, Math.min(1, value)) * 255);
      });
      if (temporal) {
        let changed = 0, foreground = 0;
        for (let i = 0; i < current.length; i++) {
          changed += (current[i] ^ temporal[i]) >>> 7;
          foreground += current[i] >>> 7;
        }
        const ratio = Math.min(1, Math.fround(changed / (foreground + 1)));
        const weight = Math.trunc(Math.fround(1 - Math.max(0, 1 - ratio / Math.fround(0.05)) * Math.fround(0.9)) * 65536);
        for (let i = 0; i < current.length; i++) {
          current[i] = ((65536 - weight) * temporal[i] + weight * current[i]) >>> 16;
        }
      }
      temporal = current;
      const smooth = new Uint8Array(current.length);
      for (let y = 0; y < height; y++) {
        const top = Math.max(0, y - 1) * width, row = y * width, bottom = Math.min(height - 1, y + 1) * width;
        for (let x = 0; x < width; x++) {
          const left = Math.max(0, x - 1), right = Math.min(width - 1, x + 1);
          smooth[row + x] =
            (current[top + left] + 2 * current[top + x] + current[top + right] +
              2 * current[row + left] + 4 * current[row + x] + 2 * current[row + right] +
              current[bottom + left] + 2 * current[bottom + x] + current[bottom + right]) >>> 4;
        }
      }
      return smooth;
    },
  };
}
