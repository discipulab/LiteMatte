/**
 * WebGL 2 compositor: upscales the grid mask (bilinear, contrast gain 3.25) and blends the frame over
 * an alpha-weighted Gaussian blur of the background or a cover-fitted replacement image.
 * Mirrors litematte/compositor.py.
 */
export function createCompositor(canvas) {
  const gl = canvas.getContext("webgl2", { alpha: false, depth: false, antialias: false });
  if (!gl) throw new Error("WebGL 2 is required for background compositing.");
  canvas.addEventListener("webglcontextlost", event => {
    event.preventDefault();
    lost = true;
  });
  let lost = false, backgroundImage, allocatedWidth = 0, allocatedHeight = 0, maskSize = "176x96", preparedSource;
  const vertex = `#version 300 es
    out vec2 uv;
    void main() {
      vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
      uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    }`;
  const header = `#version 300 es
    precision highp float;
    in vec2 uv;
    out vec4 color;
    uniform sampler2D source, mask, background;
    float alphaAt(vec2 coord) {
      vec2 size = vec2(textureSize(mask, 0));
      vec2 p = clamp(vec2(coord.x, 1.0 - coord.y) * size - 0.5, vec2(0.0), size - 1.0);
      ivec2 lo = ivec2(floor(p)), hi = min(lo + 1, ivec2(size) - 1);
      vec2 d = fract(p);
      float top = texelFetch(mask, lo, 0).r * (1.0-d.x) + texelFetch(mask, ivec2(hi.x, lo.y), 0).r * d.x;
      float bottom = texelFetch(mask, ivec2(lo.x, hi.y), 0).r * (1.0-d.x) + texelFetch(mask, hi, 0).r * d.x;
      float value = floor((top * (1.0-d.y) + bottom * d.y) * 255.0);
      return clamp(floor((value - 128.0) * 3.25 + 128.0), 0.0, 255.0) / 255.0;
    }`;
  const shaders = [], programs = [], textures = [], buffers = [];
  function program(fragment) {
    const compile = (type, text) => {
      const shader = gl.createShader(type);
      shaders.push(shader);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    const p = gl.createProgram();
    programs.push(p);
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, header + fragment));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p);
    for (const [i, name] of ["source", "mask", "background"].entries()) gl.uniform1i(gl.getUniformLocation(p, name), i);
    return p;
  }
  const weight = program(`
    void main() {
      float a = 1.0 - alphaAt(uv);
      color = vec4(texture(source, uv).rgb * a, a);
    }`);
  const blur = program(`
    uniform vec2 stepSize;
    void main() {
      vec4 sum = vec4(0.0);
      float total = 0.0;
      for (int i = -9; i <= 9; i++) {
        float w = exp(-float(i*i) / 15.125);
        sum += texture(source, uv + float(i) * stepSize) * w;
        total += w;
      }
      color = sum / total;
    }`);
  const combine = program(`
    uniform bool replacement;
    uniform vec2 backgroundScale;
    void main() {
      float a = alphaAt(uv);
      vec4 bg = texture(background, replacement ? (uv - 0.5) * backgroundScale + 0.5 : uv);
      // Normalize the alpha-weighted blur to prevent the person bleeding into the background.
      vec3 rgb = replacement ? bg.rgb : bg.rgb / max(bg.a, 0.00001);
      color = vec4(texture(source, uv).rgb * a + rgb * (1.0-a), 1.0);
    }`);
  function texture(unit, format = gl.RGBA, width = 1, height = 1) {
    const t = gl.createTexture();
    textures.push(t);
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, format === gl.RED ? gl.R8 : gl.RGBA, width, height, 0, format, gl.UNSIGNED_BYTE, null);
    return t;
  }
  const frame = texture(0), mask = texture(1, gl.RED, 176, 96), image = texture(2);
  const targets = Array.from({ length: 3 }, () => {
    const t = texture(0), fbo = gl.createFramebuffer();
    buffers.push(fbo);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { texture: t, fbo };
  });
  function bind(t, unit) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
  }
  function upload(t, unit, pixels) {
    // ImageBitmap ignores UNPACK_FLIP_Y_WEBGL; normalize uploaded photos through a canvas once.
    if (pixels instanceof ImageBitmap) {
      const imageCanvas = document.createElement("canvas");
      imageCanvas.width = pixels.width; imageCanvas.height = pixels.height;
      imageCanvas.getContext("2d").drawImage(pixels, 0, 0);
      pixels = imageCanvas;
    }
    bind(t, unit);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  }
  function draw(p, target, width, height) {
    gl.useProgram(p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target?.fbo ?? null);
    gl.viewport(0, 0, width, height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  return {
    canvas,
    beginFrame(source) {
      if (lost || gl.isContextLost()) throw new Error("WebGL context lost. Reload the page to retry.");
      upload(frame, 0, source);
      preparedSource = source;
    },
    // lowMask is the u8 model-grid mask (maskWidth x maskHeight, row-major, top row first).
    render(source, lowMask, maskWidth, maskHeight, background) {
      if (lost || gl.isContextLost()) throw new Error("WebGL context lost. Reload the page to retry.");
      const { width, height } = source;
      const bw = 176, bh = Math.ceil(height * bw / width);
      if (allocatedWidth !== width || allocatedHeight !== height) {
        canvas.width = width; canvas.height = height;
        for (const target of targets) {
          bind(target.texture, 0);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, bw, bh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
          gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
          if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("WebGL blur framebuffer unavailable.");
        }
        allocatedWidth = width; allocatedHeight = height;
      }
      if (preparedSource !== source) upload(frame, 0, source);
      preparedSource = undefined;
      bind(frame, 0);
      bind(mask, 1);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      if (maskSize !== `${maskWidth}x${maskHeight}`) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, maskWidth, maskHeight, 0, gl.RED, gl.UNSIGNED_BYTE, lowMask);
        maskSize = `${maskWidth}x${maskHeight}`;
      } else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, maskWidth, maskHeight, gl.RED, gl.UNSIGNED_BYTE, lowMask);
      if (background) {
        if (background !== backgroundImage) {
          upload(image, 2, background);
          backgroundImage = background;
        }
        bind(image, 2);
      } else {
        // Calibrated sigma ~width/64, with bounded GPU blur work.
        draw(weight, targets[0], bw, bh);
        gl.useProgram(blur);
        bind(targets[0].texture, 0);
        gl.uniform2f(gl.getUniformLocation(blur, "stepSize"), 1 / bw, 0);
        draw(blur, targets[1], bw, bh);
        bind(targets[1].texture, 0);
        gl.uniform2f(gl.getUniformLocation(blur, "stepSize"), 0, 1 / bh);
        draw(blur, targets[2], bw, bh);
        bind(targets[2].texture, 2);
      }
      bind(frame, 0);
      gl.useProgram(combine);
      gl.uniform1i(gl.getUniformLocation(combine, "replacement"), !!background);
      const scale = background ? Math.max(width / background.width, height / background.height) : 1;
      gl.uniform2f(gl.getUniformLocation(combine, "backgroundScale"),
        background ? width / (background.width * scale) : 1,
        background ? height / (background.height * scale) : 1);
      draw(combine, null, width, height);
    },
    dispose() {
      for (const p of programs) gl.deleteProgram(p);
      for (const s of shaders) gl.deleteShader(s);
      for (const t of textures) gl.deleteTexture(t);
      for (const f of buffers) gl.deleteFramebuffer(f);
    }
  };
}
