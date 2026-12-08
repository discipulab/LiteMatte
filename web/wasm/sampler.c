// Grid sampler: nine stratified samples per cell, integer BT.601 YUV with 2x2-averaged chroma,
// averaged and converted back to float RGB. Matches litematte.pipeline.sample_grid.
// Input: RGBA, top row first. Output: RGBA float32 (alpha = 1), unclamped.

static int clamp(int x, int size) { return x < 0 ? 0 : x >= size ? size - 1 : x; }

static const unsigned char *pixel(const unsigned char *rgba, int w, int h, int x, int y) {
    return rgba + 4 * (clamp(y, h) * w + clamp(x, w));
}

static int floor_div(int value, int divisor) {
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

__attribute__((export_name("sample")))
void sample(const unsigned char *rgba, int w, int h, float *out, int gw, int gh) {
    float sx = (float)w / (float)gw, sy = (float)h / (float)gh;
    for (int gy = 0; gy < gh; gy++) for (int gx = 0; gx < gw; gx++) {
        int yy = 0, uu = 0, vv = 0;
        for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
            int x = (int)(((float)gx + ((float)i + 0.5f) / 3.0f) * sx);
            int y = (int)(((float)gy + ((float)j + 0.5f) / 3.0f) * sy);
            const unsigned char *p = pixel(rgba, w, h, x, y);
            yy += (66 * p[0] + 129 * p[1] + 25 * p[2] + 128) / 256 + 16;
            int cx = (x / 2) * 2, cy = (y / 2) * 2;
            const unsigned char *a = pixel(rgba, w, h, cx, cy);
            const unsigned char *b = pixel(rgba, w, h, cx + 1, cy);
            const unsigned char *c = pixel(rgba, w, h, cx, cy + 1);
            const unsigned char *d = pixel(rgba, w, h, cx + 1, cy + 1);
            int r = a[0] + b[0] + c[0] + d[0];
            int g = a[1] + b[1] + c[1] + d[1];
            int blue = a[2] + b[2] + c[2] + d[2];
            uu += floor_div(-38 * r - 74 * g + 112 * blue + 512, 1024) + 128;
            vv += floor_div(112 * r - 94 * g - 18 * blue + 512, 1024) + 128;
        }
        float l = ((float)yy / 9.0f) * 1.1636f - 18.6176f;
        float u = (float)uu / 9.0f - 128.0f, v = (float)vv / 9.0f - 128.0f;
        int k = 4 * (gy * gw + gx);
        out[k] = l - 0.0027f * u + 1.5991f * v;
        out[k + 1] = l - 0.3913f * u - 0.8185f * v;
        out[k + 2] = l + 2.0263f * u + 0.0018f * v;
        out[k + 3] = 1.0f;
    }
}
