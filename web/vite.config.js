import { resolve } from "node:path";
import { defineConfig } from "vite";

// The demo is built against the TF.js release committed in vendor/ (same version as package.json).
const tfjs = file => resolve(import.meta.dirname, "vendor/tfjs-4.22.0", file);

export default defineConfig({
  root: "demo",
  base: "./",
  publicDir: resolve(import.meta.dirname, "model"),
  server: { fs: { allow: [".."] } },
  build: { outDir: resolve(import.meta.dirname, "dist"), emptyOutDir: true, chunkSizeWarningLimit: 1500 },
  resolve: {
    alias: [
      { find: /^@tensorflow\/tfjs-core$/, replacement: tfjs("tf-core.fesm.min.js") },
      { find: /^@tensorflow\/tfjs-converter$/, replacement: tfjs("tf-converter.fesm.min.js") },
      { find: /^@tensorflow\/tfjs-backend-wasm$/, replacement: tfjs("tf-backend-wasm.fesm.min.js") },
      { find: /^(fs|os|path|perf_hooks)$/, replacement: resolve(import.meta.dirname, "vendor/node-stub.js") },
    ],
  },
  optimizeDeps: { exclude: ["@tensorflow/tfjs-backend-wasm"] },
});
