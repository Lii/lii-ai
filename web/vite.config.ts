import { defineConfig } from "vite";

// A relative base so the same build works at any path, including GitHub Pages.
export default defineConfig({
  base: "./",
  build: { outDir: "../dist", emptyOutDir: true },
  worker: { format: "es" },
});
