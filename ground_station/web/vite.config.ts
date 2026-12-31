/// <reference types="vitest/config" />
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/** Where `npm run dev` finds the ground station program. */
const SERVER = process.env.EMBER_GS_SERVER ?? "http://127.0.0.1:8100";

const here = (path: string) => fileURLToPath(new URL(path, import.meta.url));
const STUDIO = here("../../simulation/web/src");

export default defineConfig({
  plugins: [react()],
  base: "./",
  resolve: {
    alias: { "@studio": STUDIO, "@": here("./src") },
    // Files of Ember Studio use the packages of this folder, once, whether or not Studio's own are installed.
    dedupe: ["react", "react-dom", "three", "uplot", "zustand", "vitest"],
  },
  server: {
    host: "127.0.0.1",
    port: 5183,
    fs: { allow: [here("."), STUDIO] },
    // The server only accepts requests that look like they come from its own address.
    proxy: { "/api": { target: SERVER, changeOrigin: true, ws: true, headers: { origin: SERVER } } },
  },
  build: {
    outDir: "../src/ember_gs/static",
    emptyOutDir: true,
    target: "es2023",
    chunkSizeWarningLimit: 700, // three.js, downloaded with the first page that shows something in 3D
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: "three", test: /node_modules[\\/]three/ },
            { name: "uplot", test: /node_modules[\\/]uplot/ },
          ],
        },
      },
    },
  },
  test: { environment: "node", include: ["src/**/*.test.{ts,tsx}"] },
});
