/// <reference types="vitest/config" />
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { mockApi } from "./mock/plugin.ts";

/** Where `npm run dev` finds the Python server. */
const SERVER = process.env.EMBER_SERVER ?? "http://127.0.0.1:8000";

export default defineConfig(({ mode }) => ({
  plugins: [react(), mode === "mock" && mockApi()],
  base: "./",
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: {
    host: "127.0.0.1",
    port: 5173,
    // The server only accepts requests that look like they come from its own address.
    proxy: mode === "mock" ? undefined : { "/api": { target: SERVER, changeOrigin: true, ws: true, headers: { origin: SERVER } } },
  },
  build: {
    outDir: "../src/ember_sim/studio/static",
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
}));
