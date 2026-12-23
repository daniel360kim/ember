import type { Plugin } from "vite";

type Server = typeof import("./server");

/** Answers /api from mock/server.ts, which Vite compiles and reloads like the rest of the sources. */
export function mockApi(): Plugin {
  return {
    name: "ember-mock-api",
    configureServer(vite) {
      const server = () => vite.ssrLoadModule("/mock/server.ts") as Promise<Server>;
      vite.middlewares.use("/api", (request, response) => void server().then((s) => s.handle(request, response)));
      vite.httpServer?.on("upgrade", (request, socket, head) => {
        if (request.url === "/api/ws") void server().then((s) => s.upgrade(request, socket, head));
      });
    },
  };
}
