import { vi } from "vitest";

/** Gives every element this size and lets charts draw into nothing: jsdom has no idea of layout and pictures. */
export function drawNothing(width: number, height: number): void {
  const nothing = () => {};
  vi.stubGlobal("ResizeObserver", class {
    observe = nothing;
    disconnect = nothing;
  });
  vi.stubGlobal("matchMedia", () => ({ addEventListener: nothing, removeEventListener: nothing }));
  const ink = new Proxy({}, { get: (_, name) => (name === "measureText" ? () => ({ width: 10 }) : nothing), set: () => true });
  vi.stubGlobal("Path2D", function Path2D() {
    return ink;
  });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ink as never);
  vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(width);
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(height);
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, width, height));
}
