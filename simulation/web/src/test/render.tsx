import { act, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { afterEach } from "vitest";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const cleanups: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const cleanup of cleanups.splice(0)) await cleanup();
});

/** Mounts a component in jsdom for the duration of a test. */
export async function render(node: ReactNode) {
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => root.render(node));
  cleanups.push(async () => {
    await act(async () => root.unmount());
    container.remove();
  });
  return {
    container,
    text: () => container.textContent ?? "",
    rerender: (next: ReactNode) => act(async () => root.render(next)),
    /** First match, or a failure that names the selector. */
    get<E extends Element = HTMLElement>(selector: string): E {
      const element = container.querySelector<E>(selector);
      if (!element) throw new Error(`nothing matches ${selector} in ${container.innerHTML}`);
      return element;
    },
  };
}

/** Types into a controlled input the way React notices. */
export function type(input: HTMLInputElement | HTMLTextAreaElement, text: string): Promise<void> {
  const prototype = input instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  return act(async () => {
    Object.getOwnPropertyDescriptor(prototype, "value")!.set!.call(input, text);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

export function click(element: Element): Promise<void> {
  return act(async () => element.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true })) as unknown as void);
}

export function press(element: Element, key: string, init: KeyboardEventInit = {}): Promise<void> {
  return act(async () => element.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init })) as unknown as void);
}
