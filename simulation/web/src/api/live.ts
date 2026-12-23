import type { LiveEvent } from "./types";

export type LinkState = "connecting" | "open" | "offline";

interface LiveOptions {
  url: string;
  onEvent: (event: LiveEvent) => void;
  onLink: (state: LinkState) => void;
  /** Replaced in tests. */
  Socket?: typeof WebSocket;
}

const FIRST_RETRY_MS = 500;
const LAST_RETRY_MS = 8000;

/**
 * The /api/ws connection. It reconnects by itself and then subscribes again to every run
 * being watched. Several components may watch the same run; the last one to leave ends the
 * subscription.
 */
export class LiveConnection {
  private readonly options: LiveOptions;
  private readonly watchers = new Map<string, number>();
  private socket: WebSocket | null = null;
  private retry: ReturnType<typeof setTimeout> | undefined;
  private delay = FIRST_RETRY_MS;
  private stopped = true;

  constructor(options: LiveOptions) {
    this.options = options;
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.connect();
  }

  stop(): void {
    this.stopped = true;
    clearTimeout(this.retry);
    this.socket?.close();
    this.socket = null;
  }

  /** Connect now instead of at the next retry, for example when the page becomes visible. */
  nudge(): void {
    if (this.stopped || this.socket) return;
    clearTimeout(this.retry);
    this.connect();
  }

  get watched(): string[] {
    return [...this.watchers.keys()];
  }

  /** Ask for the metrics and log of a run until the returned function is called. */
  watch(id: string): () => void {
    const count = this.watchers.get(id) ?? 0;
    this.watchers.set(id, count + 1);
    if (count === 0) this.subscribe();
    let active = true;
    return () => {
      if (!active) return;
      active = false;
      const left = this.watchers.get(id)! - 1;
      if (left > 0) {
        this.watchers.set(id, left);
      } else {
        this.watchers.delete(id);
        this.subscribe();
      }
    };
  }

  private connect(): void {
    const Socket = this.options.Socket ?? WebSocket;
    const socket = new Socket(this.options.url);
    this.socket = socket;
    this.options.onLink("connecting");
    socket.onopen = () => {
      this.delay = FIRST_RETRY_MS;
      this.subscribe();
      this.options.onLink("open");
    };
    socket.onmessage = (message: MessageEvent<string>) => this.options.onEvent(JSON.parse(message.data) as LiveEvent);
    socket.onclose = () => {
      if (this.socket !== socket) return;
      this.socket = null;
      if (this.stopped) return;
      this.options.onLink("offline");
      this.retry = setTimeout(() => this.connect(), this.delay);
      this.delay = Math.min(this.delay * 2, LAST_RETRY_MS);
    };
  }

  private subscribe(): void {
    if (this.socket?.readyState === 1) this.socket.send(JSON.stringify({ subscribe: this.watched }));
  }
}
