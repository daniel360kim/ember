import type { LiveEvent, LiveRequest } from "../api/types";

/** Whether the program behind this page answers. Not to be confused with the link to the board, which is in the state. */
export type ServerLink = "connecting" | "open" | "offline";

interface ConnectionOptions {
  url: string;
  onEvent: (event: LiveEvent) => void;
  onRows: (container: ArrayBuffer) => void;
  onLink: (link: ServerLink) => void;
  /** Replaced in tests. */
  Socket?: typeof WebSocket;
}

const FIRST_RETRY_MS = 400;
/** The server is on this computer: trying often costs nothing. */
const LAST_RETRY_MS = 3000;

/** The /api/live connection. It comes back by itself, and then asks again for what was asked for. */
export class LiveConnection {
  private readonly options: ConnectionOptions;
  private socket: WebSocket | null = null;
  private retry: ReturnType<typeof setTimeout> | undefined;
  private delay = FIRST_RETRY_MS;
  private stopped = true;
  private frames = 0;

  constructor(options: ConnectionOptions) {
    this.options = options;
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.retry = setTimeout(() => this.connect()); // not at once: React mounts everything twice in development
  }

  stop(): void {
    this.stopped = true;
    clearTimeout(this.retry);
    this.socket?.close();
    this.socket = null;
  }

  /** Connects now instead of at the next try, for example when the page becomes visible. */
  nudge(): void {
    if (this.stopped || this.socket) return;
    clearTimeout(this.retry);
    this.connect();
  }

  /** Sends if there is a connection. A request that has to arrive goes over HTTP. */
  send(request: LiveRequest): void {
    if (this.socket?.readyState === 1) this.socket.send(JSON.stringify(request));
  }

  /** Asks for raw frames until the returned function is called. */
  watchFrames(): () => void {
    if (this.frames++ === 0) this.send({ frames: true });
    let active = true;
    return () => {
      if (!active) return;
      active = false;
      if (--this.frames === 0) this.send({ frames: false });
    };
  }

  private connect(): void {
    const Socket = this.options.Socket ?? WebSocket;
    const socket = new Socket(this.options.url);
    socket.binaryType = "arraybuffer";
    this.socket = socket;
    socket.onopen = () => {
      this.delay = FIRST_RETRY_MS;
      this.options.onLink("open");
      if (this.frames > 0) this.send({ frames: true });
    };
    socket.onmessage = ({ data }: MessageEvent<string | ArrayBuffer>) => {
      if (this.socket !== socket) return;
      if (typeof data === "string") this.options.onEvent(JSON.parse(data) as LiveEvent);
      else this.options.onRows(data);
    };
    socket.onclose = () => {
      if (this.socket !== socket) return;
      this.socket = null;
      if (this.stopped) return;
      this.options.onLink("offline"); // and it stays so while it tries again, rather than going back and forth
      this.retry = setTimeout(() => this.connect(), this.delay);
      this.delay = Math.min(this.delay * 2, LAST_RETRY_MS);
    };
  }
}
