import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button, EmptyState, ErrorIcon } from "@studio/ui";
import studio from "@studio/app/shell.module.css";

interface State {
  error: Error | null;
}

/** Keeps a crash inside the page it happened on. Give it the page as `key`, so that leaving the page resets it. */
export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  override state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(error, info.componentStack);
  }

  override render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className={studio.crash}>
        <EmptyState
          icon={ErrorIcon}
          title="This page ran into a problem"
          actions={
            <>
              <Button onClick={() => this.setState({ error: null })}>Try again</Button>
              <Button variant="quiet" onClick={() => location.reload()}>
                Reload
              </Button>
            </>
          }
        >
          The link, the recording and Disarm keep working. Reloading loses nothing.
          <pre className={studio.trace}>{error.stack ?? error.message}</pre>
        </EmptyState>
      </div>
    );
  }
}
