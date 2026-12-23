import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button, EmptyState, ErrorIcon } from "../ui";
import styles from "./shell.module.css";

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
      <div className={styles.crash}>
        <EmptyState
          icon={ErrorIcon}
          title="This page ran into a problem"
          actions={
            <>
              <Button onClick={() => this.setState({ error: null })}>Try again</Button>
              <Button variant="quiet" onClick={() => location.reload()}>
                Reload the application
              </Button>
            </>
          }
        >
          The rest of the application keeps working, and running jobs are not affected.
          <pre className={styles.trace}>{error.stack ?? error.message}</pre>
        </EmptyState>
      </div>
    );
  }
}
