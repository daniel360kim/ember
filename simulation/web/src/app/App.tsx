import { lazy, Suspense, useEffect } from "react";
import { runKind } from "../domain/run";
import { saveVehicle } from "../domain/vehicle";
import { PAGES } from "../pages/registry";
import { fetchVehicles } from "../state/catalog";
import { connectRuns, onRunFinished, useRunsStore } from "../state/runs";
import { useSettings } from "../state/settings";
import { useVehicle, vehicle } from "../state/vehicle";
import { ConfirmDialog, EmptyState, KeyHint, Notice, SaveIcon, SearchIcon, SlidersIcon, StatusDot, toast, Toasts, TooltipHost, UndoIcon, RedoIcon, useCommands, useShortcuts } from "../ui";
import { CommandPalette, openPalette } from "./CommandPalette";
import { ErrorBoundary } from "./ErrorBoundary";
import { Nav } from "./Nav";
import { currentRoute, href, navigate, useRoute } from "./router";
import { RunTray } from "./RunTray";
import styles from "./shell.module.css";
import { VehiclePicker } from "./VehiclePicker";

const COMPONENTS = new Map(PAGES.map((page) => [page.id as string, lazy(page.load)]));

export function App() {
  useEffect(connectRuns, []);
  useEffect(announceFinishedRuns, []);
  const link = useRunsStore((s) => s.link);
  useEffect(() => void openLastVehicle(), [link]); // again when the server comes back
  useEffect(warnBeforeLeaving, []);
  useShortcuts();
  useAppCommands();
  return (
    <div className={styles.shell}>
      <TopBar />
      <Nav />
      <main className={styles.main}>
        <OfflineNotice />
        <CurrentPage />
      </main>
      <CommandPalette />
      <ConfirmDialog />
      <Toasts />
      <TooltipHost />
    </div>
  );
}

function TopBar() {
  return (
    <header className={styles.bar}>
      <a href={href("overview")} className={styles.wordmark}>
        EMBER<span>STUDIO</span>
      </a>
      <VehiclePicker />
      <div className={styles.spacer} />
      <button type="button" className={`${styles.barButton} ${styles.search}`} onClick={openPalette} aria-label="Search and commands">
        <SearchIcon size={14} />
        <span>Search and commands</span>
        <KeyHint keys="mod+k" />
      </button>
      <RunTray />
      <Link />
    </header>
  );
}

/** State of the live connection to the server. */
function Link() {
  const link = useRunsStore((s) => s.link);
  if (link === "open") return <StatusDot tone="ok">Connected</StatusDot>;
  return (
    <StatusDot tone={link === "offline" ? "danger" : "warn"} pulse={link === "connecting"}>
      {link === "offline" ? "Offline" : "Connecting"}
    </StatusDot>
  );
}

function OfflineNotice() {
  const link = useRunsStore((s) => s.link);
  if (link !== "offline") return null;
  return (
    <Notice tone="danger">
      The Ember server does not answer. Start it again with "ember studio"; this page reconnects by itself. Unsaved edits stay here meanwhile.
    </Notice>
  );
}

function CurrentPage() {
  const { page } = useRoute();
  const Component = COMPONENTS.get(page);
  const label = PAGES.find((p) => p.id === page)?.label;
  useEffect(() => {
    document.title = label ? `${label} · Ember Studio` : "Ember Studio";
  }, [label]);
  if (!Component) {
    return (
      <EmptyState title="There is no such page">
        <a href={href("overview")}>Go to the overview</a>
      </EmptyState>
    );
  }
  return (
    <div className={styles.page}>
      <ErrorBoundary key={page}>
        <Suspense fallback={<div className={styles.loading}>Loading</div>}>
          <Component />
        </Suspense>
      </ErrorBoundary>
    </div>
  );
}

function useAppCommands() {
  const dirty = useVehicle((s) => s.dirty);
  const undoable = useVehicle((s) => s.past.length > 0);
  const redoable = useVehicle((s) => s.future.length > 0);
  const { graphics, set: setSettings } = useSettings();
  useCommands([
    { id: "vehicle.save", section: "Vehicle", title: "Save vehicle", icon: SaveIcon, keys: "mod+s", disabled: !dirty, run: () => void saveVehicle() },
    { id: "vehicle.undo", section: "Vehicle", title: "Undo vehicle edit", icon: UndoIcon, keys: "mod+z", disabled: !undoable, run: () => vehicle.undo() },
    { id: "vehicle.redo", section: "Vehicle", title: "Redo vehicle edit", icon: RedoIcon, keys: "mod+shift+z", disabled: !redoable, run: () => vehicle.redo() },
    {
      id: "app.graphics", section: "Application", title: graphics === "full" ? "Use simpler 3D graphics" : "Use full 3D graphics", keywords: "slow shadows quality gpu", icon: SlidersIcon,
      run: () => setSettings({ graphics: graphics === "full" ? "fast" : "full" }),
    },
    { id: "app.palette", section: "Application", title: "Search and commands", icon: SearchIcon, keys: "mod+k", run: openPalette },
  ]);
}

function announceFinishedRuns() {
  return onRunFinished((run) => {
    if (currentRoute().args.includes(run.id)) return; // it is on screen, and says so itself
    const kind = runKind(run).label;
    const action = run.kind === "flight" ? { label: "Show flight", run: () => navigate("fly", [run.id]) } : { label: "Show run", run: () => navigate("runs", [run.id]) };
    if (run.status === "failed") toast.warning(`${kind} "${run.name}" failed`, { detail: run.error, action });
    else toast.success(`${kind} "${run.name}" ${run.status === "stopped" ? "stopped" : "finished"}`, { action });
  });
}

/** The vehicle of the last visit, or the first one there is. */
async function openLastVehicle(): Promise<void> {
  if (useVehicle.getState().draft) return;
  try {
    const vehicles = await fetchVehicles();
    const last = useSettings.getState().vehicleId;
    const id = vehicles.some((v) => v.id === last) ? last : vehicles[0]?.id;
    if (id && !useVehicle.getState().draft) await vehicle.open(id);
  } catch {
    // The offline notice says it already.
  }
}

function warnBeforeLeaving() {
  const onBeforeUnload = (event: BeforeUnloadEvent) => {
    if (useVehicle.getState().dirty) event.preventDefault();
  };
  addEventListener("beforeunload", onBeforeUnload);
  return () => removeEventListener("beforeunload", onBeforeUnload);
}
