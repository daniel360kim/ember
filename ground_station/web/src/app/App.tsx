import { lazy, Suspense, useEffect, useLayoutEffect } from "react";
import {
  ConfirmDialog, CubeIcon, EmptyState, InfoIcon, LockIcon, SearchIcon, SlidersIcon, toast, Toasts, TooltipHost, useCommands, useShortcuts,
} from "@studio/ui";
import studio from "@studio/app/shell.module.css";
import { useSettings as useGraphics } from "@studio/state/settings";
import { Drawer } from "../assistant/Drawer";
import { useLink, useRefusal, useStaleness } from "../live";
import { watchLiveness } from "../live/liveness";
import { connectLive } from "../live/store";
import { PAGES } from "../pages/registry";
import { api } from "../api/client";
import { Alerts } from "./Alerts";
import { AssistantIcon } from "./AssistantIcon";
import { CommandPalette, openPalette } from "./CommandPalette";
import { disconnect } from "./ConnectionMenu";
import { disarm, DISARM_KEYS } from "./Disarm";
import { ErrorBoundary } from "./ErrorBoundary";
import { ASSISTANT_KEYS, Nav } from "./Nav";
import { href, useRoute } from "./router";
import { useSettings } from "./settings";
import styles from "./shell.module.css";
import { SourceBand } from "./SourceBand";
import { TopBar } from "./TopBar";
import { canSpeak, useCallouts } from "./useCallouts";

const COMPONENTS = new Map(PAGES.map((page) => [page.id as string, lazy(page.load)]));

export function App() {
  useEffect(connectLive, []);
  useEffect(watchLiveness, []);
  useCallouts();
  useShortcuts();
  useAppCommands();
  useStaleMark();
  const assistant = useSettings((s) => s.assistant);
  return (
    <div className={styles.shell}>
      <TopBar />
      <div className={styles.strips}>
        <SourceBand />
        <Alerts />
      </div>
      <Nav />
      <main className={styles.main}>
        <CurrentPage />
      </main>
      {assistant && <Drawer onClose={() => useSettings.getState().set({ assistant: false })} />}
      <CommandPalette />
      <ConfirmDialog />
      <Toasts />
      <TooltipHost />
    </div>
  );
}

/** Tells styles/live.css how old the values are. On the root element, because popovers and dialogs are not inside the shell. */
function useStaleMark(): void {
  const { stale, gone } = useStaleness();
  useLayoutEffect(() => {
    document.documentElement.dataset.stale = gone ? "gone" : stale ? "stale" : "live";
  }, [stale, gone]);
}

function CurrentPage() {
  const { page } = useRoute();
  const Component = COMPONENTS.get(page);
  const label = PAGES.find((p) => p.id === page)?.label;
  useEffect(() => {
    document.title = label ? `${label} · Ember ground station` : "Ember ground station";
  }, [label]);
  if (!Component) {
    return (
      <EmptyState title="There is no such page">
        <a href={href("flight")}>Go to the flight page</a>
      </EmptyState>
    );
  }
  return (
    <ErrorBoundary key={page}>
      <Suspense fallback={<div className={studio.loading}>Loading</div>}>
        <Component />
      </Suspense>
    </ErrorBoundary>
  );
}

const simulate = (firmware: 1 | 2) => void api.connect({ source: "sim", firmware }).catch((error: unknown) => toast.error("The simulated board did not start", error));

function useAppCommands(): void {
  const { assistant, callouts, simFirmware, set } = useSettings();
  const { graphics, set: setGraphics } = useGraphics();
  const refusal = useRefusal("disarm");
  const connected = useLink((l) => l.status !== "closed") ?? false;
  useCommands([
    { id: "app.disarm", section: "Flight computer", title: "Disarm", icon: LockIcon, keys: DISARM_KEYS, keywords: "safe stop abort", disabled: refusal !== null, run: () => void disarm() },
    { id: "app.disconnect", section: "Flight computer", title: "Disconnect", disabled: !connected, run: () => void disconnect() },
    { id: "app.simulate", section: "Flight computer", title: "Connect the simulated board", keywords: "simulator practise", disabled: connected, run: () => simulate(simFirmware) },
    { id: "app.assistant", section: "Application", title: assistant ? "Close the assistant" : "Open the assistant", icon: AssistantIcon, keys: ASSISTANT_KEYS, run: () => set({ assistant: !assistant }) },
    {
      id: "app.callouts", section: "Application", title: callouts ? "Stop saying aloud what happens" : "Say aloud what happens in flight", keywords: "voice speech sound", icon: InfoIcon, disabled: !canSpeak(),
      run: () => set({ callouts: !callouts }),
    },
    {
      id: "app.graphics", section: "Application", title: graphics === "full" ? "Use simpler 3D graphics" : "Use full 3D graphics", keywords: "slow shadows quality gpu", icon: graphics === "full" ? SlidersIcon : CubeIcon,
      run: () => setGraphics({ graphics: graphics === "full" ? "fast" : "full" }),
    },
    { id: "app.palette", section: "Application", title: "Search and commands", icon: SearchIcon, keys: "mod+k", run: openPalette },
  ]);
}
