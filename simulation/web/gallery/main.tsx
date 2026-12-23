import { StrictMode, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { useQueryParam } from "../src/app/router";
import "../src/styles/base.css";
import { ConfirmDialog, Toasts, TooltipHost, useShortcuts } from "../src/ui";
import { ChartsSection } from "./charts";
import { ControlsSection } from "./controls";
import { FormsSection } from "./forms";
import styles from "./gallery.module.css";
import { ScenesSection } from "./scenes";

/** Every shared component with invented data. Runs with "npm run mock" at /gallery.html and is not part of the build. */
const SECTIONS: Record<string, { label: string; content: () => ReactNode }> = {
  controls: { label: "Controls", content: ControlsSection },
  forms: { label: "Forms", content: FormsSection },
  charts: { label: "Charts", content: ChartsSection },
  scenes: { label: "3D", content: ScenesSection },
};

function Gallery() {
  useShortcuts();
  const [section, setSection] = useQueryParam<string>("section", "controls");
  const Content = SECTIONS[section]?.content ?? ControlsSection;
  return (
    <div className={styles.gallery}>
      <nav className={styles.index}>
        {Object.entries(SECTIONS).map(([id, { label }]) => (
          <a key={id} href={`#/?section=${id}`} aria-current={id === section || undefined} onClick={(e) => (e.preventDefault(), setSection(id))}>
            {label}
          </a>
        ))}
      </nav>
      <main className={styles.content}>
        <Content />
      </main>
      <ConfirmDialog />
      <Toasts />
      <TooltipHost />
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Gallery />
  </StrictMode>,
);
