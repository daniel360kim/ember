import { useEffect, useMemo } from "react";
import type { Limit } from "@studio/charts/look";
import { Button, ChartIcon, Menu, useCommands } from "@studio/ui";
import { useChartView, type ChartView } from "@/domain/chartview";
import { show, unitOf } from "@/domain/format";
import { ChartControls, LiveChart } from "@/domain/LiveChart";
import { useLive } from "@/live";
import { CHARTS, toggleChart, useChoice, type ChartKind } from "./choice";
import styles from "./flight.module.css";

/** The live charts, over the same time and with the same pointer, and the choice of them. */
export function Charts() {
  const chosen = useChoice((s) => s.charts);
  const view = useChartView(useChoice.getState().window);
  useEffect(() => view.store.subscribe(({ window }) => useChoice.setState({ window })), [view]);
  const charts = CHARTS.filter((c) => chosen.includes(c.id));
  useCommands(
    CHARTS.map(({ id, title }) => ({
      id: `flight.chart.${id}`, section: "Charts", title: `${chosen.includes(id) ? "Hide" : "Show"} ${title.toLowerCase()}`, run: () => toggleChart(id),
    })),
  );
  return (
    <section className={styles.charts} aria-label="Charts">
      <header className={styles.chartBar}>
        <Menu
          items={CHARTS.map(({ id, title }) => {
            const checked = chosen.includes(id);
            return { label: title, checked, disabled: checked && charts.length === 1, onSelect: () => toggleChart(id) };
          })}
          trigger={<Button size="sm" icon={ChartIcon}>Choose charts</Button>}
        />
        <ChartControls view={view} />
      </header>
      <div className={styles.chartList} style={{ gridTemplateRows: charts.map((c) => `minmax(${c.height}px, ${c.share}fr)`).join(" ") }}>
        {charts.map((chart, i) => (
          <OneChart key={chart.id} chart={chart} view={view} first={i === 0} />
        ))}
      </div>
    </section>
  );
}

function OneChart({ chart: { id, title, lines, table, least }, view, first }: { chart: ChartKind; view: ChartView; first: boolean }) {
  const limit = useLive((s) => s.servos.mount.limit);
  const limits = useMemo((): Limit[] | undefined => {
    if (id !== "nozzle" || limit === null) return undefined;
    return [{ y: limit, label: `Limit ${show(limit, "angle")}`, side: "left", unit: unitOf("nozzle") }, { y: -limit, label: "", unit: unitOf("nozzle") }];
  }, [id, limit]);
  return <LiveChart title={title} lines={lines} table={table} view={view} least={least} limits={limits} phaseNames={first} height="fill" />;
}
