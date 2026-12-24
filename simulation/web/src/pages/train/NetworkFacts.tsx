import type { PolicyNetSpec } from "../../api/specs";
import type { TrainingCheck } from "../../api/types";
import { formatNumber, sentence } from "../../lib/format";
import { Notice, Readout, ReadoutRow, tip } from "../../ui";
import styles from "./train.module.css";
import { ACTIONS, FEATURES, inputsByFeature, sizeProblem } from "./network";

interface NetworkFactsProps {
  check: Pick<TrainingCheck, "inputs" | "sizes" | "weights" | "cost" | "period" | "obstacle">;
  network: PolicyNetSpec;
}

/** What goes into a policy and comes out, how large it is, and what it takes of the flight computer. */
export function NetworkFacts({ check: { inputs, sizes, weights, cost, period, obstacle }, network }: NetworkFactsProps) {
  const big = sizeProblem(cost);
  return (
    <div className={styles.network}>
      <div className={styles.flow}>
        <ul className={styles.features}>
          {inputsByFeature(inputs).map(({ feature, count }) => (
            <li key={feature} data-missing={FEATURES[feature]?.missing || undefined} {...tip(FEATURES[feature]?.about)}>
              {FEATURES[feature]?.name ?? feature} <span className="num dim">{count}</span>
            </li>
          ))}
          {network.history > 1 && <li className={styles.history}>{network.history} control steps back</li>}
        </ul>
        <Layers sizes={sizes} network={network} />
        <p className={styles.output}>{ACTIONS[network.action].short}</p>
      </div>
      <ReadoutRow className={styles.costs}>
        <Readout size="sm" label="Weights" value={weights.toLocaleString("en-US")} />
        <Readout size="sm" label="Flash" value={formatNumber(cost.flash / 1000, 3)} unit="kB" hint="Program memory of the flight computer, which has 8 MB of it" />
        <Readout size="sm" label="Memory" value={formatNumber(cost.ram / 1000, 3)} unit="kB" hint="Of 1 MB. The constants are copied to fast memory" status={big?.memory ? "warn" : undefined} />
        <Readout size="sm" label="Time" value={formatNumber(cost.time * 1e6, 3)} unit="µs" hint={`For one command. Estimated: ${cost.rule}`} status={big?.time ? "warn" : undefined} />
        <Readout size="sm" label="Load" value={formatNumber(100 * cost.load, 2)} unit="%" hint={`Share of the processor's time, with one command every ${formatNumber(1000 * period, 3)} ms`} />
      </ReadoutRow>
      {obstacle && <Notice tone="warn">Not for the flight computer: {sentence(obstacle)}</Notice>}
      {big && <Notice tone="warn">{big.text}</Notice>}
    </div>
  );
}

const HEIGHT = 58;
const BAR = 7;

/** The layers as bars, as high as they are wide on a logarithmic scale. */
function Layers({ sizes, network }: { sizes: readonly number[]; network: PolicyNetSpec }) {
  const step = 100 / Math.max(1, sizes.length - 1);
  const half = (n: number) => Math.min(HEIGHT / 2, 5 + 3.1 * Math.log2(n));
  const x = (i: number) => i * step;
  return (
    <figure className={styles.layers}>
      <svg viewBox={`-6 ${-HEIGHT / 2} 112 ${HEIGHT}`} preserveAspectRatio="none" aria-hidden>
        {sizes.slice(1).map((n, i) => (
          <path key={i} d={`M${x(i)} ${-half(sizes[i]!)}L${x(i + 1)} ${-half(n)}V${half(n)}L${x(i)} ${half(sizes[i]!)}Z`} className={styles.weights} />
        ))}
        {sizes.map((n, i) => (
          <rect key={i} x={x(i) - BAR / 4} y={-half(n)} width={BAR / 2} height={2 * half(n)} className={styles.layer} />
        ))}
      </svg>
      <figcaption>
        {sizes.map((n, i) => (
          <span key={i} className="num">
            {n}
          </span>
        ))}
      </figcaption>
      <p className="dim">{network.type === "gru" ? "recurrent, GRU" : network.type === "linear" ? "linear, no hidden layer" : network.activation}</p>
    </figure>
  );
}
