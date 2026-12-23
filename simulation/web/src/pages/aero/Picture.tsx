import { formatNumber } from "../../lib/format";
import { Checkbox, Segmented, Section, Slider } from "../../ui";
import styles from "./aero.module.css";
import { FLOW_QUANTITIES, type Flow } from "./flow";
import { setLook, usePage } from "./page";
import { shownSlices, type ShownSet } from "./slices";

/** What the 3D view shows of a solution. */
export function Picture({ flow }: { flow: Flow }) {
  const { look } = usePage();
  const { quantities, quantity, sets } = shownSlices(flow.slices, look);
  const drawsLines = flow.slices.some((s) => s.fields.velocity?.size === 3);
  return (
    <Section title="Picture" className={styles.part}>
      <div className={styles.picture}>
        {quantity && quantities.length > 1 && (
          <Segmented size="sm" label="Colour of the slices" options={quantities.map((q) => ({ value: q, label: FLOW_QUANTITIES[q].label }))} value={quantity} onChange={(q) => setLook({ quantity: q })} />
        )}
        {sets.map((set) => (
          <Plane key={set.id} set={set} alone={sets.filter((s) => s.across === set.across).length === 1} />
        ))}
        {drawsLines && <Checkbox label="Streamlines" checked={look.streamlines} onChange={(streamlines) => setLook({ streamlines })} />}
        <Checkbox label="Forces, CG and CP" checked={look.forces} onChange={(forces) => setLook({ forces })} />
      </div>
    </Section>
  );
}

/** Switches a set of slices on, and moves through it when it has several. */
function Plane({ set, alone }: { set: ShownSet; alone: boolean }) {
  const { look } = usePage();
  const last = set.slices.length - 1;
  const name = !alone ? set.slices[0]!.name : set.across ? (last > 0 ? "Slices across the body" : "Slice across the body") : "Slice along the body";
  const text = `${formatNumber(set.positions[set.index]! * 1000, 3)} mm`;
  return (
    <div className={styles.plane}>
      <Checkbox label={name} checked={set.on} onChange={(on) => setLook({ planes: { ...look.planes, [set.id]: on } })} />
      {last > 0 && (
        <div className={styles.slide}>
          <Slider
            label={`Position of ${name.toLowerCase()}`} min={0} max={last} step={1} value={set.index}
            valueText={set.across ? `${text} from the tail` : text}
            onChange={(i) => setLook({ position: { ...look.position, [set.id]: i / last }, planes: { ...look.planes, [set.id]: true } })}
          />
          <span className="num">{text}</span>
        </div>
      )}
    </div>
  );
}
