import { useVehicleParameters } from "../../../domain/parameters";
import { Button, Checkbox, ResetIcon, tip } from "../../../ui";
import { Block } from "../../../form/Block";
import styles from "../calibrate.module.css";
import { obstacleTo, offered, proposed, spreadText, usable, type Situation, type Unknown, type UnknownGroup } from "../unknowns";

interface UnknownsPartProps {
  situation: Situation;
  /** As a calibration asks for them; null for what is proposed. */
  chosen: readonly string[] | null;
  onChange: (chosen: string[] | null) => void;
}

/** What may differ from the vehicle file. What the log is likely to tell is ticked and comes first. */
export function UnknownsPart({ situation, chosen, onChange }: UnknownsPartProps) {
  const parameters = useVehicleParameters();
  const proposal = proposed(situation);
  const asked = usable(chosen ?? proposal, situation);
  const groups = offered(situation);
  const isOn = (u: Unknown) => u.asks.every((name) => asked.includes(name));
  const isProposed = (u: Unknown) => u.asks.every((name) => proposal.includes(name));
  const toggle = (u: Unknown, on: boolean) => onChange(usable(on ? [...asked, ...u.asks] : asked.filter((name) => !u.asks.includes(name)), situation));
  const row = (u: Unknown, obstacle: string | null) => {
    const spread = parameters?.find((p) => p.name === u.parameter);
    return (
      <div key={u.parameter} className={styles.unknown} {...tip(obstacle ?? u.about)}>
        <Checkbox label={u.label} checked={isOn(u)} disabled={obstacle !== null} onChange={(on) => toggle(u, on)} />
        <span className="num">{spread && spreadText(spread)}</span>
      </div>
    );
  };
  const first = groups.flatMap((g) => g.unknowns).filter(isProposed);
  const rest = groups.map((g): UnknownGroup => ({ ...g, unknowns: g.unknowns.filter((u) => !isProposed(u)) })).filter((g) => g.unknowns.length > 0);
  const more = rest.flatMap((g) => g.unknowns).filter(isOn).length;
  return (
    <div className={styles.unknowns}>
      <div className={styles.unknownHead}>
        <span>May differ in this flight</span>
        <span>Usually off by</span>
      </div>
      {first.map((u) => row(u, null))}
      <Block title="More" quiet meta={more > 0 ? `${more} ticked` : undefined} defaultOpen={more > 0}>
        {rest.map((group) => {
          const obstacle = obstacleTo(group.id, situation);
          return (
            <fieldset key={group.id}>
              <legend className="section">{group.title}</legend>
              {obstacle && <p className={styles.hint}>{obstacle}.</p>}
              {!obstacle && group.unknowns.map((u) => row(u, null))}
            </fieldset>
          );
        })}
      </Block>
      <p className={styles.hint}>Ask for few. What is not ticked is taken from the vehicle file, and the more there is to find, the less a single flight says about each.</p>
      {chosen !== null && (
        <Button size="sm" variant="quiet" icon={ResetIcon} onClick={() => onChange(null)}>
          Back to what is proposed
        </Button>
      )}
    </div>
  );
}
