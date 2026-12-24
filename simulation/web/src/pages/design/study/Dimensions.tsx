import type { VehicleSpec } from "../../../api/specs";
import type { FieldError, JsonSchema } from "../../../api/types";
import { formatQuantity, sentence } from "../../../lib/format";
import { Button, Checkbox, EmptyState, NumberField, ResetIcon } from "../../../ui";
import { iconOf } from "../kinds";
import { componentAt, nameOf } from "../places";
import { changeStudy, useStudies, useStudySetup } from "./settings";
import styles from "./study.module.css";
import { boundsProblem, dimensionsOf, groupsOf, pathOf, proposedBounds, toKeep, type Chosen, type Dimension } from "./variables";

interface DimensionsProps {
  spec: VehicleSpec;
  schema: JsonSchema;
  /** In the component tree. */
  selected: string;
}

/** What a study may change: dimensions of the selected component, and of all others where something is ticked. */
export function Dimensions({ spec, schema, selected }: DimensionsProps) {
  const setup = useStudySetup(spec, schema);
  const refused = useStudies((s) => s.refused);
  if (!setup) return <EmptyState title="Loading" />;
  const { chosen, settings } = setup;
  const put = (next: readonly Chosen[]) => changeStudy({ choices: next.map((c) => toKeep(spec, c)) });
  const choose = (dimension: Dimension, on: boolean) => {
    const others = chosen.filter((c) => pathOf(c.dimension) !== pathOf(dimension));
    const [low, high] = proposedBounds(spec, dimension);
    put(on ? [...others, { dimension, low, high }] : others);
  };
  const bound = (dimension: Dimension, changes: Partial<Pick<Chosen, "low" | "high">>) => put(chosen.map((c) => (pathOf(c.dimension) === pathOf(dimension) ? { ...c, ...changes } : c)));
  const groups = groupsOf(spec, schema, chosen, selected);
  return (
    <div className={styles.setup}>
      <section>
        <h2>Search better dimensions</h2>
        <p className={styles.hint}>
          Many versions of {spec.name} are built and flown, each with other dimensions, and the one that does best within the limits wins. The rocket itself does not change.
        </p>
      </section>
      {groups.length > 0 && (
        <table className={styles.dimensions}>
          <thead>
            <tr>
              <th scope="col" className="section">What may change</th>
              <th scope="col">Now</th>
              <th scope="col">From</th>
              <th scope="col">To</th>
            </tr>
          </thead>
          {groups.map(({ component, dimensions }) => (
            <tbody key={component}>
              <tr>
                <Owner spec={spec} path={component} />
              </tr>
              {dimensions.map((dimension) => (
                <Row key={pathOf(dimension)} dimension={dimension} chosen={chosen.find((c) => pathOf(c.dimension) === pathOf(dimension)) ?? null} errors={refused} onChoose={choose} onBound={bound} />
              ))}
            </tbody>
          ))}
        </table>
      )}
      <p className={styles.hint}>{moreText(spec, schema, selected, groups.length > 0)}</p>
      {settings.choices !== null && (
        <Button size="sm" variant="quiet" icon={ResetIcon} className={styles.reset} onClick={() => changeStudy({ choices: null })}>
          Back to what is proposed
        </Button>
      )}
    </div>
  );
}

function Owner({ spec, path }: { spec: VehicleSpec; path: string }) {
  const component = componentAt(spec, path)!;
  const Shape = iconOf(component);
  return (
    <th scope="rowgroup" colSpan={4} className={styles.owner}>
      <Shape size={14} />
      {component.name}
    </th>
  );
}

interface RowProps {
  dimension: Dimension;
  /** With its bounds; null while it is not ticked. */
  chosen: Chosen | null;
  errors: readonly FieldError[];
  onChoose: (dimension: Dimension, on: boolean) => void;
  onBound: (dimension: Dimension, changes: Partial<Pick<Chosen, "low" | "high">>) => void;
}

function Row({ dimension, chosen, errors, onChoose, onBound }: RowProps) {
  const { label, value, meta, range } = dimension;
  const invalid = chosen !== null && (boundsProblem(chosen) !== null || errors.some((e) => e.message.includes(pathOf(dimension))));
  return (
    <tr>
      <th scope="row">
        <Checkbox label={sentence(label)} checked={chosen !== null} onChange={(on) => onChoose(dimension, on)} />
      </th>
      <td className="num">{formatQuantity(value, meta)}</td>
      {(["low", "high"] as const).map((side) => (
        <td key={side}>
          {chosen && (
            <NumberField
              size="sm" aria-label={`${sentence(label)}, ${side === "low" ? "from" : "to"}`} value={chosen[side]} meta={meta} {...range} digits={4} invalid={invalid}
              onChange={(next) => next !== null && onBound(dimension, { [side]: next })}
            />
          )}
        </td>
      ))}
    </tr>
  );
}

/** Where to find the dimensions of everything else. */
function moreText(spec: VehicleSpec, schema: JsonSchema, selected: string, some: boolean): string {
  const nothing = componentAt(spec, selected) !== null && dimensionsOf(spec, schema, selected).length === 0;
  return `${nothing ? `Nothing about ${nameOf(spec, selected)} is worth a search. ` : ""}Select a component in the list or in the drawing to vary its dimensions${some ? ", too" : ""}.`;
}
