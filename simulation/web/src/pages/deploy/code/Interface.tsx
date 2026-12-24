import type { PolicyExport } from "../../../api/types";
import { differenceText, worstDifference } from "../../../domain/exports";
import { formatNumber, sentence } from "../../../lib/format";
import { FileIcon, Notice } from "../../../ui";
import styles from "../deploy.module.css";

/** Signals of the exported function: widths and meanings, from ember_sim/deploy/graph.py. */
const SIGNALS: Record<string, [width: string, about: string]> = {
  time: ["1", "since the ignition command, s"], quat: ["4", "attitude, body to world, scalar last"], omega: ["3", "turning rate about the axes of the body, rad/s"], accel: ["3", "specific force along the axes of the body, m/s²"],
  altitude: ["1", "of the centre of mass above the ground, m"], velocity: ["3", "east, north and up, m/s"], position: ["3", "east, north and up of the pad, m"], launch_quat: ["4", "attitude at the launch, scalar last"],
};

/** A file that nobody can read: what it is, and how another program calls it. */
export function Interface({ exported: { files, report } }: { exported: PolicyExport }) {
  const [file] = files;
  const { name, base64 = "" } = file!;
  const { period = 1 / report.rate, inputs = [], initial_memory: memory = [] } = report.interface ?? {};
  const worst = worstDifference(report);
  const about = (input: string) => (input === "memory" ? [String(memory.length), "what the last call has returned"] : (SIGNALS[input] ?? ["", ""]));
  return (
    <div className={styles.interface}>
      <div className={styles.fileFact}>
        <FileIcon size={20} />
        <div>
          <h3 className="num">{name}</h3>
          <p className="dim">
            {formatNumber((base64.length * 3) / 4000, 3)} kB{worst !== null && <>, its nozzle angles differ by {differenceText(worst)} from those of the network</>}
          </p>
        </div>
      </div>
      <p>
        One function, the whole controller. Call it every <span className="num">{formatNumber(1000 * period, 3)} ms</span> with one row per rocket, and give it back the memory it returns.
      </p>
      <table>
        <caption>Goes in</caption>
        <tbody>
          {inputs.map((input) => {
            const [width, meaning] = about(input);
            return <Signal key={input} signal={input} width={width!} about={meaning!} />;
          })}
        </tbody>
      </table>
      <table>
        <caption>Comes out</caption>
        <tbody>
          <Signal signal="command" width="2" about="nozzle angles towards x and y of the body, rad" />
          <Signal signal={report.target === "onnx" ? "memory_out" : "memory"} width={String(memory.length)} about="for the next call" />
        </tbody>
      </table>
      <p className="dim">
        The memory starts as {memory.every((v) => v === 0) ? "zeros" : <span className="num">{memory.map((v) => formatNumber(v, 3)).join(", ")}</span>}. All of this is in the file as well, {report.target === "onnx" ? <>in its metadata under <code>ember</code></> : <>as its extra file <code>ember.json</code></>}. The flight computer takes C++, not this.
      </p>
      {report.notes.map((note) => (
        <Notice key={note} tone="warn">
          {sentence(note)}
        </Notice>
      ))}
    </div>
  );
}

const Signal = ({ signal, width, about }: { signal: string; width: string; about: string }) => (
  <tr>
    <th scope="row" className="num">{signal}</th>
    <td className="num">{width}</td>
    <td>{about}</td>
  </tr>
);
