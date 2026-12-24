import { formatNumber } from "../../../lib/format";
import { useSetup } from "../../fly/page";
import type { Board } from "../board";
import { useFirmware } from "../data";
import styles from "../deploy.module.css";

/** The PID needs no export. What can change are its gains. */
export function OwnCode({ board: { controller } }: { board: Board }) {
  const { data: firmware } = useFirmware();
  const flown = useSetup()?.mission.controller;
  const gains = [controller.kp, controller.ki, controller.kd].map((gain) => formatNumber(gain, 3)).join(", ");
  return (
    <div className={styles.own}>
      <h3>Nothing to export</h3>
      <p>
        The PID is part of the firmware, in <code>src/control/pid_controller.cpp</code>. Here it flies with the gains <span className="num">{gains}</span>, {flown && "kp" in flown ? "as set on the Fly page" : "those of the firmware"}.
      </p>
      <p>
        On the board it starts with <code>kDefaultKp</code>, <code>kDefaultKi</code> and <code>kDefaultKd</code> of <code>pid_controller.h</code>. The ground station can send others, for each axis, with the command <code>CMD_PID_SET</code>.
      </p>
      {firmware?.source && (
        <p className="dim">
          The code that flies here is that in <span className="num">{firmware.source}</span>, as it is now.
        </p>
      )}
    </div>
  );
}
