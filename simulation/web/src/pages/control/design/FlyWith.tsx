import { navigate } from "../../../app/router";
import { useVehicle } from "../../../state/vehicle";
import { Button, FlyIcon, tip, useCommands } from "../../../ui";
import { setMission, useSetup as useFlight } from "../../fly/page";
import { canSteer } from "../data";
import type { Design } from "../page";

/** Goes to the Fly page with this controller in place of the one there. Weather, launch and all else stay as they are. */
export function FlyWith({ design }: { design: Design }) {
  const flight = useFlight();
  const invalid = useVehicle((s) => s.errors.length > 0);
  const reason = invalid ? "The design is not valid" : !canSteer(design) ? "Choose the training that the policy comes from" : null;
  const ready = flight !== null && reason === null;
  const fly = () => {
    setMission(flight!, { ...flight!.mission, controller: design.controller, estimator: design.estimator });
    navigate("fly");
  };
  useCommands([{ id: "control.fly", section: "Control", title: "Fly with this controller", icon: FlyIcon, keys: "mod+enter", disabled: !ready, run: fly }]);
  return (
    <span {...tip(reason ?? "Take this controller to the Fly page", { keys: reason ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={FlyIcon} disabled={!ready} onClick={fly}>
        Fly
      </Button>
    </span>
  );
}
