import { navigate } from "../../../app/router";
import { sentence } from "../../../lib/format";
import { Button, EmptyState, ErrorIcon } from "../../../ui";

/** In place of everything that needs the policy on the flight computer. `obstacle`: why it cannot run there. */
export const Refused = ({ obstacle }: { obstacle: string }) => (
  <EmptyState icon={ErrorIcon} title="The flight computer cannot run this policy" actions={<Button onClick={() => navigate("train")}>Train another one</Button>}>
    {sentence(obstacle)}.
  </EmptyState>
);
