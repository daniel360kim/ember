import { useMemo, type ReactNode } from "react";
import type { VehicleSpec } from "../../api/specs";
import type { RunInfo, Schemas } from "../../api/types";
import { href, navigate, useQueryParam, useRoute } from "../../app/router";
import { NoVehicle } from "../../domain/NoVehicle";
import { RunGate } from "../../domain/RunGate";
import { evaluationsOf, savedPolicies, trainingOf, type Checkpoint } from "../../domain/training";
import { sentence } from "../../lib/format";
import { useSchemas } from "../../state/catalog";
import { isActive, useMetrics, useRun } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { Button, EmptyState, ErrorIcon, GimbalIcon, IconButton, Page, SlidersIcon, SplitPane, TabPanel, Tabs, TrainIcon, useCommands, type Tab } from "../../ui";
import { hasPage } from "../registry";
import { BatchView, FlyMany } from "./batch/BatchView";
import { usePidBoard, usePolicyBoard, type Board } from "./board";
import { ChecksView, RunChecks } from "./checks/ChecksView";
import { CodeView, DownloadAll } from "./code/CodeView";
import { OwnCode } from "./code/OwnCode";
import { Refused } from "./code/Refused";
import { useFitness } from "./data";
import styles from "./deploy.module.css";
import { PidHead, PolicyHead } from "./Head";
import { usePage } from "./page";
import { PolicyPane } from "./PolicyPane";
import { RehearsalView, Rehearse } from "./rehearsal/RehearsalView";

/** Takes a trained policy to the flight computer, and shows what the code there does in the simulator. */
export default function DeployPage() {
  const [run] = useRoute().args;
  const vehicle = useVehicle((s) => s.draft);
  const { data: schemas, error } = useSchemas();
  if (!vehicle && !run) {
    return (
      <Page title="Deploy">
        <NoVehicle>This page takes a trained policy to the flight computer, and lets the code of the flight computer fly in the simulator.</NoVehicle>
      </Page>
    );
  }
  if (error) {
    return (
      <Page title="Deploy">
        <EmptyState icon={ErrorIcon} title="The settings could not be loaded">{error.message}</EmptyState>
      </Page>
    );
  }
  if (!schemas) return <Page title="Deploy">{null}</Page>;
  return run ? <PolicyDesk key={run} id={run} schemas={schemas} /> : <PidDesk vehicle={vehicle!} schemas={schemas} />;
}

interface FrameProps {
  /** The training on screen, null for the PID. */
  run: string | null;
  /** The rocket. */
  detail?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
}

/** The page around its content: what can steer at the left, and one thing to do at the top. */
function Frame({ run, detail, action, children }: FrameProps) {
  const paneShown = usePage((s) => s.paneShown);
  const narrow = innerWidth < 1180;
  const shown = paneShown ?? !(narrow && run !== null);
  const label = shown ? "Hide the policies" : "Show the policies";
  const toggle = () => usePage.setState({ paneShown: !shown });
  useCommands([{ id: "deploy.policies", section: "Deploy", title: label, icon: SlidersIcon, run: toggle }]);
  return (
    <Page
      title="Deploy"
      detail={detail}
      actions={
        <>
          <IconButton icon={SlidersIcon} label={label} active={shown} onClick={toggle} />
          {action}
        </>
      }
    >
      <SplitPane id="deploy.policies" size={narrow ? 268 : 292} min={240} max={480} collapsed={!shown}>
        {[
          <PolicyPane key="pane" run={run} />,
          <div key="main" className={styles.main}>
            {children}
          </div>,
        ]}
      </SplitPane>
    </Page>
  );
}

// --- what is on board ----------------------------------------------------------------------------------

/** The PID that the firmware has anyway, in the open vehicle. */
function PidDesk({ vehicle, schemas }: { vehicle: VehicleSpec; schemas: Schemas }) {
  const board = usePidBoard(schemas);
  const invalid = useVehicle((s) => s.errors.length > 0);
  if (board) return <Desk board={board} schemas={schemas} head={<PidHead board={board} />} />;
  return (
    <Frame run={null} detail={vehicle.name}>
      {invalid ? (
        <EmptyState icon={ErrorIcon} title="The design is not valid">
          <a href={href("design")}>Correct it first</a>
        </EmptyState>
      ) : (
        <EmptyState icon={GimbalIcon} title="Nothing steers the thrust" actions={hasPage("design") && <Button onClick={() => navigate("design", [], { view: "steering" })}>Add a gimbal</Button>}>
          {vehicle.name} has no motor on a gimbal, so there is nothing its flight computer could move.
        </EmptyState>
      )}
    </Frame>
  );
}

/** A policy of a training run. */
function PolicyDesk({ id, schemas }: { id: string; schemas: Schemas }) {
  return (
    <RunGate id={id} kind="train" noun="training" back={<Button onClick={() => navigate("deploy")}>Back to the PID</Button>} frame={(message) => <Frame run={id}>{message}</Frame>}>
      {(info) => <SavedPolicy info={info} schemas={schemas} />}
    </RunGate>
  );
}

/** The one of its policies that is chosen in the address. */
function SavedPolicy({ info, schemas }: { info: RunInfo; schemas: Schemas }) {
  const { detail, error } = useRun(info.id);
  const training = useMemo(() => trainingOf(detail?.config), [detail === null]);
  const { table, loaded } = useMetrics(info.id);
  const policies = useMemo(() => savedPolicies(info, evaluationsOf(table)), [info, table]);
  const [wanted, choose] = useQueryParam<Checkpoint>("checkpoint", "best.pt");
  const checkpoint = policies[wanted] ? wanted : "best.pt";
  const board = usePolicyBoard(schemas, info, training, checkpoint, policies[checkpoint]);
  if (board) return <Desk board={board} schemas={schemas} head={<PolicyHead policy={board.policy!} policies={policies} onChoose={choose} />} />;
  const none = loaded && training !== null && !policies[checkpoint];
  return (
    <Frame run={info.id} detail={training?.vehicle.name}>
      <EmptyState icon={error ? ErrorIcon : none ? TrainIcon : undefined} title={error ? "This training cannot be shown" : none ? "There is no policy yet" : "Loading the training"}>
        {error ? sentence(error.message) : none && (isActive(info) ? `${info.name} saves the first one after its first evaluation.` : `${info.name} ended before it had saved one.`)}
      </EmptyState>
    </Frame>
  );
}

// --- and what is known about it ---------------------------------------------------------------------------

type View = "checks" | "code" | "flight" | "flights";

const TABS: Tab<View>[] = [{ id: "checks", label: "Checklist" }, { id: "code", label: "Code" }, { id: "flight", label: "One flight" }, { id: "flights", label: "Many flights" }];

function Desk({ board, schemas, head }: { board: Board; schemas: Schemas; head: ReactNode }) {
  const [wanted, show] = useQueryParam<View>("view", "checks");
  const { label, id: view } = TABS.find((tab) => tab.id === wanted) ?? TABS[0]!;
  const { policy, rocket } = board;
  const obstacle = useFitness(policy)?.obstacle;
  const props = { board, schemas };
  const contents: Record<View, [content: ReactNode, action?: ReactNode]> = {
    checks: [<ChecksView {...props} onShow={show} />, !obstacle && <RunChecks {...props} />],
    code: policy ? [<CodeView policy={policy} obstacle={obstacle} onRehearse={() => show("flight")} />, <DownloadAll policy={policy} />] : [<OwnCode board={board} />],
    flight: obstacle ? [<Refused obstacle={obstacle} />] : [<RehearsalView {...props} />, <Rehearse {...props} />],
    flights: obstacle ? [<Refused obstacle={obstacle} />] : [<BatchView {...props} />, <FlyMany {...props} />],
  };
  const [content, action] = contents[view];
  return (
    <Frame run={policy?.run.id ?? null} detail={rocket.spec.name} action={action}>
      {head}
      <Tabs className={styles.tabs} label="What is known about it" tabs={TABS} active={view} onChange={show} />
      <TabPanel className={styles.view} label={label}>
        {content}
      </TabPanel>
    </Frame>
  );
}
