# Ember ground station, the web application

React 19, TypeScript, Vite. It looks and behaves like Ember Studio because it is made of the same pieces: `@studio/...`
is `simulation/web/src`, whose controls, charts, 3D views and styles are imported, never copied. Read
`simulation/web/README.md` first; what it says about design, controls and code holds here too. What the application has to
do is in `../docs/design.md`, and what crosses the wire in `src/api/types.ts`.

## Commands

```bash
npm install
npm run dev          # http://127.0.0.1:5183, /api goes to a running ground station (port 8100)
npm test             # vitest
npm run typecheck
npm run build        # type check, then write ../src/ember_gs/static, which is committed
```

`EMBER_GS_SERVER=http://127.0.0.1:8123 npm run dev` uses a server on another port. Studio's own `node_modules` are not
needed: its files find react, three, uplot and zustand here (`paths` in `tsconfig.json`, `dedupe` in `vite.config.ts`).

Several people in the same checkout add `--bypass-lock` and an address of their own: `npm run dev -- --port 5201
--bypass-lock`, and `npm run build -- --outDir /tmp/my-build --bypass-lock` to check a build without touching the
committed one.

## Layout

| Folder | Contents |
| --- | --- |
| `src/app` | Shell: navigation, top bar with DISARM, connection menu, simulated board, alerts, command palette, routing |
| `src/pages` | One folder per page, and `registry.ts`, which lists them |
| `src/assistant` | The drawer of the assistant |
| `src/domain` | What several pages need: instruments, charts, exact fields, phases, units |
| `src/live` | The live feed, its stores and hooks, commands |
| `src/api` | The contract, and a client for it |
| `src/test` | States and rows for tests |

Imports go down this list or sideways. The exceptions are `app/router.ts` and `app/NothingConnected.tsx`, which every page may use.

## Adding a page

1. Create `src/pages/servos/index.tsx` with a default export:

   ```tsx
   import { Page, Panel } from "@studio/ui";
   import { NothingConnected, useConnected } from "@/app/NothingConnected";
   import { CommandButton } from "@/live";

   export default function ServosPage() {
     if (!useConnected()) return <NothingConnected />;
     return (
       <Page title="Servos" actions={<CommandButton name="center">Center the nozzle</CommandButton>}>
         <Panel title="Nozzle">...</Panel>
       </Page>
     );
   }
   ```

2. Add one line to `src/pages/registry.ts` and the name to `PageId` in `src/app/router.ts`.

The page gets what follows its name in the address from `useRoute().args`, keeps small choices with `useQueryParam("tab", "a")`
and links with `href("flights", [id])`. An error in it stays in it. Styles go into a CSS module in its folder. Shortcuts and entries
of the command palette come with `useCommands([{ id: "servos.center", section: "Servos", title: "Center the nozzle", run }])` from
`@studio/ui`; `mod+k`, `mod+i`, `mod+.` and, with `ChartControls`, `h` are taken.

## Live data (`src/live`)

The station sends the whole state once and then the top-level keys that changed, and rows of two tables. Components never see a
message; they read, and render only when what they read has changed.

| Hook | Example |
| --- | --- |
| `useBoard`, `useLink`, `useSim`, `useLive` | `const phase = useBoard((b) => b.phase)`. Null until the station has spoken. Select as little as you need; new objects with the same content are no change |
| `useNewest` | `useNewest("fast", (row) => row.altitude, 20)`: the newest row, at most 10 times a second unless told otherwise |
| `useTableVersion`, `tables` | For work on whole columns: `useMemo(() => f(tables.fast.column("t")!), [useTableVersion("fast", 2)])` |
| `useEvents`, `useFrames(on)` | The last 2000 events; the last 5000 raw frames, which are sent only while somebody looks |
| `useStateChanges` | `useStateChanges((now, before) => ...)`: react to a change without rendering |
| `useStaleness` | `{ state, age, stale, gone }`. `state` is "off" (the program does not run), "closed", "waiting", "live", "stale" or "lost" |
| `useCommand` | `const { run, busy, refusal, result } = useCommand("zero")`. `refusal` is what `state.can` says |
| `run` | `await run("servo_hold", { servo: "j6", angle })` outside a component. Never throws: `{ ok, message }` |
| `jog(x, y)` | While something is dragged, 25 times a second and always the last value. End the drag with the command `jog` |
| `useAssistantView` | `useAssistantView((s) => s.items)` |

Other requests are in `api` (`src/api/client.ts`): `await api.flights.list()`, `errorMessage(error)`.

**An old value never looks like a live one.** The root element has `data-stale="live"`, `"stale"` (nothing for a second) or
`"gone"`. Text from the board has the class `live`: it dims and then becomes a dash. Pictures have `live-picture`. `Value`,
`Lamp`, `Level`, `NozzlePad`, `RocketView` and `LiveChart` do this by themselves. Recorded data inside a page goes into an element
with `data-recorded`, and `Value` and `Lamp` have `still` for it.

## Shared pieces

| Piece | Example |
| --- | --- |
| `CommandButton` | `<CommandButton name="zero" explain>Set zero here</CommandButton>`. Disabled with the reason as a tooltip; `explain` (or `"beside"`) also writes it, and the outcome, next to the button in a place that is kept free. `unless` is a reason of your own. Takes the props of `Button` |
| `ArmButton` | `<ArmButton />`: shows what is not ready and what is overridden, asks for the word, arms |
| `OverrideButton` | `<OverrideButton id title on />`: overrides one preflight check, or takes that back |
| `ConfirmWord` | `{asking && <ConfirmWord title="Try the parachute" word="DEPLOY" action="Release" pointless={refusal} onConfirm={(confirm) => run({ confirm })} onClose={close}>What will happen</ConfirmWord>}` |
| `StepField` | `<StepField label="Nozzle servo x" value={v} onChange={hold} min={45} max={135} steps={[5, 1, 0.1]} positions={[{ label: "Center", value: 93.4 }]} scale actual={now} disabled={refusal} />`. Typed values count with Enter; keys: arrows, Shift coarse, Alt fine. `steps` may be two, `integer` takes whole numbers only, `remark` is said below while there is nothing else to say, `bare` leaves out the buttons |
| `Value`, `Reading` | `<Reading label="Altitude" value={altitude} of="altitude" size="xl" />`: right digits, unit and a fixed width. `xl` is for two meters away |
| `Lamp`, `Lamps` | `<Lamps><Lamp title="Memory card" word="Ready" tone="ok" href={href("flights")} /></Lamps>` |
| `Level` | `<Level lean={lean} size={260} reading />`: where the nose leans, rings at 5°, 15°, 45°. `onLean` makes it a control |
| `NozzlePad` | `<NozzlePad command={gimbal} lean={lean} real={sim?.nozzle} limit={mount.limit} round={mount.kind === "polar"} reading onDrag={jog} onDrop={(x, y) => void run("jog", { x, y })} disabled={refusal} />`. Of a polar mount also `plane`, where it is turned to, and `range`, what it reaches; `reading="legend"` leaves out the numbers |
| `RocketView` | `<RocketView source="live" />` or `source={{ flight, playback }}`. `mode` is "attitude", "height" or "auto", which climbs only in flight. Fills its container |
| `LiveChart`, `ChartControls` | `const view = useChartView(30)`, then `<ChartControls view={view} />` and `<LiveChart title="Attitude" lines={LINES} view={view} height="fill" least={{ angle: [-5, 10] }} />`. `lines` are `{ column, label, of }`, outside the component. `table="slow"` for the battery |
| `FlightChart` | `<FlightChart title="Altitude" lines={LINES} flight={flightColumns(await api.flights.data(id))} phases={info.phases} sync={sync} playback={playback} />` |
| `useFlightRow` | `useFlightRow(flight, playback, (at) => at("altitude"))`: the row at the time of the playback |
| `Timeline` | `<Timeline phases={board.phases} now={board.t} />`; for a recording `onPick={(t) => playback.seek(t)}` and no `now` |
| `phases.ts` | `PHASES[phase].word`, `.tone`, `.about`; `phaseOf(row.phase)`; `isHot(phase)`, `inFlight(phase)`; `toneColor(tone)` |
| `format.ts` | `show(12, "altitude")` is "12.0 m", `digits` leaves out the unit; `clockTime`, `lasted`, `sinceLaunch`, `fileSize`. A new quantity is one line in `QUANTITIES` |

## Visual rules

Those of Studio, and:

- What matters in the field is read from two meters: `size="xl"` or `"lg"`. At most one page area has more than one such number in a row.
- A state is a word. Its color only helps to find it: amber asks for attention, red is a fault or danger, green is good.
- Nothing moves while values change. Numbers have a fixed width, and what may appear has its place kept free.
- Violet (`--series-5`) means that it is not a real rocket: the band over simulated and replayed data, the real nozzle of the simulated board.
- Orange is the burning motor, the nozzle, and the one primary button of a page.
- A control that cannot be used says why. What the board refuses, the server knows: use `refusal`, never a rule of your own.
- DISARM is in the top bar at the right end, over dialogs too. Do not put anything there, and do not build a second one.
- Pages work from 1280 px and stay usable at 1024. The top bar, the bands and the alerts take up to 210 px of the height.

## Units and signs

Angles in degrees, everything else in the units of `QUANTITIES`; the tables hold them as they are shown. Body z runs from the
tail to the nose. `gimbal` [x, y] puts the end of the nozzle at [x, −y] in body axes; `lean` [x, y] is where the nose leans to.
Pictures look down from the nose, with +X right and +Y up. `thrustOf` in `src/domain/pose.ts` turns `gimbal` into what the 3D
scene wants. All of this has tests; do not write another conversion.

## Tests

Next to the file they test. `render`, `type`, `press` and `click` come from `@studio/test/render`.

```tsx
showState(aState({ board: { phase: "ARMED", armed: true }, can: { zero: "Not now" } })); // src/test/state.ts
startSession();
sendRows("fast", [{ t: 0, altitude: 1 }, null, { t: 0.04, altitude: 2 }]); // src/test/rows.ts, null is a gap
const { text } = await render(<ServosPage />);
```

`import "@/test/browser"` adds what jsdom lacks for dialogs, lists and dragging; `drawNothing` from `@studio/test/canvas` what it lacks for charts.
