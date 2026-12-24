# Ember Studio, the web application

React 19, TypeScript, Vite. three.js draws the 3D views, uPlot the charts, zustand holds shared
state. There is no CSS framework, no router package and no query library; the few dozen lines of
each that the Studio needs are in `src/app/router.ts` and `src/state/query.ts`. The API is described
in `../docs/studio-api.md`.

## Commands

```bash
npm install
npm run dev          # http://127.0.0.1:5173, /api goes to a running "ember studio" (port 8000)
npm run mock         # the same without a server: real schemas, invented vehicles and runs
npm test             # vitest
npm run typecheck
npm run build        # type check, then write ../src/ember_sim/studio/static, which is committed
npm run schemas      # after changing a spec in Python: record the schemas, regenerate src/api/specs.ts
```

`EMBER_SERVER=http://127.0.0.1:8123 npm run dev` uses a server on another port. `npm run schemas` needs
the Python environment of the simulator to be active.

Vite refuses to run the same command twice in one folder. Several people working in the same checkout add
`--bypass-lock` and keep out of each other's way: `npm run mock -- --port 5201 --bypass-lock`, and
`npm run build -- --outDir /tmp/my-build --bypass-lock` to check a build without touching the committed one.

`npm run mock` also serves `/gallery.html`, which shows every shared component. Look there before writing
a new one. API calls the mock does not know answer 501; add what a page needs to `routes` in `mock/server.ts`,
from a file of its own when it is more than a few lines.

## Layout

| Folder | Contents |
| --- | --- |
| `src/app` | Shell: navigation, vehicle picker, job tray, command palette, routing, error boundary |
| `src/pages` | One folder per page, and `registry.ts`, which lists them |
| `src/scene` | 3D views |
| `src/charts`, `src/playback` | Charts, and the clock they share with 3D views |
| `src/form` | `SchemaForm`, which edits any document that has a JSON Schema |
| `src/domain` | What the application knows about vehicles, runs and parameters, for several pages |
| `src/ui` | Controls and layout. They know nothing about rockets |
| `src/state` | Stores and hooks for server data |
| `src/api` | Client, live connection, binary decoder, types |
| `src/lib` | Formatting, units, colours and other helpers without React components |
| `mock`, `gallery` | Development only, never part of the build |

Imports go down this list or sideways. The one exception is `app/router.ts`, which everybody may use.

## Adding a page

1. Create `src/pages/fly/index.tsx` with a default export:

   ```tsx
   import { Button, Page, PlayIcon, SplitPane } from "../../ui";
   import styles from "./fly.module.css";

   export default function FlyPage() {
     return (
       <Page title="Fly" actions={<Button variant="primary" icon={PlayIcon}>Fly</Button>}>
         ...
       </Page>
     );
   }
   ```

2. Add one line to `src/pages/registry.ts`. Navigation, routing, the command palette and lazy loading
   follow from it. Pages elsewhere that link to it with `hasPage("fly")` start showing the link.

A page gets everything after its name in the address from `useRoute().args`, keeps small choices such as the
open tab in the address with `useQueryParam`, and moves on with `navigate("runs", [id])` or a plain link to
`href("runs", [id])`. The Runs page opens `#/fly/<run id>` for the kinds of run that `src/domain/run.tsx`
assigns to a page, so take a run id as the first argument and add the page to `SHOWS_RUNS` in the registry, for
finished jobs to lead there. While it is mounted, a page can offer actions with
shortcuts to the command palette:

```tsx
useCommands([{ id: "fly.start", section: "Fly", title: "Fly now", keys: "mod+enter", run: fly }]);
```

Keep page styles in a CSS module inside the folder. Something two pages need goes to `src/domain` or lower. There
are `NoVehicle` for a page without a vehicle, `SideView`, a drawing with CG, CP and gimbal pivot, also `against` another rocket, `RunProgress` for
a job at work, `JobHead` for its name, its state and what can be done with it, `RunGate` for a run that may be gone or of another kind,
`LogView` for what a job says, `RunList` for the earlier ones, `pace` for how long the next one will take, `Presets` for settings kept in files, `controllers`, which
knows the kinds of controllers and those that were saved, and `slots`, which lets things keep their colour while others come and
go. `useOverlay` keeps in the address which runs are laid over the one on screen, `changesBetween` and `changesText` put into words
what sets two missions or trainings apart, `weather` has the words for the air, and `NozzlePad` shows where a nozzle points.
`training` reads what a training was started with, its evaluations and its policies, `SavedPolicies` lets people choose one of them,
`network` has the words for what a policy sees, and `exports` those for the files it becomes. `stability` turns a loop analysis into
a verdict, and `margins` holds the margins it goes by.

## Visual rules

- Colours, sizes and spacing come from the custom properties in `src/styles/tokens.css`, shared with the
  ground station. Code that draws on a canvas uses the same values from `src/lib/theme.ts`.
- Cyan is for interaction: focus, selection, links. Ember orange is for combustion (thrust, plume) and for
  the one primary button of a page. Green, amber and red are states and always come with a word or an icon.
- Areas are separated by hairlines, not by boxes: put `Panel`s into a `SplitPane` or an element with the
  global class `panes`, which draws the line between its children.
- Every number a person reads is set in the mono face: class `num`, or `Readout`, `DataTable` with
  `numeric`, `NumberField`. Global classes: `section` (small capitals heading), `num`, `dim`, `truncate`.
- Say what to do in empty states, and what happened and why in errors. No exclamation marks, no emoji.
- Pages have to work from 1280 px and stay usable at 1024. Movement only explains a change;
  `prefers-reduced-motion` switches it off centrally.

## Components (`src/ui`)

| Component | Use |
| --- | --- |
| `Page`, `Panel`, `Section`, `SplitPane` | Page frame with header; titled area; collapsible group; two panes with a remembered divider, the first of which can be put away with `collapsed` |
| `Button`, `IconButton`, `Menu` | `variant`: default, primary, quiet, danger. An `IconButton` needs a `label`, which is also its tooltip |
| `Segmented`, `Select`, `Tabs` | One of two to four; one of many, with a filter in long lists; parts of a page |
| `Toggle`, `Checkbox`, `Slider` | A switch that acts at once; one item of a set; a value whose exact number does not matter |
| `TextField`, `TextArea`, `SearchField`, `Field` | Text; `Field` adds label, help and error around any control |
| `NumberField` | SI value in and out, shown in the display unit. Accepts other units ("1.6 in"), arrow keys, dragging. Out-of-range input is marked and not reported |
| `Dialog`, `confirm()`, `ask()` | Modal content, with the focus on the element marked `data-autofocus`; `await confirm({ title, message, action, danger })`; a question with several answers |
| `toast.success / info / warning / error` | Results that are not visible where the action was, also above a dialog. `toast.error("Could not save", error, document)` names the places of mistakes in the document |
| `Popover`, `tip()`, `Tooltip` | Floating panel; tooltips: `<span {...tip("Why")}>` |
| `Readout`, `ReadoutRow`, `StatusDot`, `Badge`, `Progress`, `Notice`, `EmptyState` | Numbers and states |
| `DataTable` | Sortable, selectable, tickable; draws only visible rows when long |
| `TreeList` | Hierarchy with keyboard navigation that keeps the selected node in view. Siblings can be dragged when `onMove` is given, `detachable` nodes onto others that `accepts` names |
| `FileDrop`, `KeyHint`, icons | Files by drop or dialog; shortcut display; `<DownloadIcon />` and others in `icons.tsx` |

## Units and coordinates

Everything stored, sent and passed between components is SI. Conversion happens in the last step, by unit
annotations (`UnitMeta`: `unit`, `display_unit`, `display_scale`) that come with schemas and channels:
`formatQuantity(value, meta)`, `NumberField meta`, `LineSeries.unit`. `parameterUnit()` gives them for
episode parameters and `figureOf()` for summary values.

The world is east, north, up in metres, and the scene uses it unchanged: `SceneView` tells three.js that z is
up. In body axes z runs from the tail to the nose. Quaternions are scalar-last and turn body into world. A
recorded position is that of the centre of mass, so `RocketModel` needs its station, `cg`. A positive gimbal
deflection tilts the thrust towards +x or +y and the nozzle the other way. In a wind tunnel, `tunnelAttitude`, the
air blows towards +x and a positive normal force points up. All of this is in `src/scene/frames.ts`, with tests; do
not write another conversion.

## Server data

- `useVehicle(selector)` is the vehicle every page works on: `draft`, `saved`, `dirty`, `errors`, `analysis`.
  Change it with `vehicle.edit(setIn(draft, path, value), path)`; edits with the same second argument in quick
  succession are undone together. Analysis and validation follow by themselves. `domain/vehicle.ts` has the
  versions of save, switch, create and delete that talk to the user. `useVehicleMesh()` follows the draft;
  `useSavedAnalysis()` is about the file on disk, to show what an edit changes. Analysis and mesh are asked for one
  version at a time, because the server finishes what it has begun and a CAD model keeps it busy for seconds.
- `useRuns(kind)`, `useRun(id)`, `useMetrics(id)`, `useRunLog(id)`, `useSnapshotList(id)` are live. Start a job
  with `api.runs.create(kind, config)` and go on with the returned id.
- `useFlight(run, n, channels)` loads a flight, `useSnapshot(run, iteration)` the crowd that was recorded after an iteration of a
  training. `useRunVehicle(spec)` gives shape and analysis of the vehicle that a run was made with, which may have changed since.
- `useSchemas`, `useChannels`, `useParameters`, `useMaterials`, `useMeta`, `useVehicles` are lists that rarely change.
- For anything else, `useQuery(key, load)` caches by key and shares requests; `invalidate(prefix)` refetches. When the
  key follows what somebody types, `useSettled(value, ms)` waits for a pause and `useLasting(query, owner)` keeps the
  last answer on screen until the next one is there.
- For answers that should follow while a slider is still moving, `useInStep(key, load, owner)` asks for one thing at a time,
  always the newest, and says with `stale` when the answer is about an earlier one; `useEnduring(stale, ms)` says when that has
  gone on for so long that it is worth a word. With a `patience` it also takes back a request that has been overtaken.
  `usePaced(value, ms)` lets a change through now and then and the last one always. The
  preview under the settings of the Fly page works with both: `api.preview(mission, signal)` returns the nominal flight, and
  an aborted request stops it on the server.
- `useGrowing(key, run, load)` loads a result again and again to which a run is still adding.

Failed calls throw an `ApiError`; validation failures are in `error.errors` by path, ready for `SchemaForm`.
Elsewhere, `placeName(document, path)` turns such a path into "Airframe: wall thickness", and `sentence(message)`
gives a message of the server a capital letter and its fields plain names.

## Forms (`src/form`)

```tsx
const { data: schemas } = useSchemas();
<SchemaForm schema={schemas.vehicle} model="FinSet" at="stages.0.parts.2" value={part} errors={errors} onChange={...} />
```

The schema decides everything: `group` makes headings, `advanced` fields are folded away at the end,
descriptions become help (a tooltip in a narrow inspector, a column where there is room), nullable values
can be left blank or switched off, tagged unions become a type selector that keeps the fields both types
share, flat objects in a list become a table. A field that differs from its default is marked and can be
reset. Start a new document with `emptyValue(shapeOf(schema))`.

`omit` leaves out fields the page shows itself, `lead` puts the ones used most first, `labels` gives better names,
`choices` offers known names for a text field or words for the values of a choice (`{ parent: options }`, or
`{ "columns.keys": options }` for the keys of a dictionary), and `widgets` replaces a control. Materials, training
checkpoints, colours and dispersions have better controls built in. A widget takes the control column, the whole width
with `block: true`, or stands without a label with `block: "bare"`. What counts as changed, and what a reset goes back
to, is the default of the schema, or `defaults` where a form starts from something else, such as a preset. `Spreads` is a
line about what varies between flights, with a button that opens the limits of every parameter. `Part` is a section of a long
setup that says in a few words what is in it while it is closed.

## Charts (`src/charts`)

```tsx
const sync = useChartSync();
const playback = usePlayback(0, flight.duration);
<LineChart title="Tilt" x={flight.time} xLabel="Time (s)" series={channelSeries(flight, channels, "tilt")}
           markers={eventMarkers(flight)} sync={sync} playback={playback} />
```

Series with different units get panes of their own, never a second axis. Give an entity its colour once and
keep it; `SERIES` has six, and scatter plots stay readable with the first three only. Limits, bands, markers,
dimension lines (`spans`, for the margin between a curve and a limit), logarithmic axes, series with their own x values,
table view, CSV and image export are built in. `yRange` may be a function of a pane's unit. `kind: "points"`
draws samples that no line should join, `above` stacks an area on another one, and `unnamed` leaves a name out of the
legend that the page shows next to the same colour elsewhere. The legend reads the values at the pointer, else at the
`playback`, else at `readAt`, and prints them as finely as the picture shows them. A click moves the `playback`, which can as well be a cursor on another axis than time:
the Aero page reads its curves at a Mach number that way, with `useCursor`. Memoize `series`, `markers` and `limits`: a new array means
new data. `MetricsGrid` draws the metrics of one or
several runs, `Histogram` and `ScatterChart` the results of many flights.

`PlaybackBar` offers fixed speeds. After `playback.setPace((time) => speed)` it also has "Auto", which goes slowly
where the page says that much happens.

## 3D (`src/scene`)

```tsx
<Viewer label="Flight" framing={{ min, max }} playback={playback} camera="follow" subject={() => poseAt(flight, playback.time)?.position ?? null}>
  <LaunchSite rail={{ length: 1.5, elevationDeg: 85, azimuthDeg: 270 }} />
  <RocketModel mesh={mesh} motors={motorsOf(spec, analysis.stations)} pose={() => poseAt(flight, playback.time)} />
  <Trajectory positions={position} values={speed} scale={fitScale(speed)} playback={playback} time={flight.time} />
</Viewer>
```

While shapes load or change, keep the viewer mounted and use `framing={useMeshFraming(mesh, id)}`: the camera
moves when another vehicle arrives or this one outgrows the picture, and stays put during other edits.

A view draws a frame only when something calls `invalidate`: controls, a component that rendered, or the
playback clock. New scene components use two hooks. `useSceneObject(create, dependencies)` adds an object and
frees it again; `useSceneFrame(callback)` runs before every frame and is the place to move things, without
rendering React. What moves the camera passes `"camera"` as the second argument, so that labels and arrows find it
in its new place; `CameraMount` puts it at a pose of its own, for example on the airframe. Ordinary elements inside a
`Viewer` are laid over the picture. Colour maps in `src/lib/color.ts` are perceptually even and shared with charts;
show a `ColorBar` with the same scale, `flat` where there is little room. `flameGeometry` and `flameMaterial` are the plume of
`RocketModel` for instanced drawing: the gym of the Train page draws a thousand rockets with them, see `CrowdObject` there. It
measures its frames and calls `economise` on the view when they take too long. A `LaunchSite` seen from high above needs a
larger `haze`, and can do without its `figure` and `compass`.

## Tests

Test what would break unnoticed: conversions, state, keyboard handling, not markup. Files with components start
with `// @vitest-environment jsdom` and use `render`, `click`, `press` and `type` from `src/test/render.tsx`.
`flightOf` in `src/test/flight.ts` makes a flight from a few samples.
Layout has to be looked at, at 1440, 1280 and 1024 px, with an empty workspace and with an invalid design.

## Dependencies

react, react-dom, three, uplot and zustand at run time. For development: vite and its React plugin,
typescript, vitest, jsdom (component tests need a DOM) and ws (the mock server speaks WebSocket). Add another
only when it replaces more code than it brings.
