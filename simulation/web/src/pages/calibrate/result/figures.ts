import { formatNumber, formatQuantity } from "../../../lib/format";
import { displayUnit, unitLabel } from "../../../lib/units";
import { channelName, channelUnit, inOrder, type CalibratedChannel, type Calibration } from "../calibration";
import { decimalsOf } from "../words";

/** What a calibration has achieved, in numbers and in a sentence. */

export interface Figure {
  id: string;
  label: string;
  value: string;
  unit: string;
  beside: string;
  hint: string;
}

const off = (channel: CalibratedChannel, value: number): string => formatQuantity(value, channelUnit(channel), 2);

/** Two digits, also where the second one is a zero: 0.40 next to 0.36. */
const twoDigits = (value: number): string => (value >= 100 ? value.toFixed(0) : value.toPrecision(2));

/** How high the calibrated rocket itself gets, give or take what is not known about the barometer, and by which share of that its reading is off. Null without a barometer. */
function flownOf({ apogee, instruments }: Calibration): { height: string; deviation: string; off: number } | null {
  const scale = instruments.find(({ name }) => name === "barometer scale");
  if (!apogee?.flown || !scale) return null; // older results do not say
  const deviation = (apogee.flown * scale.deviation) / scale.value;
  const decimals = decimalsOf(deviation);
  const text = (value: number) => value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  return { height: text(apogee.flown), deviation: text(deviation), off: apogee.after / apogee.flown - 1 };
}

/** The highest point: as recorded, as the instrument would show it after the calibration, and as the rocket itself has it. */
function apogeeOf(result: Calibration): Figure[] {
  const { apogee, window: [, end], horizon } = result;
  if (!apogee) return [];
  const { recorded, before, after, low, expected, high } = apogee;
  const flown = flownOf(result);
  return [
    { id: "recorded", label: "Apogee, recorded", value: formatNumber(recorded, 4), unit: "m", beside: "", hint: "Highest reading of the instrument" },
    ...(end < horizon && expected !== undefined
      ? [{
          id: "foretold", label: "Apogee, foretold", value: formatNumber(expected, 4), unit: "m", beside: `${formatNumber(low, 3)}–${formatNumber(high, 3)}`,
          hint: `What the log until ${formatNumber(end, 3)} s lets expect of the instrument. Nine out of ten flights that fit it, with their gusts and small errors, get to between ${formatNumber(low, 4)} and ${formatNumber(high, 4)} m. This is their median.`,
        }]
      : []),
    { id: "apogee", label: "Apogee, calibrated", value: formatNumber(after, 4), unit: "m", beside: `was ${formatNumber(before, 4)}`, hint: "What the instrument would have shown in the calibrated flight" },
    ...(flown ? [{ id: "flown", label: "Rocket itself", value: flown.height, unit: "m", beside: `± ${flown.deviation}`, hint: "How high the calibrated rocket gets. A barometer shows something else, because it takes the air for warmer or colder than it is." }] : []),
  ];
}

/** From this share on a sentence says how far the instrument is off. */
const NOTICEABLE = 0.01;

/** "The calibrated rocket itself gets to 592 ± 15 m: by this fit the barometer shows 2.3 % too little." */
export function heightText(result: Calibration): string {
  const flown = flownOf(result);
  if (!flown || Math.abs(flown.off) < NOTICEABLE) return "";
  return `The calibrated rocket itself gets to ${flown.height} ± ${flown.deviation} m: by this fit the barometer shows ${formatNumber(100 * Math.abs(flown.off), 2)} % too ${flown.off < 0 ? "little" : "much"}.`;
}

/** The apogee, and how far the simulation is from every recorded quantity. */
export function figuresOf(result: Calibration): Figure[] {
  return [
    ...apogeeOf(result),
    ...inOrder(result.channels).flatMap((channel): Figure[] => {
      const { fitted, held_out: rest } = channel.misfit;
      if (!fitted) return [];
      const { unit, scale } = displayUnit(channelUnit(channel));
      return [{ id: channel.name, label: `${channelName(channel, true)} off by`, value: twoDigits(scale * fitted.after), unit: unitLabel(unit), beside: `was ${twoDigits(scale * fitted.before)}`, hint: `${channelName(channel)}: root mean square difference between log and simulation${rest ? `. In the part that was not fitted ${off(channel, rest.after)}, before ${off(channel, rest.before)}` : ""}` }];
    }),
  ];
}

/** "The simulation now follows the altitude to within 0.37 m, where it was 47 m off." */
export function followText({ channels, window: [, end] }: Pick<Calibration, "channels" | "window">): string {
  const [channel] = inOrder(channels);
  if (!channel?.misfit.fitted) return "";
  const { fitted, held_out: rest } = channel.misfit;
  const name = channelName(channel).toLowerCase();
  const text = `The simulation now follows the ${name} to within ${off(channel, fitted.after)}, where it was ${off(channel, fitted.before)} off.`;
  return rest ? `${text} After ${formatNumber(end, 3)} s, which the fit has not seen, it is ${off(channel, rest.after)} off instead of ${off(channel, rest.before)}.` : text;
}
