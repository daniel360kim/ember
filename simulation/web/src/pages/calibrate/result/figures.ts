import { formatNumber, formatQuantity } from "../../../lib/format";
import { displayUnit, unitLabel } from "../../../lib/units";
import { channelName, channelUnit, inOrder, type CalibratedChannel, type Calibration } from "../calibration";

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

/** The apogee, and how far the simulation is from every recorded quantity. */
export function figuresOf({ apogee, channels }: Calibration): Figure[] {
  const top = apogee
    ? [
        { id: "recorded", label: "Apogee, recorded", value: formatNumber(apogee.recorded, 4), unit: "m", beside: "", hint: "Highest reading of the instrument" },
        { id: "apogee", label: "Apogee, calibrated", value: formatNumber(apogee.after, 4), unit: "m", beside: `was ${formatNumber(apogee.before, 4)}`, hint: `What the instrument would have shown in the calibrated flight. Between ${formatNumber(apogee.low, 4)} and ${formatNumber(apogee.high, 4)} m are possible after all that is known.` },
      ]
    : [];
  return [
    ...top,
    ...inOrder(channels).flatMap((channel): Figure[] => {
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
