import type { ChannelInfo } from "../api/types";
import type { Flight } from "../state/flights";
import type { LineSeries } from "./data";
import type { Marker } from "./look";

/** Series of a recorded channel, one per component, for a LineChart over the time of the flight. */
export function channelSeries(flight: Flight, channels: Record<string, ChannelInfo>, name: string, style: Partial<LineSeries> = {}): LineSeries[] {
  const info = channels[name];
  const size = flight.channel(name)?.size ?? 0;
  if (!info || size === 0) return [];
  const unit = { unit: info.unit, ...(info.display_unit && { display_unit: info.display_unit, display_scale: info.display_scale }) };
  return Array.from({ length: size }, (_, i) => ({
    id: size > 1 ? `${name}.${i}` : name,
    label: info.components[i] ?? info.label,
    y: flight.component(name, i)!,
    unit,
    ...style,
  }));
}

/** Flight events as chart markers. */
export const eventMarkers = (flight: Flight): Marker[] => flight.happened.map((e) => ({ x: e.time, label: e.name.replaceAll("_", " ") }));
