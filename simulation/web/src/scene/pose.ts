import { interpolate, interpolateQuaternion, locate } from "../lib/sample";
import type { Flight } from "../state/flights";
import type { RocketPose, Vec3 } from "./frames";

/** State of a flight at a time, for RocketModel. Null when the flight was loaded without the channels. */
export function poseAt(flight: Flight, time: number): RocketPose | null {
  const position = flight.channel("position");
  const quaternion = flight.channel("quaternion");
  if (!position || !quaternion) return null;
  const at = locate(flight.time, time);
  const scalar = (name: string): number | undefined => {
    const channel = flight.channel(name);
    return channel ? interpolate(channel.data, channel.size, at)[0] : undefined;
  };
  const gimbal = flight.channel("gimbal");
  return {
    position: interpolate(position.data, 3, at) as Vec3,
    quaternion: interpolateQuaternion(quaternion.data, at),
    cg: scalar("cg") ?? 0,
    gimbal: gimbal ? (interpolate(gimbal.data, 2, at) as [number, number]) : undefined,
    thrust: scalar("thrust"),
  };
}

/** Channels a 3D playback needs, for `useFlight`. */
export const POSE_CHANNELS = ["position", "quaternion", "cg", "gimbal", "thrust"];
