import { Matrix4, Quaternion, Vector3 } from "three";

/**
 * Coordinate frames, in one place.
 *
 * World: x east, y north, z up, metres from the launch site. three.js is right-handed as
 * well, and SceneView tells its camera that z is up, so world coordinates go into the scene
 * unchanged. Nothing outside this folder has to swap axes.
 *
 * Body: z runs from the tail (0) to the nose; a "station" is a body z. Quaternions are
 * scalar-last [x, y, z, w] and turn body into world vectors, which is also the order of
 * three.js. A flight records the position of the momentary centre of mass, not of the tail.
 */
export type Vec3 = [x: number, y: number, z: number];
export type Quat = [x: number, y: number, z: number, w: number];

export const UP = new Vector3(0, 0, 1);
/** Body axis towards the nose. */
export const NOSE = new Vector3(0, 0, 1);

/** Where a rocket is and what it is doing at one moment. */
export interface RocketPose {
  /** Of the centre of mass. */
  position: Vec3;
  quaternion: Quat;
  /** Station of the centre of mass, m from the tail. */
  cg: number;
  /** Nozzle deflection (dx, dy), rad. */
  gimbal?: [number, number];
  /** N; draws the plume. */
  thrust?: number;
}

const RAD = Math.PI / 180;

/** Unit vector towards a compass azimuth (clockwise from north) and an elevation, in degrees. */
export function heading(azimuthDeg: number, elevationDeg = 0): Vector3 {
  const flat = Math.cos(elevationDeg * RAD);
  return new Vector3(Math.sin(azimuthDeg * RAD) * flat, Math.cos(azimuthDeg * RAD) * flat, Math.sin(elevationDeg * RAD));
}

/** Attitude of a rocket on a rail or pad with this elevation and lean. */
export function launchAttitude(elevationDeg: number, azimuthDeg: number, rollDeg = 0): Quaternion {
  const lean = new Quaternion().setFromUnitVectors(NOSE, heading(azimuthDeg, elevationDeg));
  return lean.multiply(new Quaternion().setFromAxisAngle(NOSE, rollDeg * RAD));
}

/**
 * Attitude in a wind tunnel where the air blows towards +x, at an angle of attack and a roll
 * angle of the crossflow in the convention of ember_sim.aero.database, rad. At small angles the
 * nose points against the wind and a positive normal force points up.
 */
export function tunnelAttitude(alpha: number, phi: number): Quaternion {
  const [sine, cosine] = [Math.sin(alpha), Math.cos(alpha)];
  const wind = new Vector3(-sine * Math.cos(phi), -sine * Math.sin(phi), -cosine);
  const up = new Vector3(-cosine * Math.cos(phi), -cosine * Math.sin(phi), sine);
  const toBody = new Matrix4().makeBasis(wind, new Vector3().crossVectors(up, wind), up);
  return new Quaternion().setFromRotationMatrix(toBody.transpose());
}

/**
 * Rotation of the motor about its pivot, in body axes. A deflection of +dx tilts the thrust
 * towards body +x, so the nozzle end swings towards -x; likewise dy.
 */
export function gimbalRotation([dx, dy]: readonly [number, number]): Quaternion {
  const thrust = new Vector3(Math.tan(dx), Math.tan(dy), 1).normalize();
  return new Quaternion().setFromUnitVectors(NOSE, thrust);
}

/** World position of a point given in body axes. */
export function bodyToWorld(pose: Pick<RocketPose, "position" | "quaternion" | "cg">, point: Vec3): Vector3 {
  return new Vector3(point[0], point[1], point[2] - pose.cg).applyQuaternion(new Quaternion(...pose.quaternion)).add(new Vector3(...pose.position));
}
