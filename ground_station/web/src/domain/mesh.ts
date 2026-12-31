import type { VehicleMesh } from "@studio/state/vehicle";

/** The rocket that is drawn: 1 m long and 1.2 kg, steered by its nozzle, with a motor of 29 mm. Lengths in m, z from the tail to the nose. */
export const ROCKET = {
  length: 1.0,
  radius: 0.038,
  /** Where the nose cone begins. */
  shoulder: 0.8,
  /** Station about which the motor swings. */
  pivot: 0.055,
  /** Of the centre of mass. */
  cg: 0.44,
  motorRadius: 0.0145,
  /** End of the nozzle, a little below the airframe. */
  nozzle: -0.03,
} as const;

const SEGMENTS = 48;

type Component = VehicleMesh["components"][number];

/** A body of revolution from (radius, z) pairs, whose outside is on the right-hand side of the way along them. */
function lathe(profile: readonly (readonly [number, number])[], segments = SEGMENTS): Pick<Component, "vertices" | "faces"> {
  const vertices: number[] = [];
  const faces: number[] = [];
  for (const [r, z] of profile) {
    for (let k = 0; k < segments; k++) {
      const angle = (2 * Math.PI * k) / segments;
      vertices.push(r * Math.cos(angle), r * Math.sin(angle), z);
    }
  }
  for (let ring = 0; ring + 1 < profile.length; ring++) {
    for (let k = 0; k < segments; k++) {
      const [a, b] = [ring * segments + k, ring * segments + ((k + 1) % segments)];
      const [c, d] = [a + segments, b + segments];
      if (profile[ring]![0] > 0) faces.push(a, b, d);
      if (profile[ring + 1]![0] > 0) faces.push(a, d, c);
    }
  }
  return { vertices: Float32Array.from(vertices), faces: Uint32Array.from(faces) };
}

/** Four trapezoidal fins between the axes, so that the axes stay in sight. */
function fins(): Pick<Component, "vertices" | "faces"> {
  const outline = [[ROCKET.radius - 0.001, 0.012], [ROCKET.radius + 0.05, 0.004], [ROCKET.radius + 0.05, 0.05], [ROCKET.radius - 0.001, 0.125]] as const;
  const half = 0.0015;
  const vertices: number[] = [];
  const faces: number[] = [];
  for (let k = 0; k < 4; k++) {
    const angle = Math.PI / 4 + (k * Math.PI) / 2;
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    const first = vertices.length / 3;
    for (const side of [half, -half]) for (const [r, z] of outline) vertices.push(r * c - side * s, r * s + side * c, z);
    const at = (i: number) => first + i;
    faces.push(at(0), at(2), at(1), at(0), at(3), at(2), at(4), at(5), at(6), at(4), at(6), at(7));
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      faces.push(at(i), at(j), at(j + 4), at(i), at(j + 4), at(i + 4));
    }
  }
  return { vertices: Float32Array.from(vertices), faces: Uint32Array.from(faces) };
}

/** Outline of an ogive nose with a rounded tip. */
function nose(): [number, number][] {
  const { radius: r, shoulder, length } = ROCKET;
  const h = length - shoulder;
  const rho = (r * r + h * h) / (2 * r);
  const points = Array.from({ length: 22 }, (_, i): [number, number] => {
    const z = (h * i) / 22;
    return [Math.sqrt(rho * rho - z * z) + r - rho, shoulder + z];
  });
  return [...points, [0.0028, length - 0.002], [0, length]];
}

/** Which way body +X is, painted on the airframe as a stripe. */
function stripe(): Pick<Component, "vertices" | "faces"> {
  const r = ROCKET.radius + 0.0004;
  const [from, to] = [0.16, 0.6];
  const spread = [-0.09, -0.03, 0.03, 0.09];
  const vertices = spread.flatMap((a) => [r * Math.cos(a), r * Math.sin(a), from, r * Math.cos(a), r * Math.sin(a), to]);
  const faces = [0, 1, 2].flatMap((i) => [2 * i, 2 * i + 2, 2 * i + 3, 2 * i, 2 * i + 3, 2 * i + 1]);
  return { vertices: Float32Array.from(vertices), faces: Uint32Array.from(faces) };
}

const part = (name: string, type: string, color: string, shape: Pick<Component, "vertices" | "faces">): Component => ({ name, type, internal: false, color, opacity: 1, ...shape });

/** Name of the component that swings. */
export const MOTOR = "Motor";

/** Shape of the rocket, for Studio's RocketModel. */
export function rocketMesh(): VehicleMesh {
  const { radius: r, shoulder, motorRadius: m, nozzle } = ROCKET;
  const wall = r - 0.0015;
  return {
    components: [
      // Open at the tail: the wall turns inwards and ends at a bulkhead above the motor.
      part("Airframe", "body", "#D5DBE6", lathe([[0, 0.115], [wall, 0.115], [wall, 0], [r, 0], [r, 0.66]])),
      part("Avionics bay", "body", "#2C3547", lathe([[r, 0.66], [r + 0.0006, 0.6605], [r + 0.0006, 0.7395], [r, 0.74]])),
      part("Upper airframe", "body", "#D5DBE6", lathe([[r, 0.74], [r, shoulder]])),
      part("Nose cone", "nose", "#FF7A2E", lathe(nose())),
      part("Fins", "fins", "#3A465C", fins()),
      part("Stripe", "body", "#33D6FF", stripe()),
      part("Gimbal ring", "body", "#5B6577", lathe([[m + 0.002, 0.048], [m + 0.0085, 0.048], [m + 0.0085, 0.062], [m + 0.002, 0.062], [m + 0.002, 0.048]])),
      part(MOTOR, "motor", "#8C93A1", lathe([[0, nozzle + 0.013], [0.005, nozzle + 0.013], [0.0105, nozzle], [0.0125, nozzle], [0.0065, nozzle + 0.015], [m, nozzle + 0.017], [m, 0.1], [0, 0.1]])),
    ],
  };
}
