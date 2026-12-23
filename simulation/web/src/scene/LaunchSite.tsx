import { useEffect } from "react";
import {
  BackSide, BoxGeometry, BufferGeometry, Color, CylinderGeometry, DoubleSide, Float32BufferAttribute, Group, LineBasicMaterial, LineLoop, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, Path, PlaneGeometry, ShaderMaterial, ShadowMaterial, Shape, ShapeGeometry, SphereGeometry, Vector2, type Object3D,
} from "three";
import { theme } from "../lib/theme";
import { heading, launchAttitude, NOSE } from "./frames";
import { SceneLabel } from "./SceneLabel";
import { useSceneObject, useSceneView } from "./Viewer";

const HORIZON = "#232D3F";
const GROUND = "#11151D";
const LINE = "#46546D";
/** Lowest height of the camera, m. */
const EYE_LEVEL = 0.02;
/** Radii of the rings the ground is made of, m. Small triangles near the camera keep the pattern
    exact there; past the last ring the haze has hidden everything. */
const RINGS = [4, 16, 64, 256, 1024, 4096, 16_384, 40_000];

interface LaunchSiteProps {
  /** A launch rail, as in the mission's launch settings. */
  rail?: { length: number; elevationDeg: number; azimuthDeg: number; offset?: number };
  /** A person, 1.75 m tall, to judge sizes by. */
  figure?: boolean;
  /** The ring around the pad that shows north. From far away its letter is all that is left of it. */
  compass?: boolean;
  /** Distance over which the ground fades into the haze, m. A view from high above needs more than usual. */
  haze?: number;
}

/**
 * Ground with a metric grid (1, 10, 100 m and so on, as far as each can be resolved),
 * horizon, compass ring of 2 m radius, pad and rail. The origin is the pad.
 */
export function LaunchSite({ rail, figure = true, compass = true, haze = 3500 }: LaunchSiteProps) {
  const view = useSceneView();
  useSceneObject(() => surroundings(haze), [haze]);
  useSceneObject(() => (compass ? compassRing() : new Group()), [compass]);
  useSceneObject(() => padAndRail(rail), [rail?.length, rail?.elevationDeg, rail?.azimuthDeg, rail?.offset]);
  useSceneObject(() => (figure ? person() : new Group()), [figure]);

  useEffect(
    () =>
      view.onFrame(({ camera, controls }) => {
        if (camera.position.z >= EYE_LEVEL) return;
        camera.position.z = EYE_LEVEL; // nobody watches from underground
        camera.lookAt(controls.target);
        camera.updateMatrixWorld();
      }),
    [view],
  );

  return compass && <SceneLabel at={() => [0, 2.25, 0]}>N</SceneLabel>;
}

const passWorld = /* glsl */ `
  varying vec3 world;
  void main() {
    vec4 p = modelMatrix * vec4(position, 1.0);
    world = p.xyz;
    gl_Position = projectionMatrix * viewMatrix * p;
  }`;

function surroundings(haze: number): Group {
  const group = new Group();
  const uniforms = {
    horizon: { value: new Color(HORIZON) }, zenith: { value: new Color(theme.bg) }, ground: { value: new Color(GROUND) }, line: { value: new Color(LINE) }, haze: { value: haze },
  };

  const sky = new Mesh(
    new SphereGeometry(1, 32, 16),
    new ShaderMaterial({
      side: BackSide, depthWrite: false, depthTest: false, uniforms,
      vertexShader: /* glsl */ `
        varying vec3 direction;
        void main() {
          direction = position;
          // Around the camera whatever its position, and at the far end of the depth range.
          gl_Position = (projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0)).xyww;
        }`,
      fragmentShader: /* glsl */ `
        uniform vec3 horizon, zenith;
        varying vec3 direction;
        void main() {
          float up = max(normalize(direction).z, 0.0);
          gl_FragColor = vec4(mix(horizon, zenith, 1.0 - exp(-5.0 * up)), 1.0);
          #include <colorspace_fragment>
        }`,
    }),
  );
  sky.renderOrder = -10;

  const ground = new Mesh(
    groundGeometry(),
    new ShaderMaterial({
      uniforms,
      vertexShader: passWorld,
      fragmentShader: /* glsl */ `
        uniform vec3 horizon, ground, line;
        uniform float haze;
        varying vec3 world;

        // Lines one pixel wide, fading out before they get closer than a few pixels.
        float grid(float spacing) {
          vec2 p = world.xy / spacing;
          vec2 pixel = fwidth(p);
          vec2 away = abs(fract(p - 0.5) - 0.5) / pixel;
          return (1.0 - min(min(away.x, away.y), 1.0)) * (1.0 - smoothstep(0.08, 0.3, max(pixel.x, pixel.y)));
        }

        void main() {
          float lines = max(max(0.10 * grid(0.1), 0.30 * grid(1.0)), max(0.55 * grid(10.0), max(0.75 * grid(100.0), 0.95 * grid(1000.0))));
          float hidden = 1.0 - exp(-distance(world, cameraPosition) / haze);
          gl_FragColor = vec4(mix(mix(ground, line, lines), horizon, hidden), 1.0);
          #include <colorspace_fragment>
        }`,
    }),
  );
  // The ground stays under the camera, so it never ends; its pattern belongs to the world.
  ground.onBeforeRender = (_, __, camera) => {
    ground.position.set(camera.position.x, camera.position.y, 0);
    ground.updateMatrixWorld();
  };
  ground.frustumCulled = sky.frustumCulled = false;
  ground.renderOrder = -9;

  const shadow = new Mesh(new PlaneGeometry(400, 400), new ShadowMaterial({ opacity: 0.5 }));
  shadow.position.z = 0.002;
  shadow.receiveShadow = true;

  group.add(sky, ground, shadow);
  return group;
}

function groundGeometry(segments = 48): BufferGeometry {
  const position = [0, 0, 0];
  const index: number[] = [];
  RINGS.forEach((radius, ring) => {
    for (let i = 0; i < segments; i++) {
      const angle = (2 * Math.PI * i) / segments;
      position.push(radius * Math.cos(angle), radius * Math.sin(angle), 0);
      const outer = 1 + ring * segments;
      const next = (i + 1) % segments;
      if (ring === 0) index.push(0, outer + i, outer + next);
      else index.push(outer - segments + i, outer + i, outer + next, outer - segments + i, outer + next, outer - segments + next);
    }
  });
  return new BufferGeometry().setAttribute("position", new Float32BufferAttribute(position, 3)).setIndex(index);
}

function compassRing(): Object3D {
  const points = Array.from({ length: 96 }, (_, i) => heading((i / 96) * 360).multiplyScalar(2)).flatMap((v) => [v.x, v.y, 0.004]);
  const ring = new LineLoop(new BufferGeometry().setAttribute("position", new Float32BufferAttribute(points, 3)), new LineBasicMaterial({ color: LINE, transparent: true, opacity: 0.8 }));
  const north = new Mesh(new CylinderGeometry(0, 0.05, 0.16, 3), new MeshStandardMaterial({ color: theme.textDim, roughness: 0.9 }));
  north.position.set(0, 2.08, 0.01);
  north.scale.z = 0.1;
  ring.add(north);
  return ring;
}

function padAndRail(rail: LaunchSiteProps["rail"]): Group {
  const group = new Group();
  const metal = new MeshStandardMaterial({ color: "#5B6577", roughness: 0.55, metalness: 0.5 });
  const plate = new Mesh(new BoxGeometry(0.5, 0.5, 0.016), new MeshStandardMaterial({ color: "#2A313E", roughness: 0.8, metalness: 0.2 }));
  plate.position.z = -0.006;
  group.add(plate);
  if (rail) {
    const beam = new Mesh(new BoxGeometry(0.025, 0.025, rail.length), metal);
    const attitude = launchAttitude(rail.elevationDeg, rail.azimuthDeg);
    beam.quaternion.copy(attitude);
    // Beside the rocket, on the side of body -x.
    beam.position.copy(NOSE).multiplyScalar(rail.length / 2).setX(-(rail.offset ?? 0.06) - 0.0125).applyQuaternion(attitude);
    group.add(beam);
  }
  group.traverse((o) => (o.castShadow = o.receiveShadow = true));
  return group;
}

/** Outline of one half of a standing person: height above ground, distance from the middle. */
const SILHOUETTE: [number, number][] = [
  [0, 0.02], [0, 0.13], [0.05, 0.14], [0.45, 0.115], [0.82, 0.155], [1.0, 0.165], [0.78, 0.225], [0.76, 0.275], [1.12, 0.265], [1.38, 0.235], [1.45, 0.17], [1.5, 0.055], [1.54, 0.055],
];

/** A flat figure, 1.75 m tall, that always faces the camera: enough to judge sizes by, not more. */
function person(): Group {
  const outline = [...SILHOUETTE.map(([z, x]) => new Vector2(x, z)), ...SILHOUETTE.toReversed().map(([z, x]) => new Vector2(-x, z))];
  const gap = new Path([new Vector2(0.018, 0), new Vector2(0.012, 0.8), new Vector2(-0.012, 0.8), new Vector2(-0.018, 0)]);
  const body = new Shape(outline);
  body.holes.push(gap);
  const head = new Shape().absellipse(0, 1.64, 0.085, 0.112, 0, 2 * Math.PI);
  const figure = new Mesh(new ShapeGeometry([body, head], 24).rotateX(Math.PI / 2), new MeshBasicMaterial({ color: "#3C4860", side: DoubleSide }));
  const group = new Group().add(figure);
  group.position.copy(heading(320).multiplyScalar(9)); // far enough for the whole figure to be in view behind a small rocket
  figure.onBeforeRender = (_, __, camera) => {
    group.rotation.z = Math.atan2(camera.position.y - group.position.y, camera.position.x - group.position.x) + Math.PI / 2;
    group.updateMatrixWorld();
  };
  return group;
}
