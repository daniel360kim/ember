import { AdditiveBlending, CanvasTexture, Color, DoubleSide, LatheGeometry, Mesh, ShaderMaterial, Sprite, SpriteMaterial, SRGBColorSpace, Vector2 } from "three";
import { theme } from "../lib/theme";

/** Length of the drawn flame, m: 0.4 m at 15 N, where the last half is faint, and 3 m at 1 kN. */
export const plumeLength = (thrust: number): number => 0.1 * Math.sqrt(Math.max(thrust, 0));

/** Radius of the glow around the nozzle over that of the flame. */
const GLOW = 5;

/** One picture for the glow of every plume. */
let halo: CanvasTexture | null = null;

/** The light of a flame seen from far away, for a sprite or a point. */
export function haloTexture(): CanvasTexture {
  if (halo) return halo;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  const light = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  light.addColorStop(0, "#FFF1D0");
  light.addColorStop(0.18, "#FFB56B");
  light.addColorStop(0.45, `${theme.ember}55`);
  light.addColorStop(1, `${theme.ember}00`);
  ctx.fillStyle = light;
  ctx.fillRect(0, 0, 64, 64);
  halo = new CanvasTexture(canvas);
  halo.colorSpace = SRGBColorSpace;
  return halo;
}

/** The bright spot that is seen of a flame from behind, where its sides are seen edge-on. */
function glow(): Sprite {
  const sprite = new Sprite(new SpriteMaterial({ map: haloTexture(), transparent: true, depthWrite: false, blending: AdditiveBlending, opacity: 0.85 }));
  sprite.scale.setScalar(2 * GLOW);
  sprite.position.z = -0.06;
  sprite.renderOrder = 5;
  return sprite;
}

/** Shape of a flame that points towards -z from the origin, with unit length and radius: it widens behind the nozzle, then closes to a point. */
export function flameGeometry(rings = 24, corners = 28): LatheGeometry {
  const profile = Array.from({ length: rings + 1 }, (_, i) => {
    const s = i / rings;
    return new Vector2((0.75 + 1.1 * Math.sqrt(s)) * (1 - s) ** 0.6, -s);
  });
  return new LatheGeometry(profile, corners).rotateX(Math.PI / 2); // three.js turns profiles around y
}

/** Glowing gas, for a single flame or for the instances of many. */
export const flameMaterial = (): ShaderMaterial =>
  new ShaderMaterial({
    uniforms: { core: { value: new Color("#FFF1D0") }, edge: { value: new Color(theme.ember) } },
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
    blending: AdditiveBlending,
    vertexShader: /* glsl */ `
      varying float along;
      varying vec3 toEye, facing;
      void main() {
        along = -position.z;
        vec4 p = vec4(position, 1.0);
        vec3 n = normal;
        #ifdef USE_INSTANCING
          p = instanceMatrix * p;
          vec3 x = instanceMatrix[0].xyz, y = instanceMatrix[1].xyz, z = instanceMatrix[2].xyz;
          n = n.x * x / dot(x, x) + n.y * y / dot(y, y) + n.z * z / dot(z, z); // it is stretched
        #endif
        p = modelViewMatrix * p;
        toEye = -p.xyz;
        facing = normalMatrix * n;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 core, edge;
      varying float along;
      varying vec3 toEye, facing;
      void main() {
        float depth = abs(dot(normalize(facing), normalize(toEye)));  // thick in the middle, thin at the rim
        float heat = pow(depth, 1.6) * pow(1.0 - along, 1.3);
        gl_FragColor = vec4(mix(edge, core, smoothstep(0.35, 0.95, heat)), min(1.0, 1.25 * heat));
        #include <colorspace_fragment>
      }`,
  });

/** Width of a flame over that of its nozzle: a dying motor also burns narrower. */
export const flameWidth = (thrust: number): number => Math.min(1, 0.4 + 0.1 * thrust);

/**
 * Exhaust flame pointing towards -z from the origin. Its length follows the thrust, its
 * width the nozzle.
 */
export class Plume extends Mesh<LatheGeometry, ShaderMaterial> {
  private readonly nozzleRadius: number;

  constructor(nozzleRadius: number) {
    super(flameGeometry(), flameMaterial());
    this.nozzleRadius = nozzleRadius;
    this.renderOrder = 5;
    this.add(glow());
    this.setThrust(0);
  }

  setThrust(thrust: number): void {
    this.visible = thrust > 0.01;
    const width = this.nozzleRadius * flameWidth(thrust);
    this.scale.set(width, width, Math.max(plumeLength(thrust), 1e-3));
  }
}
