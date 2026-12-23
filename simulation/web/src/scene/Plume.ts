import { AdditiveBlending, Color, DoubleSide, LatheGeometry, Mesh, ShaderMaterial, Vector2 } from "three";
import { theme } from "../lib/theme";

/** Length of the drawn flame, m: 0.4 m at 15 N, where the last half is faint, and 3 m at 1 kN. */
export const plumeLength = (thrust: number): number => 0.1 * Math.sqrt(Math.max(thrust, 0));

/**
 * Exhaust flame pointing towards -z from the origin. Its length follows the thrust, its
 * width the nozzle.
 */
export class Plume extends Mesh<LatheGeometry, ShaderMaterial> {
  private readonly nozzleRadius: number;

  constructor(nozzleRadius: number) {
    // Unit length and radius: widens behind the nozzle, then closes to a point.
    const profile = Array.from({ length: 25 }, (_, i) => {
      const s = i / 24;
      return new Vector2((0.75 + 1.1 * Math.sqrt(s)) * (1 - s) ** 0.6, -s);
    });
    const geometry = new LatheGeometry(profile, 28);
    geometry.rotateX(Math.PI / 2); // three.js turns profiles around y
    super(
      geometry,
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
            vec4 p = modelViewMatrix * vec4(position, 1.0);
            toEye = -p.xyz;
            facing = normalMatrix * normal;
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
      }),
    );
    this.nozzleRadius = nozzleRadius;
    this.renderOrder = 5;
    this.setThrust(0);
  }

  setThrust(thrust: number): void {
    this.visible = thrust > 0.01;
    // A dying motor also burns narrower.
    const width = this.nozzleRadius * Math.min(1, 0.4 + 0.1 * thrust);
    this.scale.set(width, width, Math.max(plumeLength(thrust), 1e-3));
  }
}
