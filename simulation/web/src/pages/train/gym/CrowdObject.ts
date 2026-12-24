import {
  AdditiveBlending, BoxGeometry, BufferGeometry, Color, ConeGeometry, DoubleSide, DynamicDrawUsage, Float32BufferAttribute, Group, InstancedBufferAttribute, InstancedMesh, LineBasicMaterial, LineSegments,
  Matrix4, MeshStandardMaterial, Points, ShaderMaterial, Vector2, type Material,
} from "three";
import { theme } from "../../../lib/theme";
import { flameGeometry, flameMaterial, flameWidth, haloTexture, plumeLength } from "../../../scene";
import { blankState, stateAt, type Crowd, type RocketState } from "./crowd";
import type { Paint } from "./paint";

/** Where a rocket has its engine and its centre of mass, m from the tail. */
export interface Build {
  /** Centre of mass at a time of the common clock. */
  cg: (time: number) => number;
  /** Where the gimbal turns the nozzle, and where the flame begins. */
  pivot: number;
  exit: number;
  nozzleRadius: number;
}

/** All rockets of a crowd in four draw calls, however many there are. They are invisible until `wear` gives them a body. */
export class CrowdObject extends Group {
  private readonly rockets: number;
  private readonly build: Build;
  private readonly bodies: InstancedMesh<BufferGeometry, MeshStandardMaterial>;
  private readonly nozzles: InstancedMesh<ConeGeometry, MeshStandardMaterial>;
  private readonly flames: InstancedMesh;
  private readonly glows: Points<BufferGeometry, ShaderMaterial>;
  private readonly tint: InstancedBufferAttribute;
  private readonly state: RocketState = blankState();

  /** `redraw` asks for another frame. */
  constructor(count: number, build: Build, shadows: boolean, redraw: () => void) {
    super();
    this.rockets = count;
    this.build = build;
    this.tint = new InstancedBufferAttribute(new Float32Array(4 * count), 4).setUsage(DynamicDrawUsage);
    this.bodies = instances(new BufferGeometry(), tinted(new MeshStandardMaterial({ vertexColors: true, roughness: 0.6, metalness: 0.05, side: DoubleSide })), count);
    this.bodies.castShadow = shadows;
    // The narrow end is the throat, which lies on the origin.
    const cone = new ConeGeometry(1, 1, 10, 1, true).rotateX(Math.PI / 2).translate(0, 0, -0.35);
    this.nozzles = instances(cone, new MeshStandardMaterial({ color: "#3A3F47", roughness: 0.45, metalness: 0.5, side: DoubleSide }), count);
    this.flames = instances(flameGeometry(8, 10), flameMaterial(), count);
    this.flames.renderOrder = 5;
    const points = new BufferGeometry()
      .setAttribute("position", new Float32BufferAttribute(new Float32Array(3 * count), 3).setUsage(DynamicDrawUsage))
      .setAttribute("color", new Float32BufferAttribute(new Float32Array(3 * count), 3).setUsage(DynamicDrawUsage));
    this.glows = new Points(points, glowMaterial(build.nozzleRadius));
    // Sizes of points are in pixels of the canvas, of which there can be several to one of the page.
    this.glows.onBeforeRender = (renderer) => this.glows.material.uniforms.screen!.value.set(renderer.getPixelRatio(), renderer.domElement.height);
    this.glows.frustumCulled = false;
    this.glows.renderOrder = 6;
    this.add(this.bodies, this.nozzles, this.flames, this.glows);
    this.visible = false;
    for (const mesh of [this.bodies, this.nozzles, this.flames]) beginWithOne(mesh, redraw);
  }

  /** Gives all rockets this body, as `simplified` makes it. */
  wear(body: BufferGeometry): void {
    this.bodies.geometry.dispose();
    this.bodies.geometry = body.setAttribute("tint", this.tint);
    this.visible = true;
  }

  /** Puts every rocket where it is at a time of the common clock. `hidden` is drawn by somebody else. */
  update(crowd: Crowd, places: Float32Array, time: number, paint: Paint, hidden: number | null): void {
    const { state, rockets } = this;
    const { pivot, exit, nozzleRadius } = this.build;
    const cg = this.build.cg(time);
    const [body, nozzle, flame] = [this.bodies, this.nozzles, this.flames].map((m) => m.instanceMatrix.array as Float32Array) as [Float32Array, Float32Array, Float32Array];
    const [glowAt, glowOf] = [this.glows.geometry.getAttribute("position"), this.glows.geometry.getAttribute("color")];
    for (let n = 0; n < rockets; n++) {
      stateAt(crowd, n, time, state);
      const size = n === hidden ? 0 : state.size;
      const [px, py, pz] = state.position;
      const [qx, qy, qz, qw] = state.quaternion;
      const [x0, y0] = [px + places[2 * n]!, py + places[2 * n + 1]!];
      // Body axes in the world, one column each.
      const [ax, ay, az] = [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qz * qw), 2 * (qx * qz - qy * qw)];
      const [bx, by, bz] = [2 * (qx * qy - qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qx * qw)];
      const [cx, cy, cz] = [2 * (qx * qz + qy * qw), 2 * (qy * qz - qx * qw), 1 - 2 * (qx * qx + qy * qy)];
      write(body, n, size, size, ax, ay, az, bx, by, bz, cx, cy, cz, x0 - cg * cx * size, y0 - cg * cy * size, pz - cg * cz * size);
      paint(n, state, time, this.tint.array as Float32Array, 4 * n);

      // The nozzle swings about the pivot and pushes along +t in body axes.
      const [tx, ty] = state.gimbal;
      const swing = exit - pivot;
      const [ox, oy, oz] = [swing * tx, swing * ty, exit - cg];
      const [ex, ey, ez] = [x0 + ax * ox + bx * oy + cx * oz, y0 + ay * ox + by * oy + cy * oz, pz + az * ox + bz * oy + cz * oz];
      const [nx, ny, nz] = [ax * tx + bx * ty + cx, ay * tx + by * ty + cy, az * tx + bz * ty + cz];
      write(nozzle, n, 0.9 * nozzleRadius * size, 1.8 * nozzleRadius * size, ax, ay, az, bx, by, bz, nx, ny, nz, ex, ey, ez);
      const burning = size > 0 && state.thrust > 0.01;
      const width = burning ? nozzleRadius * flameWidth(state.thrust) : 0;
      write(flame, n, width, burning ? plumeLength(state.thrust) : 0, ax, ay, az, bx, by, bz, nx, ny, nz, ex, ey, ez);
      glowAt.setXYZ(n, ex - 0.06 * nx, ey - 0.06 * ny, ez - 0.06 * nz);
      const light = burning ? 0.8 * flameWidth(state.thrust) : 0;
      glowOf.setXYZ(n, light, light, light);
    }
    for (const mesh of [this.bodies, this.nozzles, this.flames]) mesh.instanceMatrix.needsUpdate = true;
    this.tint.needsUpdate = glowAt.needsUpdate = glowOf.needsUpdate = true;
  }
}

/** A matrix with these axes, the first two stretched by `across` and the third by `along`, at a place. */
function write(
  into: Float32Array, n: number, across: number, along: number,
  ax: number, ay: number, az: number, bx: number, by: number, bz: number, cx: number, cy: number, cz: number, x: number, y: number, z: number,
): void {
  const at = 16 * n;
  into[at] = ax * across;
  into[at + 1] = ay * across;
  into[at + 2] = az * across;
  into[at + 4] = bx * across;
  into[at + 5] = by * across;
  into[at + 6] = bz * across;
  into[at + 8] = cx * along;
  into[at + 9] = cy * along;
  into[at + 10] = cz * along;
  into[at + 12] = x;
  into[at + 13] = y;
  into[at + 14] = z;
  into[at + 15] = 1;
}

function instances<G extends BufferGeometry, M extends Material>(geometry: G, material: M, count: number): InstancedMesh<G, M> {
  const mesh = new InstancedMesh(geometry, material, count);
  mesh.instanceMatrix.setUsage(DynamicDrawUsage);
  mesh.frustumCulled = false; // three.js would have to look at every instance
  return mesh;
}

/**
 * Draws one instance in the first frame, and all of them from then on. The first use of a material makes the driver
 * translate its shaders. A computer that draws without a graphics card is so slow until that is done that a thousand
 * rockets would stop everything for a minute.
 */
function beginWithOne(mesh: InstancedMesh, redraw: () => void): void {
  const { count, onAfterRender } = mesh;
  mesh.count = 1;
  mesh.onAfterRender = () => {
    mesh.count = count;
    mesh.onAfterRender = onAfterRender;
    redraw();
  };
}

/**
 * The light around the flames. Close up it is a bright spot at the nozzle. From far away, where a flame is thinner than
 * a pixel, it stays large enough to be seen.
 */
function glowMaterial(nozzleRadius: number): ShaderMaterial {
  const material = new ShaderMaterial({
    uniforms: { map: { value: haloTexture() }, screen: { value: new Vector2(1, 1) }, close: { value: 14 * nozzleRadius }, far: { value: 60 * nozzleRadius }, least: { value: 30 }, most: { value: 260 } },
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    vertexShader: /* glsl */ `
      uniform vec2 screen;
      uniform float close, far, least, most;
      varying vec3 light;
      void main() {
        light = color;
        vec4 p = modelViewMatrix * vec4(position, 1.0);
        float perMetre = 0.5 * screen.y * projectionMatrix[1][1] / -p.z;
        // Nothing to draw without a flame. A square around a rocket next to the camera would cover everything, hundreds of times.
        bool seen = color.r > 0.0 && p.z < 0.0;
        gl_Position = seen ? projectionMatrix * p : vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = seen ? min(max(close * perMetre, min(far * perMetre, least * screen.x)), most * screen.x) : 1.0;
      }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D map;
      varying vec3 light;
      void main() {
        gl_FragColor = texture2D(map, gl_PointCoord) * vec4(light, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  return material;
}

/** Mixes the colour of every instance with its `tint`: red, green and blue, and how much of them. */
function tinted(material: MeshStandardMaterial): MeshStandardMaterial {
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nattribute vec4 tint;\nvarying vec4 vTint;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvTint = tint;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec4 vTint;")
      .replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb = mix(diffuseColor.rgb, vTint.rgb, vTint.a);")
      // A state has to be recognised in the shade as well.
      .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance += 0.3 * vTint.rgb * vTint.a;");
  };
  return material;
}

// --- what stands and lies around ---------------------------------------------------------------------------

/** A launch pad for every place, like the one of the launch site. */
export function padsAt(places: Float32Array, redraw: () => void): InstancedMesh {
  const count = places.length / 2;
  const pads = new InstancedMesh(new BoxGeometry(0.4, 0.4, 0.016), new MeshStandardMaterial({ color: "#2A313E", roughness: 0.8, metalness: 0.2 }), count);
  const matrix = new Matrix4();
  for (let n = 0; n < count; n++) pads.setMatrixAt(n, matrix.makeTranslation(places[2 * n]!, places[2 * n + 1]!, -0.006));
  pads.receiveShadow = true;
  pads.frustumCulled = false;
  beginWithOne(pads, redraw);
  return pads;
}

/** Samples between two corners of a drawn path. */
const STRIDE = 4;
/** Seconds before the end from which on the path of a lost rocket turns red. */
const LOSING = 0.35;

/** The ways of all rockets, of which only the part that has been flown is seen. */
export class Paths extends LineSegments<BufferGeometry, LineBasicMaterial> {
  /** When each piece of the lines has been flown, ascending. */
  private readonly times: Float64Array;

  constructor(crowd: Crowd, places: Float32Array, opacity: number) {
    const { snapshot, count, start, end, last } = crowd;
    const { position, time, outcome } = snapshot;
    const pieces: { n: number; from: number; to: number; at: number }[] = [];
    for (let n = 0; n < count; n++) {
      for (let k = 0; k < last[n]!; k += STRIDE) {
        const to = Math.min(k + STRIDE, last[n]!);
        pieces.push({ n, from: k, to, at: start[n]! + time[to]! });
      }
    }
    pieces.sort((a, b) => a.at - b.at);
    const [points, colors] = [new Float32Array(6 * pieces.length), new Float32Array(6 * pieces.length)];
    const [plain, red] = [new Color(theme.textDim), new Color(theme.danger)];
    const color = new Color();
    pieces.forEach(({ n, from, to, at }, i) => {
      [from, to].forEach((k, side) => {
        const p = 3 * (k * count + n);
        points.set([position[p]! + places[2 * n]!, position[p + 1]! + places[2 * n + 1]!, position[p + 2]!], 6 * i + 3 * side);
      });
      const lost = outcome[n] === 0 ? Math.min(1, Math.max(0, 1 - (end[n]! - at) / LOSING)) : 0;
      color.copy(plain).lerp(red, lost);
      color.toArray(colors, 6 * i);
      color.toArray(colors, 6 * i + 3);
    });
    super(
      new BufferGeometry().setAttribute("position", new Float32BufferAttribute(points, 3)).setAttribute("color", new Float32BufferAttribute(colors, 3)),
      new LineBasicMaterial({ vertexColors: true, transparent: true, opacity, depthWrite: false }),
    );
    this.times = Float64Array.from(pieces, (p) => p.at);
    this.frustumCulled = false;
  }

  showUntil(time: number): void {
    let [low, high] = [0, this.times.length];
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.times[middle]! <= time) low = middle + 1;
      else high = middle;
    }
    this.geometry.setDrawRange(0, 2 * low);
  }
}
