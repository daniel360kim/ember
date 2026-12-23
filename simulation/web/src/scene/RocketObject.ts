import {
  Box3, BufferAttribute, BufferGeometry, Color, EdgesGeometry, Group, LineBasicMaterial, LineSegments, Mesh, MeshStandardMaterial, Vector3,
} from "three";
import { toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { theme } from "../lib/theme";
import type { VehicleMesh } from "../state/vehicle";
import { gimbalRotation, type RocketPose } from "./frames";
import type { MotorPlacement } from "./motors";
import { Plume } from "./Plume";

const HIGHLIGHT = new Color(theme.accent);
/** Edges sharper than this stay sharp when shaded, rad. */
const CREASE = (35 * Math.PI) / 180;
/** Larger meshes, from CAD files, get plain normals; finding their creases takes too long. */
const CREASE_LIMIT = 150_000;

type Component = VehicleMesh["components"][number];

/** One component of the vehicle. */
class Part {
  readonly name: string;
  readonly internal: boolean;
  readonly body: Mesh<BufferGeometry, MeshStandardMaterial>;
  private readonly opacity: number;
  private edges: LineSegments<BufferGeometry, LineBasicMaterial> | null = null;

  constructor({ name, type, internal, opacity, color, vertices, faces }: Component) {
    this.name = name;
    this.internal = internal;
    this.opacity = opacity;
    const metal = type === "motor";
    this.body = new Mesh(shadedGeometry(vertices, faces), new MeshStandardMaterial({ color, roughness: metal ? 0.45 : 0.62, metalness: metal ? 0.55 : 0.04 }));
    this.body.receiveShadow = true;
  }

  paint(xray: boolean, selected: boolean): void {
    const shell = xray && !this.internal;
    const opacity = shell ? (selected ? 0.35 : 0.14) : this.opacity;
    const { material } = this.body;
    Object.assign(material, { opacity, transparent: opacity < 1, depthWrite: opacity === 1, needsUpdate: true });
    material.emissive.copy(HIGHLIGHT).multiplyScalar(selected ? 0.22 : 0);
    this.body.castShadow = opacity === 1;
    this.body.renderOrder = opacity < 1 ? 2 : 0;
    if (selected || shell) this.outline(selected);
    else if (this.edges) this.edges.visible = false;
  }

  /** Lines along the sharp edges, computed when they are first needed. */
  private outline(selected: boolean): void {
    if (!this.edges) {
      this.edges = new LineSegments(new EdgesGeometry(this.body.geometry, 30), new LineBasicMaterial({ transparent: true }));
      this.body.add(this.edges);
    }
    this.edges.visible = true;
    this.edges.material.color.set(selected ? HIGHLIGHT : theme.textDim);
    this.edges.material.opacity = selected ? 0.9 : 0.35;
  }
}

/** The scene objects of one vehicle: root at the centre of mass, components in body axes below it. */
export class RocketObject extends Group {
  readonly parts: Part[] = [];
  readonly triangles: number;
  private readonly airframe = new Group();
  private readonly joints: Group[] = [];
  private readonly plumes: { plume: Plume; stage: number }[] = [];
  private readonly tail: number;

  constructor(mesh: VehicleMesh, motors: readonly MotorPlacement[]) {
    super();
    this.add(this.airframe);
    this.tail = meshBox(mesh).min.z;
    this.triangles = mesh.components.reduce((n, c) => n + c.faces.length / 3, 0);
    for (const component of mesh.components) {
      const part = new Part(component);
      this.parts.push(part);
      const motor = motors.find((m) => m.name === component.name);
      const parent = motor?.pivot != null ? this.joint(motor.pivot) : this.airframe;
      parent.add(part.body);
      if (component.type === "motor") this.addPlumes(part, motor, parent);
    }
  }

  setPose(pose: RocketPose | null): void {
    this.visible = pose !== null;
    if (!pose) return;
    this.position.set(...pose.position);
    this.quaternion.set(...pose.quaternion);
    this.airframe.position.z = -pose.cg;
    const turn = gimbalRotation(pose.gimbal ?? [0, 0]);
    for (const joint of this.joints) joint.quaternion.copy(turn);
    // Only the lowest stage burns while the stack is complete.
    const lowest = Math.max(...this.plumes.map((p) => p.stage));
    const burning = this.plumes.filter((p) => p.stage === lowest).length;
    for (const { plume, stage } of this.plumes) plume.setThrust(stage === lowest ? (pose.thrust ?? 0) / burning : 0);
  }

  standOnGround(): void {
    this.setPose({ position: [0, 0, -this.tail], quaternion: [0, 0, 0, 1], cg: 0 });
  }

  paint(xray: boolean, selected: string | null): void {
    for (const part of this.parts) part.paint(xray, part.name === selected);
  }

  /** A group that turns about a station and in which body coordinates still hold. */
  private joint(pivot: number): Group {
    const joint = new Group();
    joint.position.z = pivot;
    const inner = new Group();
    inner.position.z = -pivot;
    joint.add(inner);
    this.airframe.add(joint);
    this.joints.push(joint);
    return inner;
  }

  /** One flame per motor of the cluster, at the aft end of its case. */
  private addPlumes({ body }: Part, motor: MotorPlacement | undefined, parent: Group): void {
    body.geometry.computeBoundingBox();
    const { min, max } = body.geometry.boundingBox!;
    const positions = motor?.positions ?? [[(min.x + max.x) / 2, (min.y + max.y) / 2] as const];
    const across = positions.map(([x]) => x);
    const caseRadius = (max.x - min.x - (Math.max(...across) - Math.min(...across))) / 2;
    for (const [x, y] of positions) {
      const plume = new Plume(0.7 * caseRadius);
      plume.position.set(x, y, min.z);
      parent.add(plume);
      this.plumes.push({ plume, stage: motor?.stage ?? 0 });
    }
  }
}

function shadedGeometry(vertices: Float32Array, faces: Uint32Array): BufferGeometry {
  const geometry = new BufferGeometry().setAttribute("position", new BufferAttribute(vertices, 3)).setIndex(new BufferAttribute(faces, 1));
  if (faces.length / 3 <= CREASE_LIMIT) return toCreasedNormals(geometry, CREASE);
  geometry.computeVertexNormals();
  return geometry;
}

/** Extent of a vehicle in body axes. */
export function meshBox(mesh: VehicleMesh): Box3 {
  const box = new Box3();
  const point = new Vector3();
  for (const { vertices } of mesh.components) for (let i = 0; i < vertices.length; i += 3) box.expandByPoint(point.set(vertices[i]!, vertices[i + 1]!, vertices[i + 2]!));
  return box;
}
