import {
  AmbientLight, Box3, Color, DirectionalLight, HemisphereLight, MOUSE, NoToneMapping, Object3D, PCFShadowMap, PerspectiveCamera, Raycaster, Scene, Vector2, Vector3, WebGLRenderer,
  type Intersection,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { theme } from "../lib/theme";
import { heading, UP } from "./frames";

/** Looking direction of a camera: where it stands as seen from its target. */
export interface Viewpoint {
  azimuthDeg: number;
  elevationDeg: number;
}

type FrameListener = (view: SceneView) => void;

/** What a listener does before a frame: move the camera, or things that may depend on where the camera is. */
export type FramePart = "camera" | "scene";

/** Direction towards the sun: an afternoon in the south-west. */
const SUN = heading(215, 42);

/** Largest far-to-near ratio the depth buffer resolves well. */
const DEPTH_RANGE = 2e6;

/**
 * Renderer, camera, light and frame loop of one 3D view. It draws only when somebody calls
 * `invalidate`: nothing runs while nothing moves, and hidden tabs get no frames.
 */
export class SceneView {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(38, 1, 0.01, 1000);
  readonly renderer: WebGLRenderer;
  readonly controls: OrbitControls;
  readonly sun = new DirectionalLight("#FFF4E3", 2.3);
  private readonly listeners: Record<FramePart, Set<FrameListener>> = { camera: new Set(), scene: new Set() };
  private readonly shadows: boolean;
  private size = { width: 0, height: 0, pixelRatio: 1 };
  private thrifty = false;
  private frame = 0;
  private disposed = false;

  constructor(container: HTMLElement, shadows: boolean) {
    this.renderer = new WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.toneMapping = NoToneMapping; // colour maps have to look like their legend
    this.shadows = shadows;
    this.renderer.shadowMap.enabled = shadows;
    this.renderer.shadowMap.type = PCFShadowMap;
    container.append(this.renderer.domElement);

    this.scene.background = new Color(theme.bg);
    this.camera.up.copy(UP); // before the controls, which read it once
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.zoomToCursor = true;
    this.controls.mouseButtons = { LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.PAN, RIGHT: MOUSE.PAN };
    this.controls.addEventListener("change", this.invalidate);

    this.sun.position.copy(SUN).multiplyScalar(10);
    this.sun.castShadow = shadows;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0004;
    const fill = new DirectionalLight("#9CC4FF", 0.75);
    fill.position.copy(heading(60, 18));
    this.scene.add(this.sun, this.sun.target, fill, new HemisphereLight("#C5D6F2", "#30343F", 0.9), new AmbientLight("#FFFFFF", 0.25));
  }

  /** Asks for a frame. Any number of calls before the next one draw it once. */
  readonly invalidate = (): void => {
    if (!this.frame && !this.disposed) this.frame = requestAnimationFrame(this.render);
  };

  /** Calls back before every frame, for objects that follow a clock or the camera. Those that move the camera come first. */
  onFrame(listener: FrameListener, part: FramePart = "scene"): () => void {
    this.listeners[part].add(listener);
    this.invalidate();
    return () => {
      this.listeners[part].delete(listener);
      this.invalidate();
    };
  }

  /** Does without shadows and extra pixels for the time being, where a scene is too much for this computer. */
  economise(on: boolean): void {
    if (on === this.thrifty) return;
    this.thrifty = on;
    this.sun.castShadow = this.shadows && !on;
    this.resize(this.size.width, this.size.height, this.size.pixelRatio);
  }

  resize(width: number, height: number, pixelRatio: number): void {
    if (width === 0 || height === 0) return;
    this.size = { width, height, pixelRatio };
    this.renderer.setPixelRatio(this.thrifty ? 1 : pixelRatio);
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.draw(); // now, or the canvas stays blank until the next frame
  }

  /** Moves the camera so that a box fills the view. */
  fit(box: Box3, from: Viewpoint, margin = 1.15): void {
    const center = box.getCenter(new Vector3());
    const direction = heading(from.azimuthDeg, from.elevationDeg);
    const right = new Vector3().crossVectors(UP, direction).normalize();
    if (right.lengthSq() < 0.5) right.set(1, 0, 0); // from straight above
    const up = new Vector3().crossVectors(direction, right);
    const slope = Math.tan((this.camera.fov * Math.PI) / 360);
    // Far enough back for every corner, seen in perspective.
    let distance = 0.05;
    for (let i = 0; i < 8; i++) {
      const corner = new Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center);
      const across = Math.max(Math.abs(corner.dot(up)), Math.abs(corner.dot(right)) / this.camera.aspect);
      distance = Math.max(distance, corner.dot(direction) + (across * margin) / slope);
    }
    this.controls.target.copy(center);
    this.camera.position.copy(center).addScaledVector(direction, distance);
    this.controls.update();
    this.invalidate();
  }

  /** Those of the given objects, without their children, that are under the pointer, nearest first. */
  pick(event: { clientX: number; clientY: number }, objects: Object3D[]): Intersection[] {
    const box = this.renderer.domElement.getBoundingClientRect();
    const pointer = new Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2);
    const ray = new Raycaster();
    ray.setFromCamera(pointer, this.camera);
    return ray.intersectObjects(objects, false);
  }

  screenshot(): Promise<Blob> {
    this.draw(); // the browser clears the buffer after showing it, so read it right after drawing
    return new Promise((resolve, reject) =>
      this.renderer.domElement.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("the browser returned no image"))), "image/png"),
    );
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frame);
    this.controls.dispose();
    this.scene.traverse(disposeObject);
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }

  private readonly render = (): void => {
    this.frame = 0;
    this.controls.update(); // keeps calling invalidate while the damping runs out
    this.draw();
  };

  private draw(): void {
    if (this.disposed) return;
    this.listeners.camera.forEach((listener) => listener(this));
    const distance = this.camera.position.distanceTo(this.controls.target);
    this.camera.near = Math.min(Math.max(distance * 0.02, 0.004), 20);
    this.camera.far = this.camera.near * DEPTH_RANGE;
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(); // labels are placed with it, before the renderer would do this
    this.listeners.scene.forEach((listener) => listener(this));
    this.aimSun(distance);
    this.renderer.render(this.scene, this.camera);
  }

  /** Shadows are computed for the surroundings of the target only, or they would be blurred over the whole range. */
  private aimSun(distance: number): void {
    if (!this.sun.castShadow) return;
    const reach = Math.min(Math.max(distance * 0.8, 1.5), 60);
    const shadow = this.sun.shadow.camera;
    this.sun.target.position.copy(this.controls.target);
    this.sun.position.copy(SUN).multiplyScalar(reach * 3).add(this.controls.target);
    shadow.left = shadow.bottom = -reach;
    shadow.right = shadow.top = reach;
    shadow.near = reach * 0.5;
    shadow.far = reach * 6;
    shadow.updateProjectionMatrix();
  }
}

/** Frees the GPU memory of one object. */
export function disposeObject(object: Object3D): void {
  const { geometry, material } = object as Object3D & { geometry?: { dispose(): void }; material?: { dispose(): void } | { dispose(): void }[] };
  geometry?.dispose();
  (Array.isArray(material) ? material : [material]).forEach((m) => m?.dispose());
}
