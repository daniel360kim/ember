import { ConeGeometry, CylinderGeometry, Group, Mesh, MeshBasicMaterial, Quaternion, Vector3 } from "three";
import { theme } from "../lib/theme";
import { NOSE, type Vec3 } from "./frames";
import { useSceneFrame, useSceneObject } from "./Viewer";

interface ArrowProps {
  /** Read before every frame; null hides the arrow. `vector` is in metres of the scene, so scale forces first. */
  arrow: () => { from: Vec3; vector: Vec3 } | null;
  color?: string;
  /** Thickness on the screen, relative to normal. */
  weight?: number;
}

/** A vector: wind, velocity, a force. Its length is to scale, its thickness follows the zoom. */
export function Arrow({ arrow, color = theme.text, weight = 1 }: ArrowProps) {
  const group = useSceneObject(() => {
    const material = new MeshBasicMaterial({ color });
    const shaft = new Mesh(new CylinderGeometry(1, 1, 1, 12).rotateX(Math.PI / 2).translate(0, 0, 0.5), material);
    const head = new Mesh(new ConeGeometry(1, 1, 16).rotateX(Math.PI / 2).translate(0, 0, -0.5), material);
    return new Group().add(shaft, head);
  }, [color]);

  useSceneFrame(({ camera }) => {
    if (!group) return;
    const value = arrow();
    const vector = value && new Vector3(...value.vector);
    const length = vector?.length() ?? 0;
    group.visible = length > 1e-6;
    if (!value || !vector || !group.visible) return;
    const [shaft, head] = group.children as [Mesh, Mesh];
    group.position.set(...value.from);
    group.quaternion.copy(new Quaternion().setFromUnitVectors(NOSE, vector.divideScalar(length)));
    const across = camera.position.distanceTo(group.position) * Math.tan((camera.fov * Math.PI) / 360); // half the height of the picture there, m
    const radius = Math.min(0.007 * weight * across, 0.12 * length);
    const tip = Math.min(9 * radius, 0.5 * length);
    shaft.scale.set(radius, radius, length - tip);
    head.scale.set(3 * radius, 3 * radius, tip);
    head.position.z = length;
  });
  return null;
}
