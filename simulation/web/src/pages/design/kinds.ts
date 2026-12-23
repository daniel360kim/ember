import {
  AvionicsIcon, BatteryIcon, CouplerIcon, FinIcon, LugIcon, MassIcon, MotorIcon, NoseConeIcon, ParachuteIcon, RingIcon, StreamerIcon, TransitionIcon, TubeIcon, type Icon,
} from "../../ui";
import type { Component } from "./places";

export type ComponentType = Exclude<Component, { motor: unknown }>["type"] | "motor";

interface Kind {
  label: string;
  icon: Icon;
  /** Name of its model in the vehicle schema. */
  model: string;
  /** Fields people change most, in this order; the inspector shows them first. */
  lead: readonly string[];
}

export const KINDS: Record<ComponentType, Kind> = {
  nose_cone: { label: "Nose cone", icon: NoseConeIcon, model: "NoseCone", lead: ["shape", "length", "diameter", "wall_thickness"] },
  body_tube: { label: "Body tube", icon: TubeIcon, model: "BodyTube", lead: ["length", "diameter", "wall_thickness"] },
  transition: { label: "Transition", icon: TransitionIcon, model: "Transition", lead: ["shape", "length", "fore_diameter", "aft_diameter", "wall_thickness"] },
  fin_set: { label: "Fins", icon: FinIcon, model: "FinSet", lead: ["count", "shape", "root_chord", "tip_chord", "span", "sweep", "thickness", "parent", "placement"] },
  launch_lug: { label: "Launch lug", icon: LugIcon, model: "LaunchLug", lead: ["diameter", "wall_thickness", "length", "count", "parent", "placement"] },
  rail_buttons: { label: "Rail buttons", icon: LugIcon, model: "RailButtons", lead: ["spacing", "diameter", "height", "mass", "parent", "placement"] },
  protuberance: { label: "Protuberance", icon: MassIcon, model: "Protuberance", lead: ["frontal_area", "cd", "length", "mass", "angle_deg", "parent", "placement"] },
  inner_tube: { label: "Inner tube", icon: CouplerIcon, model: "InnerTube", lead: ["length", "diameter", "wall_thickness", "parent", "placement"] },
  bulkhead: { label: "Bulkhead or ring", icon: RingIcon, model: "Bulkhead", lead: ["diameter", "inner_diameter", "thickness", "count", "spacing", "parent", "placement"] },
  mass: { label: "Mass", icon: MassIcon, model: "MassPart", lead: ["mass", "kind", "parent", "placement", "length", "diameter"] },
  parachute: { label: "Parachute", icon: ParachuteIcon, model: "Parachute", lead: ["diameter", "cd", "mass", "trigger", "parent", "placement", "line_length"] },
  streamer: { label: "Streamer", icon: StreamerIcon, model: "Streamer", lead: ["length", "width", "mass", "trigger", "parent", "placement"] },
  motor: { label: "Motor mount", icon: MotorIcon, model: "MotorMount", lead: ["station"] },
};

export const typeOf = (component: Component): ComponentType => ("type" in component ? component.type : "motor");

const MASS_ICONS: Record<string, Icon> = { avionics: AvionicsIcon, battery: BatteryIcon, recovery: ParachuteIcon };

export function iconOf(component: Component): Icon {
  const type = typeOf(component);
  return (type === "mass" && MASS_ICONS[(component as { kind: string }).kind]) || KINDS[type].icon;
}

/** Types whose mass is a plain field, so that weighing them means changing it. */
export const hasOwnMass = (component: Component): boolean => "mass" in component;
