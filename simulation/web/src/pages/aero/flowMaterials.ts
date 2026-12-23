import { Color, DataTexture, DataUtils, DoubleSide, HalfFloatType, LinearFilter, RGBAFormat, RGFormat, ShaderMaterial, SRGBColorSpace } from "three";
import { colormap, type ColormapName, type ColorScale } from "../../lib/color";
import { spread } from "./flow";

/**
 * Materials that carry numbers to the fragment shader and look the colour up there: between two
 * points the number is interpolated, not the colour, and another scale only changes uniforms.
 */

const STEPS = 256;

/** Uniforms `map`, `low` and `high`, and the lookup that uses them. */
const colorLookup = /* glsl */ `
  uniform sampler2D map;
  uniform float low, high;
  vec3 colorOf(float value) {
    float t = clamp((value - low) / (high - low), 0.0, 1.0);
    return texture2D(map, vec2((t * ${STEPS - 1}.0 + 0.5) / ${STEPS}.0, 0.5)).rgb;
  }`;

function mapTexture(name: ColormapName): DataTexture {
  const texture = new DataTexture(colormap(name).bytes(), STEPS, 1, RGBAFormat);
  texture.colorSpace = SRGBColorSpace;
  texture.magFilter = texture.minFilter = LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

/** three.js frees textures only when asked to. */
function owns(material: ShaderMaterial, texture: DataTexture): DataTexture {
  material.addEventListener("dispose", () => texture.dispose());
  return texture;
}

/** Shows a material's values in this scale from the next frame on. */
export function applyScale(material: ShaderMaterial, { map, min, max }: ColorScale): void {
  const { uniforms } = material;
  if (material.userData.map !== map) {
    (uniforms.map!.value as DataTexture | null)?.dispose();
    uniforms.map!.value = owns(material, mapTexture(map));
    material.userData.map = map;
  }
  uniforms.low!.value = min;
  uniforms.high!.value = max;
}

const scaleUniforms = () => ({ map: { value: null }, low: { value: 0 }, high: { value: 1 } });

/** What a corner without a value holds; NaN does not survive every graphics driver. */
export const UNKNOWN = -1e9;

/** Surface pressure, from the attribute `value`. Shaded just enough to see the shape, so that colours match their legend. */
export function surfaceMaterial(): ShaderMaterial {
  return new ShaderMaterial({
    side: DoubleSide, // some solvers leave out the base
    uniforms: { ...scaleUniforms(), plain: { value: new Color("#59627A") }, inside: { value: new Color("#1A202C") } },
    vertexShader: /* glsl */ `
      attribute float value;
      varying float number;
      varying vec3 facing, toEye;
      void main() {
        vec4 p = modelViewMatrix * vec4(position, 1.0);
        number = value;
        facing = normalMatrix * normal;
        toEye = -p.xyz;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: /* glsl */ `
      ${colorLookup}
      uniform vec3 plain, inside;
      varying float number;
      varying vec3 facing, toEye;
      void main() {
        vec3 color = number > ${UNKNOWN.toExponential()} * 0.5 ? colorOf(number) : plain;
        color *= 0.66 + 0.34 * abs(dot(normalize(facing), normalize(toEye)));
        gl_FragColor = vec4(gl_FrontFacing ? color : inside, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

/** Layers of points inside the body that take the colour of their neighbours; the body covers them. */
const SPREAD = 2;

/**
 * A field on a grid, drawn on a plane whose texture coordinates run over the centres of its
 * points. Nothing is drawn where there is no flow. `line` marks one value, such as Mach 1.
 */
export function sliceMaterial(values: Float32Array, columns: number, rows: number, line: number | null): ShaderMaterial {
  const wide = spread(values, columns, rows, SPREAD + 1);
  const known = spread(values, columns, rows, SPREAD);
  const texels = new Uint16Array(2 * columns * rows);
  for (let i = 0; i < columns * rows; i++) {
    texels[2 * i] = DataUtils.toHalfFloat(Number.isNaN(wide[i]!) ? 0 : wide[i]!);
    texels[2 * i + 1] = DataUtils.toHalfFloat(Number.isNaN(known[i]!) ? 0 : 1);
  }
  const field = new DataTexture(texels, columns, rows, RGFormat, HalfFloatType);
  field.magFilter = field.minFilter = LinearFilter;
  field.needsUpdate = true;
  const material = new ShaderMaterial({
    side: DoubleSide,
    // Behind the lines drawn in the same plane.
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    uniforms: { ...scaleUniforms(), field: { value: field }, line: { value: line ?? UNKNOWN } },
    vertexShader: /* glsl */ `
      varying vec2 at;
      void main() {
        at = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      ${colorLookup}
      uniform sampler2D field;
      uniform float line;
      varying vec2 at;
      void main() {
        vec2 found = texture2D(field, at).rg;
        if (found.g < 0.5) discard;
        vec3 color = colorOf(found.r);
        float away = abs(found.r - line) / max(fwidth(found.r), 1e-6);
        color = mix(vec3(1.0), color, smoothstep(0.7, 1.7, away));
        gl_FragColor = vec4(color, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  owns(material, field);
  return material;
}
