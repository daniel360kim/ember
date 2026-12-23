/**
 * Design tokens for code that draws on a canvas or in WebGL and cannot use CSS variables.
 * The values are those of styles/tokens.css; theme.test.ts fails when they drift apart.
 */
export const theme = {
  bg: "#0B0E14",
  surface: "#11151E",
  card: "#161B26",
  borderSoft: "#1B2130",
  border: "#232A38",
  borderStrong: "#2C3547",
  text: "#E6EAF2",
  textDim: "#8B94A7",
  textDisabled: "#4A5264",
  accent: "#33D6FF",
  ember: "#FF7A2E",
  ok: "#3DDC97",
  warn: "#FFB454",
  danger: "#FF5C5C",
} as const;

/**
 * Categorical series colours in their fixed order. Give an entity its colour once (x is
 * always the first, y the second) and keep it when other series are hidden. In scatter
 * plots, where any two marks can touch, only the first three stay distinguishable to
 * colour-blind readers.
 */
export const SERIES = ["#009FD6", "#E0489F", "#CF7D14", "#00A878", "#8A7BF0", "#74A800"] as const;

export const SANS = '"Inter", system-ui, sans-serif';
export const MONO = '"JetBrains Mono", Menlo, Consolas, monospace';

/** "#RRGGBB" with an opacity, for canvas fills. */
export function withAlpha(hex: string, alpha: number): string {
  const byte = Math.round(Math.min(Math.max(alpha, 0), 1) * 255);
  return hex + byte.toString(16).padStart(2, "0");
}
