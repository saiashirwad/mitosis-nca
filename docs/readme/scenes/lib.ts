import { alpha, mix, tokens } from "svjeez";
import { google } from "@svjeez/fonts";

/** Light and dark tokens; backgrounds match GitHub's default themes so the figure sits flush. */
export const theme = tokens({
  light: {
    background: "#FFFFFF",
    surface: "#F6F8FA",
    border: "#D0D7DE",
    line: "#8C959F",
    muted: "#59636E",
    text: "#1F2328",
    cell: "#0969DA",
    tissue: "#2DA44E",
    accent: "#D1242F",
    focus: "#8250DF",
  },
  dark: {
    background: "#0D1117",
    surface: "#151B23",
    border: "#30363D",
    line: "#6E7681",
    muted: "#9198A1",
    text: "#E6EDF3",
    cell: "#58A6FF",
    tissue: "#3FB950",
    accent: "#FF7B72",
    focus: "#A371F7",
  },
});

export const sans = await google.family("Geist", [{ weight: 400 }, { weight: 600 }], {
  ligatures: false,
});

/** Cell fill by depth level: far cells fade into the background, near cells are the full accent. */
export const depthFill = (level: number, levels: number) =>
  mix(theme.background, theme.cell, 0.38 + (0.62 * level) / (levels - 1));

export { alpha, mix };

export type Vec3 = readonly [number, number, number];

export interface Cell {
  readonly b: number;
  readonly d: number;
  readonly from: Vec3 | null;
  readonly xyz: ReadonlyArray<Vec3>;
}

export interface Rollout {
  readonly name: string;
  readonly keyStates: ReadonlyArray<number>;
  readonly cutFrame: number;
  readonly cutX: number;
  readonly counts: ReadonlyArray<number>;
  readonly points: ReadonlyArray<Vec3>;
  readonly mesh?: ReadonlyArray<Vec3> | null;
  readonly cells: ReadonlyArray<Cell>;
}

/** Orthographic view: yaw about the vertical (y) axis, then pitch down onto the shape. */
export const view = (yaw: number, pitch: number, scale: number) => {
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];

  return ([x, y, z]: Vec3): { x: number; y: number; depth: number } => {
    const xr = x * cy + z * sy;
    const zr = -x * sy + z * cy;

    return { x: xr * scale, y: -(y * cp - zr * sp) * scale, depth: y * sp + zr * cp };
  };
};

/** 0 (far) to 1 (near) for a projected depth. */
export const depth01 = (depth: number): number => Math.max(0, Math.min(1, (depth + 0.55) / 1.1));
