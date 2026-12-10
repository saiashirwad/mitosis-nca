import { alpha, circle, group, line, mix, polygon, scene, shape, shown, span, text, track } from "svjeez";
import type { Vec } from "svjeez";
import { depth01, depthFill, sans, theme, view } from "./lib.ts";
import type { Rollout } from "./lib.ts";
import bunnyData from "../data/bunny.json";

const bunny = bunnyData as unknown as Rollout;
const W = 720;
const H = 268;
const DURATION = 11;
const S = 92;
const PANEL_Y = 108;
const XS = [90, 270, 450, 630] as const;
const project = view(0.85, 0.25, S);
const px = (v: number): number => Math.round(v * 10) / 10;
const place = (p: readonly [number, number, number]): Vec => {
  const s = project(p);

  return [px(s.x), px(s.y)];
};

// Beats, in seconds.
const T_POINTS = 1.4;
const T_TISSUE = 3.2;
const T_CELLS = 5.0;
const T_END = 10.3;
const growTime = (step: number): number =>
  T_CELLS + 0.3 + Math.min(step, 24) * 0.1 + Math.max(0, step - 24) * 0.012;

const whole = (from: number) => shown(span(from, T_END - from), { fade: 0.4 });

const depthSorted = <T extends readonly [number, number, number]>(pts: ReadonlyArray<T>) =>
  pts.map((p) => ({ p, d: project(p).depth })).sort((a, b) => a.d - b.d);

// 1. the mesh: stored surface samples, drawn as a soft clay silhouette
const mesh = depthSorted(bunny.mesh ?? []).map(({ p, d }) =>
  shape({
    geometry: circle(5.2),
    at: place(p),
    fill: mix(theme.background, theme.text, 0.13 + 0.14 * depth01(d)),
  }),
);

// 2. the 256 points the model is given
const points = depthSorted(bunny.points).map(({ p, d }, i) => ({ p, d, i }));

// 3. the tissue map: soft occupancy, radius 0.095 around every point
const blobs = (strength: number) =>
  bunny.points.flatMap((p) => [
    shape({ geometry: circle(0.095 * S * 1.35), at: place(p), fill: alpha(theme.tissue, 0.07 * strength) }),
    shape({ geometry: circle(0.095 * S * 0.8), at: place(p), fill: alpha(theme.tissue, 0.12 * strength) }),
  ]);

// 4. the cells: the real rollout's growth, one frame per keyframe
const cut = bunny.cutFrame;
const frameTime = (f: number): number => growTime(bunny.keyStates[f] ?? 0);
const cells = bunny.cells
  .filter((c) => c.b < cut)
  .map((c) => {
    const upto = Math.min(c.xyz.length, cut - c.b);
    const xyz = c.xyz.slice(0, upto);
    const final = project(xyz[upto - 1]!);
    const level = Math.max(0, Math.min(4, Math.round(((final.depth + 0.55) / 1.1) * 4)));
    const born = frameTime(c.b);
    const pos: [number, Vec][] = [];
    const size: [number, number][] = [[0, 0]];

    if (c.from) {
      const w = Math.min(0.25, born - frameTime(c.b - 1));

      pos.push([0, place(c.from)], [born - w, place(c.from)]);
      size.push([born - w, 0], [born, 1]);
    } else {
      pos.push([0, place(xyz[0]!)]);
      size.push([T_CELLS + 0.1, 0], [T_CELLS + 0.4, 1]);
    }
    xyz.forEach((p, i) => pos.push([frameTime(c.b + i), place(p)]));
    size.push([T_END - 0.5, 1], [T_END, 0]);

    const strict = <T,>(ks: [number, T][]) => {
      const out: [number, T][] = [];

      for (const [t, v] of ks) {
        const last = out.at(-1);

        if (!last || t > last[0] + 1e-3) out.push([t, v]);
        else last[1] = v;
      }

      return out;
    };

    return { final, level, pos: strict(pos), size: strict(size) };
  })
  .sort((a, b) => a.final.depth - b.final.depth);

const head = (to: Vec, from: number) => [
  shape({
    geometry: line([to[0] - 22, to[1]], [to[0], to[1]]),
    stroke: { paint: theme.line, width: 1.6, cap: "round" },
    draw: track(0).to(1, span(from, 0.4)).to(0, span(T_END - 0.4, 0.4)),
  }),
  shape({
    geometry: polygon([to[0] + 4, to[1]], [to[0] - 3, to[1] - 4.5], [to[0] - 3, to[1] + 4.5]),
    fill: theme.line,
    opacity: whole(from + 0.3),
  }),
];

const label = (x: number, title: string, note: string, from: number) => [
  text({ at: [x, 218], size: 13, weight: 600, fill: theme.text, anchor: "center", opacity: whole(from) }, title),
  text({ at: [x, 235], size: 10.5, fill: theme.muted, anchor: "center", opacity: whole(from) }, note),
];

export default scene(
  {
    fonts: { sans },
    size: [W, H],
    duration: DURATION,
    title: "Drop a mesh, it grows",
    desc: "A mesh is sampled into 256 points, the points become a soft tissue map, and a single cell divides into 256 cells that grow into that map.",
    theme,
    still: 9,
  },
  (canvas) => [
    shape({ geometry: canvas.rect, fill: theme.background }),
    group({ at: [XS[0], PANEL_Y], opacity: whole(0.2) }, mesh),
    ...head([XS[0] + 88, PANEL_Y], 1.0),
    group(
      { at: [XS[1], PANEL_Y] },
      points.map(({ p, d, i }) =>
        shape({
          geometry: circle(2.6),
          at: place(p),
          fill: mix(theme.background, theme.focus, 0.5 + 0.5 * depth01(d)),
          scale: track(0)
            .to(1, span(T_POINTS + (i / 256) * 1.1, 0.3))
            .to(0, span(T_END - 0.4, 0.4)),
        }),
      ),
    ),
    ...head([XS[1] + 88, PANEL_Y], T_TISSUE - 0.4),
    group({ at: [XS[2], PANEL_Y], opacity: whole(T_TISSUE) }, blobs(0.85)),
    group(
      { at: [XS[2], PANEL_Y] },
      points.map(({ p, d }) =>
        shape({
          geometry: circle(1.8),
          at: place(p),
          fill: mix(theme.background, theme.tissue, 0.55 + 0.45 * depth01(d)),
          opacity: whole(T_TISSUE),
        }),
      ),
    ),
    ...head([XS[2] + 88, PANEL_Y], T_CELLS - 0.4),
    group({ at: [XS[3], PANEL_Y], opacity: whole(T_CELLS - 0.2) }, blobs(0.6)),
    group(
      { at: [XS[3], PANEL_Y] },
      cells.map((c) =>
        shape({
          geometry: circle(2.4 + c.level * 0.3),
          at: track<Vec>(c.pos),
          scale: track(c.size),
          fill: depthFill(c.level, 5),
        }),
      ),
    ),
    ...label(XS[0], "mesh", "any .glb, .obj, .ply", 0.4),
    ...label(XS[1], "256 points", "sampled on the surface", T_POINTS),
    ...label(XS[2], "tissue map", "a soft blob per point", T_TISSUE),
    ...label(XS[3], "cells", "grow into the tissue", T_CELLS),
  ],
);
