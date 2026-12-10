import { alpha, circle, count, group, line, mix, numeral, run, scene, shape, shown, span, text, track } from "svjeez";
import type { Vec } from "svjeez";
import { sans, theme, view } from "./lib.ts";
import type { Rollout } from "./lib.ts";
import bunny from "../data/bunny.json";
import helix from "../data/helix.json";
import trefoil from "../data/trefoil.json";

const W = 720;
const H = 298;
const DURATION = 11;
const LEVELS = 5;
const PANEL_Y = 114;
const SCALE = 128;

// Seconds. Cells divide for 24 steps (0.11 s each), then settle; a slab is cut at T_CUT.
const T_CUT = 5.7;
const T_REGROW = 6.4;
const T_END = 10.3;

const growTime = (step: number): number =>
  0.35 + Math.min(step, 24) * 0.11 + Math.max(0, step - 24) * 0.022;
const regrowTime = (step: number): number =>
  T_REGROW + Math.min(step, 10) * 0.11 + Math.max(0, step - 10) * 0.03;

const px = (v: number): number => Math.round(v);

type Keys<T> = [number, T][];

/** Keys must be strictly increasing in time: later keys at the same time win. */
const strictly = <T,>(keys: Keys<T>): Keys<T> => {
  const out: Keys<T> = [];

  for (const [t, v] of keys) {
    const last = out.at(-1);

    if (!last || t > last[0] + 1e-3) out.push([t, v]);
    else last[1] = v;
  }

  return out;
};

const panel = (data: Rollout, cx: number, yaw: number, pitch: number) => {
  const project = view(yaw, pitch, SCALE);
  const cutStep = data.keyStates[data.cutFrame] ?? 0;
  const last = data.keyStates.length - 1;
  const frameTime = (f: number): number => {
    const step = data.keyStates[f] ?? 0;

    if (f < data.cutFrame) return growTime(step);

    return f === data.cutFrame ? T_CUT + 0.05 : regrowTime(step - cutStep);
  };
  const at = (p: readonly [number, number, number]): Vec => {
    const s = project(p);

    return [px(s.x), px(s.y)];
  };

  const depths = data.cells.map((c) => project(c.xyz[c.xyz.length - 1]!).depth);
  const [dMin, dMax] = [Math.min(...depths), Math.max(...depths)];

  const cells = data.cells.map((c) => {
    const final = project(c.xyz[c.xyz.length - 1]!);
    const level = Math.round(((final.depth - dMin) / (dMax - dMin)) * (LEVELS - 1));
    const sliced = c.d === data.cutFrame;
    const born = frameTime(c.b);
    const pos: Keys<Vec> = [];
    const size: Keys<number> = [[0, 0]];

    if (c.from) {
      // bud: appear on the parent, then slide out to the cell's own place
      const w = Math.min(0.3, born - frameTime(c.b - 1));

      pos.push([0, at(c.from)], [born - w, at(c.from)]);
      size.push([born - w, 0], [born, 1]);
    } else {
      pos.push([0, at(c.xyz[0]!)]);
      size.push([0.25, 0], [0.55, 1]);
    }

    c.xyz.forEach((p, i) => {
      const f = c.b + i;
      if (f === data.cutFrame && !sliced) pos.push([T_CUT, at(c.xyz[i - 1]!)]);
      pos.push([frameTime(f), at(p)]);
    });

    const rest = at(c.xyz[c.xyz.length - 1]!);

    if (sliced) {
      // the slab drifts away and shrinks
      pos.push([T_CUT, rest], [T_CUT + 0.6, [rest[0] + 14, rest[1] + 8]]);
      size.push([T_CUT, 1], [T_CUT + 0.6, 0]);
    } else {
      size.push([T_END - 0.5, 1], [T_END, 0]);
    }

    return { level, depth: final.depth, pos: strictly(pos), size: strictly(size) };
  });

  const cutX = project([data.cutX, 0, 0]).x;
  const counter = track<number>(
    strictly<number>([
      [0, 1],
      ...data.counts.map((n, f): [number, number] => [frameTime(f), n]),
      [T_CUT, data.counts[data.cutFrame - 1] ?? 256],
      [T_END - 0.5, data.counts[last] ?? 256],
      [T_END, 1],
    ]).sort((a, b) => a[0] - b[0]),
  );

  const ghost = data.points.flatMap((p) => {
    const at0 = at(p);

    return [
      shape({ geometry: circle(0.095 * SCALE * 1.2), at: at0, fill: alpha(theme.tissue, 0.022) }),
      shape({ geometry: circle(0.095 * SCALE * 0.7), at: at0, fill: alpha(theme.tissue, 0.032) }),
    ];
  });

  return { counter, node: group({ at: [cx, PANEL_Y] }, [
    ...ghost,
    ...cells
      .sort((a, b) => a.depth - b.depth)
      .map((c) =>
        shape({
          geometry: circle(2 + c.level * 0.6),
          at: track<Vec>(c.pos),
          scale: track(c.size),
          fill: mix(theme.background, theme.cell, 0.22 + (0.78 * c.level) / (LEVELS - 1)),
        }),
      ),
    shape({
      geometry: line([cutX, -100], [cutX, 100]),
      stroke: { paint: theme.accent, width: 1.2, dash: [3, 4], cap: "round" },
      opacity: shown(span(T_CUT - 0.3, 1)),
    }),
    text({ at: [0, 134], size: 14, weight: 600, fill: theme.text, anchor: "center" }, data.name),
  ]) };
};

const panels = [
  panel(bunny as unknown as Rollout, 120, 0.85, 0.25),
  panel(helix as unknown as Rollout, 360, 0, 0.02),
  panel(trefoil as unknown as Rollout, 600, 0, 0.12),
];

const caption = (words: string, when: ReturnType<typeof span>) =>
  text({ at: [W / 2, 286], size: 12.5, fill: theme.muted, anchor: "center", opacity: shown(when) }, [
    run({ fill: theme.text, weight: 600 }, count(panels[0]!.counter, { format: numeral({ decimals: 0 }), rate: 12 })),
    " cells  ·  " + words,
  ]);

export default scene(
  {
    fonts: { sans },
    size: [W, H],
    duration: DURATION,
    title: "One cell grows into a shape, then regrows after a cut",
    desc: "A bunny, a helix and a trefoil knot each grow from a single cell into 256 cells, have a slab cut off, and regrow it with the same rule.",
    theme,
    still: 5,
  },
  (canvas) => [
    shape({ geometry: canvas.rect, fill: theme.background }),
    ...panels.map((p) => p.node),
    shape({ geometry: line([W / 2 - 150, 264], [W / 2 + 150, 264]), stroke: { paint: theme.line, width: 1 }, opacity: 0.4 }),
    caption("growing from one cell", span(0.2, 4.9)),
    caption("a slab is cut off", span(5.2, 1.3)),
    caption("the same rule regrows it", span(6.5, 3.6)),
  ],
);
