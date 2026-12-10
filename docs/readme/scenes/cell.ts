import { alpha, circle, ease, group, line, mix, polygon, radial, rect, scene, shape, shown, span, text, timeline, track } from "svjeez";
import type { Vec } from "svjeez";
import { sans, theme } from "./lib.ts";

const W = 720;
const H = 336;
const t = timeline({ sense: 2.6, decide: 2, act: 2.8, rest: 1.1 });
const all = span(0, 7.4); // sense, decide and act as one continuous window

// Left: the cell's view. Centre of the highlighted cell and its neighbourhood radius.
const C: Vec = [128, 152];
const R = 64;
const D = 25; // probe offset, drawn to scale with the cell spacing
const CELL = 8;

// Cells sit on a jittered hex lattice; the tissue extends beyond them to the right.
const lattice = (): Vec[] => {
  const out: Vec[] = [];
  let seed = 7;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296 - 0.5) * 5;

  for (let row = -4; row <= 4; row++) {
    for (let col = -4; col <= 4; col++) {
      const x = C[0] + col * 29 + (row % 2) * 14.5 + rnd();
      const y = C[1] + row * 25 + rnd();
      const dist = Math.hypot(x - C[0], y - C[1]);

      if (dist > 26 && dist < 100 && x < C[0] + 44) out.push([Math.round(x), Math.round(y)]);
    }
  }

  return out;
};
const cells = lattice();
const near = cells.filter(([x, y]) => Math.hypot(x - C[0], y - C[1]) < R - 3);

const blob = (cx: number, cy: number, rx: number, ry: number) =>
  Array.from({ length: 6 }, (_, i) =>
    shape({
      geometry: circle(1),
      at: [cx, cy],
      scale: [rx * (1 - i * 0.15), ry * (1 - i * 0.15)],
      fill: alpha(theme.tissue, 0.055),
    }),
  );

const probes: Vec[] = [
  [0, 0],
  [D, 0],
  [-D, 0],
  [0, -D],
  [0, D],
  [-15, 11],
  [15, -11],
];
const occupancy = ([x, y]: Vec): number => {
  const [px, py] = [C[0] + x - 150, C[1] + y - 150];

  return Math.max(0.12, Math.min(1, Math.exp(-((px / 120) ** 2 + (py / 95) ** 2) * 1.2)));
};

const sense = [
  ...near.map(([x, y], i) =>
    shape({
      geometry: line(C, [x, y]),
      stroke: { paint: alpha(theme.focus, 0.55), width: 1.2, cap: "round" },
      draw: track(0).to(1, t.sense.at(0.55 + i * 0.05, 0.4)).to(0, t.rest.at(0.1, 0.4)),
    }),
  ),
];

const probeLayer = group([
  shape({
    geometry: line([-D, 0], [D, 0]),
    stroke: { paint: alpha(theme.text, 0.45), width: 1 },
    draw: track(0).to(1, t.sense.at(1.4, 0.5)).to(0, t.rest.at(0.1, 0.4)),
    at: C,
  }),
  shape({
    geometry: line([0, -D], [0, D]),
    stroke: { paint: alpha(theme.text, 0.45), width: 1 },
    draw: track(0).to(1, t.sense.at(1.4, 0.5)).to(0, t.rest.at(0.1, 0.4)),
    at: C,
  }),
  shape({
    geometry: line([-15, 11], [15, -11]),
    stroke: { paint: alpha(theme.text, 0.45), width: 1 },
    draw: track(0).to(1, t.sense.at(1.5, 0.5)).to(0, t.rest.at(0.1, 0.4)),
    at: C,
  }),
  ...probes.map((p, i) =>
    shape({
      geometry: circle(4),
      at: [C[0] + p[0], C[1] + p[1]],
      fill: alpha(theme.tissue, 0.25 + 0.75 * occupancy(p)),
      stroke: { paint: theme.text, width: 1.2 },
      scale: track(0).to(1, t.sense.at(1.3 + i * 0.1, 0.3), { curve: ease.pop }).to(0, t.rest.at(0.1, 0.4)),
    }),
  ),
]);

// Right: the shared MLP and three actions.
const BOX = { x: 332, y: 104, w: 122, h: 112 };
const boxMid = BOX.y + BOX.h / 2;
const layers = [3, 4, 3];
const net = layers.flatMap((n, col) =>
  Array.from({ length: n }, (_, k): { p: Vec; col: number } => ({
    p: [BOX.x + 30 + col * 31, BOX.y + 30 + (k - (n - 1) / 2) * 11],
    col,
  })),
);
const wires = net.flatMap((a) =>
  net.filter((b) => b.col === a.col + 1).map((b) =>
    shape({ geometry: line(a.p, b.p), stroke: { paint: theme.line, width: 0.8 }, opacity: 0.35 }),
  ),
);

const arrowHead = (to: Vec, color: Parameters<typeof shape>[0]["fill"], when: ReturnType<typeof span>) =>
  shape({
    geometry: polygon([to[0], to[1]], [to[0] - 7, to[1] - 4], [to[0] - 7, to[1] + 4]),
    fill: color,
    opacity: shown(when, { fade: 0.2 }),
  });

const flow = (from: Vec, to: Vec, off: number, dur: number, color = theme.focus) => {
  const when = t.decide.at(off, dur);

  return [
  shape({
    geometry: line(from, [to[0] - 6, to[1]]),
    stroke: { paint: color, width: 1.8, cap: "round" },
    draw: track(0).to(1, when),
    opacity: shown(all, { fade: 0.25 }),
  }),
  shape({
    geometry: polygon(to, [to[0] - 7, to[1] - 4], [to[0] - 7, to[1] + 4]),
    fill: color,
    opacity: track(0).to(1, t.decide.at(off + dur, 0.12)).to(0, t.act.at(-0.3, 0.3)),
  }),
  ];
};

const PILLS = [
  { y: 64, label: "move", note: "step toward tissue", when: t.act.at(0.2, 0.7) },
  { y: 152, label: "divide", note: "bud a daughter", when: t.act.at(1.0, 0.9) },
  { y: 240, label: "update state", note: "what to remember", when: t.act.at(1.9, 0.7) },
] as const;
const PX = 524;
const PW = 176;

const icon = (kind: string, at: Vec) => {
  const ink = { paint: theme.text, width: 1.6, cap: "round", join: "round" } as const;

  if (kind === "move")
    return group({ at }, [
      shape({ geometry: line([-9, 0], [8, 0]), stroke: ink }),
      shape({ geometry: line([2, -5], [8, 0], [2, 5]), stroke: ink }),
    ]);
  if (kind === "divide")
    return group({ at }, [
      shape({ geometry: circle(6), at: [-4, 0], stroke: ink }),
      shape({ geometry: circle(3.2), at: [8, -1], fill: theme.text }),
    ]);

  return group({ at }, [
    shape({ geometry: rect(3.5, 7, { radius: 1 }), at: [-9, -2], fill: theme.text }),
    shape({ geometry: rect(3.5, 13, { radius: 1 }), at: [-3, -8], fill: theme.text }),
    shape({ geometry: rect(3.5, 10, { radius: 1 }), at: [3, -5], fill: theme.text }),
    shape({ geometry: rect(3.5, 5, { radius: 1 }), at: [9, 0], fill: theme.text }),
  ]);
};

const pills = PILLS.flatMap((p) => [
  shape({
    geometry: rect(PW, 50, { radius: 10 }),
    at: [PX, p.y],
    fill: theme.surface,
    stroke: { paint: theme.line, width: 1 },
  }),
  shape({
    geometry: rect(PW, 50, { radius: 10 }),
    at: [PX, p.y],
    fill: alpha(theme.focus, 0.1),
    stroke: { paint: theme.focus, width: 1.6 },
    opacity: shown(p.when.at(0, 1.1), { fade: 0.25 }),
  }),
  icon(p.label, [PX + 26, p.y + 25]),
  text({ at: [PX + 50, p.y + 22], size: 13, weight: 600, fill: theme.text }, p.label),
  text({ at: [PX + 50, p.y + 38], size: 10.5, fill: theme.muted }, p.note),
]);

const stage = (label: string, x: number, when: ReturnType<typeof span>) => [
  text({ at: [x, 318], size: 12, weight: 600, fill: theme.muted, anchor: "center" }, label),
  text({ at: [x, 318], size: 12, weight: 600, fill: theme.focus, anchor: "center", opacity: shown(when, { fade: 0.3 }) }, label),
];

// Where the highlighted cell ends up: it drifts, and a daughter buds off.
const ME: Vec = [C[0] + 9, C[1] - 4];
const DAUGHTER: Vec = [C[0] + 36, C[1] + 13];

export default scene(
  {
    fonts: { sans },
    size: [W, H],
    timeline: t,
    title: "What one cell sees and does",
    desc: "A cell senses its neighbours and seven tissue-map probes, feeds them to one MLP whose weights every cell shares, and acts: it moves, divides to bud a daughter, and updates its state.",
    theme,
    still: t.act,
  },
  (canvas) => [
    shape({ geometry: canvas.rect, fill: theme.background }),
    // tissue
    ...blob(C[0] + 24, C[1] - 6, 150, 118),
    ...blob(C[0] + 70, C[1] + 20, 95, 80),
    ...cells.map((p) =>
      shape({ geometry: circle(CELL), at: p, fill: alpha(theme.cell, 0.5) }),
    ),
    ...near.map((p) =>
      shape({
        geometry: circle(CELL),
        at: p,
        fill: theme.cell,
        opacity: shown(all, { fade: 0.4 }),
      }),
    ),
    // neighbourhood
    shape({
      geometry: circle(R),
      at: C,
      stroke: { paint: alpha(theme.focus, 0.7), width: 1.4, dash: [4, 4] },
      scale: track(0.2).to(1, t.sense.at(0.1, 0.6), { curve: ease.out }),
      opacity: shown(all, { fade: 0.25 }),
    }),
    ...sense,
    // the cell itself
    shape({
      geometry: circle(CELL + 1.5),
      at: track<Vec>(C).to(ME, t.act.at(0.2, 0.7), { curve: ease.inOut }).to(C, t.rest.at(0.1, 0.8), { curve: ease.inOut }),
      fill: theme.focus,
    }),
    probeLayer,
    shape({
      geometry: circle(CELL + 1.5),
      at: ME,
      stroke: { paint: theme.focus, width: 1.6 },
      scale: track(1).to(2.6, t.act.at(1.9, 0.7), { curve: ease.out }),
      opacity: track(0).to(0.9, t.act.at(1.9, 0.1)).to(0, t.act.at(2.0, 0.6)),
    }),
    shape({
      geometry: circle(CELL),
      at: track<Vec>(ME).to(DAUGHTER, t.act.at(1.0, 0.9), { curve: ease.out }),
      fill: mix(theme.focus, theme.background, 0.25),
      scale: track(0).to(1, t.act.at(1.0, 0.4), { curve: ease.pop }).to(0, t.rest.at(0.2, 0.5)),
    }),
    text({ at: [265, C[1] - 31], size: 10.5, fill: theme.muted, anchor: "center" }, "neighbours"),
    text({ at: [265, C[1] + 42], size: 10.5, fill: theme.muted, anchor: "center" }, "tissue map x 7"),
    // flow
    ...flow([C[0] + R + 8, C[1] - 22], [BOX.x - 2, C[1] - 22], 0.05, 0.5),
    ...flow([C[0] + R + 8, C[1] + 22], [BOX.x - 2, C[1] + 22], 0.05, 0.5),
    shape({
      geometry: rect(BOX.w, BOX.h, { radius: 12 }),
      at: [BOX.x, BOX.y],
      fill: theme.surface,
      stroke: { paint: theme.line, width: 1.2 },
    }),
    shape({
      geometry: rect(BOX.w, BOX.h, { radius: 12 }),
      at: [BOX.x, BOX.y],
      fill: alpha(theme.focus, 0.08),
      stroke: { paint: theme.focus, width: 1.8 },
      opacity: shown(t.decide.at(0.4, 1.4), { fade: 0.3 }),
    }),
    ...wires,
    ...net.map(({ p }) =>
      shape({
        geometry: circle(3.2),
        at: p,
        fill: theme.muted,
        opacity: 0.7,
      }),
    ),
    ...net.map(({ p, col }) =>
      shape({
        geometry: circle(3.2),
        at: p,
        fill: theme.focus,
        opacity: shown(t.decide.at(0.4 + col * 0.28, 0.5), { fade: 0.15 }),
      }),
    ),
    text({ at: [BOX.x + BOX.w / 2, BOX.y + 70], size: 13, weight: 600, fill: theme.text, anchor: "center" }, "shared MLP"),
    text({ at: [BOX.x + BOX.w / 2, BOX.y + 86], size: 10.5, fill: theme.muted, anchor: "center" }, "same weights in"),
    text({ at: [BOX.x + BOX.w / 2, BOX.y + 99], size: 10.5, fill: theme.muted, anchor: "center" }, "every cell"),
    ...PILLS.flatMap((p) => flow([BOX.x + BOX.w + 6, boxMid], [PX - 3, p.y + 25], 1.4, 0.5)),
    ...pills,
    ...stage("1  sense", C[0], t.sense),
    ...stage("2  decide", BOX.x + BOX.w / 2, t.decide),
    ...stage("3  act", PX + PW / 2, t.act),
  ],
);
