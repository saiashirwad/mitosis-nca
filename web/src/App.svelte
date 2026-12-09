<script lang="ts">
  import { onMount } from 'svelte';
  import {
    loadBuiltin3D,
    makeCreature3D,
    makeHelix3D,
    makeStarfish3D,
    makeTorus3D,
    parseUploaded3D,
    type TargetShape3D,
  } from './lib/shapes';
  import { createMitosisSim3D, type MitosisSim3D, type MitosisTelemetry } from './lib/sim';

  type Tool = 'orbit' | 'chop';
  type ShapeId = 'starfish' | 'bunny' | 'teapot' | 'torus' | 'creature' | 'helix';

  let canvas: HTMLCanvasElement;
  let fileInput: HTMLInputElement;
  let sim: MitosisSim3D | null = null;

  let error = $state<string | null>(null);
  let playing = $state(true);
  let speed = $state(12);
  let tool = $state<Tool>('orbit');
  let showGhost = $state(true);
  let activeShape = $state<ShapeId | 'custom'>('starfish');
  let dropActive = $state(false);
  let pointerMode = $state<'none' | 'orbit' | 'chop'>('none');
  let brushPos = $state<[number, number] | null>(null);
  let lastPt: [number, number] = [0, 0];

  const BRUSH_R = 46;

  let telemetry = $state<MitosisTelemetry>({
    label: '3D Starfish',
    step: 0,
    aliveCount: 1,
    dnaGen: 0,
    dnaTotalGens: 60,
    dnaLoss: 0,
    dnaPreview: Array(24).fill(0),
    tuning: true,
    fieldMode: 'fit',
  });

  function onPointerDown(e: PointerEvent) {
    if (!sim || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    const shouldChop = e.shiftKey || tool === 'chop';
    if (shouldChop) {
      pointerMode = 'chop';
      const rect = canvas.getBoundingClientRect();
      brushPos = [e.clientX, e.clientY];
      sim.amputateBrush(e.clientX - rect.left, e.clientY - rect.top, BRUSH_R, rect.width, rect.height);
    } else {
      pointerMode = 'orbit';
      lastPt = [e.clientX, e.clientY];
    }
  }

  function onPointerMove(e: PointerEvent) {
    if (!sim) return;
    if (tool === 'chop' || e.shiftKey) brushPos = [e.clientX, e.clientY];
    else if (pointerMode !== 'chop') brushPos = null;

    if (pointerMode === 'orbit') {
      const dx = e.clientX - lastPt[0];
      const dy = e.clientY - lastPt[1];
      lastPt = [e.clientX, e.clientY];
      sim.orbitBy(-dx * 0.007, dy * 0.007);
    } else if (pointerMode === 'chop') {
      const rect = canvas.getBoundingClientRect();
      sim.amputateBrush(e.clientX - rect.left, e.clientY - rect.top, BRUSH_R, rect.width, rect.height);
    }
  }

  function onPointerUp() {
    pointerMode = 'none';
    if (tool !== 'chop') brushPos = null;
  }

  function onWheel(e: WheelEvent) {
    e.preventDefault();
    sim?.zoomBy(e.deltaY);
  }

  async function selectShape(id: ShapeId) {
    if (!sim) return;
    error = null;
    try {
      let s: TargetShape3D;
      if (id === 'bunny') s = await loadBuiltin3D('bunny');
      else if (id === 'teapot') s = await loadBuiltin3D('teapot');
      else if (id === 'torus') s = makeTorus3D();
      else if (id === 'creature') s = makeCreature3D();
      else if (id === 'helix') s = makeHelix3D();
      else s = makeStarfish3D();
      activeShape = id;
      await sim.loadShapeAndTune(s, 600);
    } catch (err: unknown) {
      error = err instanceof Error ? err.message : String(err);
    }
  }

  async function importFile(file: File) {
    if (!sim) return;
    error = null;
    try {
      const s = await parseUploaded3D(file);
      activeShape = 'custom';
      sim.resetCamera();
      await sim.loadShapeAndTune(s, 600);
    } catch (err: unknown) {
      error = err instanceof Error ? err.message : String(err);
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    dropActive = false;
    const f = e.dataTransfer?.files?.[0];
    if (f) void importFile(f);
  }

  function onFilePick(e: Event) {
    const input = e.currentTarget as HTMLInputElement;
    const f = input.files?.[0];
    if (f) void importFile(f);
    input.value = '';
  }

  function togglePlay() {
    playing = !playing;
    sim?.setPlaying(playing);
  }

  function toggleGhost() {
    showGhost = !showGhost;
    sim?.setShowGhost(showGhost);
  }

  function onKeyDown(e: KeyboardEvent) {
    if (e.target instanceof HTMLInputElement) return;
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlay();
    } else if (e.key === '.') {
      playing = false;
      sim?.setPlaying(false);
      sim?.stepOnce();
    } else if (e.key === 'r') {
      sim?.growFromOneSeed();
    } else if (e.key === 'g') {
      toggleGhost();
    } else if (e.key === '1') {
      tool = 'orbit';
    } else if (e.key === '2') {
      tool = 'chop';
    } else if (e.key === '0') {
      sim?.resetCamera();
    }
  }

  onMount(() => {
    let disposed = false;
    createMitosisSim3D(canvas, (t) => (telemetry = t), makeStarfish3D())
      .then((instance) => {
        if (disposed) {
          instance.destroy();
          return;
        }
        sim = instance;
        // Test hook: ?debug exposes the sim (and a shape picker) to automated browser checks.
        if (location.search.includes('debug')) {
          Object.assign(window, { __sim: instance, __select: selectShape });
        }
      })
      .catch((err: unknown) => {
        error = err instanceof Error ? err.message : String(err);
      });

    return () => {
      disposed = true;
      sim?.destroy();
      sim = null;
    };
  });
</script>

<svelte:window
  onkeydown={onKeyDown}
  ondragover={(e) => {
    e.preventDefault();
    dropActive = true;
  }}
  ondragleave={(e) => {
    if (e.relatedTarget === null) dropActive = false;
  }}
  ondrop={onDrop}
/>

<input
  bind:this={fileInput}
  type="file"
  accept=".glb,.obj,.ply"
  class="hidden-input"
  onchange={onFilePick}
/>

<canvas
  bind:this={canvas}
  class="stage"
  class:chopping={tool === 'chop'}
  onpointerdown={onPointerDown}
  onpointermove={onPointerMove}
  onpointerup={onPointerUp}
  onpointercancel={onPointerUp}
  onwheel={onWheel}
></canvas>

{#if brushPos}
  <div
    class="brush-ring"
    style="left:{brushPos[0]}px;top:{brushPos[1]}px;width:{BRUSH_R * 2}px;height:{BRUSH_R * 2}px"
  ></div>
{/if}

<header class="masthead">
  <h1>Mitosis NCA · 3D</h1>
  <p>
    1 seed cell divides into 256 in empty 3D space. Drop any <b>.glb / .obj / .ply</b> to fine-tune
    its genome (DNA + field weights) live in TypeGPU · <b>Shift + drag</b> to amputate limbs.
  </p>

  <div class="readout">
    <span><i>Specimen</i><b>{telemetry.label}</b></span>
    <span><i>Cells</i><b>{telemetry.aliveCount}</b>/256</span>
    <span><i>Step</i><b>{telemetry.step}</b></span>
    <span>
      <i>{telemetry.fieldMode === 'points' ? 'Field' : 'Genome tune'}</i>
      <b class:live={telemetry.tuning}>
        {telemetry.fieldMode === 'points'
          ? 'Point cloud'
          : telemetry.tuning
            ? `Step ${telemetry.dnaGen}/${telemetry.dnaTotalGens}`
            : `Locked (${telemetry.dnaLoss.toFixed(3)})`}
      </b>
    </span>
  </div>

  <div class="dna-strip" title="Live 48-float DNA genome fine-tuned in TypeGPU">
    {#each telemetry.dnaPreview as v}
      <i style="height:{Math.max(2, Math.round(Math.abs(v) * 18))}px;opacity:{0.35 + Math.abs(v) * 0.65}"></i>
    {/each}
  </div>
</header>

<aside class="deck">
  <div class="section">
    <div class="ov">Target 3D Form</div>
    <div class="row">
      <button class:active={activeShape === 'starfish'} onclick={() => selectShape('starfish')}>Starfish</button>
      <button class:active={activeShape === 'bunny'} onclick={() => selectShape('bunny')}>Bunny</button>
      <button class:active={activeShape === 'teapot'} onclick={() => selectShape('teapot')}>Teapot</button>
    </div>
    <div class="row">
      <button class:active={activeShape === 'torus'} onclick={() => selectShape('torus')}>Torus</button>
      <button class:active={activeShape === 'creature'} onclick={() => selectShape('creature')}>Creature</button>
      <button class:active={activeShape === 'helix'} onclick={() => selectShape('helix')}>Helix</button>
    </div>
    <button class="import-btn" onclick={() => fileInput.click()}>
      + Drop / Import .glb · .obj · .ply
    </button>
  </div>

  <div class="section">
    <div class="ov">Instrument</div>
    <div class="row">
      <button class:active={tool === 'orbit'} onclick={() => (tool = 'orbit')}>Orbit</button>
      <button class:active={tool === 'chop'} onclick={() => (tool = 'chop')}>Amputate</button>
      <button class:active={showGhost} onclick={toggleGhost}>Ghost</button>
    </div>
    <div class="row">
      <button onclick={() => sim?.growFromOneSeed()}>1-Cell Regrow</button>
      {#if telemetry.fieldMode !== 'points'}
        <button onclick={() => void sim?.refineDnaMore(200)}>+200 Fine-tune Steps</button>
      {/if}
    </div>
  </div>

  <div class="section">
    <div class="ov">Transport</div>
    <div class="row">
      <button onclick={togglePlay}>{playing ? 'Pause' : 'Play'}</button>
      <button
        onclick={() => {
          playing = false;
          sim?.setPlaying(false);
          sim?.stepOnce();
        }}
      >Step</button>
      <button onclick={() => sim?.resetCamera()}>Reset View</button>
    </div>
    <label class="speed">
      <span>{speed} step/s</span>
      <input
        type="range"
        min="1"
        max="30"
        value={speed}
        oninput={(e) => {
          speed = Number((e.currentTarget as HTMLInputElement).value);
          sim?.setSpeed(speed);
        }}
      />
    </label>
  </div>
</aside>

<footer class="legend">
  <div class="ov">Morphogenesis</div>
  <div class="items">
    <span><i class="dot mature"></i>Mature Cell</span>
    <span><i class="dot bud"></i>Dividing / Budding</span>
    <span><i class="dot ghost"></i>Target Silhouette</span>
  </div>
  <div class="keys">Drag orbit · Shift+drag amputate · r 1-cell grow · g ghost · Space play</div>
</footer>

{#if dropActive}
  <div class="drop-zone">Drop .glb, .obj, or .ply to fine-tune a 3D genome in TypeGPU</div>
{/if}

{#if error}
  <div class="err">{error}</div>
{/if}

<style>
  .hidden-input { display: none; }

  .stage {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    z-index: 0;
    cursor: grab;
    touch-action: none;
  }
  .stage:active { cursor: grabbing; }
  .stage.chopping { cursor: crosshair; }

  .brush-ring {
    position: fixed;
    z-index: 1;
    pointer-events: none;
    transform: translate(-50%, -50%);
    border-radius: 50%;
    border: 1px dashed rgba(248, 113, 113, 0.85);
    background: rgba(248, 113, 113, 0.06);
  }

  .masthead,
  .deck,
  .legend,
  .err,
  .drop-zone {
    position: fixed;
    z-index: 2;
  }

  .masthead {
    top: 22px;
    left: 26px;
    max-width: 400px;
    pointer-events: none;
  }

  .masthead h1 {
    font: 500 15px/1.3 var(--serif);
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }

  .masthead p {
    margin-top: 4px;
    font: italic 12.5px/1.5 var(--serif);
    color: var(--dim);
  }

  .masthead p b {
    font-style: normal;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink);
  }

  .readout {
    margin-top: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    font: 10.5px/1 var(--mono);
    color: var(--faint);
  }
  .readout span { display: flex; align-items: baseline; gap: 6px; }
  .readout i {
    font-style: normal;
    font-family: var(--serif);
    font-weight: 600;
    font-size: 9.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }
  .readout b { color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; }
  .readout b.live { color: #34d399; }

  .dna-strip {
    margin-top: 10px;
    display: flex;
    align-items: flex-end;
    gap: 2px;
    height: 20px;
    width: 192px;
  }
  .dna-strip i {
    flex: 1;
    background: linear-gradient(to top, #22d3ee, #facc15);
    display: block;
    transition: height 0.1s ease;
  }

  .deck {
    top: 22px;
    right: 26px;
    width: 264px;
    background: var(--panel);
    border: 1px solid var(--line);
    display: flex;
    flex-direction: column;
  }
  .section + .section { border-top: 1px solid var(--line); }
  .section .ov { padding: 8px 10px 6px; }

  .row { display: flex; border-top: 1px solid var(--line); }
  .row button {
    flex: 1;
    padding: 7px 4px;
    font-size: 11px;
    font-weight: 500;
    color: var(--dim);
    white-space: nowrap;
    transition: background 0.12s var(--ease), color 0.12s var(--ease);
  }
  .row button + button { border-left: 1px solid var(--line); }
  .row button:hover { background: var(--raise); color: var(--ink); }
  .row button.active {
    background: var(--sel);
    color: var(--ink);
    box-shadow: inset 0 -2px 0 var(--ink);
  }

  .import-btn {
    width: 100%;
    padding: 7px 10px;
    border-top: 1px solid var(--line);
    font: 10.5px/1 var(--mono);
    color: var(--dim);
    text-align: left;
    transition: background 0.12s var(--ease), color 0.12s var(--ease);
  }
  .import-btn:hover { background: var(--raise); color: var(--ink); }

  .speed {
    display: flex;
    flex-direction: row-reverse;
    align-items: center;
    gap: 10px;
    padding: 9px 12px;
    border-top: 1px solid var(--line);
    font: 10.5px/1 var(--mono);
    color: var(--faint);
  }
  .speed span {
    color: var(--ink);
    min-width: 9ch;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  .speed input { flex: 1; }

  .legend {
    left: 26px;
    bottom: 22px;
    width: 390px;
    pointer-events: none;
  }
  .items {
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    font: 10.5px/1 var(--mono);
    color: var(--dim);
  }
  .items span { display: inline-flex; align-items: center; gap: 5px; }
  .dot { display: inline-block; width: 7px; height: 7px; }
  .dot.mature { background: #f5c256; }
  .dot.bud { background: #38f2d8; }
  .dot.ghost { background: rgba(255, 255, 255, 0.35); }

  .keys {
    margin-top: 9px;
    font: 10px/1.4 var(--mono);
    color: var(--faint);
  }

  .drop-zone {
    inset: 16px;
    display: grid;
    place-items: center;
    background: rgba(5, 5, 6, 0.86);
    border: 1px dashed var(--line2);
    font: 500 14px/1 var(--serif);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    pointer-events: none;
  }

  .err {
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    padding: 14px 18px;
    background: var(--panel);
    border: 1px solid var(--line2);
    font: 12px/1.5 var(--mono);
    color: #f87171;
  }
</style>
