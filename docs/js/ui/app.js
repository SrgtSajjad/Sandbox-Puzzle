import { FitnessConfig, conflictNumber, cutBound, networkBound } from "../core/heuristics.js";
import { SandAction, SandState, SandboxEnvironment } from "../core/sandbox.js";
import { runBenchmarkSuiteAsync, solveAtAllCostAsync } from "../solvers/async_runner.js";
import { GAConfig, GeneticAlgorithmSolver } from "../solvers/genetic.js";
import { AStarSolver, GreedyBestFirstSolver, RBFSSolver, WeightedAStarSolver } from "../solvers/informed.js";
import { HillClimbingSolver, LocalBeamSolver, SimulatedAnnealingSolver } from "../solvers/local.js";
import { BFSSolver, DFSSolver, DLSSolver, IDDFSSolver, UCSSolver } from "../solvers/uninformed.js";
import { Board2D } from "./board2d.js";
import { Board3D } from "./board3d.js";
import { renderBarChart, renderLineChart } from "./charts.js";
import { PlaybackController } from "./playback.js";

const ALGO_CATALOG = [
  { id: "bfs", label: "BFS", cat: "uninformed" },
  { id: "ucs", label: "UCS", cat: "uninformed" },
  { id: "dls", label: "DLS", cat: "uninformed" },
  { id: "iddfs", label: "IDDFS", cat: "uninformed" },
  { id: "dfs", label: "DFS", cat: "uninformed" },
  { id: "astar", label: "A*", cat: "informed" },
  { id: "rbfs", label: "RBFS", cat: "informed" },
  { id: "wastar", label: "Weighted A*", cat: "informed" },
  { id: "gbfs", label: "Greedy", cat: "informed" },
  { id: "hc_steepest", label: "HC Steepest", cat: "local" },
  { id: "hc_stochastic", label: "HC Stochastic", cat: "local" },
  { id: "hc_restart", label: "HC Restart", cat: "local" },
  { id: "sa", label: "Sim. Annealing", cat: "local" },
  { id: "beam", label: "Local Beam", cat: "local" },
  { id: "ga", label: "Genetic Algo", cat: "evolutionary" },
];

const FAMILY_COLORS = {
  uninformed: "#2563eb",
  informed: "#059669",
  local: "#d97706",
  evolutionary: "#9333ea",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let env = new SandboxEnvironment(5);
let anchorState = env.getPreset("medium");
let currentState = anchorState;
let selectedAlgo = "astar";
let selectedFamily = "all";
let benchmarkResults = [];
let activeAbort = null;
let initialConflictBaseline = Math.max(1, conflictNumber(anchorState));

const manualSession = {
  startState: anchorState,
  history: [],   // [{ action, state, cost }]
  redoStack: [],
  totalCost: 0,
  solved: false,
};

const board2d = new Board2D($("#board2dContainer"), { env, onAction: handleManualAction });
const board3d = new Board3D($("#board3dContainer"), { env, onAction: handleManualAction });

const playback = new PlaybackController({
  onStepChange: handlePlaybackStep,
  onStateChange: (playing) => {
    $("#pbPlayPauseBtn").textContent = playing ? "⏸ Pause" : "▶ Play";
  },
});

function setGoalBanner(visible, text = "") {
  const el = $("#goalBanner");
  el.hidden = !visible;
  el.textContent = text;
}

function setLiveProgress(visible, text = "") {
  const el = $("#liveProgressBanner");
  el.hidden = !visible;
  el.textContent = text;
}

function updateManualHud() {
  $("#manualMovesCount").textContent = String(manualSession.history.length);
  $("#manualCostCount").textContent = String(manualSession.totalCost);
  $("#manualBucketCount").textContent = `${anchorState.totalSand - currentState.totalSand} / ${anchorState.totalSand}`;
  $("#manualConflictCount").textContent = String(conflictNumber(currentState));
  $("#manualUndoBtn").disabled = manualSession.history.length === 0;
  $("#manualRedoBtn").disabled = manualSession.redoStack.length === 0;
}

function renderStateAndCharts(state, stepIdx, totalSteps, states, costs, modeLabel, actions = []) {
  currentState = state;
  board2d.render(state);
  board3d.render(state);
  updateManualHud();

  const conf = conflictNumber(state);
  const cut = cutBound(env, state);
  const net = networkBound(env, state);

  $("#telStep").textContent = modeLabel;
  $("#telPathCost").textContent = String(costs[stepIdx] ?? manualSession.totalCost);
  $("#telHeuristics").textContent = `${cut} / ${net}`;
  $("#telConflict").textContent = String(conf);
  $("#conflictGaugeLabel").textContent = `conflict_number = ${conf} / ${initialConflictBaseline}`;
  const pct = Math.min(100, Math.round((conf / Math.max(1, initialConflictBaseline)) * 100));
  $("#conflictGaugeFill").style.width = `${pct}%`;

  // Inline Conflict & Cost Along Path SVG chart
  const confSeries = states.map((s) => conflictNumber(s));
  const costSeries = costs.slice(0, states.length);
  renderLineChart($("#inlineProgressChart"), {
    title: "Conflict & Paid Cost Along Path",
    xLabel: "Step",
    series: [
      { label: "conflict_number", color: "#dc2626", values: confSeries },
      { label: "Path Cost g(n)", color: "#2563eb", values: costSeries },
    ],
    height: 165,
  });

  // Timeline Chips
  const wrap = $("#timelineChips");
  wrap.innerHTML = "";
  states.forEach((_, idx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `step-chip mono ${idx === stepIdx ? "active" : ""}`;
    chip.textContent = idx === 0 ? "Start" : `${idx}:${actions[idx - 1]?.code?.() ?? ""}`;
    chip.addEventListener("click", () => {
      if (playback.states.length > 1) {
        playback.goTo(idx);
      }
    });
    wrap.appendChild(chip);
  });
}

function resetBoard(newState) {
  playback.stop(false);
  anchorState = newState;
  currentState = newState;
  initialConflictBaseline = Math.max(1, conflictNumber(newState));
  board2d.setInitialTotal(newState.totalSand);
  board3d.setInitialTotal(newState.totalSand);

  manualSession.startState = newState;
  manualSession.history = [];
  manualSession.redoStack = [];
  manualSession.totalCost = 0;
  manualSession.solved = env.goalTest(newState);

  setGoalBanner(false);
  $("#gaConvergenceCard").hidden = true;
  $("#telNodes").textContent = "—";
  $("#telElapsed").textContent = "—";
  $("#telStatusBadge").textContent = "Manual";
  $("#telStatusBadge").className = "status-badge";
  $("#solverExtraNotice").textContent = "";
  $("#stepSummaryLabel").textContent = "Manual play ready — click any glowing green trapdoor (↓) or amber side gate (↔).";

  renderStateAndCharts(newState, 0, 0, [newState], [0], "Manual (0)", []);
  renderEditorGrid();
}

function handleManualAction(action) {
  if (activeAbort !== null) return;
  if (!env.isValidAction(currentState, action)) return;

  playback.pause();
  const nextState = env.result(currentState, action);
  const stepC = env.stepCost(currentState, action, nextState);
  manualSession.totalCost += stepC;
  manualSession.history.push({ action, state: nextState, cost: stepC, cumulativeCost: manualSession.totalCost });
  manualSession.redoStack = [];

  const states = [manualSession.startState, ...manualSession.history.map((h) => h.state)];
  const costs = [0, ...manualSession.history.map((h) => h.cumulativeCost)];
  const actions = manualSession.history.map((h) => h.action);

  renderStateAndCharts(nextState, states.length - 1, actions.length, states, costs, `Manual (${actions.length})`, actions);
  $("#stepSummaryLabel").textContent = `Applied ${action.describe(env.rows)} (step cost = ${stepC}, total = ${manualSession.totalCost}).`;

  if (env.goalTest(nextState)) {
    manualSession.solved = true;
    $("#telStatusBadge").textContent = "Solved!";
    $("#telStatusBadge").className = "status-badge solved";
    setGoalBanner(true, `🎉 Solved Manually! All sand drained in ${actions.length} moves (total cost = ${manualSession.totalCost}).`);
  }
}

function handlePlaybackStep(info) {
  const { stepIndex, totalSteps, state, cost, lastAction, states, costs, actions } = info;
  const label = totalSteps > 0 ? `Step ${stepIndex}/${totalSteps}` : "Manual (0)";
  renderStateAndCharts(state, stepIndex, totalSteps, states, costs, label, actions);
  if (lastAction) {
    $("#stepSummaryLabel").textContent = `Step ${stepIndex}: ${lastAction.describe(env.rows)} (cumulative cost = ${cost}).`;
  } else if (totalSteps > 0) {
    $("#stepSummaryLabel").textContent = `Initial state — press Play or Next to animate ${totalSteps} actions.`;
  }
}

function setRunningUI(running) {
  $("#solveAllCostBtn").disabled = running;
  $("#solveBtn").disabled = running;
  $("#compareAllBtn").disabled = running;
  $("#benchRunBtn").disabled = running;
  $("#terminateBtn").disabled = !running;
  $("#benchTerminateBtn").disabled = !running;
}

function buildSelectedSolver() {
  const heuristic = $("#heuristicSelect").value;
  const weight = Number($("#weightInput").value) || 1.5;
  const maxDepth = Number($("#depthLimitInput").value) || 18;
  const beamWidth = Number($("#beamWidthInput").value) || 16;
  const seed = Number($("#seedInput").value) || 42;

  switch (selectedAlgo) {
    case "bfs": return new BFSSolver(env);
    case "ucs": return new UCSSolver(env);
    case "dls": return new DLSSolver(env, { maxDepth });
    case "iddfs": return new IDDFSSolver(env, { maxDepth });
    case "dfs": return new DFSSolver(env);
    case "astar": return new AStarSolver(env, { heuristic });
    case "rbfs": return new RBFSSolver(env, { heuristic });
    case "wastar": return new WeightedAStarSolver(env, { heuristic, weight });
    case "gbfs": return new GreedyBestFirstSolver(env, { heuristic });
    case "hc_steepest": return new HillClimbingSolver(env, { variant: "steepest", heuristic, seed });
    case "hc_stochastic": return new HillClimbingSolver(env, { variant: "stochastic", heuristic, seed });
    case "hc_restart": return new HillClimbingSolver(env, { variant: "random_restart", heuristic, seed });
    case "sa": return new SimulatedAnnealingSolver(env, { heuristic, seed });
    case "beam": return new LocalBeamSolver(env, { heuristic, beamWidth });
    case "ga": {
      const fcfg = new FitnessConfig({
        largeConstant: Number($("#gaLargeConstInput").value) || 10000,
        scaleMode: $("#gaScaleSelect").value,
        heuristicName: heuristic,
      });
      const gcfg = new GAConfig({
        populationSize: Number($("#gaPopInput").value) || 80,
        sequenceLength: Number($("#gaLenInput").value) || 28,
        numGenerations: Number($("#gaGensInput").value) || 120,
        mutationRate: Number($("#gaMutRateInput").value) || 0.25,
        selectionMethod: $("#gaSelectionSelect").value,
        crossoverType: $("#gaCrossoverSelect").value,
        mutationType: $("#gaMutationSelect").value,
        lethalMode: $("#gaLethalSelect").value,
        seed,
        fitnessConfig: fcfg,
      });
      return new GeneticAlgorithmSolver(env, gcfg);
    }
    default: return new AStarSolver(env, { heuristic });
  }
}

function applySearchResult(res) {
  $("#telNodes").textContent = `${res.metrics.nodesExpanded} / ${res.metrics.nodesGenerated}`;
  $("#telElapsed").textContent = `${res.metrics.elapsedMs.toFixed(1)} ms`;
  const badge = $("#telStatusBadge");
  badge.textContent = res.status;
  badge.className = `status-badge ${res.solved ? "solved" : "failed"}`;

  if (res.history && res.history.length > 0) {
    $("#gaConvergenceCard").hidden = false;
    renderLineChart($("#gaFitnessChart"), {
      title: "Best & Mean Fitness per Generation",
      xLabel: "Gen",
      series: [
        { label: "Best Fitness", color: "#9333ea", values: res.history.map((h) => h.best_fitness) },
        { label: "Mean Fitness", color: "#2563eb", values: res.history.map((h) => h.mean_fitness) },
      ],
      height: 160,
    });
    renderLineChart($("#gaConflictChart"), {
      title: "Minimum Conflict Along Path & Best Cost",
      xLabel: "Gen",
      series: [
        { label: "Min Conflict", color: "#dc2626", values: res.history.map((h) => h.min_conflict) },
        { label: "Best Cost", color: "#059669", values: res.history.map((h) => h.best_path_cost) },
      ],
      height: 160,
    });
  } else {
    $("#gaConvergenceCard").hidden = true;
  }

  if (res.solved && res.actions.length >= 0) {
    setGoalBanner(true, `✅ ${res.algorithm} solved in ${res.actions.length} moves, cost = ${res.pathCost} (${res.metrics.elapsedMs.toFixed(1)} ms)`);
    $("#solverExtraNotice").textContent = res.metrics.extra?.solve_mode ? `Strategy: ${res.metrics.extra.solve_mode}` : "";
    playback.load(env, anchorState, res.actions);
    if (res.actions.length > 0) playback.play();
  } else {
    setGoalBanner(false);
    $("#solverExtraNotice").textContent = `${res.algorithm} finished with status "${res.status}" (best partial cost = ${res.pathCost}).`;
  }
}

async function runSolveAtAllCost() {
  if (activeAbort) return;
  activeAbort = new AbortController();
  setRunningUI(true);
  setLiveProgress(true, "⚡ Running Solve At All Cost (A* / UCS)...");
  $("#telStatusBadge").textContent = "Running";
  $("#telStatusBadge").className = "status-badge running";

  const res = await solveAtAllCostAsync(env, anchorState, {
    signal: activeAbort.signal,
    onProgress: (p) => {
      setLiveProgress(true, `⚡ Phase ${p.phaseIndex}/${p.totalPhases}: ${p.phaseLabel} — ${p.nodesExpanded} nodes (${p.elapsedMs.toFixed(0)} ms)`);
    },
  });

  activeAbort = null;
  setRunningUI(false);
  setLiveProgress(false);
  applySearchResult(res);
}

async function runSelectedAlgorithm() {
  if (activeAbort) return;
  activeAbort = new AbortController();
  setRunningUI(true);
  const solver = buildSelectedSolver();
  setLiveProgress(true, `▶ Running ${solver.name}...`);
  $("#telStatusBadge").textContent = "Running";
  $("#telStatusBadge").className = "status-badge running";

  const res = await solver.solveAsync(anchorState, {
    signal: activeAbort.signal,
    onProgress: (p) => {
      setLiveProgress(true, `▶ ${solver.name}: ${p.nodesExpanded ?? 0} evaluations...`);
    },
  });

  activeAbort = null;
  setRunningUI(false);
  setLiveProgress(false);
  applySearchResult(res);
}

async function runComparisonSuite() {
  if (activeAbort) return;
  activeAbort = new AbortController();
  setRunningUI(true);
  benchmarkResults = [];
  const tbody = $("#benchmarkTable tbody");
  tbody.innerHTML = "";
  $("#benchStatusLabel").textContent = "Streaming live multi-algorithm benchmark...";
  setLiveProgress(true, "📊 Running Compare All Algorithms across 4 AI families...");

  const gaSeed = Number($("#seedInput").value) || 42;
  await runBenchmarkSuiteAsync(env, anchorState, {
    gaSeed,
    signal: activeAbort.signal,
    onSolverStart: (info) => {
      setLiveProgress(true, `📊 [${info.index + 1}/${info.total}] Running ${info.label}...`);
    },
    onSolverFinish: ({ result }) => {
      benchmarkResults.push(result);
      const tr = document.createElement("tr");
      const famColor = FAMILY_COLORS[result.category] || "#64748b";
      tr.innerHTML = `
        <td><strong>${result.algorithm}</strong></td>
        <td><span style="color:${famColor};font-weight:700;">${result.category}</span></td>
        <td><span class="status-badge ${result.solved ? "solved" : "failed"}">${result.status}</span></td>
        <td class="mono">${result.solved ? result.actions.length : "—"}</td>
        <td class="mono">${result.solved ? result.pathCost : "—"}</td>
        <td class="mono">${result.metrics.nodesExpanded}</td>
        <td class="mono">${result.metrics.elapsedMs.toFixed(1)}</td>
      `;
      tbody.appendChild(tr);

      const solvedList = benchmarkResults.filter((r) => r.solved);
      renderBarChart($("#benchCostChart"), {
        title: "Solution Sandbox Cost (Lower is Better)",
        items: solvedList.map((r) => ({
          label: r.algorithm,
          value: r.pathCost,
          display: String(r.pathCost),
          color: FAMILY_COLORS[r.category],
        })),
      });
      renderBarChart($("#benchNodesChart"), {
        title: "Nodes / Evaluations Expanded",
        items: benchmarkResults.map((r) => ({
          label: r.algorithm,
          value: Math.max(1, r.metrics.nodesExpanded),
          display: String(r.metrics.nodesExpanded),
          color: FAMILY_COLORS[r.category],
        })),
      });
    },
  });

  const aborted = activeAbort?.signal.aborted;
  activeAbort = null;
  setRunningUI(false);
  setLiveProgress(false);
  $("#benchStatusLabel").textContent = aborted
    ? `Benchmark terminated early (${benchmarkResults.length} solvers completed).`
    : `Completed ${benchmarkResults.length} solvers across all 4 AI search families.`;
}

function terminateActiveRun() {
  if (activeAbort) {
    activeAbort.abort();
    setLiveProgress(true, "⏹ Terminating active solver...");
  }
}

function renderAlgoPills() {
  const container = $("#algoPills");
  container.innerHTML = "";
  const list = selectedFamily === "all" ? ALGO_CATALOG : ALGO_CATALOG.filter((a) => a.cat === selectedFamily);
  for (const item of list) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `algo-pill ${item.id === selectedAlgo ? "active" : ""}`;
    btn.dataset.cat = item.cat;
    btn.textContent = item.label;
    btn.addEventListener("click", () => {
      selectedAlgo = item.id;
      renderAlgoPills();
      syncContextualParams();
    });
    container.appendChild(btn);
  }
}

function syncContextualParams() {
  const info = ALGO_CATALOG.find((a) => a.id === selectedAlgo);
  const needsHeur = info && (info.cat === "informed" || info.cat === "local" || info.cat === "evolutionary");
  $("#heuristicGroup").hidden = !needsHeur;
  $("#weightGroup").hidden = selectedAlgo !== "wastar";
  $("#depthLimitGroup").hidden = !(selectedAlgo === "dls" || selectedAlgo === "iddfs");
  $("#beamWidthGroup").hidden = selectedAlgo !== "beam";
  if (selectedAlgo === "ga") {
    $("#gaParamsDrawer").open = true;
  }
}

// Custom Board Editor
let editorBoxes = anchorState.boxes.slice();
function renderEditorGrid() {
  editorBoxes = anchorState.boxes.slice();
  const grid = $("#editorGrid");
  grid.innerHTML = "";
  editorBoxes.forEach((val, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "editor-cell-btn mono";
    const rDisp = env.rows - Math.floor(idx / 2);
    const col = idx % 2 === 0 ? "L" : "R";
    btn.textContent = `R${rDisp}${col}: ${val}`;
    btn.addEventListener("click", () => {
      editorBoxes[idx] = (editorBoxes[idx] + 1) % 3;
      btn.textContent = `R${rDisp}${col}: ${editorBoxes[idx]}`;
      $("#editorTextInput").value = editorBoxes.join(", ");
    });
    grid.appendChild(btn);
  });
  $("#editorTextInput").value = editorBoxes.join(", ");
}

function wireEvents() {
  // Navigation tabs
  $$(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".nav-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.dataset.tab;
      $$(".tab-panel").forEach((p) => {
        p.hidden = p.dataset.panel !== target;
      });
    });
  });

  // Theme toggle
  $("#themeToggleBtn").addEventListener("click", () => {
    const root = document.documentElement;
    const isDark = root.dataset.theme === "dark";
    root.dataset.theme = isDark ? "light" : "dark";
    $("#themeToggleBtn").textContent = isDark ? "🌙 Dark" : "☀ Light";
  });

  // View modes & overlays
  $$(".view-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".view-mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      $("#boardsStage").dataset.view = btn.dataset.view;
    });
  });
  $("#overlayToggle").addEventListener("change", (e) => {
    board2d.setOverlaysVisible(e.target.checked);
  });

  // 3D Camera presets
  $("#camIsoBtn").addEventListener("click", () => board3d.setPreset("isometric"));
  $("#camFrontBtn").addEventListener("click", () => board3d.setPreset("front"));
  $("#camLowBtn").addEventListener("click", () => board3d.setPreset("low"));
  $("#camZoomInBtn").addEventListener("click", () => board3d.adjustZoom(0.12));
  $("#camZoomOutBtn").addEventListener("click", () => board3d.adjustZoom(-0.12));

  // Manual Undo / Redo / Reset
  $("#manualUndoBtn").addEventListener("click", () => {
    if (manualSession.history.length === 0) return;
    const popped = manualSession.history.pop();
    manualSession.redoStack.push(popped);
    manualSession.totalCost = manualSession.history.length > 0
      ? manualSession.history[manualSession.history.length - 1].cumulativeCost
      : 0;
    const states = [manualSession.startState, ...manualSession.history.map((h) => h.state)];
    const costs = [0, ...manualSession.history.map((h) => h.cumulativeCost)];
    const actions = manualSession.history.map((h) => h.action);
    const curr = states[states.length - 1];
    setGoalBanner(false);
    $("#telStatusBadge").textContent = "Manual";
    $("#telStatusBadge").className = "status-badge";
    renderStateAndCharts(curr, states.length - 1, actions.length, states, costs, `Manual (${actions.length})`, actions);
  });

  $("#manualRedoBtn").addEventListener("click", () => {
    if (manualSession.redoStack.length === 0) return;
    const item = manualSession.redoStack.pop();
    manualSession.history.push(item);
    manualSession.totalCost = item.cumulativeCost;
    const states = [manualSession.startState, ...manualSession.history.map((h) => h.state)];
    const costs = [0, ...manualSession.history.map((h) => h.cumulativeCost)];
    const actions = manualSession.history.map((h) => h.action);
    renderStateAndCharts(item.state, states.length - 1, actions.length, states, costs, `Manual (${actions.length})`, actions);
  });

  $("#manualResetBtn").addEventListener("click", () => resetBoard(anchorState));

  // Playback
  $("#pbFirstBtn").addEventListener("click", () => playback.first());
  $("#pbPrevBtn").addEventListener("click", () => playback.prev());
  $("#pbPlayPauseBtn").addEventListener("click", () => playback.toggle());
  $("#pbNextBtn").addEventListener("click", () => playback.next());
  $("#pbLastBtn").addEventListener("click", () => playback.last());
  $("#pbStopBtn").addEventListener("click", () => playback.stop(true));
  $("#pbSpeedRange").addEventListener("input", (e) => {
    playback.setSpeed(e.target.value);
    $("#pbSpeedLabel").textContent = `${e.target.value} ms`;
  });

  // Board setup
  $("#applyPresetBtn").addEventListener("click", () => {
    const rows = Math.max(2, Math.min(7, Number($("#rowsInput").value) || 5));
    if (rows !== env.rows) {
      env = new SandboxEnvironment(rows);
      board2d.setEnvironment(env);
      board3d.setEnvironment(env);
    }
    resetBoard(env.getPreset($("#presetSelect").value));
  });

  $("#randomBoardBtn").addEventListener("click", () => {
    const rows = Math.max(2, Math.min(7, Number($("#rowsInput").value) || 5));
    if (rows !== env.rows) {
      env = new SandboxEnvironment(rows);
      board2d.setEnvironment(env);
      board3d.setEnvironment(env);
    }
    const seed = Number($("#seedInput").value) || 42;
    resetBoard(env.generateRandomState(seed));
  });

  $("#toggleEditorBtn").addEventListener("click", () => {
    const panel = $("#customEditorPanel");
    panel.hidden = !panel.hidden;
  });

  $("#editorApplyBtn").addEventListener("click", () => {
    const parsed = $("#editorTextInput")
      .value.split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => n === 0 || n === 1 || n === 2);
    if (parsed.length !== 2 * env.rows) {
      alert(`Please enter exactly ${2 * env.rows} values in {0, 1, 2}.`);
      return;
    }
    const sum = parsed.reduce((a, b) => a + b, 0);
    if (sum === 0) {
      alert("Board must have at least 1 half-unit of sand.");
      return;
    }
    resetBoard(new SandState({ boxes: parsed, opened: 0 }));
  });

  // Family tabs
  $$(".family-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".family-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      selectedFamily = tab.dataset.family;
      renderAlgoPills();
    });
  });

  // Solver buttons
  $("#solveAllCostBtn").addEventListener("click", runSolveAtAllCost);
  $("#solveBtn").addEventListener("click", runSelectedAlgorithm);
  $("#compareAllBtn").addEventListener("click", () => {
    // Switch to Benchmarks tab automatically? Or stay & notify + allow viewing
    $$(".nav-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === "benchmarks"));
    $$(".tab-panel").forEach((p) => (p.hidden = p.dataset.panel !== "benchmarks"));
    runComparisonSuite();
  });
  $("#benchRunBtn").addEventListener("click", runComparisonSuite);
  $("#terminateBtn").addEventListener("click", terminateActiveRun);
  $("#benchTerminateBtn").addEventListener("click", terminateActiveRun);

  // Exports
  $("#exportJsonBtn").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(benchmarkResults.map((r) => r.toJSON()), null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "sandbox_benchmark.json";
    a.click();
  });
  $("#exportCsvBtn").addEventListener("click", () => {
    const header = "algorithm,category,status,solved,moves,path_cost,nodes_expanded,elapsed_ms\n";
    const rows = benchmarkResults
      .map((r) => `"${r.algorithm}",${r.category},${r.status},${r.solved},${r.actions.length},${r.pathCost},${r.metrics.nodesExpanded},${r.metrics.elapsedMs.toFixed(2)}`)
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "sandbox_benchmark.csv";
    a.click();
  });
}

// Init
renderAlgoPills();
syncContextualParams();
wireEvents();
resetBoard(anchorState);
