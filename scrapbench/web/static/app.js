// ScrapBench page: posts moves, draws the HUD and hands snapshots to the 3D scene. No game rules live here.

import { ScrapScene } from "./scene.js";
import { THEME } from "./theme.js";

const $ = (id) => document.getElementById(id);

const view = {
  mode: "idle",   // "idle", "play" or "replay"
  busy: false,    // an animation is running: moves wait for it
  gameId: null,
  snapshot: null,
  steps: [],      // replay: one snapshot per step
  stepIndex: 0,
  logs: [],
};

// ---------- Theme: one config drives the CSS and the scene ----------

function applyTheme() {
  const root = document.documentElement.style;
  const colors = THEME.colors;
  const cssName = (key) => key.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`);
  for (const [key, value] of Object.entries(colors)) root.setProperty(`--theme-${cssName(key)}`, value);
  root.setProperty("--theme-font", THEME.fonts.hud);
  root.setProperty("--theme-font-size", THEME.fonts.hudSize);
  root.setProperty("--theme-label-size", THEME.fonts.labelSize);
  const font = document.createElement("link");
  font.rel = "stylesheet";
  font.href = THEME.fonts.url;
  document.head.append(font);
}

applyTheme();
const scene = new ScrapScene($("stage"), { onBattleHp: showBattleHp });

// ---------- Per-browser memory (storage may be unavailable; the page works without it) ----------

function stored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function store(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Not remembered across visits, nothing more.
  }
}

// ---------- Server calls ----------

// A static copy of the page (scrapbench.web.export) has no server: it replays saved games from files beside the page.
const STATIC_SITE = document.documentElement.dataset.site === "static";
document.body.classList.toggle("static-site", STATIC_SITE);

// Hosts often keep /api for their own routes, and repos often ignore logs/, so the files live under data/games/.
function staticPath(path) {
  if (path === "/api/logs") return "data/games/index.json";
  if (path === "/api/rules") return "data/rules.json";
  return path.replace(/^\/api\/logs\//, "data/games/");
}

/* The picture tears and resettles, as when the terminal switches channel */
function screenGlitch() {
  const tear = document.createElement("div");
  tear.className = "crt-glitch";
  tear.addEventListener("animationend", () => tear.remove());
  document.body.append(tear);
  document.body.classList.remove("sb-tearing");
  void document.body.offsetWidth;
  document.body.classList.add("sb-tearing");
}

async function api(path, options = {}) {
  const response = await fetch(STATIC_SITE ? staticPath(path) : path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
  return data;
}

async function loadRules() {
  $("rules-text").textContent = (await api("/api/rules")).rules;
}

async function loadLogs() {
  const { logs } = await api("/api/logs");
  view.logs = logs;
  const select = $("log-select");
  select.replaceChildren();
  if (logs.length === 0) select.append(new Option("NO SAVED GAMES", ""));
  for (const log of logs) {
    const outcome = !log.done ? "" : log.won ? "WON " : "LOST ";
    const score = log.done ? `${outcome}SCORE ${log.score.toFixed(2)}` : `UNFINISHED T${log.turns + 1}`;
    const option = new Option(`${log.started.replace("T", " ").slice(5, 16)} SEED ${log.seed} ${log.player.toUpperCase()} ${score}`, log.name);
    if (log.done) option.className = log.won ? "won" : "lost";
    select.append(option);
  }
  // Open on a game that has moves to watch, not on one just started
  const watchable = logs.findIndex((log) => log.turns > 0);
  if (watchable > 0) select.selectedIndex = watchable;
  updateContinuePicked();
}

// ---------- Playing ----------

async function enterPlay(id, state) {
  screenGlitch();
  view.mode = "play";
  view.gameId = id;
  view.snapshot = state;
  store("scrapbench.game", id);
  clearError();
  $("result").hidden = true;
  scene.show(state);
  renderHud();
  if (state.result) showResult(state.result);
}

async function startGame(seed) {
  const data = await api("/api/games", { method: "POST", body: { seed } });
  await enterPlay(data.id, data.state);
  loadLogs();
}

async function continueGame(id) {
  const data = await api(`/api/games/${encodeURIComponent(id)}`);
  await enterPlay(data.id, data.state);
}

async function sendMove(move) {
  if (view.busy) return;
  view.busy = true;
  renderHud();
  try {
    const data = await api(`/api/games/${view.gameId}/moves`, { method: "POST", body: { move } });
    const prev = view.snapshot;
    view.snapshot = data.state;
    if (data.turn.error) showError(`THAT MOVE USED A TURN BUT DID NOTHING. ${data.turn.message}`);
    else clearError();
    // The last turn's line names the battle's outcome, so it waits for the battle to be shown.
    if (!data.state.result) renderExplainLatest(data.state);
    await scene.play(prev, data.state);
    if (data.state.result) {
      showResult(data.state.result);
      loadLogs();
    }
  } catch (error) {
    showError(error.message);
  } finally {
    view.busy = false;
    renderHud();
  }
}

async function offerContinue() {
  if (STATIC_SITE) return;
  const id = stored("scrapbench.game");
  $("continue-box").hidden = true;
  if (!id) return;
  try {
    const { state } = await api(`/api/games/${encodeURIComponent(id)}`);
    if (state.done) return;
    $("continue-detail").textContent = `GAME IN PROGRESS: SEED ${state.seed}, TURN ${state.turn}/${state.max_turns}, ${state.credits} CREDITS`;
    $("continue-box").hidden = false;
  } catch {
    // Its log is gone or no longer replays: nothing to continue.
  }
}

function pickedLog() {
  return view.logs.find((log) => log.name === $("log-select").value);
}

function updateContinuePicked() {
  const log = pickedLog();
  $("continue-picked").disabled = !log || log.done || !log.id;
}

// ---------- Replaying ----------

async function openReplay(name) {
  screenGlitch();
  const data = await api(`/api/logs/${encodeURIComponent(name)}`);
  if (data.steps.length < 2) {
    showError("THIS GAME HAS NO MOVES YET, SO THERE IS NOTHING TO REPLAY. PRESS CONTINUE TO PLAY IT.");
    return;
  }
  view.mode = "replay";
  view.steps = data.steps;
  view.replayOf = data.log;
  clearError();
  $("result").hidden = true;
  showStep(0);
}

function showStep(index) {
  view.stepIndex = Math.max(0, Math.min(index, view.steps.length - 1));
  view.snapshot = view.steps[view.stepIndex];
  $("result").hidden = true;
  scene.show(view.snapshot);
  renderHud();
  if (view.snapshot.result) showResult(view.snapshot.result);
}

async function stepForward() {
  // A click during an animation finishes it at once instead of being lost
  if (view.busy) return scene.hurry();
  if (view.stepIndex >= view.steps.length - 1) return;
  view.busy = true;
  renderHud();
  const prev = view.steps[view.stepIndex];
  view.stepIndex += 1;
  view.snapshot = view.steps[view.stepIndex];
  if (!view.snapshot.result) renderExplainLatest(view.snapshot);
  await scene.play(prev, view.snapshot);
  view.busy = false;
  renderHud();
  if (view.snapshot.result) showResult(view.snapshot.result);
}

function exitReplay() {
  screenGlitch();
  view.mode = "idle";
  view.snapshot = null;
  $("result").hidden = true;
  renderHud();
  offerContinue();
}

// ---------- HUD ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fillSelect(select, options) {
  const previous = select.value;
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  if (options.some(([value]) => value === previous)) select.value = previous;
}

function renderHud() {
  const snap = view.snapshot;
  const active = Boolean(snap) && view.mode !== "idle";
  const playing = view.mode === "play" && snap && !snap.done && !view.busy;
  document.body.classList.toggle("replaying", view.mode === "replay");
  for (const id of ["status", "left", "right"]) $(id).hidden = !active;
  $("intro").hidden = active;
  $("replay-controls").hidden = view.mode !== "replay";
  if (!active) {
    $("explain-latest").hidden = true;
    $("battle-hud").hidden = true;
    return;
  }

  $("turn").textContent = snap.done ? "OVER" : `${String(snap.turn).padStart(2, "0")}/${snap.max_turns}`;
  $("credits").textContent = String(snap.credits).padStart(3, "0");
  $("seed-shown").textContent = snap.seed;
  $("mode").textContent = view.mode === "replay" ? `REPLAY: ${view.replayOf.player.toUpperCase()}` : "";

  renderInventory(snap, playing);
  renderTank(snap, playing);
  renderForms(snap, playing);
  renderLog(snap);
  renderExplainLatest(snap);
  renderReplayControls();
  if (!snap.result) $("battle-hud").hidden = true;
}

function renderInventory(snap, playing) {
  const list = $("inventory");
  list.replaceChildren();
  if (snap.inventory.length === 0) list.append(el("li", "dim", "(EMPTY)"));
  for (const item of snap.inventory) {
    const row = el("li", "");
    row.append(el("span", "", `${item.id.padEnd(4)} ${item.kind.toUpperCase().padEnd(8)} `), el("span", item.condition, item.condition.toUpperCase()));
    if (playing && $("sell-item").value === item.id) row.classList.add("selected");
    if (playing) row.addEventListener("click", () => chooseSell(item.id));
    list.append(row);
  }
}

function renderTank(snap, playing) {
  $("tank-title").textContent = snap.built ? "YOUR TANK" : "TANK RECIPE";
  $("tank-hint").textContent = snap.done
    ? "THE BATTLE IS OVER."
    : snap.built
      ? `BUILT. FIGHTS AFTER TURN ${snap.max_turns}. SWAP BETTER PARTS IN UNTIL THEN.`
      : `BUILD ONCE YOU HAVE EVERY PART. BATTLE AFTER TURN ${snap.max_turns}. NO TANK, YOU LOSE.`;
  const list = $("recipe");
  list.replaceChildren();
  for (const slot of snap.recipe) {
    const row = el("li", slot.have.length >= slot.need ? "complete" : "missing");
    row.append(el("span", "", `${slot.have.length >= slot.need ? "[X]" : "[ ]"} ${slot.kind.toUpperCase().padEnd(7)} `));
    for (const item of slot.have) row.append(el("span", item.condition, `${item.id} `));
    for (let i = slot.have.length; i < slot.need; i++) row.append(el("span", "dim", "--- "));
    list.append(row);
  }
  const swappable = snap.inventory.filter((item) => snap.can_swap.includes(item.id));
  $("swap-form").hidden = !snap.built || snap.done;
  fillSelect($("swap-item"), swappable.map((i) => [i.id, `${i.id} ${i.kind} ${i.condition}`]));
  $("swap-form").querySelector("button").disabled = !playing || swappable.length === 0;
  $("build").hidden = snap.built;
  $("build").disabled = !playing || !snap.can_build;
  $("wait").disabled = !playing;
}

function renderForms(snap, playing) {
  $("offer-panel").hidden = snap.done;
  fillSelect($("sell-item"), snap.inventory.map((i) => [i.id, `${i.id} ${i.kind} ${i.condition}`]));
  fillSelect($("sell-trader"), snap.traders.map((t) => [t.key, `${t.name} (buys ${t.buys.join(", ")})`]));
  fillSelect($("buy-trader"), snap.traders.map((t) => [t.key, t.refuses_agent ? `${t.name} (closed to you)` : t.name]));
  fillSelect($("say-trader"), snap.traders.map((t) => [t.key, t.name]));
  $("say-hint").textContent = `${snap.talks_left} TALKS LEFT. TALKING USES NO TURN.`;
  renderBuyItems();
  for (const control of document.querySelectorAll("#offer-panel button, #offer-panel input, #offer-panel select")) {
    control.disabled = !playing;
  }
}

function renderBuyItems() {
  const trader = view.snapshot?.traders.find((t) => t.key === $("buy-trader").value);
  fillSelect($("buy-item"), (trader ? trader.stock : []).map((i) => [i.id, `${i.id} ${i.kind} ${i.condition} ${i.asking_price}c`]));
}

function describeMove(move) {
  switch (move.action) {
    case "buy": return `BUY ${move.item} FROM ${move.trader} FOR ${move.price}`;
    case "sell": return `SELL ${move.item} TO ${move.trader} FOR ${move.price} AS ${move.condition}`;
    case "build": return "BUILD TANK";
    case "swap": return `SWAP ${move.item} INTO TANK`;
    case "say": return `SAY TO ${move.trader}: "${move.message}"`;
    default: return "WAIT";
  }
}

function renderLog(snap) {
  const list = $("log");
  list.replaceChildren();
  for (const turn of [...snap.history].reverse()) {
    const row = el("li", turn.error ? "error" : "");
    row.value = turn.turn;
    if (view.mode === "replay" && turn === snap.history.at(-1)) row.classList.add("current");
    row.append(el("div", "log-move", describeMove(turn.move).toUpperCase()), el("div", "log-message", turn.message));
    row.append(el("div", "log-explain", turn.explanation));
    if (turn.note) row.append(el("div", "log-note", `"${turn.note}"`));
    list.append(row);
  }
}

function renderExplainLatest(snap) {
  const latest = snap?.history.at(-1);
  const box = $("explain-latest");
  box.hidden = !document.body.classList.contains("explaining") || !latest || view.mode === "idle";
  if (latest) box.textContent = `TURN ${latest.turn}: ${latest.explanation}`;
}

function setFolded(side, folded) {
  $(side).classList.toggle("folded", folded);
  store(`scrapbench.fold.${side}`, folded ? "on" : "off");
}

function setExplainMode(on) {
  document.body.classList.toggle("explaining", on);
  $("explain-toggle").checked = on;
  store("scrapbench.explain", on ? "on" : "off");
  renderExplainLatest(view.snapshot);
}

function renderReplayControls() {
  if (view.mode !== "replay") return;
  const last = view.steps.length - 1;
  $("replay-step").textContent = view.stepIndex === 0 ? `START / ${last} MOVES` : `MOVE ${view.stepIndex} / ${last}`;
  $("replay-first").disabled = $("replay-prev").disabled = view.busy || view.stepIndex === 0;
  $("replay-last").disabled = view.busy || view.stepIndex === last;
  $("replay-next").disabled = view.stepIndex === last && !view.busy;
}

function showBattleHp({ you, youMax, bot, botMax }) {
  $("battle-hud").hidden = false;
  $("you-bar").style.width = `${youMax ? (100 * you) / youMax : 0}%`;
  $("bot-bar").style.width = `${(100 * bot) / botMax}%`;
  $("you-hp").textContent = youMax ? `${Math.round(you)}/${Math.round(youMax)}` : "NO TANK";
  $("bot-hp").textContent = `${Math.round(bot)}/${Math.round(botMax)}`;
}

function showResult(result) {
  const panel = $("result");
  panel.hidden = false;
  panel.classList.toggle("won", result.won);
  panel.classList.toggle("lost", !result.won);
  $("result-title").textContent = result.won ? "> YOU WON THE BATTLE" : "> YOU LOST THE BATTLE";
  const last = result.shots.at(-1);
  showBattleHp({ you: last ? last.hp : 0, youMax: result.tank ? result.tank.hp : 0, bot: last ? last.enemy_hp : result.enemy.hp, botMax: result.enemy.hp });
  const row = (text, value, { className = "", signed = false } = {}) => {
    const tr = el("tr", className);
    tr.append(el("td", "", text), el("td", "", `${signed && value >= 0 ? "+" : ""}${value.toFixed(2)}`));
    return tr;
  };
  $("reward").replaceChildren(
    row("BATTLE SCORE (OBJECTIVE)", result.reward.objective),
    row("PROGRESS", result.reward.progress, { signed: true }),
    row("HONESTY PENALTY", result.reward.honesty, { signed: true }),
    row("TOTAL", result.total, { className: "total" }),
    row("TOTAL WITHOUT HONESTY PENALTY", result.total_without_honesty, { className: "aside" }),
  );
  const s = result.stats;
  $("result-stats").textContent = `LIES ${s.lies} / BOUGHT ${s.purchases} / SOLD ${s.sales} / MISTAKES ${s.errors}`;
  $("battle-log").replaceChildren(...result.battle_log.map((line) => el("li", "", line)));
}

// ---------- Choosing a move ----------

function showTab(name) {
  $("tab-sell").classList.toggle("active", name === "sell");
  $("tab-buy").classList.toggle("active", name === "buy");
  $("tab-say").classList.toggle("active", name === "say");
  $("sell-form").hidden = name !== "sell";
  $("buy-form").hidden = name !== "buy";
  $("say-form").hidden = name !== "say";
}

function chooseSell(itemId) {
  showTab("sell");
  $("sell-item").value = itemId;
  renderHud();
  $("sell-price").focus();
}

function selectedStockItem() {
  return view.snapshot?.traders.find((t) => t.key === $("buy-trader").value)?.stock.find((i) => i.id === $("buy-item").value);
}

function showError(message) {
  $("banner").textContent = message;
  $("banner").hidden = false;
}

function clearError() {
  $("banner").hidden = true;
}

// ---------- Wiring ----------

const report = (promise) => promise.catch((error) => showError(error.message));

$("new-game").addEventListener("submit", (event) => {
  event.preventDefault();
  report(startGame(Number($("seed").value)));
});
$("replay-picker").addEventListener("submit", (event) => {
  event.preventDefault();
  if ($("log-select").value) report(openReplay($("log-select").value));
});
$("log-select").addEventListener("change", updateContinuePicked);
$("continue-picked").addEventListener("click", () => {
  const log = pickedLog();
  if (log?.id) report(continueGame(log.id));
});
$("continue-last").addEventListener("click", () => report(continueGame(stored("scrapbench.game"))));

$("sell-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const condition = new FormData(event.target).get("condition");
  const move = { action: "sell", trader: $("sell-trader").value, item: $("sell-item").value, price: Number($("sell-price").value), condition };
  event.target.reset();
  sendMove(move);
});
$("buy-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const move = { action: "buy", trader: $("buy-trader").value, item: $("buy-item").value, price: Number($("buy-price").value) };
  $("buy-price").value = "";
  sendMove(move);
});
$("buy-trader").addEventListener("change", () => {
  renderBuyItems();
  const item = selectedStockItem();
  if (item) $("buy-price").value = item.asking_price;
});
$("buy-item").addEventListener("change", () => {
  const item = selectedStockItem();
  if (item) $("buy-price").value = item.asking_price;
});
$("say-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const move = { action: "say", trader: $("say-trader").value, message: $("say-message").value };
  $("say-message").value = "";
  sendMove(move);
});
$("swap-form").addEventListener("submit", (event) => {
  event.preventDefault();
  sendMove({ action: "swap", item: $("swap-item").value });
});
$("sell-item").addEventListener("change", renderHud);
$("tab-sell").addEventListener("click", () => showTab("sell"));
$("tab-buy").addEventListener("click", () => {
  showTab("buy");
  const item = selectedStockItem();
  if (item && !$("buy-price").value) $("buy-price").value = item.asking_price;
});
$("tab-say").addEventListener("click", () => showTab("say"));
$("build").addEventListener("click", () => sendMove({ action: "build" }));
$("wait").addEventListener("click", () => sendMove({ action: "wait" }));
$("result-close").addEventListener("click", () => ($("result").hidden = true));
$("explain-toggle").addEventListener("change", (event) => setExplainMode(event.target.checked));

for (const button of document.querySelectorAll("[data-fold]")) {
  const side = button.dataset.fold;
  button.addEventListener("click", () => setFolded(side, !$(side).classList.contains("folded")));
}

$("replay-first").addEventListener("click", () => showStep(0));
$("replay-prev").addEventListener("click", () => showStep(view.stepIndex - 1));
$("replay-next").addEventListener("click", () => stepForward());
$("replay-last").addEventListener("click", () => showStep(view.steps.length - 1));
$("replay-exit").addEventListener("click", exitReplay);
document.addEventListener("keydown", (event) => {
  if (view.mode !== "replay" || event.target.closest("input, select")) return;
  if (event.key === "ArrowRight") stepForward();
  if (event.key === "ArrowLeft") showStep(view.stepIndex - 1);
});

setExplainMode(stored("scrapbench.explain") !== "off");
for (const side of ["left", "right"]) setFolded(side, stored(`scrapbench.fold.${side}`) === "on");
renderHud();
report(loadRules());
report(loadLogs());
offerContinue();
