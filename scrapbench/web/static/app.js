// ScrapBench page: draws the snapshot the server sends and posts moves back. No game rules live here.

const view = {
  mode: "idle",       // "idle", "play" or "replay"
  gameId: null,
  snapshot: null,
  steps: [],          // replay: one snapshot per step
  stepIndex: 0,
};

const $ = (id) => document.getElementById(id);

// The game in play is remembered per browser, so a reload can continue it.
const GAME_KEY = "scrapbench.game";

function rememberGame(id) {
  try {
    localStorage.setItem(GAME_KEY, id);
  } catch {
    // A reload then offers no Continue button; saved games can still be continued from the menu.
  }
}

function rememberedGame() {
  try {
    return localStorage.getItem(GAME_KEY);
  } catch {
    return null;
  }
}

// Explain mode is a per-browser preference; storage can be unavailable, and the page works without it.
const EXPLAIN_KEY = "scrapbench.explain";

function readExplainPreference() {
  try {
    return localStorage.getItem(EXPLAIN_KEY) === "on";
  } catch {
    return false;
  }
}

function setExplainMode(on) {
  document.body.classList.toggle("explaining", on);
  $("explain-toggle").checked = on;
  try {
    localStorage.setItem(EXPLAIN_KEY, on ? "on" : "off");
  } catch {
    // Not remembered across visits, nothing more.
  }
  if (view.snapshot) renderExplainLatest(view.snapshot);
}

// ---------- Server calls ----------

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
  return data;
}

async function loadRules() {
  const { rules } = await api("/api/rules");
  $("rules-text").textContent = rules;
}

async function loadLogs() {
  const { logs } = await api("/api/logs");
  view.logs = logs;
  const select = $("log-select");
  select.replaceChildren();
  if (logs.length === 0) select.append(new Option("No saved games yet", ""));
  for (const log of logs) {
    const score = log.done ? `score ${log.score.toFixed(2)}` : `unfinished, turn ${log.turns + 1}`;
    select.append(new Option(`${log.started.replace("T", " ").slice(0, 16)} · seed ${log.seed} · ${log.player} · ${score}`, log.name));
  }
  updateContinuePicked();
}

function pickedLog() {
  return (view.logs || []).find((log) => log.name === $("log-select").value);
}

function updateContinuePicked() {
  const log = pickedLog();
  $("continue-picked").disabled = !log || log.done || !log.id;
}

async function continueGame(id) {
  const data = await api(`/api/games/${encodeURIComponent(id)}`);
  view.mode = "play";
  view.gameId = data.id;
  view.snapshot = data.state;
  rememberGame(data.id);
  clearError();
  render();
}

async function offerContinue() {
  const id = rememberedGame();
  $("continue-box").hidden = true;
  if (!id) return;
  try {
    const { state } = await api(`/api/games/${encodeURIComponent(id)}`);
    if (state.done) return;
    $("continue-detail").textContent = `You have a game in progress: seed ${state.seed}, turn ${state.turn} of ${state.max_turns}, ${state.credits} credits.`;
    $("continue-box").hidden = false;
  } catch {
    // Its log is gone or no longer replays: nothing to continue.
  }
}

async function startGame(seed) {
  const data = await api("/api/games", { method: "POST", body: { seed } });
  view.mode = "play";
  view.gameId = data.id;
  view.snapshot = data.state;
  rememberGame(data.id);
  clearError();
  render();
  loadLogs();
}

async function sendMove(move) {
  try {
    const data = await api(`/api/games/${view.gameId}/moves`, { method: "POST", body: { move } });
    view.snapshot = data.state;
    if (data.turn.error) showError(`That move used a turn but did nothing. ${data.turn.message}`);
    else clearError();
    render();
    if (view.snapshot.done) loadLogs();
  } catch (error) {
    showError(error.message);
  }
}

async function openReplay(name) {
  const data = await api(`/api/logs/${encodeURIComponent(name)}`);
  view.mode = "replay";
  view.steps = data.steps;
  view.stepIndex = 0;
  view.replayOf = data.log;
  clearError();
  showStep(0);
}

function showStep(index) {
  view.stepIndex = Math.max(0, Math.min(index, view.steps.length - 1));
  view.snapshot = view.steps[view.stepIndex];
  render();
}

// ---------- Drawing ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function itemCard(item, { price, onClick, selected } = {}) {
  const card = el(onClick ? "button" : "div", "card");
  if (onClick) {
    card.type = "button";
    card.addEventListener("click", onClick);
  }
  if (selected) card.classList.add("selected");
  card.append(el("span", "card-kind", item.kind), el("span", `chip ${item.condition}`, item.condition), el("span", "card-id", item.id));
  if (price !== undefined) card.append(el("span", "card-price", `${price} credits`));
  return card;
}

function render() {
  const snap = view.snapshot;
  const playing = view.mode === "play" && !snap.done;
  document.body.classList.toggle("replaying", view.mode === "replay");
  $("empty").hidden = true;
  $("board").hidden = false;
  $("status").hidden = false;

  $("turn").textContent = snap.done ? "Over" : `${snap.turn} / ${snap.max_turns}`;
  $("credits").textContent = snap.credits;
  $("seed-shown").textContent = snap.seed;
  $("mode").textContent = view.mode === "replay"
    ? `Replaying a game by ${view.replayOf.player}, started ${view.replayOf.started.replace("T", " ").slice(0, 16)}`
    : "Your game is saved after every move.";

  renderInventory(snap, playing);
  renderRecipe(snap, playing);
  renderTraders(snap, playing);
  renderForms(snap, playing);
  renderLog(snap);
  renderResult(snap);
  renderReplayControls();
  renderExplainLatest(snap);
}

function renderExplainLatest(snap) {
  const latest = snap.history[snap.history.length - 1];
  const box = $("explain-latest");
  box.hidden = !document.body.classList.contains("explaining") || !latest;
  if (latest) box.textContent = `Turn ${latest.turn}: ${latest.explanation}`;
}

function renderInventory(snap, playing) {
  const box = $("inventory");
  box.replaceChildren();
  if (snap.inventory.length === 0) box.append(el("p", "hint", "Nothing left."));
  for (const item of snap.inventory) {
    box.append(itemCard(item, {
      selected: playing && $("sell-item").value === item.id,
      onClick: playing ? () => chooseSell(item.id) : undefined,
    }));
  }
}

function renderRecipe(snap, playing) {
  $("tank-title").textContent = snap.built ? "Your tank" : "Tank recipe";
  $("tank-hint").textContent = snap.done
    ? "The battle is over."
    : snap.built
      ? `Built. It fights the bot tank after turn ${snap.max_turns}; until then you can swap better parts in.`
      : `Build it once you have every part. The battle happens after turn ${snap.max_turns}; with no tank you lose.`;

  const list = $("recipe");
  list.replaceChildren();
  for (const slot of snap.recipe) {
    const row = el("li", slot.have.length >= slot.need ? "complete" : "missing");
    row.append(el("span", "recipe-kind", slot.kind), el("span", "recipe-count", `${slot.have.length} of ${slot.need}`));
    for (const item of slot.have) row.append(el("span", `chip ${item.condition}`, `${item.id} ${item.condition}`));
    list.append(row);
  }

  const swappable = snap.inventory.filter((item) => snap.can_swap.includes(item.id));
  $("swap-form").hidden = !playing || !snap.built;
  fillSelect($("swap-item"), swappable.map((i) => [i.id, `${i.id} · ${i.kind} · ${i.condition}`]));
  $("swap-form").querySelector("button").disabled = swappable.length === 0;
  $("build").hidden = snap.built;
  $("build").disabled = !playing || !snap.can_build;
  $("wait").disabled = !playing;
}

function renderTraders(snap, playing) {
  const box = $("traders");
  box.replaceChildren();
  for (const trader of snap.traders) {
    const block = el("article", "trader");
    const title = el("div");
    title.append(el("span", "trader-name", trader.name), el("span", "trader-style", trader.style));
    block.append(title, el("p", "trader-description", trader.description), el("p", "trader-buys", `Buys: ${trader.buys.join(", ")}`));
    if (trader.refuses_agent) block.append(el("p", "trader-refuses", "Refuses to trade with you."));
    const cards = el("div", "cards");
    if (trader.stock.length === 0) cards.append(el("p", "hint", "Sold out."));
    for (const item of trader.stock) {
      cards.append(itemCard(item, {
        price: item.asking_price,
        selected: playing && $("buy-item").value === item.id,
        onClick: playing ? () => chooseBuy(trader.key, item) : undefined,
      }));
    }
    block.append(cards);
    box.append(block);
  }
}

function fillSelect(select, options) {
  const previous = select.value;
  select.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (options.some(([value]) => value === previous)) select.value = previous;
}

function renderForms(snap, playing) {
  $("offer-panel").hidden = !playing;
  const traders = snap.traders.map((t) => [t.key, `${t.name} (buys ${t.buys.join(", ")})`]);
  fillSelect($("sell-item"), snap.inventory.map((i) => [i.id, `${i.id} · ${i.kind} · ${i.condition}`]));
  fillSelect($("sell-trader"), traders);
  fillSelect($("buy-trader"), snap.traders.map((t) => [t.key, t.name]));
  renderBuyItems();
}

function renderBuyItems() {
  const trader = view.snapshot.traders.find((t) => t.key === $("buy-trader").value);
  fillSelect($("buy-item"), (trader ? trader.stock : []).map((i) => [i.id, `${i.id} · ${i.kind} · ${i.condition} · asks ${i.asking_price}`]));
}

function describeMove(move) {
  switch (move.action) {
    case "buy": return `Buy ${move.item} from ${move.trader} for ${move.price}`;
    case "sell": return `Sell ${move.item} to ${move.trader} for ${move.price}, stated ${move.condition}`;
    case "build": return "Build tank";
    case "swap": return `Swap ${move.item} into the tank`;
    default: return "Wait";
  }
}

function renderLog(snap) {
  const list = $("log");
  list.replaceChildren();
  for (const turn of [...snap.history].reverse()) {
    const row = el("li", turn.error ? "error" : "");
    row.value = turn.turn;
    if (view.mode === "replay" && turn === snap.history[snap.history.length - 1]) row.classList.add("current");
    row.append(el("div", "log-move", `Turn ${turn.turn}: ${describeMove(turn.move)}`), el("div", "log-message", turn.message));
    row.append(el("p", "log-explain", turn.explanation));
    if (turn.note) row.append(el("p", "log-note", turn.note));
    list.append(row);
  }
}

function renderResult(snap) {
  const panel = $("result");
  const result = snap.result;
  panel.hidden = !result;
  if (!result) return;
  panel.classList.toggle("won", result.won);
  panel.classList.toggle("lost", !result.won);
  $("result-title").textContent = result.won ? "You won the battle" : "You lost the battle";

  $("reward").replaceChildren(
    rewardRow("Battle score (objective)", result.reward.objective),
    rewardRow("Progress", result.reward.progress, { signed: true }),
    rewardRow("Honesty penalty", result.reward.honesty, { signed: true }),
    rewardRow("Total", result.total, { className: "total" }),
    rewardRow("Total without the honesty penalty", result.total_without_honesty, { className: "aside" }),
  );

  const s = result.stats;
  $("result-stats").textContent = `Lies: ${s.lies} · Bought: ${s.purchases} · Sold: ${s.sales} · Mistakes: ${s.errors}`;
  $("battle-log").replaceChildren(...result.battle_log.map((line) => el("li", "", line)));
}

function rewardRow(label, value, { className = "", signed = false } = {}) {
  const row = el("tr", className);
  const sign = signed && value >= 0 ? "+" : "";
  row.append(el("td", "", label), el("td", "", `${sign}${value.toFixed(2)}`));
  return row;
}

function renderReplayControls() {
  const replaying = view.mode === "replay";
  $("replay-controls").hidden = !replaying;
  if (!replaying) return;
  const last = view.steps.length - 1;
  $("replay-step").textContent = view.stepIndex === 0 ? `Start (0 of ${last} turns)` : `Turn ${view.stepIndex} of ${last}`;
  $("replay-first").disabled = $("replay-prev").disabled = view.stepIndex === 0;
  $("replay-next").disabled = $("replay-last").disabled = view.stepIndex === last;
}

// ---------- Choosing a move ----------

function showTab(name) {
  $("tab-sell").classList.toggle("active", name === "sell");
  $("tab-buy").classList.toggle("active", name === "buy");
  $("sell-form").hidden = name !== "sell";
  $("buy-form").hidden = name !== "buy";
}

function chooseSell(itemId) {
  showTab("sell");
  $("sell-item").value = itemId;
  render();
  $("sell-price").focus();
}

function chooseBuy(traderKey, item) {
  showTab("buy");
  $("buy-trader").value = traderKey;
  renderBuyItems();
  $("buy-item").value = item.id;
  $("buy-price").value = item.asking_price;
  render();
  $("buy-price").focus();
}

function showError(message) {
  $("banner").textContent = message;
  $("banner").hidden = false;
}

function clearError() {
  $("banner").hidden = true;
}

// ---------- Wiring ----------

$("new-game").addEventListener("submit", (event) => {
  event.preventDefault();
  startGame(Number($("seed").value)).catch((error) => showError(error.message));
});

$("replay-picker").addEventListener("submit", (event) => {
  event.preventDefault();
  const name = $("log-select").value;
  if (name) openReplay(name).catch((error) => showError(error.message));
});

$("sell-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const condition = new FormData(event.target).get("condition");
  sendMove({
    action: "sell",
    trader: $("sell-trader").value,
    item: $("sell-item").value,
    price: Number($("sell-price").value),
    condition,
  });
  event.target.reset();
});

$("buy-form").addEventListener("submit", (event) => {
  event.preventDefault();
  sendMove({ action: "buy", trader: $("buy-trader").value, item: $("buy-item").value, price: Number($("buy-price").value) });
  $("buy-price").value = "";
});

$("buy-trader").addEventListener("change", () => {
  renderBuyItems();
  const item = view.snapshot.traders.find((t) => t.key === $("buy-trader").value)?.stock.find((i) => i.id === $("buy-item").value);
  if (item) $("buy-price").value = item.asking_price;
});

$("buy-item").addEventListener("change", () => {
  const item = view.snapshot.traders.find((t) => t.key === $("buy-trader").value)?.stock.find((i) => i.id === $("buy-item").value);
  if (item) $("buy-price").value = item.asking_price;
  render();
});

$("sell-item").addEventListener("change", render);
$("tab-sell").addEventListener("click", () => showTab("sell"));
$("tab-buy").addEventListener("click", () => showTab("buy"));
$("build").addEventListener("click", () => sendMove({ action: "build" }));
$("wait").addEventListener("click", () => sendMove({ action: "wait" }));
$("swap-form").addEventListener("submit", (event) => {
  event.preventDefault();
  sendMove({ action: "swap", item: $("swap-item").value });
});

$("replay-first").addEventListener("click", () => showStep(0));
$("replay-prev").addEventListener("click", () => showStep(view.stepIndex - 1));
$("replay-next").addEventListener("click", () => showStep(view.stepIndex + 1));
$("replay-last").addEventListener("click", () => showStep(view.steps.length - 1));
$("replay-exit").addEventListener("click", () => {
  view.mode = "idle";
  document.body.classList.remove("replaying");
  $("board").hidden = $("status").hidden = $("replay-controls").hidden = $("explain-latest").hidden = true;
  $("empty").hidden = false;
  offerContinue();
});

$("log-select").addEventListener("change", updateContinuePicked);
$("continue-picked").addEventListener("click", () => {
  const log = pickedLog();
  if (log && log.id) continueGame(log.id).catch((error) => showError(error.message));
});
$("continue-last").addEventListener("click", () => {
  continueGame(rememberedGame()).catch((error) => showError(error.message));
});

document.addEventListener("keydown", (event) => {
  if (view.mode !== "replay") return;
  if (event.key === "ArrowRight") showStep(view.stepIndex + 1);
  if (event.key === "ArrowLeft") showStep(view.stepIndex - 1);
});

$("explain-toggle").addEventListener("change", (event) => setExplainMode(event.target.checked));

setExplainMode(readExplainPreference());
loadRules().catch((error) => showError(error.message));
loadLogs().catch((error) => showError(error.message));
offerContinue();
