// ScrapBench 3D view: a vector-wireframe scrapyard drawn from game snapshots.
// It knows no rules. `show(snapshot)` draws a state; `play(prev, next)` animates the turn between two states
// (and the battle when `next` holds the result), so live play and replays of saved games use the same calls.

import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { THEME } from "./theme.js";

const C = THEME.colors;

// Where things stand on the ground (x across, z toward the viewer).
const STALL_X = [-5.4, 0, 5.4];
const STALL_Z = -5;
const YARD = { x: -5.0, z: 4.4, columns: 4, spacing: 1.0 };
const BAY = new THREE.Vector3(4.2, 0, 4.4);
const ARENA = { you: new THREE.Vector3(-3.6, 0, 0.4), bot: new THREE.Vector3(3.6, 0, 0.4) };
const TOWN_VIEW = { position: new THREE.Vector3(0, 12.5, 13.5), target: new THREE.Vector3(0, 0, -0.2) };
const ARENA_VIEW = { position: new THREE.Vector3(0, 6.5, 10.5), target: new THREE.Vector3(0, 0.6, 0.4) };
// The town is framed for this width-to-height shape; a narrower view widens the lens so the whole town still fits.
const CAMERA_FOV = 42;
const FRAMED_ASPECT = 1.5;

// ---------- Lines and materials ----------

// `style` is a condition ("good", "worn", "broken") or "ghost" / "dim"; `color` overrides the condition's color.
function material(style, color) {
  const L = THEME.lines;
  switch (style) {
    case "worn":
      return new THREE.LineDashedMaterial({ color: color ?? C.worn, dashSize: L.dashSize, gapSize: L.gapSize, transparent: true });
    case "broken": {
      const broken = new THREE.LineBasicMaterial({ color: color ?? C.broken, transparent: true });
      broken.userData.flicker = true;
      return broken;
    }
    case "ghost": {
      const ghost = new THREE.LineDashedMaterial({
        color: C.lineDim, dashSize: L.dashSize, gapSize: L.gapSize, transparent: true, opacity: L.ghostOpacity,
      });
      ghost.userData.ghost = true;
      return ghost;
    }
    case "dim":
      return new THREE.LineBasicMaterial({ color: color ?? C.lineDim, transparent: true, opacity: L.gridOpacity });
    default:
      return new THREE.LineBasicMaterial({ color: color ?? C.good, transparent: true });
  }
}

function edges(geometry, style, color) {
  const lines = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 20), material(style, color));
  lines.computeLineDistances();
  geometry.dispose();
  return lines;
}

function segments(pairs, style, color) {
  const geometry = new THREE.BufferGeometry().setFromPoints(pairs.flat().map(([x, y, z]) => new THREE.Vector3(x, y, z)));
  const lines = new THREE.LineSegments(geometry, material(style, color));
  lines.computeLineDistances();
  return lines;
}

function at(object, x, y, z, rotation = [0, 0, 0]) {
  object.position.set(x, y, z);
  object.rotation.set(...rotation);
  return object;
}

function label(text, className) {
  const element = document.createElement("div");
  element.className = `scene-label ${className}`;
  element.textContent = text;
  return new CSS2DObject(element);
}

// A small deterministic random source, so the town looks the same on every load.
function seeded(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- Item models (one per kind, all built from primitives) ----------

const ITEM_MODELS = {
  engine: (style) => [
    at(edges(new THREE.BoxGeometry(0.5, 0.32, 0.4), style), 0, 0.16, 0),
    at(edges(new THREE.CylinderGeometry(0.08, 0.08, 0.22, 6), style), 0.1, 0.42, 0),
    at(edges(new THREE.CylinderGeometry(0.08, 0.08, 0.22, 6), style), -0.1, 0.42, 0),
  ],
  cannon: (style) => [
    at(edges(new THREE.BoxGeometry(0.22, 0.2, 0.22), style), -0.22, 0.12, 0),
    at(edges(new THREE.CylinderGeometry(0.06, 0.06, 0.6, 6), style), 0.17, 0.12, 0, [0, 0, Math.PI / 2]),
  ],
  armor: (style) => [at(edges(new THREE.BoxGeometry(0.56, 0.07, 0.42), style), 0, 0.12, 0, [0.35, 0.3, 0])],
  tracks: (style) => [
    at(edges(new THREE.CylinderGeometry(0.16, 0.16, 0.1, 8), style), -0.17, 0.17, 0, [Math.PI / 2, 0, 0]),
    at(edges(new THREE.CylinderGeometry(0.16, 0.16, 0.1, 8), style), 0.17, 0.17, 0, [Math.PI / 2, 0, 0]),
    segments([[[-0.17, 0.33, 0], [0.17, 0.33, 0]], [[-0.17, 0.01, 0], [0.17, 0.01, 0]]], style),
  ],
  battery: (style) => [
    at(edges(new THREE.BoxGeometry(0.3, 0.34, 0.24), style), 0, 0.17, 0),
    at(edges(new THREE.CylinderGeometry(0.04, 0.04, 0.08, 5), style), -0.07, 0.38, 0),
    at(edges(new THREE.CylinderGeometry(0.04, 0.04, 0.08, 5), style), 0.07, 0.38, 0),
  ],
};

function itemModel(kind, style) {
  const group = new THREE.Group();
  group.add(...(ITEM_MODELS[kind] ?? ITEM_MODELS.battery)(style));
  return group;
}

// ---------- The tank: hull plus one slot per recipe part ----------

// `parts` maps a slot to a condition, null for a missing part (drawn as a ghost). `color` draws every present part
// in one color (the bot tank, or yours in battle); `opacity` dims present parts (held but not built in).
function tankModel(parts, { color, opacity = 1 } = {}) {
  const tank = new THREE.Group();
  const part = (geometry, slot) => edges(geometry, parts[slot] === null ? "ghost" : parts[slot], color);
  const hull = (geometry) => edges(geometry, "good", color ?? C.line);
  tank.add(at(hull(new THREE.BoxGeometry(2.3, 0.45, 1.3)), 0, 0.62, 0));
  tank.add(segments([[[1.15, 0.85, -0.65], [1.45, 0.62, -0.65]], [[1.15, 0.85, 0.65], [1.45, 0.62, 0.65]],
    [[1.45, 0.62, -0.65], [1.45, 0.62, 0.65]], [[1.15, 0.4, -0.65], [1.45, 0.62, -0.65]],
    [[1.15, 0.4, 0.65], [1.45, 0.62, 0.65]]], "good", color ?? C.line));
  tank.add(at(part(new THREE.BoxGeometry(0.6, 0.32, 1.0), "engine"), -0.8, 1.0, 0));
  tank.add(at(part(new THREE.BoxGeometry(0.9, 0.36, 0.85), "cannon"), 0.1, 1.03, 0));
  tank.add(at(part(new THREE.CylinderGeometry(0.07, 0.07, 1.3, 6), "cannon"), 1.2, 1.05, 0, [0, 0, Math.PI / 2]));
  for (const [index, z] of [[0, -0.74], [1, 0.74]]) {
    tank.add(at(part(new THREE.BoxGeometry(2.2, 0.38, 0.05), `armor${index}`), 0, 0.68, z * 1.05));
    tank.add(at(part(new THREE.BoxGeometry(2.6, 0.38, 0.32), "tracks"), 0, 0.2, z));
    for (const x of [-0.9, -0.3, 0.3, 0.9]) {
      tank.add(at(part(new THREE.CylinderGeometry(0.15, 0.15, 0.34, 8), "tracks"), x, 0.2, z, [Math.PI / 2, 0, 0]));
    }
  }
  if (opacity < 1) {
    tank.traverse((child) => {
      if (child.material && !child.material.userData.ghost) child.material.opacity = opacity;
    });
  }
  return tank;
}

// The tank's slots from a list of parts (recipe `have` entries or result parts): armor fills two slots.
function slotsFrom(parts) {
  const slots = { engine: null, cannon: null, armor0: null, armor1: null, tracks: null };
  let armor = 0;
  for (const part of parts) {
    if (part.kind === "armor") slots[`armor${armor++}`] = part.condition;
    else slots[part.kind] = part.condition;
  }
  return slots;
}

// ---------- Layout: where each item of a snapshot sits ----------

export function layout(snapshot) {
  const places = new Map();
  snapshot.traders.forEach((trader, t) => {
    trader.stock.forEach((item, i) => {
      const row = Math.floor(i / 3);
      places.set(item.id, new THREE.Vector3(STALL_X[t] - 1.1 + (i % 3) * 1.1, 0, STALL_Z + 2.0 + row * 0.95));
    });
  });
  snapshot.inventory.forEach((item, i) => {
    const row = Math.floor(i / YARD.columns);
    places.set(item.id, new THREE.Vector3(YARD.x + (i % YARD.columns) * YARD.spacing, 0, YARD.z - 0.5 + row * YARD.spacing));
  });
  if (snapshot.built) for (const slot of snapshot.recipe) for (const item of slot.have) places.set(item.id, BAY.clone());
  return places;
}

function stallPosition(snapshot, traderKey) {
  const index = snapshot.traders.findIndex((t) => t.key === traderKey);
  return new THREE.Vector3(STALL_X[Math.max(index, 0)], 0, STALL_Z + 0.8);
}

// ---------- The scene ----------

export class ScrapScene {
  constructor(container, { onBattleHp } = {}) {
    this.container = container;
    this.onBattleHp = onBattleHp ?? (() => {});
    this.flickers = [];
    this.tweens = [];
    this.clock = new THREE.Clock();

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(C.background);
    container.append(this.renderer.domElement);

    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = "scene-labels";
    container.append(this.labels.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(C.background, 20, 42);
    this.camera = new THREE.PerspectiveCamera(CAMERA_FOV, 1, 0.1, 100);
    this.cameraTarget = TOWN_VIEW.target.clone();
    this.camera.position.copy(TOWN_VIEW.position);

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), THEME.glow.strength, THEME.glow.radius, THEME.glow.threshold);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.buildTown();
    this.dynamic = new THREE.Group();
    this.scene.add(this.dynamic);

    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (!width || !height) return;
    this.camera.aspect = width / height;
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(CAMERA_FOV / 2));
    const fitted = halfHeight * Math.max(1, FRAMED_ASPECT / this.camera.aspect);
    this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(fitted));
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.composer.setSize(width, height);
    this.labels.setSize(width, height);
  }

  // ---------- Static town ----------

  buildTown() {
    const town = new THREE.Group();
    const grid = new THREE.GridHelper(44, 44, C.lineDim, C.lineDim);
    grid.material.transparent = true;
    grid.material.opacity = THEME.lines.gridOpacity;
    town.add(grid);

    // Fence around the yard and a road to the arena.
    const fence = [[-9, -8], [9, -8], [9, 7], [-9, 7]];
    town.add(segments(fence.map((p, i) => [[p[0], 0.6, p[1]], [fence[(i + 1) % 4][0], 0.6, fence[(i + 1) % 4][1]]]), "dim"));
    for (const [x, z] of fence) town.add(segments([[[x, 0, z], [x, 0.9, z]]], "dim"));

    // Scrap heaps and towers in the back, the same every load.
    const random = seeded(7);
    for (let i = 0; i < 16; i++) {
      const x = -8.5 + random() * 17;
      const z = -7.2 - random() * 2.5;
      const size = 0.5 + random() * 1.1;
      const heap = random() > 0.5 ? new THREE.ConeGeometry(size, size * 1.1, 5) : new THREE.BoxGeometry(size, size * 0.7, size);
      town.add(at(edges(heap, "dim"), x, size * 0.45, z, [0, random() * Math.PI, random() * 0.3]));
    }
    for (const x of [-8.2, 8.2]) town.add(at(edges(new THREE.CylinderGeometry(0.35, 0.5, 4.5, 6), "dim"), x, 2.25, -6.5));

    // Areas on the ground.
    const outline = (x, z, w, d) =>
      segments([[[x, 0.01, z], [x + w, 0.01, z]], [[x + w, 0.01, z], [x + w, 0.01, z + d]],
        [[x + w, 0.01, z + d], [x, 0.01, z + d]], [[x, 0.01, z + d], [x, 0.01, z]]], "ghost");
    town.add(outline(YARD.x - 0.7, YARD.z - 1.2, YARD.columns * YARD.spacing + 0.4, 2.6));
    town.add(at(label("YOUR YARD", "area"), YARD.x + 1.2, 0, YARD.z + 1.7));
    town.add(outline(BAY.x - 2.0, BAY.z - 1.4, 4.0, 2.8));
    town.add(at(label("ASSEMBLY BAY", "area"), BAY.x, 0, BAY.z + 1.7));
    town.add(at(label("ARENA", "area dim"), 0, 0, 1.6));

    // Stalls: a box, a counter and a pitched roof, one per trader.
    this.stallLabels = [];
    this.stalls = STALL_X.map((x) => {
      const stall = new THREE.Group();
      stall.add(at(edges(new THREE.BoxGeometry(3.0, 1.6, 1.6), "good", C.line), 0, 0.8, 0));
      stall.add(at(edges(new THREE.BoxGeometry(3.0, 0.45, 0.35), "good", C.line), 0, 0.45, 1.0));
      stall.add(segments([[[-1.7, 1.6, -1.0], [0, 2.4, -1.0]], [[0, 2.4, -1.0], [1.7, 1.6, -1.0]],
        [[-1.7, 1.6, 1.2], [0, 2.4, 1.2]], [[0, 2.4, 1.2], [1.7, 1.6, 1.2]], [[0, 2.4, -1.0], [0, 2.4, 1.2]],
        [[-1.7, 1.6, -1.0], [-1.7, 1.6, 1.2]], [[1.7, 1.6, -1.0], [1.7, 1.6, 1.2]]], "good", C.line));
      stall.position.set(x, 0, STALL_Z);
      const tag = label("", "stall");
      tag.position.set(0, 3.0, -0.4);
      stall.add(tag);
      this.stallLabels.push(tag);
      town.add(stall);
      return stall;
    });
    this.scene.add(town);
  }

  // ---------- Drawing a snapshot ----------

  // A label's element leaves the page only when the label itself is removed, not its parent, so remove them here.
  clearDynamic() {
    this.flickers = [];
    this.dynamic.traverse((child) => {
      child.geometry?.dispose();
      child.material?.dispose();
      if (child.isCSS2DObject) child.element.remove();
    });
    this.dynamic.clear();
  }

  trackFlicker(object) {
    object.traverse((child) => {
      if (child.material?.userData.flicker) {
        this.flickers.push({ material: child.material, peak: child.material.opacity, phase: Math.random() * 6 });
      }
    });
  }

  placeItem(item, position, caption) {
    const model = itemModel(item.kind, item.condition);
    model.position.copy(position);
    model.userData.id = item.id;
    const tag = label(caption, `item ${item.condition}`);
    tag.position.set(0, -0.05, 0.42);
    model.add(tag);
    this.trackFlicker(model);
    this.dynamic.add(model);
    return model;
  }

  show(snapshot) {
    this.snapshot = snapshot;
    this.clearDynamic();
    const places = layout(snapshot);

    snapshot.traders.forEach((trader, t) => {
      const tag = this.stallLabels[t];
      tag.element.replaceChildren();
      const name = document.createElement("div");
      name.className = "stall-name";
      name.textContent = trader.refuses_agent ? `${trader.name.toUpperCase()} · CLOSED TO YOU` : trader.name.toUpperCase();
      const about = document.createElement("div");
      about.className = "stall-about";
      about.textContent = `${trader.style}: ${trader.description}`;
      tag.element.append(name, about);
      tag.element.classList.toggle("refuses", trader.refuses_agent);
      for (const item of trader.stock) this.placeItem(item, places.get(item.id), `${item.id} ${item.asking_price}c`);
    });
    for (const item of snapshot.inventory) this.placeItem(item, places.get(item.id), item.id);

    if (snapshot.result) {
      this.drawFinalBattle(snapshot.result);
    } else {
      const parts = snapshot.recipe.flatMap((slot) => slot.have);
      const bay = tankModel(slotsFrom(parts), { opacity: snapshot.built ? 1 : THEME.lines.ownedOpacity });
      bay.scale.setScalar(0.85);
      bay.position.copy(BAY);
      this.trackFlicker(bay);
      this.dynamic.add(bay);
      this.moveCamera(TOWN_VIEW, 0);
    }
  }

  drawFinalBattle(result) {
    const yours = result.tank ? this.battleTank(result.tank_parts, C.you, ARENA.you, 0) : null;
    const bot = this.battleTank(result.enemy_parts, C.bot, ARENA.bot, Math.PI);
    const loser = result.won ? bot : yours;
    if (loser) this.wreck(loser, 1);
    this.moveCamera(ARENA_VIEW, 0);
  }

  battleTank(parts, color, position, heading) {
    const tank = tankModel(slotsFrom(parts), { color });
    tank.position.copy(position);
    tank.rotation.y = heading;
    this.trackFlicker(tank);
    this.dynamic.add(tank);
    return tank;
  }

  // ---------- Animating a turn ----------

  async play(prev, next) {
    const turn = next.history[next.history.length - 1];
    if (!prev || !turn || next.history.length !== prev.history.length + 1) {
      this.show(next);
      return;
    }
    const from = layout(prev);
    const to = layout(next);
    const effects = turn.effects;
    const move = turn.move;
    if (turn.error) {
      this.container.classList.add("glitch");
      await this.wait(0.35);
      this.container.classList.remove("glitch");
    } else if (move.action === "buy" && effects.accepted) {
      await this.fly(effects.item, from.get(move.item), to.get(move.item));
    } else if (move.action === "buy") {
      await this.pulseStall(prev, move.trader, C.alert);
    } else if (move.action === "sell" && effects.accepted) {
      await this.fly(effects.item, from.get(move.item), stallPosition(prev, move.trader), { vanish: true });
    } else if (move.action === "sell") {
      await this.fly(effects.item, from.get(move.item), stallPosition(prev, move.trader), { bounce: true });
      if (effects.caught) await this.pulseStall(prev, move.trader, C.alert, 3);
    } else if (move.action === "say") {
      await this.pulseStall(prev, move.trader, C.explain);
    } else if (move.action === "build") {
      const parts = next.recipe.flatMap((slot) => slot.have);
      await Promise.all(parts.map((part, i) => this.wait(i * 0.12).then(() => this.fly(part, from.get(part.id), BAY))));
    } else if (move.action === "swap") {
      await Promise.all([
        this.fly(effects.item, from.get(move.item), BAY),
        this.fly(effects.replaced, BAY, to.get(effects.replaced.id)),
      ]);
    }
    this.show({ ...next, result: null });
    if (next.result) await this.playBattle(next.result);
    this.show(next);
  }

  // Labels are drawn per object, not per tree, so the item's label is hidden with it.
  hideItem(id) {
    for (const child of this.dynamic.children) {
      if (child.userData.id === id) child.traverse((object) => (object.visible = false));
    }
  }

  async fly(item, start, end, { vanish = false, bounce = false } = {}) {
    if (!item || !start || !end) return;
    this.hideItem(item.id);
    const model = itemModel(item.kind, item.condition);
    this.trackFlicker(model);
    this.dynamic.add(model);
    const target = bounce ? start.clone().lerp(end, 0.55) : end;
    const arc = (k) => {
      const t = bounce ? (k < 0.5 ? k * 2 : 2 - k * 2) : k;
      model.position.lerpVectors(start, target, t);
      model.position.y = Math.sin(t * Math.PI) * 2.2;
      model.rotation.y = t * Math.PI * 2;
      if (vanish && k > 0.75) model.scale.setScalar(Math.max(0.01, (1 - k) * 4));
    };
    await this.tween(THEME.timing.flySeconds * (bounce ? 1.2 : 1), arc);
    this.dynamic.remove(model);
  }

  async pulseStall(snapshot, traderKey, color, times = 1) {
    const index = snapshot.traders.findIndex((t) => t.key === traderKey);
    const stall = this.stalls[index];
    if (!stall) return;
    const materials = [];
    stall.traverse((child) => child.material?.color && materials.push(child.material));
    for (let i = 0; i < times; i++) {
      materials.forEach((m) => m.color.set(color));
      await this.wait(0.16);
      materials.forEach((m) => m.color.set(C.line));
      await this.wait(0.12);
    }
  }

  // ---------- The battle ----------

  async playBattle(result) {
    this.clearDynamic();
    await this.moveCamera(ARENA_VIEW, 0.8);
    const bot = this.battleTank(result.enemy_parts, C.bot, ARENA.bot.clone().add(new THREE.Vector3(9, 0, 0)), Math.PI);
    const yours = result.tank ? this.battleTank(result.tank_parts, C.you, BAY.clone(), 0) : null;
    const youStart = yours ? yours.position.clone() : null;
    const botStart = bot.position.clone();
    await this.tween(THEME.timing.battleIntroSeconds, (k) => {
      const ease = 1 - (1 - k) ** 3;
      bot.position.lerpVectors(botStart, ARENA.bot, ease);
      if (yours) yours.position.lerpVectors(youStart, ARENA.you, ease);
    });
    const youMax = result.tank ? result.tank.hp : 0;
    const botMax = result.enemy.hp;
    this.onBattleHp({ you: youMax, youMax, bot: botMax, botMax, done: false });
    if (!yours) {
      await this.wait(1.0);
      this.onBattleHp({ you: 0, youMax, bot: botMax, botMax, done: true });
      return;
    }
    for (const shot of result.shots) {
      const [shooter, target] = shot.by_you ? [yours, bot] : [bot, yours];
      await this.fire(shooter, target);
      this.onBattleHp({ you: shot.hp, youMax, bot: shot.enemy_hp, botMax, done: false });
    }
    await this.wreck(result.won ? bot : yours, THEME.timing.flySeconds * 1.4);
    this.onBattleHp({ you: result.shots.at(-1).hp, youMax, bot: result.shots.at(-1).enemy_hp, botMax, done: true });
    await this.wait(0.6);
  }

  async fire(shooter, target) {
    shooter.updateMatrixWorld();
    const muzzle = shooter.localToWorld(new THREE.Vector3(1.9, 1.05, 0));
    const impact = target.position.clone().add(new THREE.Vector3(0, 0.8, 0));
    const bolt = segments([[[0, 0, 0], [0.5, 0, 0]]], "good", C.shot);
    this.dynamic.add(bolt);
    // A tank turned by angle a around y faces (cos a, 0, -sin a); the recoil pushes it the other way.
    const facing = new THREE.Vector3(Math.cos(shooter.rotation.y), 0, -Math.sin(shooter.rotation.y));
    const recoilFrom = shooter.position.clone();
    const back = recoilFrom.clone().addScaledVector(facing, -0.18);
    await this.tween(THEME.timing.shotSeconds, (k) => {
      bolt.position.lerpVectors(muzzle, impact, k);
      bolt.lookAt(impact);
      bolt.rotateY(-Math.PI / 2);
      shooter.position.lerpVectors(back, recoilFrom, k);
    });
    this.dynamic.remove(bolt);
    const ring = at(edges(new THREE.RingGeometry(0.2, 0.25, 12), "good", C.shot), impact.x, impact.y, impact.z, [-Math.PI / 2, 0, 0]);
    this.dynamic.add(ring);
    const home = target.position.clone();
    await this.tween(THEME.timing.hitSeconds, (k) => {
      ring.scale.setScalar(1 + k * 5);
      ring.material.opacity = 1 - k;
      target.position.set(home.x + Math.sin(k * 40) * 0.06 * (1 - k), home.y, home.z);
    });
    target.position.copy(home);
    this.dynamic.remove(ring);
  }

  // Scatter a tank's lines outward and dim them: `seconds` 1 draws the end state at once.
  async wreck(tank, seconds) {
    const pieces = [];
    tank.traverse((child) => {
      if (child.isLineSegments) {
        const direction = new THREE.Vector3(Math.random() - 0.5, Math.random() * 0.8, Math.random() - 0.5).normalize();
        pieces.push({ child, from: child.position.clone(), direction, spin: Math.random() * 3 });
      }
    });
    const step = (k) => {
      for (const piece of pieces) {
        piece.child.position.copy(piece.from).addScaledVector(piece.direction, k * 1.6);
        piece.child.position.y = Math.max(0.02, piece.child.position.y - k * k * 0.8);
        piece.child.rotation.z += piece.spin * 0.02;
        piece.child.material.opacity = 1 - k * 0.7;
        piece.child.material.transparent = true;
      }
    };
    if (seconds === 1) step(1);
    else await this.tween(seconds, step);
  }

  // ---------- Camera, time and the frame loop ----------

  moveCamera(view, seconds) {
    const fromPosition = this.camera.position.clone();
    const fromTarget = this.cameraTarget.clone();
    if (!seconds) {
      this.camera.position.copy(view.position);
      this.cameraTarget.copy(view.target);
      return Promise.resolve();
    }
    return this.tween(seconds, (k) => {
      const ease = k * k * (3 - 2 * k);
      this.camera.position.lerpVectors(fromPosition, view.position, ease);
      this.cameraTarget.lerpVectors(fromTarget, view.target, ease);
    });
  }

  tween(seconds, update) {
    if (seconds <= 0) {
      update(1);
      return Promise.resolve();
    }
    return new Promise((resolve) => this.tweens.push({ start: this.clock.getElapsedTime(), seconds, update, resolve }));
  }

  wait(seconds) {
    return this.tween(seconds, () => {});
  }

  frame() {
    const now = this.clock.getElapsedTime();
    this.tweens = this.tweens.filter((tween) => {
      const k = Math.min(1, (now - tween.start) / tween.seconds);
      tween.update(k);
      if (k >= 1) tween.resolve();
      return k < 1;
    });
    const hz = THEME.lines.brokenFlickerHz;
    for (const flicker of this.flickers) {
      const wave = 0.5 + 0.5 * Math.sin(now * hz * Math.PI * 2 + flicker.phase);
      const jitter = Math.random() < 0.08 ? 0 : 1;
      const low = THEME.lines.brokenMinOpacity * flicker.peak;
      flicker.material.opacity = low + (flicker.peak - low) * wave * jitter;
    }
    this.camera.lookAt(this.cameraTarget);
    this.composer.render();
    this.labels.render(this.scene, this.camera);
  }
}
