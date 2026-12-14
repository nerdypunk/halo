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

// A side or top profile, `[x, y]` points, extruded `depth` along z and centered on it, with chamfered edges.
function prism(points, depth, bevel = 0.04) {
  const shape = new THREE.Shape(points.map(([x, y]) => new THREE.Vector2(x, y)));
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth, bevelEnabled: bevel > 0, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 1, curveSegments: 6,
  });
  geometry.translate(0, 0, -depth / 2);
  return geometry;
}

// A top-view profile, `[x, z]` points, raised `height` from y = 0.
function plate(points, height, bevel = 0.05) {
  const geometry = prism(points.map(([x, z]) => [x, -z]), height, bevel);
  geometry.translate(0, 0, height / 2);
  geometry.rotateX(-Math.PI / 2);
  return geometry;
}

const HULL_PROFILE = [[-1.25, 0.42], [1.05, 0.42], [1.5, 0.66], [1.15, 0.9], [-1.05, 0.9], [-1.3, 0.72]];
const TRACK_PROFILE = [[-1.35, 0.08], [1.25, 0.08], [1.48, 0.3], [1.3, 0.5], [-1.32, 0.5], [-1.52, 0.3]];
const TURRET_PROFILE = [[-0.6, -0.42], [0.35, -0.5], [0.78, -0.22], [0.78, 0.22], [0.35, 0.5], [-0.6, 0.42], [-0.78, 0]];
const MUZZLE = new THREE.Vector3(2.62, 1.14, 0);

// `parts` maps a slot to a condition, null for a missing part (drawn as a ghost). `color` draws every present part
// in one color (the bot tank, or yours in battle); `opacity` dims present parts (held but not built in).
function tankModel(parts, { color, opacity = 1 } = {}) {
  const tank = new THREE.Group();
  const part = (geometry, slot) => edges(geometry, parts[slot] === null ? "ghost" : parts[slot], color);
  const lines = (pairs, slot) => segments(pairs, parts[slot] === null ? "ghost" : parts[slot], color);
  const hull = (geometry) => edges(geometry, "good", color ?? C.line);

  // Hull: sloped glacis, raked rear, chamfered edges, headlights.
  tank.add(hull(prism(HULL_PROFILE, 1.2)));
  for (const z of [-0.42, 0.42]) tank.add(at(hull(new THREE.BoxGeometry(0.1, 0.1, 0.16)), 1.34, 0.74, z, [0, 0, -0.5]));

  // Engine: rear deck with a cooling grille and two angled exhaust stacks.
  tank.add(at(part(new THREE.BoxGeometry(0.75, 0.12, 1.0), "engine"), -0.68, 0.98, 0));
  tank.add(lines([-1.0, -0.88, -0.76, -0.64, -0.52, -0.4].map((x) => [[x, 1.045, -0.42], [x, 1.045, 0.42]]), "engine"));
  for (const z of [-0.5, 0.5]) {
    tank.add(at(part(new THREE.CylinderGeometry(0.06, 0.07, 0.42, 6), "engine"), -1.18, 1.05, z, [0, 0, 0.35]));
  }

  // Cannon: faceted turret, mantlet, long barrel with bore evacuator and muzzle brake, sensor dome, hatch, antenna.
  tank.add(at(part(plate(TURRET_PROFILE, 0.34), "cannon"), 0.15, 0.95, 0));
  tank.add(at(part(new THREE.BoxGeometry(0.22, 0.26, 0.38), "cannon"), 0.98, 1.14, 0));
  tank.add(at(part(new THREE.CylinderGeometry(0.055, 0.065, 1.5, 6), "cannon"), 1.82, 1.14, 0, [0, 0, Math.PI / 2]));
  tank.add(at(part(new THREE.CylinderGeometry(0.09, 0.09, 0.18, 6), "cannon"), 1.95, 1.14, 0, [0, 0, Math.PI / 2]));
  tank.add(at(part(new THREE.BoxGeometry(0.2, 0.14, 0.2), "cannon"), 2.56, 1.14, 0));
  tank.add(at(part(new THREE.IcosahedronGeometry(0.14, 0), "cannon"), -0.2, 1.42, 0.22));
  tank.add(at(part(new THREE.CylinderGeometry(0.15, 0.15, 0.06, 6), "cannon"), -0.15, 1.33, -0.22));
  tank.add(lines([[[-0.45, 1.29, -0.3], [-0.62, 2.25, -0.36]], [[-0.62, 2.25, -0.36], [-0.7, 2.25, -0.36]]], "cannon"));

  for (const [index, side] of [[0, -1], [1, 1]]) {
    // Tracks: track run with drive sprocket, idler, five road wheels, tread marks and a track guard.
    const z = side * 0.78;
    tank.add(at(part(prism(TRACK_PROFILE, 0.3, 0.02), "tracks"), 0, 0, z));
    for (const x of [-0.95, -0.48, 0, 0.48, 0.95]) {
      tank.add(at(part(new THREE.CylinderGeometry(0.15, 0.15, 0.34, 8), "tracks"), x, 0.24, z, [Math.PI / 2, 0, 0]));
    }
    for (const x of [-1.32, 1.28]) {
      tank.add(at(part(new THREE.CylinderGeometry(0.17, 0.17, 0.3, 8), "tracks"), x, 0.3, z, [Math.PI / 2, 0, 0]));
    }
    const treads = [];
    for (let x = -1.2; x <= 1.15; x += 0.16) treads.push([[x, 0.06, z - 0.16], [x, 0.06, z + 0.16]]);
    tank.add(lines(treads, "tracks"));
    tank.add(at(part(new THREE.BoxGeometry(2.9, 0.03, 0.4), "tracks"), 0, 0.55, z));

    // Armor: three bolted skirt plates per side, leaning out.
    for (const x of [-0.88, 0, 0.88]) {
      tank.add(at(part(new THREE.BoxGeometry(0.82, 0.3, 0.04), `armor${index}`), x, 0.66, side * 0.99, [side * 0.14, 0, 0]));
      const bolts = [];
      for (const [bx, by] of [[-0.32, 0.1], [0.32, 0.1], [-0.32, -0.1], [0.32, -0.1]]) {
        const px = x + bx, py = 0.66 + by, pz = side * (1.02 + by * 0.14 * side * side);
        bolts.push([[px - 0.03, py, pz], [px + 0.03, py, pz]], [[px, py - 0.03, pz], [px, py + 0.03, pz]]);
      }
      tank.add(lines(bolts, `armor${index}`));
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

// ---------- The hangar each trader works from ----------

const HANGAR = { halfWidth: 1.5, wall: 0.25, rise: 1.85, back: -1.0, front: 0.8 };

function arch(z, steps = 14) {
  const { halfWidth, wall, rise } = HANGAR;
  const points = [];
  for (let i = 0; i <= steps; i++) {
    const a = (Math.PI * i) / steps;
    points.push([-Math.cos(a) * halfWidth, wall + Math.sin(a) * rise, z]);
  }
  const pairs = [[[-halfWidth, 0, z], points[0]], [points.at(-1), [halfWidth, 0, z]]];
  for (let i = 0; i < steps; i++) pairs.push([points[i], points[i + 1]]);
  return pairs;
}

function hangar() {
  const { halfWidth, wall, rise, back, front } = HANGAR;
  const group = new THREE.Group();
  const pairs = [];
  for (let z = back; z <= front + 1e-6; z += (front - back) / 5) pairs.push(...arch(z));
  for (const a of [0, 0.25, 0.5, 0.75, 1].map((k) => k * Math.PI)) {
    const px = -Math.cos(a) * halfWidth;
    const py = wall + Math.sin(a) * rise;
    pairs.push([[px, py, back], [px, py, front]]);
  }
  for (const side of [-1, 1]) pairs.push([[side * halfWidth, 0, back], [side * halfWidth, 0, front]]);
  // Door opening, door track, and two sliding doors pulled half open with cross braces.
  const doorTop = 1.45;
  const fz = front + 0.02;
  pairs.push([[-1.05, 0, fz], [-1.05, doorTop, fz]], [[1.05, 0, fz], [1.05, doorTop, fz]],
    [[-1.05, doorTop, fz], [1.05, doorTop, fz]], [[-1.45, doorTop + 0.08, fz + 0.06], [1.45, doorTop + 0.08, fz + 0.06]]);
  for (const [x0, x1] of [[-1.4, -0.55], [0.55, 1.4]]) {
    const z = fz + 0.06;
    pairs.push([[x0, 0, z], [x1, 0, z]], [[x1, 0, z], [x1, doorTop, z]], [[x1, doorTop, z], [x0, doorTop, z]],
      [[x0, doorTop, z], [x0, 0, z]], [[x0, 0, z], [x1, doorTop, z]], [[x1, 0, z], [x0, doorTop, z]]);
  }
  // Sign frame on two posts above the roof.
  const top = wall + rise;
  pairs.push([[-0.7, top - 0.05, 0.1], [-0.7, top + 0.55, 0.1]], [[0.7, top - 0.05, 0.1], [0.7, top + 0.55, 0.1]],
    [[-1.0, top + 0.25, 0.1], [1.0, top + 0.25, 0.1]], [[1.0, top + 0.25, 0.1], [1.0, top + 0.7, 0.1]],
    [[1.0, top + 0.7, 0.1], [-1.0, top + 0.7, 0.1]], [[-1.0, top + 0.7, 0.1], [-1.0, top + 0.25, 0.1]]);
  // Gantry crane over the counter, with a trolley and a hook.
  const gz = 1.45;
  const gy = 2.35;
  pairs.push([[-1.75, 0, gz], [-1.75, gy, gz]], [[1.75, 0, gz], [1.75, gy, gz]], [[-1.9, gy, gz], [1.9, gy, gz]],
    [[-1.75, gy - 0.35, gz], [-1.4, gy, gz]], [[1.75, gy - 0.35, gz], [1.4, gy, gz]],
    [[0.45, gy, gz], [0.45, 1.75, gz]], [[0.35, 1.75, gz], [0.55, 1.75, gz]], [[0.55, 1.75, gz], [0.5, 1.65, gz]]);
  // Floodlight mast at the back corner.
  pairs.push([[1.95, 0, back + 0.2], [1.95, 3.1, back + 0.2]], [[1.75, 3.1, back + 0.2], [2.15, 3.1, back + 0.2]]);
  group.add(segments(pairs, "good", C.line));
  group.add(at(edges(new THREE.BoxGeometry(2.2, 0.42, 0.32), "good", C.line), 0, 0.21, 1.05));
  group.add(at(edges(new THREE.BoxGeometry(0.28, 0.16, 0.16), "good", C.line), 0.45, gy - 0.08, gz));
  for (const x of [1.82, 2.08]) {
    group.add(at(edges(new THREE.BoxGeometry(0.18, 0.14, 0.12), "good", C.line), x, 3.18, back + 0.2, [0.5, 0, 0]));
  }
  const beam = segments([[[1.82, 3.1, back + 0.3], [1.1, 0, 1.2]], [[2.08, 3.1, back + 0.3], [2.4, 0, 1.2]]], "dim");
  beam.userData.keepColor = true;
  group.add(beam);
  return group;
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
    this.ambient = [];
    this.tweens = [];
    this.hurrying = false;
    this.shake = { until: 0, strength: 0 };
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

    // Stalls: one Quonset hangar per trader, with ribbed arched roof, sliding doors, a counter, a gantry crane, a
    // floodlight mast and a sign frame under the trader's name.
    this.stallLabels = [];
    this.stalls = STALL_X.map((x) => {
      const stall = new THREE.Group();
      stall.add(hangar());
      stall.position.set(x, 0, STALL_Z);
      const tag = label("", "stall");
      tag.position.set(0, 3.15, -0.4);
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
    this.ambient = [];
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
    if (loser) {
      this.wreck(loser, 1);
      this.smolder(loser.position);
    }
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
    this.hurrying = false;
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
    stall.traverse((child) => child.material?.color && !child.userData.keepColor && materials.push(child.material));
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
      await this.victoryLap(bot);
      this.onBattleHp({ you: 0, youMax, bot: botMax, botMax, done: true });
      return;
    }
    for (const shot of result.shots) {
      const [shooter, target] = shot.by_you ? [yours, bot] : [bot, yours];
      await this.fire(shooter, target);
      this.onBattleHp({ you: shot.hp, youMax, bot: shot.enemy_hp, botMax, done: false });
    }
    await this.explode(result.won ? bot : yours);
    this.onBattleHp({ you: result.shots.at(-1).hp, youMax, bot: result.shots.at(-1).enemy_hp, botMax, done: true });
    await this.wait(0.6);
  }

  async fire(shooter, target) {
    shooter.updateMatrixWorld();
    const muzzle = shooter.localToWorld(MUZZLE.clone());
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

  // The losing tank blows apart: a white flash, two shockwave rings racing over the ground, burning debris thrown out
  // and falling, smoke rolling up, the hull's lines scattering, and the camera shaking.
  async explode(tank) {
    const center = tank.position.clone().add(new THREE.Vector3(0, 0.75, 0));
    const fx = new THREE.Group();
    this.dynamic.add(fx);
    this.shake = { until: this.clock.getElapsedTime() + 0.7, strength: 0.28 };

    const flash = at(edges(new THREE.IcosahedronGeometry(0.45, 1), "good", C.shot), center.x, center.y, center.z);
    const core = at(edges(new THREE.IcosahedronGeometry(0.3, 0), "good", C.worn), center.x, center.y, center.z);
    const rings = [0, 0.12].map((delay) => {
      const ring = at(edges(new THREE.RingGeometry(0.95, 1, 48), "good", delay ? C.broken : C.worn),
        center.x, 0.03, center.z, [-Math.PI / 2, 0, 0]);
      return { ring, delay };
    });
    const random = seeded(Math.round(center.x * 100) + 17);
    const shards = Array.from({ length: 46 }, (_, i) => {
      const length = 0.12 + random() * 0.35;
      const shard = segments([[[0, 0, 0], [length, 0, 0]]], "good", [C.worn, C.broken, C.shot, C.bot][i % 4]);
      shard.position.copy(center);
      const angle = random() * Math.PI * 2;
      const speed = 2.5 + random() * 4.5;
      const velocity = new THREE.Vector3(Math.cos(angle) * speed, 2 + random() * 5.5, Math.sin(angle) * speed * 0.7);
      return { shard, velocity, spin: new THREE.Vector3(random() * 14, random() * 14, random() * 14) };
    });
    const smoke = Array.from({ length: 7 }, () => {
      const puff = edges(new THREE.IcosahedronGeometry(0.35, 0), "good", C.lineDim);
      puff.position.copy(center).add(new THREE.Vector3((random() - 0.5) * 0.8, random() * 0.3, (random() - 0.5) * 0.6));
      return { puff, rise: 1.2 + random() * 1.6, grow: 2 + random() * 2.5, delay: random() * 0.35 };
    });
    fx.add(flash, core, ...rings.map((r) => r.ring), ...shards.map((s) => s.shard), ...smoke.map((s) => s.puff));

    const seconds = 2.2;
    let last = 0;
    const wreckDone = this.wreck(tank, 1.4);
    await this.tween(seconds, (k) => {
      const t = k * seconds;
      const dt = t - last;
      last = t;
      flash.scale.setScalar(1 + t * 14);
      flash.material.opacity = Math.max(0, 1 - t * 2.6);
      core.scale.setScalar(1 + t * 5);
      core.rotation.y += dt * 4;
      core.material.opacity = Math.max(0, 1 - t * 1.4);
      for (const { ring, delay } of rings) {
        const r = Math.max(0, t - delay);
        ring.scale.setScalar(0.2 + r * 7);
        ring.material.opacity = Math.max(0, 1 - r * 0.9);
      }
      for (const piece of shards) {
        if (piece.shard.position.y > 0.02) {
          piece.velocity.y -= 9.8 * dt;
          piece.shard.position.addScaledVector(piece.velocity, dt);
          piece.shard.rotation.x += piece.spin.x * dt;
          piece.shard.rotation.y += piece.spin.y * dt;
          piece.shard.rotation.z += piece.spin.z * dt;
        } else {
          piece.shard.position.y = 0.02;
        }
        piece.shard.material.opacity = Math.max(0.15, 1 - t * 0.45);
      }
      for (const s of smoke) {
        const age = Math.max(0, t - s.delay);
        s.puff.position.y = center.y + age * s.rise;
        s.puff.scale.setScalar(1 + age * s.grow);
        s.puff.rotation.y += dt * 0.8;
        s.puff.material.opacity = Math.max(0, 0.9 - age * 0.45);
      }
    });
    await wreckDone;
    this.dynamic.remove(fx);
    fx.traverse((child) => {
      child.geometry?.dispose();
      child.material?.dispose();
    });
    this.smolder(tank.position);
  }

  // Smoke and flickering flames that keep rising from a wreck until the scene is redrawn.
  smolder(position) {
    const random = seeded(Math.round(position.x * 10) + 3);
    for (let i = 0; i < 6; i++) {
      const puff = edges(new THREE.IcosahedronGeometry(0.22, 0), "good", C.lineDim);
      this.dynamic.add(puff);
      const offset = new THREE.Vector3((random() - 0.5) * 0.9, 0.4, (random() - 0.5) * 0.6);
      const period = 2.4 + random() * 1.2;
      const phase = random() * period;
      this.ambient.push((now) => {
        const k = ((now + phase) % period) / period;
        puff.position.copy(position).add(offset).add(new THREE.Vector3(k * 0.35, k * 2.6, 0));
        puff.scale.setScalar(0.6 + k * 2.4);
        puff.rotation.y = now * 0.6 + i;
        puff.material.opacity = 0.75 * (1 - k);
      });
    }
    const flames = [];
    for (let i = 0; i < 9; i++) {
      const x = position.x + (random() - 0.5) * 1.6;
      const z = position.z + (random() - 0.5) * 0.9;
      const h = 0.2 + random() * 0.45;
      flames.push([[x, 0.05, z], [x + (random() - 0.5) * 0.12, h, z]]);
    }
    const fire = segments(flames, "broken", C.broken);
    this.dynamic.add(fire);
    this.trackFlicker(fire);
  }

  // With no tank to fight, the bot rolls forward, spins its turret around and fires one salute into the air.
  async victoryLap(bot) {
    const start = bot.position.clone();
    const end = start.clone().add(new THREE.Vector3(-1.6, 0, 0));
    await this.tween(1.0, (k) => bot.position.lerpVectors(start, end, 1 - (1 - k) ** 3));
    await this.tween(1.0, (k) => (bot.rotation.y = Math.PI + Math.sin(k * Math.PI) * 0.5));
    const ring = at(edges(new THREE.RingGeometry(0.95, 1, 48), "good", C.bot), end.x, 0.03, end.z, [-Math.PI / 2, 0, 0]);
    this.dynamic.add(ring);
    await this.tween(0.9, (k) => {
      ring.scale.setScalar(0.5 + k * 5);
      ring.material.opacity = 1 - k;
    });
    this.dynamic.remove(ring);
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

  /** Jumps the running animation and the rest of this move's animations to their end. */
  hurry() {
    this.hurrying = true;
    for (const tween of this.tweens.splice(0)) {
      tween.update(1);
      tween.resolve();
    }
  }

  tween(seconds, update) {
    if (seconds <= 0 || this.hurrying) {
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
    for (const update of this.ambient) update(now);
    const shaking = now < this.shake.until;
    const offset = new THREE.Vector3();
    if (shaking) {
      const left = (this.shake.until - now) / 0.7;
      offset.set(Math.random() - 0.5, Math.random() - 0.5, 0).multiplyScalar(this.shake.strength * left);
      this.camera.position.add(offset);
    }
    this.camera.lookAt(this.cameraTarget);
    this.composer.render();
    this.labels.render(this.scene, this.camera);
    if (shaking) this.camera.position.sub(offset);
  }
}
