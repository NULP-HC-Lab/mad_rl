var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __commonJS = (cb, mod) => function __require() {
  try {
    return mod || (0, cb[__getOwnPropNames(cb)[0]])((mod = { exports: {} }).exports, mod), mod.exports;
  } catch (e) {
    throw mod = 0, e;
  }
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));

// src/engine/plugin-three-shim.cjs
var require_plugin_three_shim = __commonJS({
  "src/engine/plugin-three-shim.cjs"(exports, module) {
    "use strict";
    var THREE2 = globalThis.__mjswanThree;
    if (!THREE2) {
      throw new Error(
        "mjswan: the engine must be loaded before a custom-MDP plugin (three not initialized)."
      );
    }
    module.exports = THREE2;
  }
});

// ../../../../../../../../../../../home/mdemid/Projects/Uni/mad_rl-wt/wysdemo/scripts/mjswan/perception.ts
var THREE = __toESM(require_plugin_three_shim());
function names(m, count, adr) {
  const bytes = new Uint8Array(m.names);
  const out = [];
  for (let i = 0; i < count; i++) {
    let end = adr[i];
    while (end < bytes.length && bytes[end] !== 0) end++;
    out.push(new TextDecoder().decode(bytes.subarray(adr[i], end)));
  }
  return out;
}
function dense(x, w, b) {
  const y = new Float64Array(b.length);
  for (let o = 0; o < b.length; o++) {
    let acc = b[o];
    const row = o * x.length;
    for (let i = 0; i < x.length; i++) acc += w[row + i] * x[i];
    y[o] = acc;
  }
  return y;
}
function normLeaky(x, g, b) {
  let mean = 0;
  x.forEach((v) => mean += v);
  mean /= x.length;
  let variance = 0;
  x.forEach((v) => variance += (v - mean) ** 2);
  const scale = 1 / Math.sqrt(variance / x.length + 1e-5);
  for (let i = 0; i < x.length; i++) {
    const v = (x[i] - mean) * scale * g[i] + b[i];
    x[i] = v > 0 ? v : 0.1 * v;
  }
  return x;
}
var toThree = (x, y, z, out, i) => {
  out[3 * i] = x;
  out[3 * i + 1] = z;
  out[3 * i + 2] = -y;
};
var Perception = class {
  constructor(ctx, p) {
    this.ctx = ctx;
    this.p = p;
    const n = p.grid.nx * p.grid.ny;
    const k = p.grid.patch * p.grid.patch;
    this.hitX = new Float64Array(n);
    this.hitY = new Float64Array(n);
    this.hitZ = new Float64Array(n);
    this.cloud = new THREE.Points(
      new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * n), 3)).setAttribute("color", new THREE.BufferAttribute(new Float32Array(3 * n), 3)),
      new THREE.PointsMaterial({ size: 0.022, vertexColors: true, transparent: true, opacity: 0.8 })
    );
    const colors = new Float32Array(3 * 2 * k);
    for (let i = 0; i < 2 * k; i++) colors.set(i < k ? [0.13, 0.77, 0.37] : [0.23, 0.51, 0.96], 3 * i);
    this.patches = new THREE.Points(
      new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 2 * k), 3)).setAttribute("color", new THREE.BufferAttribute(colors, 3)),
      new THREE.PointsMaterial({ size: 0.04, vertexColors: true })
    );
    for (const p2 of [this.cloud, this.patches]) p2.frustumCulled = false;
    this.group.add(this.cloud, this.patches);
    for (let f = 0; f < 2; f++) {
      const foot = new THREE.Mesh(new THREE.SphereGeometry(0.04, 12, 8), new THREE.MeshBasicMaterial({ color: 14753167 }));
      this.feet.push(foot);
      this.group.add(foot);
    }
    ctx.scene.add(this.group);
  }
  ctx;
  p;
  visible = true;
  /** Last results, for the headless test. */
  state = { footholds: [0, 0, 0, 0], fpmIn: [], hits: 0 };
  group = new THREE.Group();
  cloud;
  patches;
  feet = [];
  hitZ;
  hitX;
  hitY;
  geomId = new Int32Array(1);
  mask = new Uint8Array([1, 0, 0, 0, 0, 0]);
  // terrain is group 0, the robot group 3
  ids = null;
  resolvedFor = null;
  resolve(m) {
    if (this.resolvedFor === m) return this.ids !== null;
    this.resolvedFor = m;
    const bodies = names(m, m.nbody, m.name_bodyadr);
    const joints = names(m, m.njnt, m.name_jntadr);
    const base = bodies.indexOf(this.p.base);
    const frame = bodies.indexOf(this.p.frame);
    const js = this.p.joints.map((j) => joints.indexOf(j));
    if (base < 0 || frame < 0 || js.some((j) => j < 0)) {
      console.warn("[perception] robot bodies or joints not found; nothing drawn");
      this.ids = null;
      return false;
    }
    const freeJoint = m.body_jntadr[base];
    this.ids = {
      base,
      frame,
      qpos: js.map((j) => m.jnt_qposadr[j]),
      qvel: js.map((j) => m.jnt_dofadr[j]),
      free: [m.jnt_qposadr[freeJoint], m.jnt_dofadr[freeJoint]]
    };
    return true;
  }
  /** The FPM's two footholds (x, y) in the base frame, for `command` [vx, vy, wz]. */
  footholds(command) {
    const { mjData: d } = this.ctx;
    const ids = this.ids;
    const b = ids.base;
    const R = Array.from(d.xmat.subarray(9 * b, 9 * b + 9));
    const tr = (v) => [0, 1, 2].map((c) => R[c] * v[0] + R[3 + c] * v[1] + R[6 + c] * v[2]);
    const va = ids.free[1];
    const w = [d.qvel[va + 3], d.qvel[va + 4], d.qvel[va + 5]];
    const ww = [0, 1, 2].map((r2) => R[3 * r2] * w[0] + R[3 * r2 + 1] * w[1] + R[3 * r2 + 2] * w[2]);
    const r = [0, 1, 2].map((k) => d.xipos[3 * b + k] - d.xpos[3 * b + k]);
    const vCom = [
      d.qvel[va] + ww[1] * r[2] - ww[2] * r[1],
      d.qvel[va + 1] + ww[2] * r[0] - ww[0] * r[2],
      d.qvel[va + 2] + ww[0] * r[1] - ww[1] * r[0]
    ];
    const x = Float64Array.from([
      ...tr(vCom),
      ...w,
      ...tr([0, 0, -1]),
      ...command,
      ...ids.qpos.map((a, i) => d.qpos[a] - this.p.rest[i]),
      ...ids.qvel.map((a) => d.qvel[a])
    ]);
    this.state.fpmIn = Array.from(x);
    const f = this.p.fpm;
    for (let i = 0; i < x.length; i++) x[i] = (x[i] - f.in_mean[i]) / f.in_std[i];
    let h = normLeaky(dense(x, f["0.weight"], f["0.bias"]), f["1.weight"], f["1.bias"]);
    h = normLeaky(dense(h, f["3.weight"], f["3.bias"]), f["4.weight"], f["4.bias"]);
    return Array.from(dense(h, f["6.weight"], f["6.bias"]));
  }
  update(command) {
    const { mujoco, mjModel: m, mjData: d } = this.ctx;
    this.group.visible = this.visible;
    if (!this.visible || !m || !d || !this.resolve(m)) return;
    const { x0, y0, res, nx, ny, patch } = this.p.grid;
    const t = this.ids.frame;
    const px = d.xpos[3 * t], py = d.xpos[3 * t + 1], pz = d.xpos[3 * t + 2];
    const yaw = Math.atan2(d.xmat[9 * t + 3], d.xmat[9 * t]);
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const cloud = this.cloud.geometry.attributes.position.array;
    const color = this.cloud.geometry.attributes.color.array;
    let lo = Infinity, hi = -Infinity, hits = 0;
    for (let k = 0; k < nx * ny; k++) {
      const ox = x0 + res * (k % nx), oy = y0 + res * Math.floor(k / nx);
      const wx = px + c * ox - s * oy, wy = py + s * ox + c * oy;
      const dist = mujoco.mj_ray(
        m,
        d,
        [wx, wy, pz + 20],
        [0, 0, -1],
        this.mask,
        true,
        -1,
        this.geomId,
        null
      );
      this.hitX[k] = wx;
      this.hitY[k] = wy;
      this.hitZ[k] = dist >= 0 ? pz + 20 - dist : 0;
      hits += dist >= 0 ? 1 : 0;
      lo = Math.min(lo, this.hitZ[k]);
      hi = Math.max(hi, this.hitZ[k]);
    }
    const span = Math.max(hi - lo, 0.3);
    for (let k = 0; k < nx * ny; k++) {
      toThree(this.hitX[k], this.hitY[k], this.hitZ[k] + 0.01, cloud, k);
      const u = (this.hitZ[k] - lo) / span;
      color.set([0.55 + 0.43 * u, 0.58 + 0.32 * u, 0.62 - 0.5 * u], 3 * k);
    }
    const pred = this.footholds(command);
    const pts = this.patches.geometry.attributes.position.array;
    const half = Math.floor(patch / 2);
    for (let f = 0; f < 2; f++) {
      const ax = Math.round((pred[2 * f] - x0) / res), ay = Math.round((pred[2 * f + 1] - y0) / res);
      let j = f * patch * patch;
      for (let dx = -half; dx <= half; dx++)
        for (let dy = -half; dy <= half; dy++, j++) {
          const ix = Math.min(nx - 1, Math.max(0, ax + dx)), iy = Math.min(ny - 1, Math.max(0, ay + dy));
          const k = iy * nx + ix;
          toThree(this.hitX[k], this.hitY[k], this.hitZ[k] + 0.015, pts, j);
          if (dx === 0 && dy === 0) {
            this.feet[f].position.set(this.hitX[k], this.hitZ[k] + 0.03, -this.hitY[k]);
          }
        }
    }
    this.cloud.geometry.attributes.position.needsUpdate = true;
    this.cloud.geometry.attributes.color.needsUpdate = true;
    this.patches.geometry.attributes.position.needsUpdate = true;
    this.state.footholds = pred;
    this.state.hits = hits;
  }
  dispose() {
    this.ctx.scene.remove(this.group);
    this.group.traverse((o) => {
      const mesh = o;
      mesh.geometry?.dispose();
      mesh.material?.dispose?.();
    });
  }
};

// ../../../../../../../../../../../home/mdemid/Projects/Uni/mad_rl-wt/wysdemo/scripts/mjswan/KeyboardVelocity.ts
var KEYS = {
  // code: [axis, sign]; axis 0 vx, 1 vy, 2 wz
  KeyW: [0, 1],
  KeyS: [0, -1],
  KeyA: [1, 1],
  KeyD: [1, -1],
  KeyQ: [2, 1],
  KeyE: [2, -1]
};
function editable(t) {
  const el = t instanceof HTMLElement ? t : null;
  return !!el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName));
}
var KeyboardVelocity = class {
  constructor(_name, config, context) {
    this.context = context;
    const m = config.max ?? [0.8, 0.4, 1];
    this.max = [m[0], m[1], m[2]];
    this.slew = config.slew ?? 2;
    this.onDown = (e) => {
      if (e.altKey || e.ctrlKey || e.metaKey || editable(e.target)) return;
      if (e.code === "KeyV" && !e.repeat && this.perception) {
        this.perception.visible = !this.perception.visible;
        this.legend.style.display = this.perception.visible ? "" : "none";
        return;
      }
      if (!(e.code in KEYS)) return;
      this.held.add(e.code);
      e.preventDefault();
    };
    this.onUp = (e) => {
      this.held.delete(e.code);
    };
    this.onBlur = () => this.held.clear();
    window.addEventListener("keydown", this.onDown);
    window.addEventListener("keyup", this.onUp);
    window.addEventListener("blur", this.onBlur);
    const params = config.perception;
    this.perception = params ? new Perception(context, params) : null;
    this.legend = document.createElement("div");
    this.legend.style.cssText = "position:fixed;left:12px;bottom:44px;z-index:10;padding:4px 8px;border-radius:6px;background:rgba(0,0,0,.45);color:#fff;font:11px/1.5 system-ui,sans-serif;pointer-events:none";
    const dot = (rgb) => `<span style="color:${rgb}">&#9679;</span>`;
    this.legend.innerHTML = `${dot("#e11d8f")} predicted footholds &nbsp; ${dot("#22c55e")}${dot("#3b82f6")} patches the policy reads &nbsp; ${dot("#d8d27a")} full map (not used) &nbsp; <b>V</b> hides`;
    if (this.perception) document.body.appendChild(this.legend);
    this.controls = document.createElement("div");
    this.controls.style.cssText = "position:fixed;left:12px;bottom:12px;z-index:10;padding:4px 8px;border-radius:6px;background:rgba(0,0,0,.6);color:#fff;font:12px/1.5 system-ui,sans-serif;pointer-events:none";
    const k = (key) => `<kbd style="display:inline-block;min-width:1.4em;text-align:center;padding:0 3px;border:1px solid #fff8;border-radius:3px;font:inherit;font-weight:600">${key}</kbd>`;
    this.controls.innerHTML = `${k("W")}${k("S")} forward / back &nbsp; ${k("A")}${k("D")} sideways &nbsp; ${k("Q")}${k("E")} turn &nbsp; ${k("R")} reset to start` + (this.perception ? ` &nbsp; ${k("V")} perception view` : "") + ` &nbsp; <span style="opacity:.75">click the scene first if keys do nothing</span>`;
    document.body.appendChild(this.controls);
    const hide = () => {
      const row = document.querySelector('label[for="policy-select"]')?.closest(".mantine-Flex-root")?.parentElement;
      if (row instanceof HTMLElement && row.style.display !== "none") row.style.display = "none";
    };
    this.hidePolicyRow = new MutationObserver(hide);
    this.hidePolicyRow.observe(document.body, { childList: true, subtree: true });
    hide();
    this.publish();
  }
  context;
  max;
  slew;
  held = /* @__PURE__ */ new Set();
  cmd = new Float32Array(3);
  legend;
  controls;
  perception;
  onDown;
  onUp;
  onBlur;
  hidePolicyRow;
  /** The value each axis is heading for: +max, -max or 0 (opposite keys cancel). */
  goal() {
    const g = [0, 0, 0];
    this.held.forEach((code) => {
      const [axis, sign] = KEYS[code];
      g[axis] += sign * this.max[axis];
    });
    return g;
  }
  update(dt) {
    const goal = this.goal();
    const reach = this.slew * dt;
    goal.forEach((g, axis) => {
      const gap = g - this.cmd[axis];
      this.cmd[axis] += Math.sign(gap) * Math.min(Math.abs(gap), reach);
    });
    this.perception?.update(this.cmd);
    this.publish();
  }
  publish() {
    const qpos = this.context.mjData?.qpos;
    const p = this.perception;
    window.__wysTwist = {
      command: Array.from(this.cmd),
      time: this.context.mjData?.time ?? null,
      qpos: qpos ? Array.from(qpos.slice(0, 7)) : null,
      perception: p ? { visible: p.visible, ...p.state } : null
    };
  }
  getCommand() {
    return Float32Array.from(this.cmd);
  }
  getStateField(field) {
    return field === "command" || field === "vel_command_b" ? this.getCommand() : null;
  }
  reset() {
    this.cmd.fill(0);
  }
  dispose() {
    window.removeEventListener("keydown", this.onDown);
    window.removeEventListener("keyup", this.onUp);
    window.removeEventListener("blur", this.onBlur);
    this.legend.remove();
    this.controls.remove();
    this.hidePolicyRow.disconnect();
    this.perception?.dispose();
  }
};

// src/.plugins-entry.ts
var commands = { KeyboardVelocity };
export {
  commands
};
