/** The interactive model: a brick model on a baseplate that can be turned, zoomed and built step by step. */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type { ModelFile } from "../api";
import { bodyGeometry, lights, PLATE, plastic, studGeometry } from "./pieces";
import { BUILT, HIDDEN, NEW, ROW, stateAt } from "./steps";

const NEW_PIECE = 0xe1301e, BASEPLATE = 0x3d8a57;

interface Box { x: number; y: number; z: number; w: number; h: number; d: number }
interface View { target: THREE.Vector3; at: THREE.Spherical }

export class BrickScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.5, 600);
  private controls: OrbitControls;
  private sun: THREE.DirectionalLight;
  private model: THREE.Group | null = null;
  private bodies: { mesh: THREE.InstancedMesh; list: number[] }[] = [];
  private studs: THREE.InstancedMesh | null = null;
  private baseplate: THREE.Group | null = null;
  private outline: THREE.InstancedMesh | null = null;
  private data: ModelFile | null = null;
  private colours: THREE.Color[] = [];
  private cells = new Int32Array(0);
  private radius = 10;
  private frame = 0;
  private gliding: { start: number; from: View; to: View } | null = null;
  private touched = false;
  private sizes: ResizeObserver;

  constructor(private host: HTMLElement, options: { turning?: boolean } = {}) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    host.appendChild(this.renderer.domElement);

    const room = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = room.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.22;              // just enough for a sheen on the plastic
    room.dispose();
    this.sun = lights(this.scene);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.radius = 3;
    this.scene.add(this.sun.target);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.12, enablePan: false, maxPolarAngle: Math.PI * 0.72, autoRotateSpeed: -0.9 });
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.controls.autoRotate = !!options.turning && !still;
    this.controls.addEventListener("start", () => {
      this.touched = true;
      this.gliding = null;
      this.controls.autoRotate = false;
      this.wake();
    });
    this.controls.addEventListener("change", () => this.wake());

    this.sizes = new ResizeObserver(() => this.resize());
    this.sizes.observe(host);
    this.resize();
  }

  /** Draw only when something moves: a still model costs no battery. */
  private wake() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      if (this.gliding) this.glide();
      const moving = this.controls.update();
      this.renderer.render(this.scene, this.camera);
      if (moving || this.gliding || this.controls.autoRotate) this.wake();
    });
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.limits();
    // Setting the size clears the canvas, so draw now rather than flash.
    this.renderer.render(this.scene, this.camera);
    this.wake();
  }

  /** Distance at which a ball of this radius fills the view. */
  private fit(radius: number) {
    const v = THREE.MathUtils.degToRad(this.camera.fov) / 2;
    return radius / Math.sin(Math.min(v, Math.atan(Math.tan(v) * this.camera.aspect)));
  }

  private limits() {
    const fit = this.fit(this.radius);
    const keep = this.camera.position.distanceTo(this.controls.target) / (this.controls.maxDistance / 2.2 || fit);
    this.controls.minDistance = Math.min(this.radius * 0.7, 8);
    this.controls.maxDistance = fit * 2.2;
    if (this.data && Number.isFinite(keep)) {
      const away = this.camera.position.clone().sub(this.controls.target).setLength(fit * (this.touched ? keep : 1));
      this.camera.position.copy(this.controls.target).add(away);
    }
    this.camera.far = fit * 5;
    this.camera.updateProjectionMatrix();
  }

  /** Show a model. The viewing angle is kept when one version of a model replaces another. */
  show(data: ModelFile, baseplate = true) {
    const first = this.data === null;
    this.clear();
    this.data = data;
    const [X, Y, Z] = data.dims;
    const n = data.bricks.length / ROW;
    const b = data.bricks;
    this.model = new THREE.Group();
    this.model.position.set(-X / 2, 0, -Z / 2);
    this.scene.add(this.model);

    this.cells = new Int32Array(X * Y * Z).fill(-1);
    this.colours = [];
    const kinds = new Map<string, number[]>();
    for (let i = 0; i < n; i++) {
      const [x, y, z, w, d, h, c] = b.slice(i * ROW, i * ROW + 7);
      this.colours.push(new THREE.Color(data.colours[c].hex));
      for (let p = x; p < x + w; p++) for (let q = y; q < y + h; q++) for (let r = z; r < z + d; r++) this.cells[(p * Y + q) * Z + r] = i;
      const key = `${w},${d},${h}`;
      if (!kinds.has(key)) kinds.set(key, []);
      kinds.get(key)!.push(i);
    }
    const material = plastic();
    const at = new THREE.Matrix4();
    for (const [key, list] of kinds) {
      const [w, d, h] = key.split(",").map(Number);
      const mesh = new THREE.InstancedMesh(bodyGeometry(w, d, h), material, list.length);
      list.forEach((index, k) => {                      // `step` moves these about; here they only need to exist
        mesh.setMatrixAt(k, at);
        mesh.setColorAt(k, this.colours[index]);
      });
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      this.model.add(mesh);
      this.bodies.push({ mesh, list });
    }
    let tops = 0;
    for (let i = 0; i < n; i++) tops += b[i * ROW + 3] * b[i * ROW + 4];
    this.studs = new THREE.InstancedMesh(studGeometry(n > 1500 ? 10 : 14), material, tops);
    this.studs.setColorAt(0, this.colours[0]);
    this.studs.receiveShadow = this.studs.castShadow = true;
    this.studs.frustumCulled = false;
    this.model.add(this.studs);
    this.baseplate = baseplate ? this.makeBaseplate(X, Z) : null;
    if (this.baseplate) this.model.add(this.baseplate);

    const tall = Y * PLATE;
    const rim = baseplate ? 7 : 0;
    this.radius = Math.max(Math.hypot(X, tall, Z) / 2, Math.hypot(X + rim, tall, Z + rim) / 2 - 1) + 0.6;
    this.controls.target.set(0, tall / 2, 0);
    if (first) {
      this.camera.position.set(0.62, 0.52, 1).setLength(1).add(this.controls.target);
      this.controls.maxDistance = Infinity;
    }
    this.limits();
    const r = Math.hypot(X, Z) / 2 + 7;
    this.sun.target.position.set(0, tall / 2, 0);
    this.sun.position.set(0.55, 1.15, 0.85).normalize().multiplyScalar(r * 2 + tall).add(this.sun.target.position);
    const s = this.sun.shadow.camera;
    Object.assign(s, { left: -r, right: r, top: r + tall / 2, bottom: -r - tall / 2, near: 0.5, far: r * 4 + tall * 2 });
    s.updateProjectionMatrix();
    this.sun.shadow.normalBias = 0.04;
    this.step(null);
  }

  private makeBaseplate(X: number, Z: number) {
    const even = (v: number) => Math.ceil((v + 6) / 2) * 2;
    const [w, d] = [even(X), even(Z)];
    const material = plastic();
    material.color.set(BASEPLATE);
    const plate = new THREE.Mesh(bodyGeometry(w, d, 1), material);
    // Line the plate's studs up with the model's.
    const shiftX = ((w - X) % 2) / 2, shiftZ = ((d - Z) % 2) / 2;
    plate.position.set(X / 2 + shiftX, -PLATE / 2, Z / 2 + shiftZ);
    plate.receiveShadow = true;
    const spots: [number, number][] = [];
    const [, Y] = this.data!.dims;
    for (let i = 0; i < w; i++) for (let k = 0; k < d; k++) {
      const x = i - (w - X) / 2 + shiftX, z = k - (d - Z) / 2 + shiftZ;
      const covered = x >= 0 && z >= 0 && x < X && z < Z && this.cells[x * Y * Z + z] >= 0;
      if (!covered) spots.push([x, z]);
    }
    const studs = new THREE.InstancedMesh(studGeometry(10), material, spots.length);
    const at = new THREE.Matrix4();
    spots.forEach(([x, z], i) => studs.setMatrixAt(i, at.makeTranslation(x + 0.5, 0, z + 0.5)));
    studs.receiveShadow = true;
    studs.frustumCulled = false;
    return new THREE.Group().add(plate, studs);
  }

  /**
   * Show the model as it stands after `step`, or the section that step builds, with the new pieces picked out.
   * `null` shows it finished.
   */
  step(step: number | null, pickOut = step !== null) {
    if (!this.data || !this.studs) return;
    const b = this.data.bricks, [, Y, Z] = this.data.dims, n = b.length / ROW;
    let state: Uint8Array;
    if (step !== null && pickOut) state = stateAt(this.data, step);
    else state = Uint8Array.from({ length: n }, (_, i) => (step === null || b[i * ROW + 8] <= step ? BUILT : HIDDEN));
    const pale = new THREE.Color(0xf4f8fa), tint = new THREE.Color();
    const shade = (i: number) => (pickOut && state[i] !== NEW ? tint.copy(this.colours[i]).lerp(pale, 0.55) : this.colours[i]);
    for (const { mesh, list } of this.bodies) {
      const m = mesh.instanceMatrix.array;
      let shown = 0;
      for (const i of list) {
        if (state[i] === HIDDEN) continue;
        const o = i * ROW, e = shown * 16;
        m[e + 12] = b[o] + b[o + 3] / 2;
        m[e + 13] = (b[o + 1] + b[o + 5] / 2) * PLATE;
        m[e + 14] = b[o + 2] + b[o + 4] / 2;
        mesh.setColorAt(shown++, shade(i));
      }
      mesh.count = shown;
      mesh.visible = shown > 0;
      mesh.instanceMatrix.needsUpdate = mesh.instanceColor!.needsUpdate = true;
    }
    // Only studs with nothing on them yet can be seen.
    const m = this.studs.instanceMatrix.array, c = this.studs.instanceColor!.array;
    let k = 0;
    for (let i = 0; i < n; i++) {
      if (state[i] === HIDDEN) continue;
      const o = i * ROW;
      const { r, g, b: blue } = shade(i);
      const y = b[o + 1] + b[o + 5];
      for (let x = b[o]; x < b[o] + b[o + 3]; x++) for (let z = b[o + 2]; z < b[o + 2] + b[o + 4]; z++) {
        const over = y < Y ? this.cells[(x * Y + y) * Z + z] : -1;
        if (over >= 0 && state[over] !== HIDDEN) continue;
        const e = k * 16;
        m.fill(0, e, e + 16);
        m[e] = m[e + 5] = m[e + 10] = m[e + 15] = 1;
        m[e + 12] = x + 0.5;
        m[e + 13] = y * PLATE;
        m[e + 14] = z + 0.5;
        c[k * 3] = r;
        c[k * 3 + 1] = g;
        c[k * 3 + 2] = blue;
        k++;
      }
    }
    this.studs.count = k;
    this.studs.instanceMatrix.needsUpdate = this.studs.instanceColor!.needsUpdate = true;
    const section = step !== null && pickOut ? this.data.step_section[step] : 0;
    if (this.baseplate) this.baseplate.visible = section === 0;
    this.pickOut(pickOut ? state : null, section);
    this.renderer.shadowMap.needsUpdate = true;
    this.wake();
  }

  /** Red outline: slightly larger copies of the new pieces, drawn inside out so only their rims show. */
  private pickOut(state: Uint8Array | null, section = 0) {
    if (this.outline) {
      this.model!.remove(this.outline);
      this.outline.geometry.dispose();
      (this.outline.material as THREE.Material).dispose();
      this.outline.dispose();
      this.outline = null;
    }
    if (!state || !this.data) {
      if (this.gliding || !this.controls.target.equals(new THREE.Vector3(0, ((this.data?.dims[1] ?? 0) * PLATE) / 2, 0))) this.look(null);
      return;
    }
    const fresh = [...state.keys()].filter((i) => state[i] === NEW);
    const red = new THREE.MeshBasicMaterial({ color: NEW_PIECE, side: THREE.BackSide });
    this.outline = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), red, fresh.length);
    this.outline.frustumCulled = false;
    const b = this.data.bricks, rim = 0.09, at = new THREE.Matrix4(), middle = new THREE.Vector3();
    fresh.forEach((i, k) => {
      const [x, y, z, w, d, h] = b.slice(i * ROW, i * ROW + 6);
      at.makeScale(w + rim, h * PLATE + rim, d + rim).setPosition(x + w / 2, (y + h / 2) * PLATE, z + d / 2);
      this.outline!.setMatrixAt(k, at);
      middle.add(new THREE.Vector3().setFromMatrixPosition(at));
    });
    this.model!.add(this.outline);
    if (fresh.length) this.look(middle.divideScalar(fresh.length), this.boxOf(section));
  }

  /** The space a finished section fills, in studs and plates. */
  private boxOf(section: number): Box {
    const [w, h, d] = this.data!.dims;
    if (section === 0) return { x: 0, y: 0, z: 0, w, h, d };
    const state = stateAt(this.data!, this.data!.step_section.lastIndexOf(section)), b = this.data!.bricks;
    const lo = [Infinity, Infinity, Infinity], hi = [0, 0, 0];
    state.forEach((s, i) => {
      if (s === HIDDEN) return;
      const [x, y, z, w, d, h] = b.slice(i * ROW, i * ROW + 6);
      [x, y, z].forEach((v, a) => (lo[a] = Math.min(lo[a], v)));
      [x + w, y + h, z + d].forEach((v, a) => (hi[a] = Math.max(hi[a], v)));
    });
    return { x: lo[0], y: lo[1], z: lo[2], w: hi[0] - lo[0], h: hi[1] - lo[1], d: hi[2] - lo[2] };
  }

  /** Move in on the layer being built, from the side where the new pieces go. `null` steps back to see it all. */
  private look(at: THREE.Vector3 | null, box?: Box) {
    if (this.touched || !this.data) return;             // the person is steering
    const [X, Y, Z] = this.data.dims;
    const from = this.view();
    const to = { target: new THREE.Vector3(0, (Y * PLATE) / 2, 0), at: from.at.clone() };
    if (at && box) {
      const [cx, cz] = [box.x + box.w / 2, box.z + box.d / 2];
      const x = at.x - cx, z = at.z - cz, across = Math.hypot(box.w, box.d);
      to.target.set(cx - X / 2 + x * 0.25, at.y, cz - Z / 2 + z * 0.25);
      to.at.radius = Math.min(this.fit(Math.max(across / 2 + 1, 5)), this.fit(this.radius));
      to.at.phi = 0.92;
      if (Math.hypot(x, z) > 0.2 * across) {
        const turn = ((Math.atan2(x, z) - from.at.theta + Math.PI * 5) % (Math.PI * 2)) - Math.PI;
        // Already on this side: stay. Otherwise come round, stopping a little short, as an angle shows depth.
        if (Math.abs(turn) > 1.05) to.at.theta += turn - Math.sign(turn) * 0.6;
      }
    } else {
      to.at.radius = this.fit(this.radius);
      to.at.phi = 1.15;
    }
    this.gliding = { start: performance.now(), from, to };
  }

  private view(): View {
    return { target: this.controls.target.clone(), at: new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target)) };
  }

  private glide() {
    const { start, from, to } = this.gliding!;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const t = still ? 1 : Math.min(1, (performance.now() - start) / 550);
    const e = 1 - (1 - t) ** 3;
    const mix = (a: number, b: number) => a + (b - a) * e;
    const at = new THREE.Spherical(mix(from.at.radius, to.at.radius), mix(from.at.phi, to.at.phi), mix(from.at.theta, to.at.theta));
    this.controls.target.lerpVectors(from.target, to.target, e);
    this.camera.position.setFromSpherical(at).add(this.controls.target);
    if (t === 1) this.gliding = null;
  }

  /** Hand steering back to the app, for example when moving to the next step. */
  release() {
    this.touched = false;
  }

  private clear() {
    if (!this.model) return;
    this.pickOut(null);
    this.model.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
        if (o instanceof THREE.InstancedMesh) o.dispose();
      }
    });
    this.scene.remove(this.model);
    this.model = this.studs = this.baseplate = null;
    this.bodies = [];
  }

  dispose() {
    cancelAnimationFrame(this.frame);
    this.frame = -1;
    this.sizes.disconnect();
    this.controls.dispose();
    this.clear();
    this.scene.environment?.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}
