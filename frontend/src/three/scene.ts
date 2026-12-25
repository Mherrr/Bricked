/** The interactive model: a brick model on a baseplate that can be turned, zoomed and built step by step. */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type { ModelFile } from "../api";
import { bodyGeometry, lights, PLATE, plastic, studGeometry } from "./pieces";

const ROW = 10;
const NEW_PIECE = 0xe1301e, BASEPLATE = 0x3d8a57;

interface Part { step: number; index: number }
interface View { target: THREE.Vector3; at: THREE.Spherical }

export class BrickScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.5, 600);
  private controls: OrbitControls;
  private sun: THREE.DirectionalLight;
  private model: THREE.Group | null = null;
  private bodies: { mesh: THREE.InstancedMesh; parts: Part[] }[] = [];
  private studs: THREE.InstancedMesh | null = null;
  private outline: THREE.Group | null = null;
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
      // Pieces arrive in build order, so showing "up to step 12" is just drawing fewer of each kind.
      const parts = list.map((index, k) => {
        const o = index * ROW;
        mesh.setMatrixAt(k, at.makeTranslation(b[o] + w / 2, (b[o + 1] + h / 2) * PLATE, b[o + 2] + d / 2));
        mesh.setColorAt(k, this.colours[index]);
        return { index, step: b[o + 8] };
      });
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      this.model.add(mesh);
      this.bodies.push({ mesh, parts });
    }
    let tops = 0;
    for (let i = 0; i < n; i++) tops += b[i * ROW + 3] * b[i * ROW + 4];
    this.studs = new THREE.InstancedMesh(studGeometry(n > 1500 ? 10 : 14), material, tops);
    this.studs.setColorAt(0, this.colours[0]);
    this.studs.receiveShadow = this.studs.castShadow = true;
    this.studs.frustumCulled = false;
    this.model.add(this.studs);
    if (baseplate) this.addBaseplate(X, Z);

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

  private addBaseplate(X: number, Z: number) {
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
    this.model!.add(plate, studs);
  }

  /** Show the model as it stands after `step`, with that step's pieces picked out. `null` shows it finished. */
  step(step: number | null, pickOut = step !== null) {
    if (!this.data || !this.studs) return;
    const b = this.data.bricks, [, Y, Z] = this.data.dims;
    const last = step ?? Infinity;
    const pale = new THREE.Color(0xf4f8fa), tint = new THREE.Color();
    const shade = (i: number) => {
      const old = pickOut && b[i * ROW + 8] !== step;
      return old ? tint.copy(this.colours[i]).lerp(pale, 0.55) : this.colours[i];
    };
    for (const { mesh, parts } of this.bodies) {
      let shown = 0;
      while (shown < parts.length && parts[shown].step <= last) {
        mesh.setColorAt(shown, shade(parts[shown].index));
        shown++;
      }
      mesh.count = shown;
      mesh.visible = shown > 0;
      mesh.instanceColor!.needsUpdate = true;
    }
    // Only studs with nothing on them yet can be seen.
    const m = this.studs.instanceMatrix.array, c = this.studs.instanceColor!.array;
    let k = 0;
    for (let i = 0, n = b.length / ROW; i < n; i++) {
      const o = i * ROW;
      if (b[o + 8] > last) break;
      const { r, g, b: blue } = shade(i);
      const y = b[o + 1] + b[o + 5];
      for (let x = b[o]; x < b[o] + b[o + 3]; x++) for (let z = b[o + 2]; z < b[o + 2] + b[o + 4]; z++) {
        const over = y < Y ? this.cells[(x * Y + y) * Z + z] : -1;
        if (over >= 0 && b[over * ROW + 8] <= last) continue;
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
    this.pickOut(pickOut ? step : null);
    this.renderer.shadowMap.needsUpdate = true;
    this.wake();
  }

  /** Red outline: slightly larger copies of the new pieces, drawn inside out so only their rims show. */
  private pickOut(step: number | null) {
    if (this.outline) {
      this.outline.traverse((o) => o instanceof THREE.Mesh && o.geometry.dispose());
      this.model!.remove(this.outline);
      this.outline = null;
    }
    if (step === null || !this.data) {
      if (this.gliding || !this.controls.target.equals(new THREE.Vector3(0, ((this.data?.dims[1] ?? 0) * PLATE) / 2, 0))) this.look(null);
      return;
    }
    this.outline = new THREE.Group();
    const red = new THREE.MeshBasicMaterial({ color: NEW_PIECE, side: THREE.BackSide });
    const b = this.data.bricks, rim = 0.09;
    const middle = new THREE.Vector3();
    let count = 0;
    for (let o = 0; o < b.length; o += ROW) {
      if (b[o + 8] !== step) continue;
      const [x, y, z, w, d, h] = b.slice(o, o + 6);
      const box = new THREE.Mesh(new THREE.BoxGeometry(w + rim, h * PLATE + rim, d + rim), red);
      box.position.set(x + w / 2, (y + h / 2) * PLATE, z + d / 2);
      this.outline.add(box);
      middle.add(box.position);
      count++;
    }
    this.model!.add(this.outline);
    if (count) this.look(middle.divideScalar(count));
  }

  /** Move in on the layer being built, from the side where the new pieces go. `null` steps back to see it all. */
  private look(at: THREE.Vector3 | null) {
    if (this.touched || !this.data) return;             // the person is steering
    const [X, Y, Z] = this.data.dims;
    const from = this.view();
    const to = { target: new THREE.Vector3(0, (Y * PLATE) / 2, 0), at: from.at.clone() };
    if (at) {
      const x = at.x - X / 2, z = at.z - Z / 2;
      to.target.set(x * 0.25, at.y, z * 0.25);
      to.at.radius = Math.min(this.fit(Math.max(Math.hypot(X, Z) / 2 + 1, 5)), this.fit(this.radius));
      to.at.phi = 0.92;
      if (Math.hypot(x, z) > 0.2 * Math.hypot(X, Z)) {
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
    this.model = this.studs = null;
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
