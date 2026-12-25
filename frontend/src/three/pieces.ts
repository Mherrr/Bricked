/** Shapes and pictures of single pieces. One unit is one stud (8 mm). */

import * as THREE from "three";

export const PLATE = 0.4;
export const STUD_RADIUS = 0.3;
export const STUD_HEIGHT = 0.2;
const GAP = 0.012, BEVEL = 0.035;

/** A box with cut edges, so that light picks out the seam between two pieces of the same colour. */
export function bodyGeometry(w: number, d: number, plates: number): THREE.BufferGeometry {
  const half = [w / 2 - GAP, (plates * PLATE) / 2 - GAP / 2, d / 2 - GAP];
  // Each corner has three points, one on each face that meets there.
  const at = (sx: number, sy: number, sz: number, face: number) =>
    [sx, sy, sz].map((s, a) => s * (half[a] - (a === face ? 0 : BEVEL))) as [number, number, number];
  const pos: number[] = [], normal: number[] = [];
  const p = new THREE.Vector3(), q = new THREE.Vector3(), r = new THREE.Vector3();
  const polygon = (points: [number, number, number][]) => {
    p.fromArray(points[0]);
    q.fromArray(points[1]).sub(p);
    r.fromArray(points[2]).sub(p);
    const n = q.cross(r).normalize();
    const mid = points.reduce((m, v) => m.map((c, i) => c + v[i]) as [number, number, number], [0, 0, 0] as [number, number, number]);
    const flip = n.dot(p.fromArray(mid)) < 0;
    if (flip) n.negate();
    const ring = flip ? [...points].reverse() : points;
    for (let i = 1; i < ring.length - 1; i++)
      for (const v of [ring[0], ring[i], ring[i + 1]]) {
        pos.push(...v);
        normal.push(n.x, n.y, n.z);
      }
  };
  const S = [-1, 1];
  for (let a = 0; a < 3; a++) {
    const b = (a + 1) % 3, c = (a + 2) % 3;
    const corner = (sa: number, sb: number, sc: number, face: number) => {
      const s = [0, 0, 0];
      s[a] = sa; s[b] = sb; s[c] = sc;
      return at(s[0], s[1], s[2], face);
    };
    for (const s of S) polygon([corner(s, -1, -1, a), corner(s, 1, -1, a), corner(s, 1, 1, a), corner(s, -1, 1, a)]);
    for (const sb of S)
      for (const sc of S) polygon([corner(-1, sb, sc, b), corner(1, sb, sc, b), corner(1, sb, sc, c), corner(-1, sb, sc, c)]);
  }
  for (const x of S) for (const y of S) for (const z of S) polygon([at(x, y, z, 0), at(x, y, z, 1), at(x, y, z, 2)]);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
  return g;
}

/** A stud standing on y = 0. The underside is never seen, so it is left out. */
export function studGeometry(sides = 14): THREE.BufferGeometry {
  const pos: number[] = [], normal: number[] = [];
  for (let i = 0; i < sides; i++) {
    const a = (i / sides) * 2 * Math.PI, b = ((i + 1) / sides) * 2 * Math.PI;
    const [ax, az, bx, bz] = [Math.sin(a), Math.cos(a), Math.sin(b), Math.cos(b)];
    const R = STUD_RADIUS, H = STUD_HEIGHT;
    pos.push(ax * R, 0, az * R, bx * R, 0, bz * R, bx * R, H, bz * R, ax * R, 0, az * R, bx * R, H, bz * R, ax * R, H, az * R);
    normal.push(ax, 0, az, bx, 0, bz, bx, 0, bz, ax, 0, az, bx, 0, bz, ax, 0, az);
    pos.push(0, H, 0, ax * R, H, az * R, bx * R, H, bz * R);
    normal.push(0, 1, 0, 0, 1, 0, 0, 1, 0);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
  return g;
}

export const plastic = () => new THREE.MeshStandardMaterial({ roughness: 0.38, metalness: 0 });

export function lights(scene: THREE.Scene): THREE.DirectionalLight {
  scene.add(new THREE.HemisphereLight(0xffffff, 0xaebbc4, 0.85));
  const sun = new THREE.DirectionalLight(0xfffaf2, 2.35);
  sun.position.set(0.55, 1.15, 0.85);
  scene.add(sun);
  return sun;
}

const pictures = new Map<string, string>();
let studio: { renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.OrthographicCamera } | null = null;

/** A small picture of one piece, for parts lists. Always drawn at the same scale up to 8 studs long. */
export function pieceImage(kind: string, size: string, hex: string): string {
  const key = `${kind}-${size}-${hex}`;
  const known = pictures.get(key);
  if (known) return known;
  if (!studio) {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(2);
    renderer.setSize(112, 80);
    const scene = new THREE.Scene();
    lights(scene);
    studio = { renderer, scene, camera: new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 200) };
  }
  const { renderer, scene, camera } = studio;
  const [a, b] = size.split("x").map(Number);
  const [w, d, plates] = [Math.max(a, b), Math.min(a, b), kind === "brick" ? 3 : 1];
  const material = plastic();
  material.color.set(hex);
  const group = new THREE.Group();
  const body = new THREE.Mesh(bodyGeometry(w, d, plates), material);
  body.position.y = (plates * PLATE) / 2;
  const studs = new THREE.InstancedMesh(studGeometry(12), material, w * d);
  const m = new THREE.Matrix4();
  for (let i = 0; i < w * d; i++) studs.setMatrixAt(i, m.makeTranslation((i % w) + 0.5 - w / 2, plates * PLATE, Math.floor(i / w) + 0.5 - d / 2));
  group.add(body, studs);
  scene.add(group);

  camera.position.set(7, 7.2, 10);
  camera.lookAt(0, (plates * PLATE) / 2, 0);
  camera.updateMatrixWorld();
  // Frame the piece's eight corners, but don't blow a 1x1 up to the size of a 2x8.
  const v = new THREE.Vector3();
  let x = 0, y = 0;
  for (const sx of [-w / 2, w / 2]) for (const sy of [0, plates * PLATE + STUD_HEIGHT]) for (const sz of [-d / 2, d / 2]) {
    v.set(sx, sy, sz).applyMatrix4(camera.matrixWorldInverse);
    x = Math.max(x, Math.abs(v.x));
    y = Math.max(y, Math.abs(v.y));
  }
  const half = Math.max(x * 1.04, y * 1.04 * (112 / 80), 2.1);
  Object.assign(camera, { left: -half, right: half, top: half * (80 / 112), bottom: -half * (80 / 112) });
  camera.updateProjectionMatrix();
  renderer.render(scene, camera);
  const url = renderer.domElement.toDataURL("image/png");
  scene.remove(group);
  body.geometry.dispose();
  studs.geometry.dispose();
  studs.dispose();
  material.dispose();
  pictures.set(key, url);
  return url;
}
