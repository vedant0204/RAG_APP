// A twin-engine airliner made in code, in metres: x to the right wing, y up, z to the tail, 0,0,0 on the axis of the cabin near the wing.
// No airline and no exact type: "narrow" has the size of a short-haul plane (37 m), "wide" of a long-haul one (62 m). Drawn by us.
import * as T from "../vendor/three.module.js";
import { clamp, mix, smooth } from "./geo.js";

export const EARTH_M = 6371000; // metres in one Earth radius
const BODY = 0, WING = 1, FIN = 2, ENGINE = 3, FAN = 4, METAL = 5, DARK = 6, TYRE = 7, STRUT = 8, INTAKE = 9;
const SIZE = {
  narrow: { L: 37.6, r: 1.975, semi: 17.05, engine: 1.2, stand: 3.85, bogie: 1 },
  wide: { L: 62.8, r: 2.88, semi: 29.6, engine: 1.82, stand: 5.35, bogie: 2 },
};
// The nose and tail of the cabin seen from the side, in metres for the narrow one: [distance from the nose, top, bottom, half width]
const NOSE = [[0, -0.52, -0.52, 0], [0.06, -0.27, -0.76, 0.25], [0.2, -0.06, -0.95, 0.46], [0.5, 0.18, -1.17, 0.75], [1, 0.47, -1.42, 1.06], [1.5, 0.72, -1.6, 1.29], [1.75, 0.87, -1.67, 1.38], [2.3, 1.29, -1.79, 1.55], [2.75, 1.55, -1.87, 1.67], [3.4, 1.77, -1.95, 1.79], [4.4, 1.95, -2.02, 1.9], [5.6, 2.05, -2.06, 1.96], [6.8, 2.07, -2.07, 1.975]];
const TAIL = [[14.6, 2.07, -2.07, 1.975], [12.6, 2.07, -1.96, 1.965], [10.4, 2.07, -1.6, 1.9], [8, 2.06, -1.02, 1.72], [5.6, 2.0, -0.36, 1.4], [3.2, 1.86, 0.32, 0.93], [1.4, 1.69, 0.82, 0.5], [0.4, 1.57, 1.04, 0.29], [0, 1.5, 1.1, 0.2]];
/** A smooth line through rows [x, a, b, c], without overshoot. */
function through(rows, x) {
  const n = rows.length, up = rows[n - 1][0] > rows[0][0]; let i = 0; while (i < n - 2 && (up ? rows[i + 1][0] < x : rows[i + 1][0] > x)) i++;
  const A = rows[i], B = rows[i + 1], h = B[0] - A[0], t = clamp((x - A[0]) / h, 0, 1), P = rows[i - 1], Q = rows[i + 2];
  return [1, 2, 3].map((k) => { const d = (B[k] - A[k]) / h, slope = (L, R) => { if (!L || !R) return d; const p = (L[1][k] - L[0][k]) / (L[1][0] - L[0][0]), q = (R[1][k] - R[0][k]) / (R[1][0] - R[0][0]); return p * q <= 0 ? 0 : (2 * p * q) / (p + q); }, m0 = slope(P && [P, A], [A, B]), m1 = slope([A, B], Q && [B, Q]), t2 = t * t, t3 = t2 * t; return (2 * t3 - 3 * t2 + 1) * A[k] + (t3 - 2 * t2 + t) * h * m0 + (-2 * t3 + 3 * t2) * B[k] + (t3 - t2) * h * m1; });
}
class Clay {
  constructor() { this.p = []; this.n = []; this.u = []; this.m = []; this.x = []; }
  /** A bent sheet of rows x cols points. at(i, j) gives [x, y, z, u, v, shade?, flapY?, flapZ?]. ring: the last column meets the first. */
  sheet(rows, cols, part, at, { ring = false, flip = false } = {}) {
    const base = this.p.length / 3, P = [], N = new Float64Array(rows * cols * 3), id = (i, j) => i * cols + j;
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) P.push(at(i, j));
    const face = (a, b, c) => { const A = P[a], B = P[b], C = P[c], e = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], f = [C[0] - A[0], C[1] - A[1], C[2] - A[2]], q = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]]; if (Math.hypot(...q) < 1e-9) return; for (const k of [a, b, c]) for (let d = 0; d < 3; d++) N[3 * k + d] += q[d]; this.x.push(base + a, base + b, base + c); };
    for (let i = 0; i < rows - 1; i++) for (let j = 0; j < cols - 1; j++) { const a = id(i, j), b = id(i, j + 1), c = id(i + 1, j + 1), d = id(i + 1, j); if (flip) { face(a, c, b); face(a, d, c); } else { face(a, b, c); face(a, c, d); } }
    if (ring) for (let i = 0; i < rows; i++) { const a = id(i, 0), b = id(i, cols - 1); for (let d = 0; d < 3; d++) { const s = N[3 * a + d] + N[3 * b + d]; N[3 * a + d] = N[3 * b + d] = s; } }
    P.forEach((q, k) => { const l = Math.hypot(N[3 * k], N[3 * k + 1], N[3 * k + 2]) || 1; this.p.push(q[0], q[1], q[2]); this.n.push(N[3 * k] / l, N[3 * k + 1] / l, N[3 * k + 2] / l); this.u.push(q[3] || 0, q[4] || 0, part, q[5] ?? 1); this.m.push(q[6] || 0, q[7] || 0); }); return this;
  }
  /** Round body along the z axis: rows of [z, radius]. */
  lathe(cx, cy, prof, seg, part, o = {}) { return this.sheet(prof.length, seg + 1, part, (i, j) => { const a = (j / seg) * Math.PI * 2, r = prof[i][1]; return [cx + Math.sin(a) * r, cy + Math.cos(a) * r, prof[i][0], j / seg, prof[i][2] ?? r, prof[i][3] ?? 1]; }, { ring: true, ...o }); }
  /** A round bar between two points. */
  bar(a, b, r, part, seg = 10, r2 = r) {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...d), z = d.map((x) => x / l), h = Math.abs(z[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], x = [h[1] * z[2] - h[2] * z[1], h[2] * z[0] - h[0] * z[2], h[0] * z[1] - h[1] * z[0]], q = Math.hypot(...x), X = x.map((v) => v / q), Y = [z[1] * X[2] - z[2] * X[1], z[2] * X[0] - z[0] * X[2], z[0] * X[1] - z[1] * X[0]], rows = [[0, 0], [0, r], [1, r2], [1, 0]];
    return this.sheet(4, seg + 1, part, (i, j) => { const w = (j / seg) * Math.PI * 2, c = Math.cos(w) * rows[i][1], s = Math.sin(w) * rows[i][1], t = rows[i][0]; return [0, 1, 2].map((k) => a[k] + d[k] * t + X[k] * c + Y[k] * s); }, { ring: true });
  }
  done() { const g = new T.BufferGeometry(), f = (a, n) => new T.BufferAttribute(new Float32Array(a), n); g.setAttribute("position", f(this.p, 3)); g.setAttribute("normal", f(this.n, 3)); g.setAttribute("info", f(this.u, 4)); g.setAttribute("flap", f(this.m, 2)); g.setIndex(this.x); return g; }
}
/** Half thickness of a wing section, as a part of its depth. */
const thick = (x, t) => 5 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4), camber = (x, c) => c * (x < 0.55 ? 1 - ((0.55 - x) / 0.55) ** 2 : 1 - ((x - 0.55) / 0.45) ** 2);
/** A wing-like surface through stations { at:[x, y, z] of the front edge, c: depth, t: thickness, tilt: turn of the section in degrees, roll: degrees the surface leans, bend, flap }. side -1 = left. */
function blade(clay, part, stations, side, { n = 15, bend = 0.012, flapFrom = 0.74 } = {}) {
  const cols = 2 * n - 1;
  clay.sheet(stations.length, cols, part, (i, j) => {
    const s = stations[i], k = j - (n - 1), x = 0.5 * (1 - Math.cos((Math.abs(k) / (n - 1)) * Math.PI)), up = k <= 0 ? 1 : -1, y = camber(x, s.bend ?? bend) + up * thick(x, s.t), a = ((s.tilt || 0) * Math.PI) / 180, zc = x * s.c, yc = y * s.c, Z = zc * Math.cos(a) + yc * Math.sin(a), Y = yc * Math.cos(a) - zc * Math.sin(a), r = ((s.roll || 0) * Math.PI) / 180;
    const f = s.flap && x > flapFrom ? (x - flapFrom) * s.c * s.flap : 0;
    return [side * (s.at[0] - Y * Math.sin(r)), s.at[1] + Y * Math.cos(r), s.at[2] + Z, s.u ?? s.at[0], x * up, s.ao ?? 1, -f * 0.62, f * 0.1];
  }, { flip: side < 0 });
}
function build(kind) {
  const S = SIZE[kind], kr = S.r / 1.975, kw = S.semi / 17.05, { L } = S, zero = 0.445 * L, Z = (s) => s - zero, body = new Clay(), feet = new Clay();
  // cabin
  const tail = 14.6 * kr * (kind === "wide" ? 1.12 : 1), nose = 6.8 * kr, at = [...[0, 0.02, 0.06, 0.12, 0.2, 0.32, 0.5, 0.75, 1, 1.25, 1.5, 1.7, 1.9, 2.1, 2.3, 2.55, 2.8, 3.1, 3.5, 4, 4.6, 5.4, 6.2, 6.8].map((x) => x * kr)];
  for (let i = 1; i < 14; i++) at.push(mix(nose, L - tail, i / 14)); for (let i = 0; i <= 20; i++) at.push(L - tail + tail * Math.sin((i / 20) * Math.PI * 0.5) ** (i < 20 ? 1 : 1));
  const shape = (s) => (s < nose ? through(NOSE, s / kr) : s > L - tail ? through(TAIL, ((L - s) * 14.6) / tail) : [2.07, -2.07, 1.975]).map((x) => x * kr), seg = 44;
  body.sheet(at.length, seg + 1, BODY, (i, j) => { const s = at[i], [t, b, w] = shape(s), a = (j / seg) * Math.PI * 2, c = Math.cos(a); return [Math.sin(a) * w, (t + b) / 2 + ((t - b) / 2) * c, Z(s), s, j / seg, 1]; }, { ring: true });
  const [et, eb, ew] = shape(L); body.sheet(2, 13, DARK, (i, j) => { const a = (j / 12) * Math.PI * 2; return [Math.sin(a) * ew * (1 - i), (et + eb) / 2 + (((et - eb) / 2) * Math.cos(a)) * (1 - i), Z(L) - i * 0.25, 0, 0]; }, { ring: true });
  // the smooth hump where wing and belly meet
  const root = 0.316 * L, depth = 7.1 * kw, belly = (q) => Math.sin(Math.PI * clamp(q, 0, 1)) ** 0.75;
  body.sheet(19, 23, BODY, (i, j) => { const q = i / 18, s = root - 1.6 * kr + q * (depth + 4.6 * kr), k = belly(q), a = mix(0.29, 0.71, j / 22) * Math.PI * 2, w = (1.95 + 0.4 * k) * kr, h = (2.0 + 0.35 * k) * kr, e = Math.sin(a), f = Math.cos(a); return [Math.sign(e) * Math.abs(e) ** mix(1, 0.72, k) * w, Math.sign(f) * Math.abs(f) ** mix(1, 0.85, k) * h, Z(s), 999, 0.5, 0.9]; });
  // wings: front edge swept back 27 degrees, a kink at the back where the engine hangs, tips curved up
  const wy = -1.18 * kr, sweep = 0.518, rise = 0.089, front = (x) => root + x * sweep, chord = (x) => (x < 6.4 ? mix(7.15, 3.95, x / 6.4) : mix(3.95, 1.55, (x - 6.4) / 9.9)), W = [];
  for (const x of [0, 0.9, 1.7, 2.2, 3, 4, 5.2, 6.4, 7.6, 9, 10.5, 12, 13.5, 14.8, 15.7, 16.3]) W.push({ at: [x * kw, wy + x * kw * rise + 0.55 * kw * (x / 16.3) ** 2, Z(front(x * kw))], c: chord(x) * kw, t: mix(0.142, 0.098, smooth(0, 9, x)), tilt: mix(3.4, -1.2, x / 16.3), roll: 5 + 3 * (x / 16.3), u: x, ao: mix(0.72, 1, smooth(1.6, 4.5, x)), flap: x > 1.6 && x < 12.6 ? 1 : 0 });
  let tip = W[W.length - 1], [x, y, z] = tip.at, c = tip.c; const curve = 9; for (let i = 1; i <= curve; i++) { const q = i / curve, lean = mix(8, 76, smooth(0, 0.62, q)), step = 0.335 * kw; x += Math.cos((lean * Math.PI) / 180) * step; y += Math.sin((lean * Math.PI) / 180) * step; z += step * mix(0.62, 1.12, q); c = kw * mix(1.55, 0.55, q ** 1.15) * (i === curve ? 0.72 : 1); W.push({ at: [x, y, z + (i === curve ? 0.1 * kw : 0)], c, t: i === curve ? 0.05 : 0.09, tilt: -1.2 * (1 - q), roll: lean, u: 16.3 + q * 3, bend: 0.012 * (1 - q) }); }
  for (const s of [1, -1]) blade(body, WING, W, s, { n: 17, bend: 0.016 });
  const last = W[W.length - 1], light = [last.at[0] * 0.93, W[15].at[1] + 0.12 * kw, Z(front(16.6 * kw)) + 0.1];
  // tail plane and fin
  const H = []; for (const h of [0, 0.5, 1.3, 2.4, 3.6, 4.8, 5.7, 6.15, 6.28]) H.push({ at: [h * kw, 0.95 * kr + h * kw * 0.1, Z(L - 5.75 * kw + h * kw * 0.62 + (h > 6.2 ? 0.25 : 0))], c: (h > 6.2 ? 0.95 : mix(3.75, 1.35, h / 6.15)) * kw, t: h > 6.2 ? 0.04 : 0.1, roll: 6, u: 40 + h, bend: -0.004, ao: mix(0.8, 1, smooth(0.6, 2, h)) });
  for (const s of [1, -1]) blade(body, WING, H, s, { n: 11 });
  const F = [], top = 1.62 * kr; for (const h of [0, 0.35, 0.8, 1.5, 2.5, 3.6, 4.7, 5.6, 6.1, 6.24]) { const early = Math.max(0, 1 - h / 0.95) ** 2 * 2.6; F.push([h * kw, Z(L - 8.05 * kw + h * kw * 0.8 - early * kw + (h > 6.2 ? 0.3 * kw : 0)), ((h > 6.2 ? 1.5 : mix(5.9, 2.15, h / 6.1)) + early) * kw, h > 6.2 ? 0.045 : 0.105]); }
  const fn = 13; body.sheet(F.length, 2 * fn - 1, FIN, (i, j) => { const [h, zf, cf, t] = F[i], k = j - (fn - 1), q = 0.5 * (1 - Math.cos((Math.abs(k) / (fn - 1)) * Math.PI)), up = k <= 0 ? -1 : 1; return [up * thick(q, t) * cf, top + h, zf + q * cf, h / kw, q, 1]; });
  // engines: outer shell, bright front lip, dark intake with the fan, hot end
  const ex = 5.75 * kw, R = S.engine * 1.04, ey = wy + ex * rise - 0.33 * kw - R * 1.07, l = R / 1.25, e0 = Z(front(ex)) - 3.75 * l, E = (a) => a.map(([q, r, ...m]) => [e0 + q * l, r * l, ...m]);
  for (const s of [1, -1]) {
    body.lathe(s * ex, ey, E([[0, 0.985], [-0.045, 1.03], [-0.03, 1.075], [0.05, 1.115], [0.2, 1.155]]), 40, METAL); body.lathe(s * ex, ey, E([[0.2, 1.155], [0.55, 1.215], [1.1, 1.255], [1.8, 1.26], [2.5, 1.215], [3.2, 1.115], [3.75, 1.0]]), 40, ENGINE);
    body.lathe(s * ex, ey, E([[3.75, 1.0, 1], [3.72, 0.965, 1], [3.1, 0.98, 1]]), 40, DARK, { flip: false }); body.lathe(s * ex, ey, E([[0, 0.985, 0, 1], [0.1, 0.955, 0, 0.9], [0.4, 0.955, 0, 0.6], [0.95, 0.985, 0, 0.35]]), 40, INTAKE, { flip: true });
    body.lathe(s * ex, ey, E([[0.95, 0.985, 1], [0.93, 0.62, 0.63], [0.9, 0.27, 0.275]]), 40, FAN, { flip: true }); body.lathe(s * ex, ey, E([[0.92, 0.3, -0.3], [0.72, 0.235, -0.235], [0.5, 0.135, -0.135], [0.4, 0.05, -0.05], [0.385, 0, 0]]), 24, FAN, { flip: true });
    body.lathe(s * ex, ey, E([[2.9, 0.78], [3.75, 0.72], [4.4, 0.6], [4.75, 0.52]]), 32, STRUT); body.lathe(s * ex, ey, E([[4.75, 0.52], [4.72, 0.48], [4.3, 0.46]]), 32, DARK); body.lathe(s * ex, ey, E([[4.2, 0.4], [4.7, 0.36], [5.15, 0.2], [5.45, 0.03], [5.46, 0]]), 24, STRUT);
    // pylon
    const p0 = e0 + 0.75 * l, p1 = Z(front(ex)) + 2.7 * kw; body.sheet(2, 13, ENGINE, (i, j) => { const k = j - 6, q = Math.abs(k) / 6, up = k <= 0 ? -1 : 1, za = i ? Z(front(ex)) + 0.12 * kw : p0; return [s * ex + up * Math.sin(Math.PI * Math.min(1, q * 0.94 + 0.03)) ** 0.6 * 0.2 * l, i ? wy + ex * rise + 0.02 * kw : ey + 0.98 * l, za + q * (p1 - za), 0, 0, 0.8]; }, { flip: s > 0 ? false : false });
    // covers of the flap rails under the wing
    for (const fx of [3.6, 7.9, 10.7]) { const X = fx * kw, cc = chord(fx) * kw, zz = Z(front(X)), yy = wy + X * rise + 0.55 * kw * (fx / 16.3) ** 2 - 0.1 * kw, len = 2.5 * kw * mix(1, 0.72, fx / 11); body.sheet(9, 9, WING, (i, j) => { const q = i / 8, r = Math.sin(Math.PI * q) ** 0.7 * 0.17 * kw, a = (j / 8) * Math.PI * 2; return [s * X + Math.sin(a) * r * 0.7, yy + Math.cos(a) * r - 0.1 * kw - q * 0.12 * kw, zz + cc - len * 0.72 + q * len, 100, -0.3, 0.85, -0.1 * q, 0]; }, { ring: true }); }
  }
  // wheels: metres are real size, so the plane stands on its tyres
  const g0 = -S.stand, mz = Z(root + depth * 0.79), nz = Z(5.05 * kr), wheel = (cx, z0, r, w) => { feet.bar([cx - w / 2, g0 + r, z0], [cx + w / 2, g0 + r, z0], r, TYRE, 22); feet.bar([cx - w / 2 - 0.012, g0 + r, z0], [cx + w / 2 + 0.012, g0 + r, z0], r * 0.52, STRUT, 16); };
  for (const s of [1, -1]) { const gx = 3.8 * kr, r = 0.58 * (S.bogie > 1 ? 1.15 : 1); for (const dz of S.bogie > 1 ? [-0.82, 0.82] : [0]) for (const dx of [-0.46, 0.46]) wheel(s * gx + dx * (S.bogie > 1 ? 1.35 : 1), mz + dz, r, 0.42); if (S.bogie > 1) feet.bar([s * gx, g0 + r, mz - 0.95], [s * gx, g0 + r, mz + 0.95], 0.13, STRUT); feet.bar([s * gx, g0 + r, mz], [s * gx * 0.97, wy + 0.2, mz - 0.1], 0.15, STRUT); feet.bar([s * gx, g0 + r * 2.1, mz], [s * gx * 0.5, wy, mz - 0.1], 0.075, STRUT, 8); feet.sheet(2, 2, ENGINE, (i, j) => [s * (gx + 0.32), i ? g0 + r * 1.9 : wy + 0.25, mz + (j ? 0.55 : -0.55), 0, 0, 0.9]); }
  for (const dx of [-0.26, 0.26]) wheel(dx * kr, nz, 0.39 * (S.bogie > 1 ? 1.2 : 1), 0.23); feet.bar([0, g0 + 0.42, nz], [0, -1.6 * kr, nz - 0.25], 0.09, STRUT); for (const dx of [-0.42, 0.42]) feet.sheet(2, 2, ENGINE, (i, j) => [dx * kr, i ? -2.55 * kr : -1.95 * kr, nz + (j ? 0.7 : -0.9), 0, 0, 0.9]);
  return { S, kr, kw, body: body.done(), feet: feet.done(), light, tailLight: [0, 1.3 * kr, Z(L) + 0.05], fin: [0, top + 6.24 * kw, Z(L - 1.4 * kw)], beacon: [[0, 2.1 * kr, Z(L * 0.42)], [0, -2.42 * kr, Z(L * 0.45)]], lamp: [[2.2 * kw, wy, Z(front(2.0 * kw))], [-2.2 * kw, wy, Z(front(2.0 * kw))], [0, -2.6 * kr, nz]], engines: [[ex, ey, e0 + 5.3 * l], [-ex, ey, e0 + 5.3 * l]], wing: { y: wy, rise, root: Z(root), sweep, kink: 6.4 * kw, c0: 7.15 * kw, c1: 3.95 * kw, c2: 1.55 * kw, end: 16.3 * kw }, zero, main: [g0, mz] };
}
const SHAPE_V = `attribute vec4 info; attribute vec2 flap; uniform float flaps,flex,span; uniform vec2 eyeZ; uniform float unit; varying vec3 vL,vN; varying vec4 vI;
void main(){ vec3 p=position; p.y+=flap.x*flaps; p.z+=flap.y*flaps; if(info.z>.5&&info.z<1.5&&(info.x<30.||info.x>99.)) p.y+=flex*pow(abs(p.x)/span,2.2); vL=p; vN=normal; vI=info; vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m; gl_Position.z=((eyeZ.y+eyeZ.x)*(-m.z)-2.*eyeZ.y*eyeZ.x)/(eyeZ.y-eyeZ.x); }`; // own near and far, so the plane never depends on the depth range of the globe
const SHAPE_F = `precision highp float; uniform vec3 sunL,upL,eyeL,sunC,skyC,landC; uniform float night,spin,R,kr,len,lit; uniform vec4 wingA,wingB; varying vec3 vL,vN; varying vec4 vI;
float box(vec2 p,vec2 b,float r){ vec2 q=abs(p)-b+r; return length(max(q,0.))+min(max(q.x,q.y),0.)-r; }
float rnd(float x){ return fract(sin(x*91.7)*4373.7); }
float wingShade(vec3 p){ float s=1.; for(int i=0;i<2;i++){ float k=i==0?1.:-1.; float d=sunL.y-k*wingA.y*sunL.x; if(abs(d)<1e-4) continue; float t=(wingA.x+k*wingA.y*p.x-p.y)/d; if(t<.25) continue; vec3 h=p+sunL*t; float x=h.x*k; float f=wingA.z+x*wingA.w, c=x<wingB.x?mix(wingB.y,wingB.z,x/wingB.x):mix(wingB.z,wingB.w*.0+1.55*wingB.z/3.95,(x-wingB.x)/(wingB.w-wingB.x)); float e=.06+t*.02; float in_=smoothstep(-e,e,h.z-f)*smoothstep(-e,e,f+c-h.z)*smoothstep(-e,e,x-.5)*smoothstep(-e,e,wingB.w-x); s*=1.-in_; } return s; }
float bodyShade(vec3 p){ float a=dot(sunL.xy,sunL.xy); if(a<1e-4) return 1.; float t=-dot(p.xy,sunL.xy)/a; if(t<.3) return 1.; vec3 h=p+sunL*t; float r=R*(1.-smoothstep(len*.24,len*.55,h.z)*.85), e=.05+t*.02; return 1.-(1.-smoothstep(r-e,r+e,length(h.xy)))*smoothstep(-len*.445,-len*.43,h.z)*(1.-smoothstep(len*.53,len*.555,h.z)); }
vec3 env(vec3 r){ float h=dot(r,upL); vec3 s=mix(skyC*1.7+sunC*.10,skyC*.75,smoothstep(0.,.55,h)); return mix(landC,s,smoothstep(-.06,.05,h)); }
void main(){
  vec3 N=normalize(vN), V=normalize(eyeL-vL); if(!gl_FrontFacing) N=-N; float part=vI.z, ao=vI.w, s=vI.x, gloss=.6, metal=0., shade=1.; vec3 base=vec3(.9), glow=vec3(0.);
  vec2 px=fwidth(vL.zy)+1e-5; float nv=max(dot(N,V),0.);
  if(part<.5){ // cabin
    base=vec3(.93,.94,.95); float y=vL.y/kr; base=mix(vec3(.60,.64,.68),base,smoothstep(-1.04,-1.0,y+(s>900.?0.:0.))); shade=wingShade(vL);
    if(s<900.){ float side=smoothstep(.55,.75,abs(vL.x)/R);
      // cabin windows, 0.53 m apart; far away they melt into one line
      float a=(s-5.9*kr)/.533, id=floor(a), n=(fract(a)-.5)*.533, w=floor((len-9.6*kr-5.9*kr)/.533); float on=step(0.,a)*step(a,w)*side; float dz=box(vec2(n,vL.y-.62*kr),vec2(.118,.172),.10); float aa=max(px.x,px.y); float win=mix(clamp(.5-dz/aa,0.,1.),.42*clamp(.5-(abs(vL.y-.62*kr)-.17)/max(px.y,.02),0.,1.),smoothstep(.12,.34,px.x))*on;
      float rim=clamp(.5-(abs(dz-.028)-.012)/aa,0.,1.)*on*(1.-smoothstep(.02,.06,aa)); base*=1.-rim*.25; float lamp=.35+.65*rnd(id+step(0.,vL.x)*177.); lamp*=step(.22,rnd(id*1.7+9.)); lamp=mix(lamp,.55,smoothstep(.12,.34,px.x)); base=mix(base,vec3(.03,.04,.05),win); glow+=vec3(1.,.80,.52)*win*lamp*lit*.95; gloss=mix(gloss,1.,win);
      // cockpit glass
      float q=s/kr; float yb=mix(.74,.68,smoothstep(1.6,3.2,q)), yt=mix(1.36,1.27,smoothstep(2.3,3.4,q)); float g=max(max(yb-y,y-yt),max(q-3.42+(y-yb)*.55,1.2-q)); float ax=abs(vL.x)/kr; float post=min(min(ax-.035,abs(ax-1.02+(y-.7)*.36)-.04),abs(q-2.72-(y-.7)*.25)-.035+step(ax,.95)*9.); g=max(g,-post)*kr; float ga=max(aa,length(fwidth(vL.xy))*.8); float glass=clamp(.5-g/ga,0.,1.)*step(q,4.); base=mix(base,vec3(.018,.024,.03),glass); gloss=mix(gloss,1.,glass); glow+=vec3(1.,.7,.42)*glass*lit*.10;
      // doors
      for(int i=0;i<2;i++){ float c=i==0?4.55*kr:len-8.3*kr; float d=box(vec2(s-c,vL.y-.12*kr),vec2(.43,.95),.16); base*=1.-.38*side*clamp(.5-(abs(d)-.011)/aa,0.,1.)*(1.-smoothstep(.03,.11,aa)*.7); }
    } else ao=.92;
    base*=mix(.86,1.,smoothstep(-2.2,-.6,y));
  } else if(part<1.5){ // wings and tail plane
    base=vec3(.70,.73,.76); float u=vI.x, c=vI.y, a=abs(c); shade=bodyShade(vL); if(u>=16.3&&u<30.) base=mix(base,vec3(.90,.92,.94),smoothstep(16.6,17.6,u)); if(a<.085&&u<30.) base=mix(vec3(.84,.86,.88),base,smoothstep(.06,.085,a)); metal=.15;
    vec2 f=fwidth(vec2(u,a))+1e-5; float line=0.; if(u<16.2){ float back=u<12.6?1.:.0; line=max(line,clamp(1.5-abs(a-(u<12.6?.74:.76))/f.y,0.,1.)*step(1.7,u)); if(c>0.){ line=max(line,.8*clamp(1.5-abs(a-.60)/f.y,0.,1.)*step(2.6,u)*step(u,12.4)); for(int i=0;i<6;i++){ float x=2.6+float(i)*1.96; line=max(line,.8*clamp(1.5-abs(u-x)/f.x,0.,1.)*step(.60,a)*step(a,.74)); } } line=max(line,clamp(1.5-abs(u-6.6)/f.x,0.,1.)*step(.74,a)); line=max(line,clamp(1.5-abs(u-12.6)/f.x,0.,1.)*step(.74,a)); line=max(line,clamp(1.5-abs(a-.13)/f.y,0.,1.)*.7*step(2.2,u)); } else if(u>39.&&u<60.) line=clamp(1.5-abs(a-.70)/f.y,0.,1.)*step(41.2,u);
    base*=1.-.34*line*(1.-smoothstep(.02,.07,f.y)); if(c<0.) base*=.93;
  } else if(part<2.5){ // fin
    float h=vI.x, q=vI.y; float band=h*.74+q*-1.6; float aa=fwidth(band)+1e-4; base=mix(vec3(.90,.92,.94),vec3(.42,.49,.57),smoothstep(1.0-aa,1.0+aa,band)); base=mix(base,vec3(.55,.62,.69),smoothstep(1.62-aa,1.62+aa,band)*step(band,1.80)); float f=fwidth(q)+1e-5; base*=1.-.3*clamp(1.5-abs(q-.70)/f,0.,1.)*step(.6,h)*(1.-smoothstep(.02,.07,f)); glow+=base*vec3(1.,.92,.80)*lit*.22*smoothstep(0.,1.6,h)*smoothstep(6.6,3.,h); shade=bodyShade(vL);
  } else if(part<3.5){ base=vec3(.88,.90,.92); shade=wingShade(vL)*bodyShade(vL); float f=fwidth(vL.z)+1e-5; }
  else if(part<4.5){ // fan
    float r=vI.y; if(r<0.){ float sw=fract(vI.x+r*2.2/kr-spin*.13); base=mix(vec3(.10),vec3(.8),smoothstep(.0,.06,sw)*smoothstep(.26,.2,sw)); gloss=.3; } else { float b=fract((vI.x-spin)*20.+r*1.1); base=mix(vec3(.05),vec3(.26,.27,.29),smoothstep(0.,.35,b)*smoothstep(1.,.65,b)); metal=.5; } ao=.55; shade=0.; }
  else if(part<5.5){ base=vec3(.72,.74,.77); metal=.85; gloss=1.; shade=wingShade(vL)*bodyShade(vL); }
  else if(part<6.5){ base=vec3(.035); gloss=0.; ao=.5; }
  else if(part<7.5){ base=vec3(.045); gloss=.05; shade=wingShade(vL); }
  else if(part<8.5){ base=vec3(.52,.53,.55); metal=.45; shade=wingShade(vL); }
  else { base=vec3(.5,.52,.55); gloss=.2; shade=0.; }
  base*=base; // from here on in light, not in screen values
  float d=max(dot(N,sunL),0.), hem=.5+.5*dot(N,upL); vec3 amb=mix(landC*.9,skyC,hem)*ao; vec3 H=normalize(sunL+V); float nh=max(dot(N,H),0.), fr=pow(1.-nv,5.);
  vec3 col=base*(1.-metal*.75)*(sunC*d*shade+amb); vec3 r=reflect(-V,N); vec3 f0=mix(vec3(.04),base,metal); vec3 fre=f0+(1.-f0)*fr*.75; col+=env(r)*fre*gloss*mix(.7,1.,ao); col+=sunC*shade*(pow(nh,420.)*5.*gloss+pow(nh,60.)*.35*gloss)*fre*3.*step(0.,dot(N,sunL));
  col+=glow; col=col*(1.+col*.12)/(1.+col*.42); gl_FragColor=vec4(pow(max(col,0.),vec3(1./2.2)),1.);
}`;
const LAMP_V = `attribute vec4 ink; attribute float big; uniform float dpr,view,flex,span; uniform vec2 eyeZ; varying vec4 vC; void main(){ vec3 p=position; p.y+=flex*pow(abs(p.x)/span,2.2); vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m; gl_Position.z=((eyeZ.y+eyeZ.x)*(-m.z)-2.*eyeZ.y*eyeZ.x)/(eyeZ.y-eyeZ.x)*.9995; vC=ink; gl_PointSize=ink.a>.002?clamp(big*view/gl_Position.w,3.,90.)*dpr:0.; }`;
const LAMP_F = `precision mediump float; varying vec4 vC; void main(){ float r=length(gl_PointCoord-.5)*2.; float a=exp(-r*r*34.)*1.5+pow(max(0.,1.-r),3.)*.38; vec3 c=mix(vC.rgb,vec3(1.),smoothstep(.22,.0,r)*.75); gl_FragColor=vec4(c*a*vC.a,1.); }`;

const cache = {};
export class Airliner {
  /** kind: "narrow" or "wide". Put .group in a scene whose unit is the Earth's radius, set position, quaternion and scale (use size()). */
  constructor(kind = "narrow") {
    const m = (this.m = cache[kind] ||= build(kind)); this.kind = kind; this.length = m.S.L; this.span = (m.wing.end + 1.6 * m.kw) * 2; this.stand = m.S.stand; this.main = m.main[1]; this.group = new T.Group(); this.gear = 1; this.flaps = 0; this.lit = 0; this.spin = 0; this.k = 1;
    const V3 = () => ({ value: new T.Vector3() }); this.eyeZ = { value: new T.Vector2(1e-7, 1) };
    this.u = { sunL: V3(), upL: V3(), eyeL: V3(), sunC: V3(), skyC: V3(), landC: V3(), night: { value: 0 }, lit: { value: 0 }, spin: { value: 0 }, flaps: { value: 0 }, flex: { value: 0 }, span: { value: m.wing.end }, R: { value: m.S.r * 1.02 }, kr: { value: m.kr }, len: { value: m.S.L }, unit: { value: 1 }, eyeZ: this.eyeZ, wingA: { value: new T.Vector4(m.wing.y, m.wing.rise + 0.02, m.wing.root, m.wing.sweep) }, wingB: { value: new T.Vector4(m.wing.kink, m.wing.c0, m.wing.c1, m.wing.end) } };
    const mat = new T.ShaderMaterial({ vertexShader: SHAPE_V, fragmentShader: SHAPE_F, uniforms: this.u, side: T.DoubleSide, transparent: true, blending: T.NoBlending }); // counted as see-through so that it is drawn after the sky and everything on the ground
    this.body = new T.Mesh(m.body, mat); this.feet = new T.Mesh(m.feet, mat); for (const x of [this.body, this.feet]) { x.frustumCulled = false; x.renderOrder = 60; this.group.add(x); }
    this.body.onBeforeRender = (gl) => gl.clearDepth(); // nothing on the ground may cut into the plane
    const L = m.light, pts = [[L, [0.15, 1, 0.35], 1.5], [[-L[0], L[1], L[2]], [1, 0.1, 0.08], 1.5], [m.tailLight, [1, 1, 1], 1.1], [L, [1, 1, 1], 4.5], [[-L[0], L[1], L[2]], [1, 1, 1], 4.5], [m.beacon[0], [1, 0.12, 0.08], 3], [m.beacon[1], [1, 0.12, 0.08], 3], ...m.lamp.map((p) => [p, [1, 0.96, 0.86], 5])], g = new T.BufferGeometry();
    this.base = pts.map((p) => p[1]); g.setAttribute("position", new T.Float32BufferAttribute(pts.flatMap((p) => p[0]), 3)); this.ink = new T.BufferAttribute(new Float32Array(pts.flatMap((p) => [...p[1], 0])), 4); g.setAttribute("ink", this.ink); g.setAttribute("big", new T.Float32BufferAttribute(pts.map((p) => p[2]), 1));
    this.lamps = new T.Points(g, new T.ShaderMaterial({ vertexShader: LAMP_V, fragmentShader: LAMP_F, uniforms: { dpr: { value: 1 }, view: { value: 1000 }, eyeZ: this.eyeZ, flex: this.u.flex, span: this.u.span }, transparent: true, blending: T.AdditiveBlending, depthWrite: false })); this.lamps.frustumCulled = false; this.lamps.renderOrder = 61; this.group.add(this.lamps);
    this.inv = new T.Matrix4(); this.q = new T.Quaternion(); this.v = new T.Vector3();
  }
  /** How many triangles it has. */
  get triangles() { return (this.m.body.index.count + this.m.feet.index.count) / 3; }
  /** k = 1 is real size. */
  size(k) { this.k = k; this.group.scale.setScalar(k / EARTH_M); }
  /** Light, lamps and moving parts for this picture. sun and up: directions in the world; now in ms. Call after the group has been placed. */
  light({ sun, up, cam, now, dt = 0.016, height = 0, dpr = 1, h = 800, roll = 0, power = 0.6 }) {
    const u = this.u, G = this.group; G.updateMatrixWorld(true); this.inv.copy(G.matrixWorld).invert(); u.eyeL.value.copy(cam.position).applyMatrix4(this.inv); this.q.copy(G.quaternion).invert(); u.sunL.value.set(...sun).normalize().applyQuaternion(this.q); u.upL.value.set(...up).normalize().applyQuaternion(this.q);
    const s = sun[0] * up[0] + sun[1] * up[1] + sun[2] * up[2], dip = Math.min(0.06, Math.sqrt(Math.max(0, height) / EARTH_M) * 1.3), day = smooth(-0.03 - dip, 0.12, s), low = 1 - smooth(-0.02, 0.32, s), dusk = smooth(-0.24, 0.02, s); // from the air the sun sets a little later
    u.sunC.value.set(1.16, mix(1.1, 0.7, low), mix(1.01, 0.36, low)).multiplyScalar(day); u.skyC.value.set(mix(0.02, 0.24, dusk), mix(0.028, 0.34, dusk), mix(0.048, 0.5, dusk)).multiplyScalar(mix(0.6, 1, smooth(-0.1, 0.3, s))); u.landC.value.set(mix(0.008, 0.17, smooth(-0.12, 0.25, s)), mix(0.01, 0.17, smooth(-0.12, 0.25, s)), mix(0.016, 0.16, smooth(-0.12, 0.25, s)));
    const night = 1 - smooth(-0.06, 0.1, s); this.lit = night; u.lit.value = mix(0.04, 1, night); this.spin = (this.spin + dt * mix(0.7, 2.6, power)) % 1000; u.spin.value = this.spin; u.flaps.value = this.flaps; u.flex.value = mix(-0.25, 0.85, clamp(roll, 0, 1)) * this.m.kw;
    this.feet.visible = this.gear > 0.02; this.feet.position.y = (1 - this.gear) * this.stand * 0.72; this.feet.scale.set(1, Math.max(0.02, this.gear), 1); this.feet.position.y = (1 - this.gear) * -1.2 * this.m.kr;
    const far = u.eyeL.value.length(), k = this.k / EARTH_M; this.eyeZ.value.set(Math.max(0.4, far * 0.02) * k, (far + 400) * k); // metres of the model in world units
    const t = (now / 1000) % 1.3, blink = t < 0.05 || (t > 0.16 && t < 0.21) ? 1 : 0, red = Math.max(0, Math.sin((now / 1000) * 3.6)) ** 6, a = this.ink.array, put = (i, x) => (a[4 * i + 3] = x), n = mix(0.3, 1, night); put(0, n * 0.9); put(1, n * 0.9); put(2, n * 0.7); put(3, blink * mix(0.35, 1, night)); put(4, blink * mix(0.35, 1, night)); put(5, red * mix(0.25, 0.8, night)); put(6, red * mix(0.25, 0.8, night)); const lamp = this.gear > 0.5 ? mix(0.35, 1, night) : 0, front = -u.eyeL.value.z / Math.max(1, far); for (const i of [7, 8, 9]) put(i, lamp * smooth(-0.15, 0.6, front)); this.ink.needsUpdate = true;
    this.lamps.material.uniforms.dpr.value = dpr; this.lamps.material.uniforms.view.value = (h / 2 / Math.tan((cam.fov * Math.PI) / 360)) * k; 
  }
  dispose() { this.body.material.dispose(); this.lamps.material.dispose(); this.lamps.geometry.dispose(); }
}

// Two white trails behind the engines, as long as the view: they start thin behind the engines, widen and fade.
const TRAIL_V = `attribute vec2 way; uniform vec3 eyeL; uniform float side,ex,ey,ez,reach,bend; uniform vec2 eyeZ; varying float vS,vA,vN; void main(){ float t=way.x, z=ez+t*t*reach; vec3 c=vec3(side*ex*mix(1.,.72,smoothstep(0.,.5,t))+bend*z*z,ey-t*1.5,z); vec3 d=normalize(vec3(2.*bend*z,0.,1.)), v=normalize(eyeL-c), s=normalize(cross(d,v)); float w=mix(.35,3.4,pow(t,.6)); vec3 p=c+s*way.y*w; vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m; gl_Position.z=((eyeZ.y+eyeZ.x)*(-m.z)-2.*eyeZ.y*eyeZ.x)/(eyeZ.y-eyeZ.x); vS=way.y; vN=z; vA=smoothstep(0.,.05,t)*pow(1.-t,1.3)*smoothstep(12.,55.,length(eyeL-c)); }`;
const TRAIL_F = `precision highp float; uniform float power,sun; varying float vS,vA,vN; float h(float x){ return fract(sin(x*127.1)*43758.5); } float n(float x){ float i=floor(x),f=fract(x); f=f*f*(3.-2.*f); return mix(h(i),h(i+1.),f); } void main(){ float r=1.-vS*vS; float a=r*r*vA*power*(.62+.2*n(vN*.09)+.18*n(vN*.31)); vec3 c=mix(vec3(1.,.72,.55),vec3(1.),smoothstep(0.,.3,sun)); gl_FragColor=vec4(c*a*.8,a*.8); }`;
export class Contrail {
  constructor(plane) {
    this.group = new T.Group(); this.plane = plane; const e = plane.m.engines, n = 40, way = [], idx = []; for (let i = 0; i <= n; i++) for (const y of [-1, 1]) way.push(i / n, y); for (let i = 0; i < n; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2); const g = (this.g = new T.BufferGeometry()); g.setAttribute("way", new T.Float32BufferAttribute(way, 2)); g.setAttribute("position", new T.Float32BufferAttribute(new Float32Array(way.length * 1.5), 3)); g.setIndex(idx);
    this.all = [1, -1].map((side) => { const m = new T.Mesh(g, new T.ShaderMaterial({ vertexShader: TRAIL_V, fragmentShader: TRAIL_F, uniforms: { eyeL: plane.u.eyeL, eyeZ: plane.eyeZ, side: { value: side }, ex: { value: e[0][0] }, ey: { value: e[0][1] }, ez: { value: e[0][2] + 4 }, reach: { value: plane.length * 9 }, bend: { value: 0 }, power: { value: 0 }, sun: { value: 1 } }, transparent: true, depthWrite: false, side: T.DoubleSide, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor })); m.frustumCulled = false; m.renderOrder = 62; this.group.add(m); return m; });
  }
  frame({ power, sun }) { const p = this.plane.group; this.group.visible = power > 0.01; this.group.position.copy(p.position); this.group.quaternion.copy(p.quaternion); this.group.scale.copy(p.scale); for (const m of this.all) { m.material.uniforms.power.value = power * 0.8; m.material.uniforms.sun.value = sun; } }
  dispose() { this.g.dispose(); for (const m of this.all) m.material.dispose(); }
}
