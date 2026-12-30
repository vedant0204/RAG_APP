// Silhouettes seen from above, nose up, each in a box of 24 x 24 with its middle at 12,12. Fill rule: nonzero.
// Most things are the same left and right, so only the right half is written down, from the nose to the tail.
const r2 = (x) => Math.round(x * 100) / 100;
/** Takes the right half "M x y L x y C x y x y x y ..." (first and last point on x = 12) and closes it with its mirror image. */
function half(d) {
  const segs = [...d.matchAll(/([MLCQ])([^MLCQ]*)/g)].map(([, k, n]) => [k, n.trim().split(/[\s,]+/).map(Number)]), out = [], back = []; let at = null;
  for (const [k, n] of segs) { out.push(k + n.map(r2).join(" ")); if (k !== "M") { const pts = []; for (let i = 0; i < n.length - 2; i += 2) pts.unshift(r2(24 - n[i]), n[i + 1]); back.unshift(k + [...pts, r2(24 - at[0]), at[1]].join(" ")); } at = n.slice(-2); }
  return out.join("") + back.join("") + "Z";
}
/** The same small part on both sides. */
const twin = (d) => { const p = [...d.matchAll(/([MLCQZ])([^MLCQZ]*)/g)]; return d + p.map(([, k, n]) => k + (n.trim() ? n.trim().split(/[\s,]+/).map((v, i) => (i % 2 ? +v : r2(24 - v))).join(" ") : "")).join(""); };
const box = (x, y, w, h) => `M${r2(x)} ${r2(y)}L${r2(x + w)} ${r2(y)}L${r2(x + w)} ${r2(y + h)}L${r2(x)} ${r2(y + h)}Z`; // solid
const cut = (x, y, w, h) => `M${r2(x)} ${r2(y)}L${r2(x)} ${r2(y + h)}L${r2(x + w)} ${r2(y + h)}L${r2(x + w)} ${r2(y)}Z`; // a hole: goes round the other way
const disc = (x, y, r) => `M${r2(x)} ${r2(y - r)}A${r} ${r} 0 0 1 ${r2(x)} ${r2(y + r)}A${r} ${r} 0 0 1 ${r2(x)} ${r2(y - r)}Z`;
const hole = (x, y, r) => `M${r2(x)} ${r2(y - r)}A${r} ${r} 0 0 0 ${r2(x)} ${r2(y + r)}A${r} ${r} 0 0 0 ${r2(x)} ${r2(y - r)}Z`;
/** A thin bar from one point to another, for rotor blades. */
const bar = (x0, y0, x1, y1, w) => { const L = Math.hypot(x1 - x0, y1 - y0), a = ((y0 - y1) / L) * (w / 2), b = ((x1 - x0) / L) * (w / 2); return "M" + [[x0 - a, y0 - b], [x1 - a, y1 - b], [x1 + a, y1 + b], [x0 + a, y0 + b]].map((p) => p.map(r2).join(" ")).join("L") + "Z"; };

export const SHAPES = {
  airliner: half("M12 .6C12.95 .9 13.45 2.5 13.45 4.2L13.45 8.55L15.8 10.15L15.8 9.1C15.8 8.35 17.45 8.35 17.45 9.1L17.45 11.25L23.3 15.2C23.6 15.45 23.7 16 23.6 16.6L16.6 14.55L13.45 14.3L13.1 18.9L16.7 21.25L16.7 22.5L12.75 21.75L12 23.5"),
  jet: half("M12 .5C12.7 2 13.1 4 13.2 6.2L14.2 9.6L21 15.7L21 17.5L14.7 17.1L14.7 18.5L17.9 21L17.9 22.6L14 22.2L13.6 23.3L12.35 23.3L12 22.4"),
  bomber: half("M12 3.2C13 3.2 13.35 4.2 13.35 5.4L13.35 8.1L15.2 8.35L15.2 6.7C15.2 6 16.6 6 16.6 6.7L16.6 8.55L19 8.9L19 7.5C19 6.8 20.4 6.8 20.4 7.5L20.4 9.1L23.2 9.5C23.8 9.7 23.8 10.7 23.2 10.8L13.35 12.1L12.75 17.6L16.9 18.2C17.4 18.4 17.4 19.4 16.9 19.5L12.6 19.7L12 21"),
  prop: half("M12 3.1C12.4 3.1 12.6 3.6 12.6 4.1L15.4 4.1L15.4 4.9L13.05 4.9L13.6 7.7L22.4 8.1C23.5 8.2 23.5 11.3 22.4 11.4L13.6 11.7L12.75 18L16.2 18.5C16.9 18.7 16.9 20.5 16.2 20.6L12.6 20.7L12 21.8"),
  helicopter: half("M12 4.6C14 4.6 14.9 6.8 14.9 9.2C14.9 12 13.7 13.8 12.75 14.6L12.6 20L14.9 20L14.9 21.6L12.6 21.6L12 22.8") + bar(4.2, 1.6, 19.8, 17.2, 1.3) + bar(19.8, 1.6, 4.2, 17.2, 1.3),
  drone: half("M12 2.4C13.4 2.4 13.8 3.8 13.6 5.4L13.1 9.2L22.9 10.1C23.8 10.3 23.8 11.6 22.9 11.7L13.1 12.6L12.9 17.2L17 20.3L16.3 21.6L12.7 19.6L12.5 21.2L12 21.2"),
  quad: half("M12 8.6L13.4 8.6L16 6.1L17.6 7.7L15.2 10.4L15.2 13.6L17.6 16.3L16 17.9L13.4 15.4L12 15.4") + [[5, 5], [19, 5], [5, 19], [19, 19]].map(([x, y]) => disc(x, y, 4.2) + hole(x, y, 2.9)).join("") + twin("M17.9 5L19 3.9L20.1 5L19 6.1Z") + twin("M17.9 19L19 17.9L20.1 19L19 20.1Z"),
  rocket: half("M12 .5C14.3 2.7 15 5.6 15 8.8L15 14.6L18.4 18.2L18.4 21.6L14.7 19.8L14 19.8L14.9 22.6L12 22.6") + hole(12, 8.4, 1.5),
  missile: half("M12 .4C12.8 1.6 13.2 3 13.2 4.6L13.2 11.4L15.6 13.4L15.6 14.7L13.2 14.4L13.2 18.9L16.6 21.6L16.6 23L13 22.3L12.8 23.6L12 23.6"),
  container: half("M12 .5C13.9 2.1 15.4 4.3 15.4 6.8L15.4 22.4C15.4 23 15 23.5 14.4 23.5L12 23.5") + [6.4, 9.2, 12, 14.8].map((y) => cut(9.4, y, 5.2, 0.75)).join("") + cut(9.4, 17.6, 5.2, 1) + cut(9.4, 20.4, 5.2, 0.9),
  tanker: half("M12 .7C14.6 1.2 15.8 3.4 15.8 6L15.8 21.6C15.8 22.8 15 23.4 14 23.4L12 23.4") + cut(12.5, 4.6, 0.75, 6) + cut(10.75, 4.6, 0.75, 6) + cut(12.5, 12.4, 0.75, 5) + cut(10.75, 12.4, 0.75, 5) + cut(9.2, 18.4, 5.6, 0.9),
  bulker: half("M12 .5C14.2 1.6 15.6 3.8 15.6 6.4L15.6 22.2C15.6 23 15 23.5 14.2 23.5L12 23.5") + [5.4, 8.6, 11.8, 15].map((y) => cut(10, y, 4, 2.1)).join("") + cut(9.2, 18.7, 5.6, 0.8),
  warship: half("M12 .4C13.2 3.2 14.5 6.6 14.6 10L14.6 18C14.6 20.4 14.3 22.2 13.9 23.6L12 23.6") + hole(12, 6.6, 1) + cut(10.6, 9.6, 2.8, 0.8) + cut(10.9, 12.8, 2.2, 1.4) + cut(10.6, 16.6, 2.8, 0.75) + hole(12, 20.3, 1.15),
  carrier: "M10.2 .6L14 .6L14.7 5.2L17.4 7.6L17.4 16.8L15.8 18.6L15.8 23.3L8.6 23.3L8.6 20L6.2 17.4L6.2 8.4L9.3 5.4Z" + "M14.9 9.4L14.9 13.4L16.3 13.4L16.3 9.4Z" + "M8.1 7.7L12.6 21.6L13.4 21.6L8.9 7.7Z" + "M11.6 2.4L11.6 6.4L12.4 6.4L12.4 2.4Z",
  sail: half("M12 .4C13.2 1.8 14.1 3.2 14.6 4.7C16.6 5 18.3 5.6 19.6 6.6L19.2 8.2C17.9 7.7 16.6 7.4 15.2 7.3L15.4 9.6C17.8 9.9 19.8 10.6 21.4 11.8L20.9 13.6C19.2 12.9 17.5 12.5 15.5 12.4L15.4 14.9C17.2 15.1 18.7 15.6 19.9 16.5L19.5 18.1C18 17.5 16.7 17.3 15 17.2C14.7 19.4 14.3 21.6 13.8 23.4L12 23.4") + [[7.3, 0.9], [12.4, 0.9], [17.2, 0.9]].map(([y, h]) => `M9.6 ${y + 0.15}L9.8 ${r2(y + h + 0.1)}C11 ${r2(y + h - 0.1)} 13 ${r2(y + h - 0.1)} 14.2 ${r2(y + h + 0.1)}L14.4 ${y + 0.15}C13 ${y - 0.05} 11 ${y - 0.05} 9.6 ${y + 0.15}Z`).join(""),
  boat: half("M12 2C15 5.2 16.4 8.8 16.4 13L16 21.4C15.9 22 15.6 22.3 15 22.3L12 22.3") + "M12 7.4C10.6 9 9.8 11 9.7 13L10 19.6L14 19.6L14.3 13C14.2 11 13.4 9 12 7.4Z" + box(9.8, 13.6, 4.4, 1.5),
  submarine: half("M12 .7C13.8 .8 14.5 2.6 14.5 4.8L14.5 14.4C14.5 17.2 13.7 19.2 12.9 20.4L16.2 20.6L16.2 22L12.6 22L12.6 22.6L13.9 22.6L13.9 23.4L12 23.4") + "M12 6.6C11.2 7.4 10.9 8.4 10.9 9.4L11.3 11.8L12.7 11.8L13.1 9.4C13.1 8.4 12.8 7.4 12 6.6Z",
  train: half("M12 .5C14.4 .6 15.3 2.4 15.3 4.6L15.3 8.1L12 8.1") + "M10.4 3.6L10.2 5L13.8 5L13.6 3.6C13 3.1 11 3.1 10.4 3.6Z" + [8.9, 16.5].map((y) => box(8.7, y, 6.6, 6.9)).join("") + box(11.4, 7.9, 1.2, 1.2) + box(11.4, 15.6, 1.2, 1.1),
  army: half("M12 1.6L21.6 21.4L12 16.6"),
  foot: "M15.8 1.2C17.6 1.2 18.6 3.2 18.4 5.6C18.2 7.4 17.7 8.6 17.6 9.8L14.4 9.4C14.2 8.2 13.4 7 13.4 5C13.4 2.8 14.3 1.2 15.8 1.2ZM14.4 10.9L17.5 11.3C17.6 13 17 14.2 15.8 14.1C14.6 14 14.2 12.6 14.4 10.9Z" + "M8.2 9.8C9.7 9.8 10.6 11.4 10.6 13.6C10.6 15.6 9.8 16.8 9.6 18L6.4 18.4C6.3 17.2 5.8 16 5.6 14.2C5.4 11.8 6.4 9.8 8.2 9.8ZM9.6 19.5C9.8 21.2 9.4 22.6 8.2 22.7C7 22.8 6.4 21.6 6.5 19.9Z",
  horse: half("M12 1.6C17.8 1.6 20.8 6 20.6 11.4C20.4 15.8 18.6 19.4 17 22.2L13.9 21.2C15.4 18 16.5 14.8 16.6 11.4C16.7 7.8 15 5.6 12 5.6") + [[17.4, 7.2], [18.1, 11.4], [17, 15.8]].map(([x, y]) => hole(x, y, 0.62) + hole(24 - x, y, 0.62)).join(""),
  city: "M2.4 21.6L2.4 12.6L7.4 12.6L7.4 21.6L8.8 21.6L8.8 5.4L12 2.4L15.2 5.4L15.2 21.6L16.6 21.6L16.6 9.4L21.6 9.4L21.6 21.6L22.6 21.6L22.6 22.8L1.4 22.8L1.4 21.6Z" + cut(11.4, 7.4, 1.2, 2) + cut(11.4, 11.4, 1.2, 2) + cut(11.4, 15.4, 1.2, 2) + cut(18.5, 12.2, 1.2, 2) + cut(18.5, 16.2, 1.2, 2) + cut(4.3, 15.2, 1.2, 2),
  pin: "M12 23.4C8.4 18.6 4.6 14.2 4.6 8.8A7.4 7.4 0 0 1 19.4 8.8C19.4 14.2 15.6 18.6 12 23.4Z" + hole(12, 8.8, 2.9),
};

const made = new Map();
const pathOf = (name) => { let p = made.get(name); if (!p) made.set(name, (p = new Path2D(SHAPES[name] || SHAPES.pin))); return p; };
/**
 * Draws one shape with its middle at x, y. size = side of its box in dots, angle = degrees clockwise from straight up.
 * ink = fill colour, edge = colour of a thin outline that lifts it off a bright ground, glow = colour of a soft light around it.
 */
export function draw(ctx, name, x, y, size, angle = 0, { ink = "#fff", edge, glow } = {}) {
  const p = pathOf(name), k = size / 24; ctx.save(); ctx.translate(x, y); if (angle) ctx.rotate((angle * Math.PI) / 180); ctx.scale(k, k); ctx.translate(-12, -12); ctx.lineJoin = "round";
  if (glow) { const a = ctx.globalAlpha; ctx.strokeStyle = glow; for (let w = 11; w > 1; w -= 1.6) { ctx.globalAlpha = a * 0.055; ctx.lineWidth = w; ctx.stroke(p); } ctx.globalAlpha = a; }
  if (edge) { ctx.strokeStyle = edge; ctx.lineWidth = Math.min(3, 2.2 / k); ctx.stroke(p); } // about one dot on each side, whatever the size
  ctx.fillStyle = ink; ctx.fill(p); ctx.restore();
}
/**
 * All shapes on one sheet for WebGL: white on clear, so a shader can multiply it with a colour. at[name] = [u, v, w, h]:
 * u, v = lower left corner, as a three.js CanvasTexture counts (flipY on, the default); the nose points to +v. Each cell has an empty rim, so mipmaps do not mix.
 * With { edge: 1.5 } (in dots of the sheet) every shape also gets a black outline, which stays black when multiplied.
 */
export function atlas(names = Object.keys(SHAPES), size = 64, { edge = 0 } = {}) {
  const n = Math.ceil(Math.sqrt(names.length)), rows = Math.ceil(names.length / n), cell = Math.ceil(size * 1.125), canvas = document.createElement("canvas"); canvas.width = n * cell; canvas.height = rows * cell;
  const c = canvas.getContext("2d"), at = {}, k = size / 24; c.lineJoin = "round";
  names.forEach((name, i) => { const q = i % n, r = Math.floor(i / n), p = pathOf(name); c.save(); c.translate(q * cell + (cell - size) / 2, r * cell + (cell - size) / 2); c.scale(k, k); if (edge) { c.strokeStyle = "#000"; c.lineWidth = (2 * edge) / k; c.stroke(p); } c.fillStyle = "#fff"; c.fill(p); c.restore(); at[name] = [q / n, 1 - (r + 1) / rows, 1 / n, 1 / rows]; });
  return { canvas, at };
}
