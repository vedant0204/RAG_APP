// Small helpers for places on a ball of radius 1, and for where the sun is right now.
export const RAD = Math.PI / 180;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const mix = (a, b, t) => a + (b - a) * t;
export const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const wrap = (lon) => ((((lon + 180) % 360) + 360) % 360) - 180;
export function vec(lat, lon, r = 1) { const c = Math.cos(lat * RAD) * r; return [c * Math.cos(lon * RAD), Math.sin(lat * RAD) * r, -c * Math.sin(lon * RAD)]; }
export function place([x, y, z]) { const r = Math.hypot(x, y, z); return [Math.asin(y / r) / RAD, Math.atan2(-z, x) / RAD]; }
export function km(a, b) { const h = Math.sin(((b[0] - a[0]) * RAD) / 2) ** 2 + Math.cos(a[0] * RAD) * Math.cos(b[0] * RAD) * Math.sin(((b[1] - a[1]) * RAD) / 2) ** 2; return 12742 * Math.asin(Math.min(1, Math.sqrt(h))); }
/** A point part of the way along the shortest line over the ball. */
export function between(a, b, t) {
  const p = vec(a[0], a[1]), q = vec(b[0], b[1]), d = Math.acos(clamp(p[0] * q[0] + p[1] * q[1] + p[2] * q[2], -1, 1)); if (d < 1e-6) return b;
  const s = Math.sin(d), u = Math.sin((1 - t) * d) / s, v = Math.sin(t * d) / s; return place([p[0] * u + q[0] * v, p[1] * u + q[1] * v, p[2] * u + q[2] * v]);
}
const days = (t) => t / 864e5 - 10957.5; // since noon, 1 January 2000
/** Degrees the Earth has turned against the stars. */
export const turn = (t) => (280.46061837 + 360.98564736629 * days(t)) % 360;
/** The place where the sun is straight overhead. */
export function sunAt(t) {
  const d = days(t), g = (357.529 + 0.98560028 * d) * RAD, l = (280.459 + 0.98564736 * d + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * RAD, e = (23.439 - 3.6e-7 * d) * RAD;
  return [Math.asin(Math.sin(e) * Math.sin(l)) / RAD, wrap(Math.atan2(Math.cos(e) * Math.sin(l), Math.cos(l)) / RAD - turn(t))];
}
/** How high the sun stands at a place, in degrees; below zero is night. */
export function sunHeight(t, lat, lon) { const s = sunAt(t); return 90 - (km(s, [lat, lon]) / 6371) / RAD; }
