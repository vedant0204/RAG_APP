// Planes and ships as shapes that lie on the globe and point where they go.
// Planes: real flights seen at one moment (data/air/sky.json), moved on along their routes. Ships: the globe's own fleet (G.ships) and real ships of the Baltic Sea.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth, vec, place, km } from "./geo.js";
import { atlas } from "./shapes.js";

const url = (f) => new URL(`../${f}`, import.meta.url).href, R_KM = 6371, PAUSE = 2700; // seconds on the ground before a flight starts again
const CELLS = ["airliner", "prop", "container", "tanker", "bulker", "boat"], WARM = [1, 0.95, 0.84], PALE = [0.7, 0.89, 1];
const CARGO = { "Cooking gas (LPG)": "tanker", "Crude oil": "tanker", "Petrol and diesel": "tanker", "Natural gas (LNG)": "tanker", "Cooking oil": "tanker", Coal: "bulker", Fertiliser: "bulker", Wheat: "bulker", Rice: "bulker", Maize: "bulker", Soybeans: "bulker", "Iron ore": "bulker", Copper: "bulker", Steel: "bulker" }; // the rest sails in boxes
const KIND = { container: "Container ship", tanker: "Tanker", bulker: "Bulk carrier", boat: "Passenger ship" };

// One instance = one body and the trail behind it: position.x across, y along, z = 1 body, 0 trail.
// The shader is put together from parts, because planes know both ends of the way and the fleet only knows its place and direction.
const HEAD = `attribute vec4 look; uniform float t,view,base,room,alpha,chosen,lift,real; uniform vec4 cells[6]; uniform vec3 eye,ink; varying vec2 vUv; varying vec3 vC; varying float vA,vBody,vAlong,vSide;`;
const WAY = `attribute vec3 p0,p1; attribute vec4 when; vec3 P,D; vec4 tone; float on(){ float s=min(t-when.x,when.z), f=s/when.y; if(f<0.||f>1.) return 0.; float w=acos(clamp(dot(p0,p1),-1.,1.)), q=max(sin(w),1e-6), a=(1.-f)*w, b=f*w; if(w<3e-4){ P=normalize(mix(p0,p1,f)); D=p1-p0; } else { P=normalize((sin(a)*p0+sin(b)*p1)/q); D=cos(b)*p1-cos(a)*p0; } tone=vec4(ink,step(when.y,1e7)); return mix(1.,smoothstep(0.,.012,f)*(1.-smoothstep(.988,1.,f)),when.w); }`;
const FREE = `attribute vec3 at,dir; attribute vec4 tint; vec3 P,D; vec4 tone; float on(){ P=normalize(at); D=dir; float hot=step(tint.g,.5); tone=vec4(mix(tint.b>.9?ink:tint.rgb,vec3(1.,.30,.20),hot),tint.a); if(dot(D,D)<.5) return 0.; return hot>.5?1.:smoothstep(.04,.30,tint.a); }`;
const TAIL = `void main(){
  gl_Position=vec4(2.,2.,2.,1.); vA=0.; float a=on(); if(a<=0.) return; vec3 U=P; D=normalize(D-U*dot(U,D)); vec3 c=U*lift; float d=length(eye-c), face=dot(U,(eye-c)/d); a*=smoothstep(.03,.24,face); if(a<=0.) return;
  float me=step(abs(look.w-chosen),.5), other=step(-.5,chosen)*(1.-me), hot=step(tone.g,.35); float gap=look.y*view/d; a*=mix(smoothstep(room*.97,room*1.03,gap),1.,max(me,hot*smoothstep(room*.2,room*.4,gap))); a*=mix(1.,.34,other)*alpha; if(a<.004) return;
  float px=base*look.x*mix(1.,1.7,me); float size=max(px*d/view,real*look.x); vec3 R=cross(D,U); vC=mix(tone.rgb,vec3(1.),me*.6); vBody=position.z; vec2 q=position.xy;
  if(position.z>.5){ vUv=cells[int(look.z+.5)].xy+(q*.5+.5)*cells[int(look.z+.5)].zw; c+=(R*q.x+D*q.y)*size*.5; }
  else { a*=tone.a; vAlong=q.y*.5+.5; vSide=q.x; c+=R*q.x*size*TW*mix(TE,1.,vAlong)-D*size*(TS+(1.-vAlong)*TL); }
  vA=a; gl_Position=projectionMatrix*viewMatrix*vec4(c,1.); }`;
const FRAG = `precision highp float; uniform sampler2D sheet; varying vec2 vUv; varying vec3 vC; varying float vA,vBody,vAlong,vSide;
void main(){ if(vA<.004) discard; if(vBody>.5){ vec4 s=texture2D(sheet,vUv); float a=s.a*vA; if(a<.01) discard; gl_FragColor=vec4(vC*(s.rgb/max(s.a,.01))*a,a); }
  else { float x=abs(vSide); WAKE gl_FragColor=vec4(vC*a,a*.55); } }`;
const PLANE_TRAIL = "float a=vA*.62*vAlong*vAlong*(1.-smoothstep(.35,1.,x));", SHIP_WAKE = "float e=smoothstep(.55,.92,x)*(1.-smoothstep(.92,1.,x)); float a=vA*vAlong*(.34*e+.20*(1.-smoothstep(.0,.8,x)));";
const LINE_V = `attribute vec3 a,b; attribute vec2 part; uniform vec2 size; uniform float wide,lift; uniform vec3 eye; varying float vS,vF,vE; void main(){ vec3 A=a*lift,B=b*lift; vec4 p=projectionMatrix*viewMatrix*vec4(A,1.), q=projectionMatrix*viewMatrix*vec4(B,1.); vec2 d=(q.xy/q.w-p.xy/p.w)*size; float l=max(length(d),1e-4); d/=l; vec4 e=position.x<.5?p:q; vec3 P=position.x<.5?A:B; vE=smoothstep(.0,.16,dot(normalize(P),normalize(eye-P))); if(p.w<0.||q.w<0.){gl_Position=vec4(2.,2.,2.,1.);return;} e.xy+=(vec2(-d.y,d.x)*position.y*wide+d*(position.x*2.-1.)*.4)/size*e.w; vS=position.y; vF=position.x<.5?part.x:part.y; gl_Position=e; }`;
const LINE_F = `precision highp float; uniform float done,power,dash; varying float vS,vF,vE; void main(){ float s=1.-abs(vS), core=smoothstep(.45,.75,s), glow=s*s*.35; float ahead=step(done,vF); float d=mix(1.,smoothstep(.28,.36,abs(fract(vF*dash)-.5)*1.4),ahead); float a=(core*mix(.95,.55,ahead)*d+glow*mix(1.,.5,ahead))*vE*power; gl_FragColor=vec4(vec3(1.,.90,.70)*a,a*.7); }`;
const RING_F = `precision highp float; uniform float power; varying vec2 vQ; varying float vE; void main(){ float r=length(vQ), w=fwidth(r)*1.2; float a=smoothstep(w,0.,abs(r-.72)-.07)+smoothstep(w,0.,r-.30); gl_FragColor=vec4(vec3(1.,.93,.78)*a,a)*vE*power; }`;
const RING_V = `uniform vec3 at,eye; uniform float px,view,lift; varying vec2 vQ; varying float vE; void main(){ vec3 U=at, E=normalize(abs(U.y)<.99?cross(vec3(0.,1.,0.),U):vec3(1.,0.,0.)), N=cross(U,E), c=U*lift; float d=length(eye-c); vE=smoothstep(.0,.16,dot(U,(eye-c)/d)); vQ=position.xy; gl_Position=projectionMatrix*viewMatrix*vec4(c+(E*vQ.x+N*vQ.y)*px*d/view,1.); }`;

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], angle = (a, b) => 2 * Math.asin(Math.min(1, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 2));
/** The place at part f of the shortest way, and the direction there. */
function along(a, b, f) { const w = angle(a, b), s = Math.sin(w); if (w < 1e-7) return { p: a, d: [0, 0, 0] }; const u = Math.sin((1 - f) * w) / s, v = Math.sin(f * w) / s, x = -Math.cos((1 - f) * w), y = Math.cos(f * w); return { p: a.map((q, i) => q * u + b[i] * v), d: a.map((q, i) => q * x + b[i] * y) }; }
const quad = () => { const g = new T.InstancedBufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1], 3)); g.setIndex([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]); return g; };
const inst = (a, n) => new T.InstancedBufferAttribute(a, n);
const nice = (n) => Math.round(n).toLocaleString("en-GB"), sentence = (ms) => { const d = new Date(ms), p = (x) => String(x).padStart(2, "0"); return { day: d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }), clock: `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}` }; };

export class Traffic {
  constructor(G) {
    this.G = G; this.shown = { planes: true, ships: true }; this.level = { planes: 0, ships: 0 }; this.strength = 1; this.live = false; this.pace = null; // pace: how many seconds pass in one second; null = chosen by height, 1 = real time
    this.source = "data/air/sky.json"; // later: a file on our own site that a scheduled job writes again and again (same format); then call refresh("planes")
    this.time = 0; this.from = 0; this.chosen = null; this.planes = null; this.baltic = null; this.tick = 0;
  }
  async load() {
    const s = atlas(CELLS, 128, { edge: 7 }), tex = new T.CanvasTexture(s.canvas); tex.colorSpace = T.NoColorSpace; tex.anisotropy = 4; tex.generateMipmaps = true; tex.minFilter = T.LinearMipmapLinearFilter; tex.premultiplyAlpha = false; this.sheet = tex; this.cells = CELLS.map((n) => new T.Vector4(...s.at[n]));
    const [sky, sea] = await Promise.all([fetch(url(this.source)).then((r) => (r.ok ? r.json() : null)).catch(() => null), fetch(url("data/air/baltic.json")).then((r) => (r.ok ? r.json() : null)).catch(() => null)]);
    if (sky) this.#sky(sky); if (sea) this.#baltic(sea); return this;
  }
  #mat(way, { ink, trail, tail: [w, e, s, l] }) {
    const n = (x) => x.toFixed(3); return new T.ShaderMaterial({ vertexShader: HEAD + way + TAIL.replace("TW", n(w)).replace("TE", n(e)).replace("TS", n(s)).replace("TL", n(l)), fragmentShader: FRAG.replace("WAKE", trail), transparent: true, depthWrite: false, depthTest: false, premultipliedAlpha: true, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor, side: T.DoubleSide,
      uniforms: { t: { value: 0 }, view: { value: 1 }, base: { value: 15 }, room: { value: 22 }, alpha: { value: 0 }, chosen: { value: -9 }, lift: { value: 1.002 }, real: { value: 0 }, cells: { value: this.cells }, eye: { value: new T.Vector3() }, ink: { value: new T.Color(...ink) }, sheet: { value: this.sheet } } });
  }
  #mesh(g, m, order) { const x = new T.Mesh(g, m); x.frustumCulled = false; x.renderOrder = order; this.G.scene.add(x); return x; }
  // ---- planes ----
  #sky(d) {
    const p = d.planes, n = p.lat.length, A = new Float32Array(n * 3), B = new Float32Array(n * 3), when = new Float32Array(n * 4), look = new Float32Array(n * 4); this.sky = d; this.time = 0; this.from = d.time;
    const port = d.ports.map((x) => vec(x[4], x[5])), at = p.lat.map((x, i) => vec(x, p.lon[i])); this.leg = { a: p.a.map((i) => port[i]), b: p.b.map((i) => port[i]), at, left: new Float64Array(n), all: new Float64Array(n) };
    for (let i = 0; i < n; i++) { const v = Math.max(380, p.kmh[i]), cruise = Math.max(v, 780) * 0.94; this.leg.left[i] = ((angle(at[i], this.leg.b[i]) * R_KM) / (p.m[i] > 7000 ? Math.max(v, 600) : cruise * 0.8)) * 3600 + 120; this.leg.all[i] = ((angle(this.leg.a[i], this.leg.b[i]) * R_KM) / cruise) * 3600 + 900; const big = d.types[p.type[i]][2]; look.set([big === 2 ? 1.16 : big === 1 ? 1 : 0.86, p.gap[i] / R_KM, big ? 0 : 1, i], 4 * i); }
    const g = quad(); g.setAttribute("p0", inst(A, 3)); g.setAttribute("p1", inst(B, 3)); g.setAttribute("when", inst(when, 4)); g.setAttribute("look", inst(look, 4)); g.instanceCount = n; if (this.planes) { this.G.scene.remove(this.planes); this.planes.geometry.dispose(); }
    this.planes = this.#mesh(g, this.planes?.material || this.#mat(WAY, { ink: WARM, trail: PLANE_TRAIL, tail: [0.075, 0.25, 0.3, 2.6] }), 9); this.#legs();
  }
  /** Which flight each plane is on now: the rest of the real one first, then the same flight again from its start. */
  #legs() {
    const { p0, p1, when } = this.planes.geometry.attributes, L = this.leg, t = this.time, n = L.at.length; this.base = t;
    for (let i = 0; i < n; i++) {
      let a = L.at[i], start = 0, long = L.left[i]; if (t > long) { const round = L.all[i] + PAUSE, s = t - long - PAUSE; a = L.a[i]; long = L.all[i]; start = L.left[i] + PAUSE + Math.max(0, Math.floor(s / round)) * round; }
      const b = L.b[i], k = 3 * i; p0.array[k] = a[0]; p0.array[k + 1] = a[1]; p0.array[k + 2] = a[2]; p1.array[k] = b[0]; p1.array[k + 1] = b[1]; p1.array[k + 2] = b[2]; const w = 4 * i; when.array[w] = start - t; when.array[w + 1] = long; when.array[w + 2] = 1e9; when.array[w + 3] = start ? 1 : 0; // only a flight that starts again fades in
    }
    p0.needsUpdate = p1.needsUpdate = when.needsUpdate = true;
  }
  /** Place and direction of plane i now, or null while it is on the ground. */
  #plane(i) { const g = this.planes.geometry.attributes, k = 3 * i, f = (this.time - this.base - g.when.array[4 * i]) / g.when.array[4 * i + 1]; if (f < 0 || f > 1) return null; const a = g.p0.array, b = g.p1.array; return { ...along([a[k], a[k + 1], a[k + 2]], [b[k], b[k + 1], b[k + 2]], f), f, first: this.time <= this.leg.left[i] }; }
  // ---- ships ----
  /** The globe's fleet: its places and colours are used as they are, direction and shape are added here. */
  #fleet() {
    const G = this.G, n = G.ships.length; this.src = G.pos; if (this.fleet) { G.scene.remove(this.fleet); this.fleet.geometry.dispose(); this.fleet = null; } if (!n) return; const g = quad(), look = new Float32Array(n * 4), P = G.pos.array;
    const rank = G.ships.map((h, i) => [h.size + Math.random() * 1.2, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]), gap = new Float32Array(n); // big ones first; each next one is shown when it has room
    for (let r = 0; r < n; r++) { const i = rank[r]; let best = 4; for (let q = 0; q < r; q++) { const j = rank[q], x = P[3 * i] - P[3 * j], y = P[3 * i + 1] - P[3 * j + 1], z = P[3 * i + 2] - P[3 * j + 2], d = x * x + y * y + z * z; if (d < best) best = d; } gap[i] = r < 3 ? 2 : Math.sqrt(best); }
    G.ships.forEach((h, i) => { h.shape ??= CARGO[h.s.good] || "container"; look.set([0.86 + 0.09 * clamp(h.size - 2, 0, 2.3), gap[i], CELLS.indexOf(h.shape), i], 4 * i); });
    g.setAttribute("at", inst(P, 3)); g.setAttribute("tint", inst(G.tint.array, 4)); g.setAttribute("dir", inst(new Float32Array(n * 3), 3)); g.setAttribute("look", inst(look, 4)); g.instanceCount = n; this.fleetMat ||= this.#mat(FREE, { ink: PALE, trail: SHIP_WAKE, tail: [0.2, 1.7, 0.36, 1.5] }); this.fleet = this.#mesh(g, this.fleetMat, 8);
  }
  #steer() {
    const D = this.fleet.geometry.attributes.dir, a = D.array, S = this.G.ships; for (let n = 0; n < S.length; n++) { const h = S[n], x = h.on.xyz, i = 3 * h.i, back = h.state === 5 ? -1 : 1; let u = x[i + 3] - x[i], v = x[i + 4] - x[i + 1], w = x[i + 5] - x[i + 2]; const l = back / (Math.hypot(u, v, w) || 1), k = h.turned ? 0.12 : 1; u *= l; v *= l; w *= l; h.turned = 1; a[3 * n] += (u - a[3 * n]) * k; a[3 * n + 1] += (v - a[3 * n + 1]) * k; a[3 * n + 2] += (w - a[3 * n + 2]) * k; const m = 1 / (Math.hypot(a[3 * n], a[3 * n + 1], a[3 * n + 2]) || 1); a[3 * n] *= m; a[3 * n + 1] *= m; a[3 * n + 2] *= m; } // turns softly at a bend
    D.needsUpdate = true; const g = this.fleet.geometry.attributes; g.at.needsUpdate = g.tint.needsUpdate = true;
  }
  /** Real ships: [mmsi, lat, lon, knots, course, type 0..3, name, going to]. They sail on by their course for 20 minutes at most, then they stop. */
  #baltic(d) {
    const s = d.ships, n = s.length, A = new Float32Array(n * 3), B = new Float32Array(n * 3), when = new Float32Array(n * 4), look = new Float32Array(n * 4); this.sea = d; this.seaTime = 0; const P = s.map((x) => vec(x[1], x[2])), order = s.map((x, i) => [(x[3] > 1 ? 5 : 0) + ((i * 7919) % 97) / 97, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]), gap = new Float32Array(n);
    order.forEach((i, r) => { let best = 0.02; for (let q = 0; q < r; q++) { const j = order[q], w = Math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1], P[i][2] - P[j][2]); if (w < best) best = w; } gap[i] = best; });
    s.forEach((x, i) => { const p = P[i], a = x[4] * RAD, la = x[1] * RAD, lo = x[2] * RAD, N = [-Math.sin(la) * Math.cos(lo), Math.cos(la), Math.sin(la) * Math.sin(lo)], E = [-Math.sin(lo), 0, -Math.cos(lo)], w = 20 / R_KM; for (let k = 0; k < 3; k++) { A[3 * i + k] = p[k]; B[3 * i + k] = p[k] * Math.cos(w) + (N[k] * Math.cos(a) + E[k] * Math.sin(a)) * Math.sin(w); } const v = x[3] * 1.852; when.set([-1, v > 0.6 ? (20 / v) * 3600 : 1e8, v > 0.6 ? 1200 : 1e6, 0], 4 * i); look.set([x[5] === 3 ? 0.8 : 0.9, gap[i], [2, 3, 4, 5][x[5]], i], 4 * i); });
    const g = quad(); for (const [k, a, m] of [["p0", A, 3], ["p1", B, 3], ["when", when, 4], ["look", look, 4]]) g.setAttribute(k, inst(a, m)); g.instanceCount = n; if (this.real) { this.G.scene.remove(this.real); this.real.geometry.dispose(); }
    this.real = this.#mesh(g, this.real?.material || this.#mat(WAY, { ink: [0.80, 0.94, 1], trail: SHIP_WAKE, tail: [0.2, 1.7, 0.36, 1.5] }), 8);
  }
  /** Fresh real ships from the Finnish traffic service. Only when the page may load from outside. */
  async refresh(what = "ships") {
    if (what === "planes") { const d = await fetch(url(this.source), { cache: "no-store" }).then((r) => r.json()); if (d.time > this.from) this.#sky(d); return; }
    const get = (f) => fetch(`https://meri.digitraffic.fi/api/ais/v1/${f}`).then((r) => { if (!r.ok) throw r.status; return r.json(); }); const [at, who] = await Promise.all([get("locations"), get("vessels")]); this.#baltic({ time: Date.parse(at.dataUpdatedTime) || Date.now(), live: true, ships: Traffic.vessels(at, who) });
  }
  /** Turns the two answers of the traffic service into short rows. Only cargo, tank and passenger ships; positions older than 30 minutes are left out. */
  static vessels(at, who) {
    const w = new Map(who.map((v) => [v.mmsi, v])), last = Date.parse(at.dataUpdatedTime) || Date.now(), out = [];
    for (const f of at.features) { const p = f.properties, v = w.get(f.mmsi), [lon, lat] = f.geometry.coordinates, k = v ? Math.floor(v.shipType / 10) : 0; if (![6, 7, 8].includes(k) || last - p.timestampExternal > 18e5 || p.sog > 45 || Math.abs(lat) > 85) continue; const course = p.sog > 1 && p.cog < 360 ? p.cog : p.heading < 360 ? p.heading : p.cog % 360; out.push([f.mmsi, +lat.toFixed(4), +lon.toFixed(4), p.sog, Math.round(course), k === 8 ? 1 : k === 6 ? 3 : 2, (v.name || "").trim(), (v.destination || "").trim()]); }
    return out;
  }
  // ---- what others call ----
  show(x) { Object.assign(this.shown, x); }
  fade(x) { this.strength = clamp(x, 0, 1); }
  /** The moment the picture of the sky stands for. */
  get clock() { return this.from + this.time * 1000; }
  get note() {
    const out = []; if (this.sky) { const s = sentence(this.sky.time); out.push(`Real flights seen on ${s.day} at ${s.clock} UTC, moved on along their routes. Not live.`); } if (this.sky && this.time > 60) out.push("Time runs faster here so that you can see them move."); if (this.sky) out.push("Volunteers with radio receivers report the planes. Over oceans, Africa and India few are seen, so many flights are missing there."); out.push("Ships: drawn by us in proportion to real trade, on real sea lanes."); if (this.sea) { const s = sentence(this.sea.time); out.push(`Baltic Sea: real ships, ${s.day}, ${s.clock} UTC${this.sea.live ? "" : ". Not live"}.`); } return out.join(" ");
  }
  frame(now, dt) {
    const G = this.G, alt = G.at.alt, k = this.strength; if (G.pos && G.pos !== this.src) this.#fleet(); if (G.boats) G.boats.visible = false; if (!this.sheet) return;
    const high = smooth(0.0012, 0.004, alt), e = G.still ? 1 : 1 - Math.exp(-6 * dt); for (const w of ["planes", "ships"]) { const to = this.shown[w] ? k * high : 0; this.level[w] = Math.abs(to - this.level[w]) < 0.004 ? to : mix(this.level[w], to, e); }
    const pace = this.pace ?? (G.still ? 1 : clamp(alt * 230, 1, 800)), slow = this.pace ?? (G.still ? 1 : clamp(alt * 22, 1, 75)); this.time += dt * pace; this.seaTime = Math.min(1200, (this.seaTime || 0) + dt * slow);
    const near = 1 - smooth(0.03, 0.9, alt), view = (0.5 * G.h) / Math.tan((G.cam.fov * RAD) / 2), small = G.small ? 0.92 : 1;
    for (const [m, w] of [[this.planes, "planes"], [this.fleet, "ships"], [this.real, "ships"]]) {
      if (!m) continue; m.visible = this.level[w] > 0.004; if (!m.visible) continue; const u = m.material.uniforms, plane = w === "planes"; u.eye.value.copy(G.cam.position); u.view.value = view; u.alpha.value = this.level[w]; u.base.value = (plane ? mix(15.5, 25, near) : mix(21, 31, near)) * small; u.room.value = plane ? mix(25, 36, near) : mix(24, 36, near); u.lift.value = plane ? 1 + mix(0.0018, 0.0035, 1 - near) : 1 + mix(0.0001, 0.0016, 1 - near); u.real.value = (plane ? 0.05 : 0.2) / R_KM;
      u.t.value = plane ? this.time - this.base : this.seaTime; const c = this.chosen; u.chosen.value = c && c.mesh === m ? c.i : c ? 1e6 : -9;
    }
    if (this.planes?.visible && this.time - this.base > 600) this.#legs(); if (this.fleet?.visible) this.#steer(); if (this.path) this.#route(view);
    if (this.live && this.real && G.at.lat > 50 && G.at.lat < 68 && G.at.lon > 5 && G.at.lon < 35 && now - (this.asked || -1e9) > 180000) { this.asked = now; this.refresh("ships").catch(() => {}); }
  }
  /** Every shape near a point of the screen that is shown now. */
  #near(x, y, far) {
    const G = this.G, view = (0.5 * G.h) / Math.tan((G.cam.fov * RAD) / 2), e = G.eye; let best = null, d0 = far; const seen = (p, gap, room) => { const c = [e[0] - p[0], e[1] - p[1], e[2] - p[2]], d = Math.hypot(...c); return (dot(p, c) / d > 0.1 && (gap * view) / d > room); };
    const look = (mesh, i, p, kind) => { const L = mesh.geometry.attributes.look.array, s = G.spot(p); if (!s) return; const d = Math.hypot(s[0] - x, s[1] - y); if (d < d0 && (seen(p, L[4 * i + 1], mesh.material.uniforms.room.value * 0.95) || (this.chosen?.mesh === mesh && this.chosen.i === i))) { d0 = d; best = { mesh, i, kind, p }; } };
    if (this.planes?.visible) for (let i = 0; i < this.leg.at.length; i++) { const q = this.#plane(i); if (q) look(this.planes, i, q.p, "plane"); }
    if (this.fleet?.visible) { const P = this.G.pos.array, C = this.G.tint.array; for (let i = 0; i < this.G.ships.length; i++) if (C[4 * i + 3] > 0.1) { const s = 1 / 1.0022; look(this.fleet, i, [P[3 * i] * s, P[3 * i + 1] * s, P[3 * i + 2] * s], "ship"); } }
    if (this.real?.visible) for (let i = 0; i < this.sea.ships.length; i++) look(this.real, i, this.#ship(i), "ship"); return best;
  }
  #ship(i) { const g = this.real.geometry.attributes, k = 3 * i, w = g.when.array, a = g.p0.array, b = g.p1.array; return along([a[k], a[k + 1], a[k + 2]], [b[k], b[k + 1], b[k + 2]], Math.min(this.seaTime + 1, w[4 * i + 2]) / w[4 * i + 1]).p; }
  #tell(b) {
    const at = place(b.p); if (b.kind === "plane") {
      const d = this.sky, p = d.planes, i = b.i, q = this.#plane(i), port = (n) => { const x = d.ports[n]; return { code: x[0], name: x[1], city: x[2], at: [x[4], x[5]] }; }, from = port(p.a[i]), to = port(p.b[i]), line = d.airlines[p.line[i]][1]; const lines = [`${from.city} (${from.code}) to ${to.city} (${to.code})`, d.types[p.type[i]][1]]; if (q?.first) lines.push(`${nice(Math.round(p.m[i] / 100) * 100)} m high, ${nice(p.kmh[i])} km/h when it was seen`); lines.push(`Call sign ${p.sign[i]}`);
      return { id: `plane:${p.sign[i]}`, kind: "plane", title: line, lines, from, to, at, real: true };
    }
    if (b.mesh === this.real) { const s = this.sea.ships[b.i], t = sentence(this.sea.time); return { id: `ship:${s[0]}`, kind: "ship", title: s[6] || "Ship without a name", lines: [["Cargo ship", "Tanker", "Cargo ship", "Passenger ship"][s[5]], s[3] > 0.5 ? `${nice(s[3] * 1.852)} km/h` : "Not moving", ...(s[7] ? [`Says it goes to ${s[7]}`] : []), `Real ship, seen ${t.clock} UTC`], from: null, to: null, at, real: true }; }
    const h = this.G.ships[b.i], N = this.G.countries, name = (n) => N?.[n]?.short || N?.[n]?.name, a = name(h.s.a), z = name(h.s.b); return { id: `fleet:${b.i}`, kind: "ship", title: KIND[h.shape], lines: [`${h.s.good}${a && z ? `, ${a} to ${z}` : ""}`, h.state === 1 ? "Waits outside the closed strait" : h.state === 4 || h.state === 5 ? "Takes the longer way" : "", "Drawn by us: it stands for real trade on this route"].filter(Boolean), from: a ? { name: a } : null, to: z ? { name: z } : null, at, real: false };
  }
  /** The plane or ship under a point of the screen, or null. */
  hit(x, y) { const b = this.#near(x, y, this.G.small ? 24 : 15); return b && { ...this.#tell(b) }; }
  /** Marks one plane or ship and draws the way of a plane from airport to airport. null clears it. Gives back what hit() gives. */
  pick(id) {
    this.chosen = null; if (this.path) { this.G.scene.remove(this.path.line, ...this.path.rings); this.path.line.geometry.dispose(); this.path = null; } if (!id) return null; const [kind, key] = [id.split(":")[0], id.slice(id.indexOf(":") + 1)]; let b = null;
    if (kind === "plane" && this.sky) { const i = this.sky.planes.sign.indexOf(key); if (i >= 0) { const q = this.#plane(i) || { p: this.leg.a[i] }; b = { mesh: this.planes, i, kind, p: q.p }; } } else if (kind === "ship" && this.sea) { const i = this.sea.ships.findIndex((s) => String(s[0]) === key); if (i >= 0) b = { mesh: this.real, i, kind, p: this.#ship(i) }; } else if (kind === "fleet" && this.G.ships[+key]) { const P = this.G.pos.array, k = 3 * key; b = { mesh: this.fleet, i: +key, kind: "ship", p: [P[k], P[k + 1], P[k + 2]] }; }
    if (!b) return null; this.chosen = b; if (b.kind === "plane") this.#draw(b.i); return this.#tell(b);
  }
  /** What is picked now, with its place at this moment. */
  get picked() { const c = this.chosen; if (!c) return null; if (c.kind === "plane") { const q = this.#plane(c.i); if (q) c.p = q.p; } else if (c.mesh === this.fleet) { const P = this.G.pos.array, k = 3 * c.i; c.p = [P[k], P[k + 1], P[k + 2]]; } return this.#tell(c); }
  #draw(i) {
    const L = this.leg, q = this.#plane(i), a = L.a[i], b = L.b[i], via = q?.first ? L.at[i] : null, P = []; const add = (p, r) => { const n = Math.max(2, Math.ceil(angle(p, r) / 0.03)); for (let k = P.length ? 1 : 0; k <= n; k++) P.push(along(p, r, k / n).p); }; if (via) { add(a, via); add(via, b); } else add(a, b);
    const n = P.length - 1, len = [0]; for (let k = 1; k <= n; k++) len.push(len[k - 1] + angle(P[k - 1], P[k])); const all = len[n] || 1, g = new T.InstancedBufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute("a", inst(new Float32Array(P.slice(0, n).flat()), 3)); g.setAttribute("b", inst(new Float32Array(P.slice(1).flat()), 3)); g.setAttribute("part", inst(new Float32Array(Array.from({ length: n }, (_, k) => [len[k] / all, len[k + 1] / all]).flat()), 2)); g.instanceCount = n;
    const common = { transparent: true, depthWrite: false, depthTest: false, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor, side: T.DoubleSide }, eye = { value: new T.Vector3() }, power = { value: 0 }; const line = this.#mesh(g, new T.ShaderMaterial({ vertexShader: LINE_V, fragmentShader: LINE_F, uniforms: { size: { value: new T.Vector2() }, wide: { value: 4 }, lift: { value: 1.0022 }, eye, done: { value: 0 }, power, dash: { value: clamp((all * R_KM) / 160, 8, 60) } }, ...common }), 7);
    const rings = [a, b].map((p) => this.#mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ vertexShader: RING_V, fragmentShader: RING_F, uniforms: { at: { value: new T.Vector3(...p) }, eye, power, px: { value: 8 }, view: { value: 1 }, lift: { value: 1.0022 } }, ...common }), 7)); this.path = { line, rings, i, via: via ? angle(a, via) / all : 0, all, power };
  }
  #route(view) {
    const { line, rings, i, via, all, power } = this.path, u = line.material.uniforms, q = this.#plane(i); power.value = this.level.planes; u.eye.value.copy(this.G.cam.position); u.size.value.set(this.G.w / 2, this.G.h / 2); u.done.value = !q ? 0 : q.first ? via + (1 - via) * q.f : q.f; for (const r of rings) r.material.uniforms.view.value = view;
  }
}
