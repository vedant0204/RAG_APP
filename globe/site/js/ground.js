// The ground close up: picture tiles with real heights, own close-up pictures, pictures of earlier years.
// Every tile gets one finished picture, painted on the graphics card from all its layers (globe picture, tile from a source, close-ups).
// So the ground is one mesh per tile, and layers can never fight each other.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth, vec, wrap } from "./geo.js";
import { SOURCES, USE, PAST, HEIGHTS, wayback, daily, outside, tile } from "./ground-src.js";
import { EARTH, Heights, mercX, mercY, latOf, read } from "./ground-high.js";
import { AIR, Sky, sky } from "./ground-air.js";

const here = (f) => (/^(https?:|\/)/.test(f) ? f : new URL(`../${f}`, import.meta.url).href), PX = 512, BASE = 8; // dots along one side of a tile's picture; the globe's own pictures are worth painting down to level 8
const levelOf = (m, lat) => Math.log2((40075017 * Math.cos(lat * RAD)) / PX / m); // tile level at which one dot is m metres
const LAMP = "float lampOf(vec3 l){ return max(0.,l.r-l.b*.42-.035); }";
// ---- painting one tile picture ----
const PAINT_V = "varying vec2 q; void main(){ q=vec2(position.x,1.-position.y); gl_Position=vec4(position.xy*2.-1.,0.,1.); }";
const PAINT_F = `precision highp float; precision highp int; varying vec2 q; ${LAMP}
uniform sampler2D t, n, ratio; uniform int kind; uniform vec4 box; uniform vec2 merc, soft; uniform vec3 gain; uniform float edge, grey, holes, keep;
// smooth enlarging: four reads that together weigh sixteen dots
vec4 big(sampler2D s, vec2 uv, vec2 size){ vec2 p=uv*size-.5, f=fract(p); p-=f; vec2 a=1.-f, w0=a*a*a/6., w1=(4.-6.*f*f+3.*f*f*f)/6., w2=(4.-6.*a*a+3.*a*a*a)/6., w3=f*f*f/6.; vec2 g0=w0+w1, g1=w2+w3, h0=(p+w1/g0-.5)/size, h1=(p+w3/g1+1.5)/size;
  return (texture2D(s,vec2(h0.x,h0.y))*g0.x+texture2D(s,vec2(h1.x,h0.y))*g1.x)*g0.y+(texture2D(s,vec2(h0.x,h1.y))*g0.x+texture2D(s,vec2(h1.x,h1.y))*g1.x)*g1.y; }
void main(){
  if(kind==0){ // a globe picture: rows evenly spaced in latitude. box = west, width, south, height as parts of the whole Earth
    float lat=2.*atan(exp(3.14159265359*(1.-2.*(merc.x+q.y*merc.y))))-1.57079632679; vec2 g=vec2(box.x+q.x*box.y,(lat/3.14159265359+.5-box.z)/box.w); if(g.x<-1e-4||g.x>1.0001||g.y<-1e-4||g.y>1.0001) discard; vec3 d,l;
    if(keep>.5){ g=clamp(g,.0012,.9988); d=big(t,vec2(g.x,.5+g.y*.5),soft).rgb; l=big(t,vec2(g.x,min(g.y*.5,.4990)),soft).rgb; } else { d=big(t,g,soft).rgb; l=big(n,g,soft).rgb; }
    float water=smoothstep(.015,.11,d.b-d.r); vec3 c=mix(d,vec3(dot(d,vec3(.25,.35,.40)))*vec3(.42,.80,1.12)+d*vec3(.10,.22,.22),water*.72); c=pow(c,vec3(1.03))*1.1;
    if(grey>0.) c=mix(c,vec3(dot(c,vec3(.3,.59,.11))),grey); gl_FragColor=vec4(c,lampOf(l)); return; }
  vec2 u=(q-box.xy)*box.zw; if(u.x<0.||u.x>1.||u.y<0.||u.y>1.) discard;
  vec4 c=soft.x>0.?big(t,u,soft):texture2D(t,u); float a=c.a;
  if(holes>0.) a*=smoothstep(.012,.05,max(c.r,max(c.g,c.b)));
  if(edge>0.){ float e=min(min(u.x,1.-u.x),min(u.y,1.-u.y)); a*=smoothstep(0.,edge,e); c.rgb*=mix(texture2D(ratio,u).rgb*2.5,gain,smoothstep(0.,.3,e)); }
  if(grey>0.) c.rgb=mix(c.rgb,vec3(dot(c.rgb,vec3(.3,.59,.11))),grey);
  gl_FragColor=vec4(c.rgb,a); }`;
// ---- drawing one tile ----
const TILE_V = `attribute float h0,h1,drop; uniform vec3 at; uniform float morph,tall,skirt; uniform vec4 boxA,boxB; varying vec2 vA,vB; varying vec3 vN,vHaze,vThru; varying float vRim; uniform float low; ${AIR}
void main(){ vec3 up=normalize(at+position); float h=mix(h0,h1,morph)*tall; vec4 e=modelViewMatrix*vec4(position+up*(h-drop*skirt),1.); vN=up; vA=boxA.xy+uv*boxA.zw; vB=boxB.xy+uv*boxB.zw; gl_Position=projectionMatrix*e;
  // the air between the camera and this point; what a straight look down crosses is already in the picture
  float d=length(e.xyz)*796.4, y=h*796.4, dy=high-y, mean=abs(dy)<.002?exp(-high):(exp(-y)-exp(-high))/dy, through=max(0.,d*mean-1.6*max(dy,0.)*mean); vec3 k=1.-exp(-vec3(.150,.190,.245)*through); k*=low; vHaze=rimOf(e.xyz/max(length(e.xyz),1e-9))*k; vThru=1.-k; vRim=1.+dot(normalize((viewMatrix*vec4(up,0.)).xyz),e.xyz/max(length(e.xyz),1e-9)); }`;
const TILE_F = `precision highp float; varying vec2 vA,vB; varying vec3 vN,vHaze,vThru; varying float vRim; uniform sampler2D a,b,whereT,stateT; uniform float fade,alpha,dark,low,lampK,wide; uniform vec3 sun;
void main(){ vec4 t=texture2D(a,vA); if(fade<1.) t=mix(texture2D(b,vB),t,fade); vec3 n=normalize(vN), d=t.rgb; float s=dot(n,sun); s=mix(s,min(s,-.35),dark);
  float day=smoothstep(-.14,.10,s), lum=dot(d,vec3(.3,.59,.11));
  vec3 lit=d*mix(vec3(.84,.70,.60),vec3(1.),smoothstep(0.,.35,s))*(.62+.38*smoothstep(0.,.4,s)), dim=mix(vec3(lum),d,.45)*vec3(.13,.19,.335)+vec3(.0025,.005,.011);
  if(day<1.){ float x=t.a, lamps=x*x*1.5+x*.85, keep=1.; vec2 g=vec2(atan(-n.z,n.x)/6.28318530718+.5,asin(n.y)/3.14159265359+.5); keep=texture2D(stateT,vec2((texture2D(whereT,g).r*255.+.5)/256.,.5)).r;
    vec3 warm=mix(vec3(1.,.55,.22),vec3(1.,.90,.72),clamp(lamps*1.25,0.,1.)); warm=mix(warm,vec3(1.,.20,.07),smoothstep(1.,.35,keep)*.85); float shine=(1.-exp(-(lamps*1.75+max(0.,x-.015)*.4)))*mix(.05,1.,keep); dim+=warm*shine*1.12*lampK+d*vec3(1.,.74,.45)*shine*.62*(1.-lampK); } // from far the lamps are seen, from near what they light
  lit=mix(lit,mix(vec3(dot(lit,vec3(.3,.59,.11))),lit,1.12)*1.14,wide); vec3 c=mix(dim,lit,day); c=c*vThru+vHaze;
  float rim=pow(clamp(vRim,0.,1.),3.4)*(1.-low); c+=mix(vec3(.95,.42,.17),vec3(.36,.60,.95),smoothstep(-.02,.30,s))*rim*smoothstep(-.18,.22,s)*.5;
  gl_FragColor=vec4(c,alpha); }`;

const SPREAD = [-0.98, 0, 0.98];
/** One square of the picture tree. */
class Node {
  constructor(z, x, y, p) {
    this.z = z; this.x = x; this.y = y; this.p = p; this.kids = null; const n = 2 ** z; this.half = 0.5 / n; this.X = (x + 0.5) / n; this.Y = (y + 0.5) / n; this.lat = latOf(this.Y); this.lon = this.X * 360 - 180; this.n = vec(this.lat, this.lon); this.w = (2 * Math.PI * Math.cos(this.lat * RAD)) / n;
    const at = (i, j) => vec(latOf((y + j) / n), ((x + i) / n) * 360 - 180), c = at(0, 0), d = at(0, 1), q = this.n; this.c = [c, at(1, 0), d, at(1, 1)]; const far = (a) => Math.hypot(a[0] - q[0], a[1] - q[1], a[2] - q[2]); this.r = Math.max(far(c), far(d)); // half of the diagonal
    this.h = 0; this.hv = -1; this.epoch = -1; this.state = 0; // 0 nothing asked, 1 loading, 2 has its picture, 3 there is none: the parent's is used
    this.tex = null; this.old = null; this.fade = 1; this.tries = 0; this.wait = 0; this.seen = 0; this.asked = 0; this.slot = null; this.lay = null; this.layV = -1; this.painted = 0;
  }
  split() { if (!this.kids) { const { z, x, y } = this; this.kids = [new Node(z + 1, 2 * x, 2 * y, this), new Node(z + 1, 2 * x + 1, 2 * y, this), new Node(z + 1, 2 * x, 2 * y + 1, this), new Node(z + 1, 2 * x + 1, 2 * y + 1, this)]; } return this.kids; }
}

export class Ground {
  constructor(globe, { live, close = "data/close.json" } = {}) {
    this.G = globe; this.small = globe.small; this.live = false; this.force = live; this.closeUrl = close; this.epoch = 0; this.on = 0; this.year = null; this.day = null; this.past = null; this.back = null; this.own = null; this.credits = {}; this.credit = ""; this.dated = null; this.ready = 0; this.stats = { tiles: 0, loading: 0, ready: 0, pictures: 0, ms: 0 };
    this.max = this.small ? 26 : 44; this.keepPics = this.small ? 44 : 120; this.jobs = this.small ? 3 : 4; this.N = this.small ? 32 : 64; this.step = this.small ? 3 : 2;
    this.high = new Heights(HEIGHTS.max); this.layers = []; this.layV = 0; this.places = []; this.roots = []; for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) this.roots.push(new Node(2, x, y, null));
    this.slots = []; this.free = []; this.pool = []; this.have = new Set(); this.done = []; this.busy = 0; this.hbusy = 0; this.drawn = []; this.wants = []; this.flight = new Set(); this.tick = 0; this.aim = null;
    this.u = { zen: { value: new T.Color() }, hor: { value: new T.Color() }, sunny: { value: new T.Color() }, sunV: { value: new T.Vector3() }, upV: { value: new T.Vector3() }, high: { value: 0 }, low: { value: 0 }, tall: { value: 0 }, skirtK: { value: 0 }, alpha: { value: 0 }, lampK: { value: 1 }, wide: { value: 0 }, eyeN: { value: new T.Vector3() } };
    this.sky = new Sky(this.u); globe.scene.add(this.sky.mesh); this.#grid(); this.#painter();
  }
  async load() {
    fetch(here(this.closeUrl)).then((r) => (r.ok ? r.json() : [])).then((d) => this.places_(d)).catch(() => {});
    this.live = this.force ?? (await outside()); if (this.live) { this.epoch++; this.high.version++; } return this;
  }
  // ---- what is asked for ----
  /** Pictures of a year (decimal) where there are any, or null for today. Resolves with a short description, or null when there is nothing older to show. */
  async setTime(year) {
    this.year = year ?? null; const was = this.past?.key + "|" + this.back?.key; this.past = this.live && year != null ? PAST.filter((p) => year >= p.years[0] && year < p.years[1] + 1) : []; if (!this.past.length) this.past = null; this.past && (this.past.key = this.past.map((p) => p.key).join());
    const now = new Date().getFullYear() + new Date().getMonth() / 12; let w = null; if (this.live && year != null && year >= 2014.13 && year < now - 0.25) w = await wayback(year).catch(() => null); if (this.year !== (year ?? null)) return this.dated; this.back = w;
    this.dated = this.past ? { what: this.past.map((p) => p.what).join(". ") } : w ? { what: w.what, day: w.day } : null; if (was !== this.past?.key + "|" + this.back?.key) this.epoch++; this.places_(null); return this.dated;
  }
  /** The satellite picture of one day ("2025-05-07"), from 24 February 2000 on; null turns it off. True when it is shown. */
  setDay(day) { const ok = !!day && this.live && /^\d{4}-\d\d-\d\d$/.test(day) && day >= "2000-02-24" && day <= new Date(Date.now() - 864e5).toISOString().slice(0, 10), was = this.day?.key; this.day = ok ? daily(day) : null; if (was !== this.day?.key) this.epoch++; return ok; }
  /** Puts one place's own close-up pictures on top, also where sharper pictures of today are live. null: off. */
  show(id) { if (this.own !== (id ?? null)) { this.own = id ?? null; this.places_(null); this.epoch++; } }
  /** Metres above the sea of the ground as it is drawn now. */
  heightAt(lat, lon) { return this.high.at(lat, lon) * this.u.tall.value; }
  /** How many metres one dot of the best picture covers here. */
  dots(lat, lon) { if (this.live) return 0.3; let m = 1250; for (const l of this.layers) if (lat > l.box[1] && lat < l.box[3] && lon > l.box[0] && lon < l.box[2]) m = Math.min(m, l.m); return m; }
  /** Takes in the list of close-ups, or works out again which of them belong to the chosen year. */
  places_(list) {
    if (list) { this.places = list; if (list.length) fetch(here("data/credits.json")).then((r) => (r.ok ? r.json() : [])).then((c) => { for (const x of Array.isArray(c) ? c : Object.values(c)) if (x?.key) this.credits[x.key] = x.short || x.who; }).catch(() => {}); }
    const all = [], one = new Map(); for (const p of this.places) { if (p.when && !(this.year != null && this.year >= p.when[0] && this.year < p.when[1] + 1)) continue; let last = 1250; const L = [...(p.layers || [])].sort((a, b) => b.m - a.m); for (const [i, x] of L.entries()) { const l = one.get(x.f) || x; L[i] = l; if (l !== x) { if (x.h && !l.h) { l.h = true; l.id = p.id; } l.over ||= p.id === this.own; last = l.m; continue; } one.set(x.f, l); const lat = (l.box[1] + l.box[3]) / 2; l.X0 = mercX(l.box[0]); l.X1 = mercX(l.box[2]); l.Y0 = mercY(l.box[3]); l.Y1 = mercY(l.box[1]); l.z0 = Math.max(8, Math.round(levelOf(last, lat) + 1.5)); l.z1 = Math.ceil(levelOf(l.m, lat) + 0.3); l.id = p.id; l.old = !!p.when; l.under = i ? L[i - 1] : null; l.over = !!p.when || l.m < 0.45 || p.id === this.own; last = l.m; all.push(l); } }
    all.sort((a, b) => a.old - b.old || b.m - a.m); this.layers = all; this.layV++;
  }
  /** Starts loading what a flight will need when it arrives. */
  ahead(lat, lon, alt) { this.aim = { lat, lon, z: clamp(Math.round(Math.log2((2 * Math.PI * Math.cos(lat * RAD) * this.focal) / alt / 560)), 0, 18), until: performance.now() + 9000 }; }

  // ---- shared shapes and the painter ----
  #grid() {
    const n = this.N, m = n + 1, uv = [], drop = [], idx = [], edge = []; for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { uv.push(i / n, 1 - j / n); drop.push(0); }
    const at = (i, j) => j * m + i; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = at(i, j), b = a + 1, c = a + m, d = c + 1; if ((i + j) & 1) idx.push(a, c, b, b, c, d); else idx.push(a, c, d, a, d, b); }
    const side = (f) => { const s = uv.length / 2; for (let k = 0; k <= n; k++) { const g = f(k); edge.push(g); uv.push(uv[2 * g], uv[2 * g + 1]); drop.push(1); if (k < n) idx.push(g, s + k, f(k + 1), f(k + 1), s + k, s + k + 1); } }; side((k) => at(0, k)); side((k) => at(n, n - 0 - (n - k))); side((k) => at(n - k, 0)); side((k) => at(k, n));
    this.shape = { uv: new T.BufferAttribute(new Float32Array(uv), 2), drop: new T.BufferAttribute(new Float32Array(drop), 1), index: new T.BufferAttribute(new Uint16Array(idx), 1), edge, count: uv.length / 2 };
  }
  #slot() {
    const s = this.shape, g = new T.BufferGeometry(); g.setIndex(s.index); g.setAttribute("uv", s.uv); g.setAttribute("drop", s.drop); const f = (name, k) => { const a = new T.BufferAttribute(new Float32Array(s.count * k), k); a.setUsage(T.DynamicDrawUsage); g.setAttribute(name, a); return a; };
    const slot = { pos: f("position", 3), h0: f("h0", 1), h1: f("h1", 1), node: null, seen: 0, hz: null, morph: 1 }, G = this.G.u, u = { ...this.u, sun: G.sun, dark: G.dark, whereT: G.whereT, stateT: G.stateT, a: { value: null }, b: { value: null }, boxA: { value: new T.Vector4(0, 0, 1, 1) }, boxB: { value: new T.Vector4(0, 0, 1, 1) }, fade: { value: 1 }, morph: { value: 1 }, skirt: { value: 0 }, at: { value: new T.Vector3() } };
    slot.u = u; slot.mesh = new T.Mesh(g, new T.ShaderMaterial({ vertexShader: TILE_V, fragmentShader: TILE_F, uniforms: u, side: T.DoubleSide })); const m = slot.mesh; m.frustumCulled = false; m.matrixAutoUpdate = false; m.name = "ground"; this.G.scene.add(m); this.slots.push(slot); return slot;
  }
  #painter() {
    const g = new T.BufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); const one = new T.DataTexture(new Uint8Array([102, 102, 102, 255]), 1, 1); one.needsUpdate = true; this.one = one; this.paint = { scene: new T.Scene(), cam: new T.Camera(), g, quads: [] }; this.paint.scene.matrixWorldAutoUpdate = false;
  }
  #quad(i) {
    const p = this.paint; let q = p.quads[i]; if (q) return q; const m = new T.Mesh(p.g, new T.ShaderMaterial({ vertexShader: PAINT_V, fragmentShader: PAINT_F, depthTest: false, depthWrite: false, transparent: true, blending: T.CustomBlending, uniforms: { t: { value: null }, n: { value: null }, ratio: { value: this.one }, kind: { value: 0 }, box: { value: new T.Vector4() }, merc: { value: new T.Vector2() }, soft: { value: new T.Vector2() }, gain: { value: new T.Vector3(1, 1, 1) }, edge: { value: 0 }, grey: { value: 0 }, holes: { value: 0 }, keep: { value: 0 } } }));
    m.frustumCulled = false; m.renderOrder = i; p.scene.add(m); q = p.quads[i] = m; return q;
  }
  /** Paints a tile's picture. parts: from the bottom to the top. */
  #compose(n, parts, credit) {
    let i = 0; for (const p of parts) {
      const q = this.#quad(i++), u = q.material.uniforms, base = p.kind === 0; q.visible = true; u.kind.value = p.kind; u.t.value = p.tex; u.n.value = p.night || p.tex; u.box.value.set(...p.box); u.keep.value = p.pair ? 1 : 0; u.merc.value.set(n.Y - n.half, 2 * n.half); u.soft.value.set(p.w || 0, p.h || 0); u.edge.value = p.edge || 0; u.ratio.value = p.ratio || this.one; if (p.gain) u.gain.value.set(...p.gain); else u.gain.value.set(1, 1, 1); u.grey.value = p.grey || 0; u.holes.value = p.holes ? 1 : 0;
      const m = q.material; m.blendSrc = base ? T.OneFactor : T.SrcAlphaFactor; m.blendDst = base ? T.ZeroFactor : T.OneMinusSrcAlphaFactor; m.blendSrcAlpha = base ? T.OneFactor : T.ZeroFactor; m.blendDstAlpha = base ? T.ZeroFactor : T.OneFactor;
    } for (; i < this.paint.quads.length; i++) this.paint.quads[i].visible = false;
    const gl = this.G.gl, rt = this.pool.pop() || new T.WebGLRenderTarget(PX, PX, { depthBuffer: false, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter, magFilter: T.LinearFilter, anisotropy: this.small ? 4 : Math.min(8, gl.capabilities.getMaxAnisotropy()), colorSpace: T.NoColorSpace });
    gl.setRenderTarget(rt); gl.render(this.paint.scene, this.paint.cam); gl.setRenderTarget(null); this.painted++;
    // the new picture fades in over the tile's older one, or over the parent's
    if (n.old) this.#give(n.old); n.old = n.tex; if (!n.tex) { const a = this.#up(n.p); n.from = a; } else n.from = null; n.tex = { rt, credit }; n.fade = this.G.still || !(n.old || n.from) ? 1 : 0; if (n.fade === 1 && n.old) { this.#give(n.old); n.old = null; } this.have.add(n);
  }
  #give(t) { if (this.pool.length < 24) this.pool.push(t.rt); else t.rt.dispose(); }
  #up(n) { while (n && !n.tex) n = n.p; return n; }
  /** Paints from the globe's own pictures. False while they are still loading. */
  #base(n, grey) {
    const G = this.G, W = n.X - n.half, dx = 2 * n.half, S = n.z >= 7 ? 11.25 : 22.5, parts = [{ kind: 0, tex: G.dayT, night: G.nightT, box: [W, dx, 0, 1], w: G.dayT.image.width, h: G.dayT.image.height, grey }]; if (n.z < 5) return parts;
    const N = latOf(n.Y - n.half), Z = latOf(n.Y + n.half), q = Math.floor(n.lon / S + 180 / S), r0 = Math.floor((90 - N) / S), r1 = Math.floor((90 - Z) / S - 1e-9);
    for (let r = r0; r <= r1; r++) { let p = null, s = S, qq = q, rr = r; if (S < 20 && G.sharp?.has(`${q}_${r}`)) p = G.pic(`u/${q}_${r}`); if (!p || p.state === 3) { s = 22.5; qq = S < 20 ? q >> 1 : q; rr = S < 20 ? r >> 1 : r; p = G.pic(`t/${qq}_${rr}`); } if (p.state === 1) return null; if (p.state === 2) parts.push({ kind: 0, tex: p.tex, pair: true, box: [(W - (qq * s) / 360) * (360 / s), dx * (360 / s), 1 - ((rr + 1) * s) / 180, s / 180], w: p.tex.image.width, h: p.tex.image.height, grey }); }
    return parts;
  }
  // ---- own close-ups ----
  #of(n) { if (n.layV !== this.layV) { n.layV = this.layV; const a = n.X - n.half, b = n.X + n.half, c = n.Y - n.half, d = n.Y + n.half; n.lay = this.layers.length ? this.layers.filter((l) => l.X0 < b && l.X1 > a && l.Y0 < d && l.Y1 > c) : []; } return n.lay; }
  #layer(l) {
    if (l.state) { l.seen = this.now; return l; } l.state = 1; l.seen = this.now;
    (async () => {
      const b = await fetch(here(l.f)).then((r) => { if (!r.ok) throw 0; return r.blob(); }), o = { colorSpaceConversion: "none", premultiplyAlpha: "none" }; let m = await createImageBitmap(b, o); if (this.small && m.width > 1100) { const s = 1024 / Math.max(m.width, m.height); m = await createImageBitmap(b, { ...o, resizeWidth: Math.round(m.width * s), resizeHeight: Math.round(m.height * s), resizeQuality: "high" }); }
      if (l.h && !this.live && !this.high.own.some((h) => h.id === l.id)) { const slot = { id: l.id, X0: l.X0, X1: l.X1, Y0: l.Y0, Y1: l.Y1 }; fetch(here(`close/${l.id}/h.png`)).then((r) => (r.ok ? r.blob() : null)).then((x) => x && createImageBitmap(x, o)).then((x) => { if (!x) return; slot.data = read(x, () => true); slot.w = x.width; slot.h = x.height; this.high.own.push(slot); this.high.version++; }).catch(() => {}); }
      await this.#match(l, m); const t = new T.Texture(m); t.flipY = false; t.colorSpace = T.NoColorSpace; t.generateMipmaps = true; t.minFilter = T.LinearMipmapLinearFilter; t.anisotropy = 4; t.needsUpdate = true; l.tex = t; l.w = m.width; l.hh = m.height; l.state = 2;
    })().catch(() => { l.state = 3; }); return l;
  }
  /** Colours: at its edge a close-up takes the colour of what lies around it, in the middle it stays close to itself. */
  async #match(l, m) {
    const n = 12, c = (this.mini ||= Object.assign(document.createElement("canvas"), { width: n, height: n })), x = (this.miniX ||= c.getContext("2d", { willReadFrequently: true })); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
    const small = await createImageBitmap(m, { resizeWidth: n, resizeHeight: n, resizeQuality: "high", colorSpaceConversion: "none", premultiplyAlpha: "none" }), look = (img, sx, sy, sw, sh) => { x.clearRect(0, 0, n, n); x.drawImage(img, sx, sy, sw, sh, 0, 0, n, n); return x.getImageData(0, 0, n, n).data.slice(); }, mine = look(small, 0, 0, n, n); let under = null, g0 = [1, 1, 1];
    if (l.under) { const w = await this.#wait(l.under); if (w) { const u = l.under, i = w.tex.image, X = i.width / (u.X1 - u.X0), Y = i.height / (u.Y1 - u.Y0); under = look(i, (l.X0 - u.X0) * X, (l.Y0 - u.Y0) * Y, (l.X1 - l.X0) * X, (l.Y1 - l.Y0) * Y); g0 = u.gain; } }
    if (!under && !this.live) { const lat = (l.box[1] + l.box[3]) / 2, lon = (l.box[0] + l.box[2]) / 2, q = Math.floor((lon + 180) / 11.25), r = Math.floor((90 - lat) / 11.25); let p = this.G.sharp?.has(`${q}_${r}`) ? this.G.pic(`u/${q}_${r}`) : null, s = 11.25; if (!p) { s = 22.5; p = this.G.pic(`t/${q >> 1}_${r >> 1}`); } for (let i = 0; i < 60 && p.state === 1; i++) await new Promise((ok) => setTimeout(ok, 100)); if (p.state === 2) { const i = p.tex.image, W = Math.floor((lon + 180) / s) * s - 180, N = 90 - Math.floor((90 - lat) / s) * s, kx = i.width / s, ky = i.height / 2 / s; under = look(i, clamp((l.box[0] - W) * kx, 0, i.width - 1), clamp((N - l.box[3]) * ky, 0, i.height / 2 - 1), Math.max(1, (l.box[2] - l.box[0]) * kx), Math.max(1, (l.box[3] - l.box[1]) * ky)); for (let k = 0; k < under.length; k += 4) { const [a, b, d] = grade(under[k] / 255, under[k + 1] / 255, under[k + 2] / 255); under[k] = a * 255; under[k + 1] = b * 255; under[k + 2] = d * 255; } } }
    const out = new Uint8Array(n * n * 4).fill(102), sum = [0, 0, 0]; if (under) for (let i = 0; i < n * n; i++) for (let k = 0; k < 3; k++) { const v = clamp((under[4 * i + k] * g0[k] + 5) / (mine[4 * i + k] + 5), 0.35, 2.5); out[4 * i + k] = Math.round((v / 2.5) * 255); sum[k] += v / n / n; } else sum.fill(1);
    const lean = l.old ? 0 : l.under ? 0.7 : 0.35; l.gain = sum.map((v) => clamp(mix(1, v, lean), 0.7, 1.35)); const t = new T.DataTexture(out, n, n, T.RGBAFormat); t.minFilter = t.magFilter = T.LinearFilter; t.needsUpdate = true; l.ratio = t;
  }
  async #wait(l) { this.#layer(l); for (let i = 0; i < 100 && l.state === 1; i++) await new Promise((ok) => setTimeout(ok, 80)); return l.state === 2 ? l : null; }
  #part(l, n) { const k = 0.5 / n.half, near = n.z > levelOf(l.m, n.lat) - 0.3; return { kind: 1, tex: l.tex, box: [(l.X0 - (n.X - n.half)) * k, (l.Y0 - (n.Y - n.half)) * k, 1 / ((l.X1 - l.X0) * k), 1 / ((l.Y1 - l.Y0) * k)], edge: 0.07, ratio: l.ratio, gain: l.gain, w: near ? l.w : 0, h: near ? l.hh : 0 }; }
  /** The close-ups a tile shows. Asks for those not loaded yet. */
  #layersOf(n) { const out = []; for (const l of this.#of(n)) if (n.z >= l.z0 && (!this.live || l.over)) out.push(this.#layer(l)); return out; }

  // ---- one tile's picture: what it needs, asking for it ----
  #fits(s, n) { return n.z >= s.min && n.z <= s.max && this.#inside(s, n); }
  #inside(s, n) { if (!s.box) return true; const w = n.half * 360, b = s.box; return n.lon + w > b[0] && n.lon - w < b[2] && n.lat + w > b[1] && n.lat - w < b[3]; }
  #fresh(n) { if (n.epoch !== this.epoch) { n.epoch = this.epoch; n.state = 0; n.tries = 0; n.wait = 0; n.pastHere = undefined; n.ctl?.abort(); n.ctl = null; } }
  /** Deepest level worth splitting to at this tile. */
  #deep(n) { let z = 0; for (const l of this.#of(n)) if (l.z1 > z && (!this.live || l.over)) z = l.z1; if (!this.live) return Math.max(BASE, z); if (n.state === 3 && n.z > 5) return Math.max(n.z, z); return Math.max(18, z); }
  /** What this tile is painted from. "wait": an ancestor must answer first. null: nothing of its own. */
  #plan(n) {
    if (this.day && n.z <= this.day.max) return { over: this.day, main: [] }; if (n.z < 5) return { main: [] }; const lay = this.#of(n).some((l) => n.z >= l.z0 && n.z <= l.z1 && (!this.live || l.over));
    if (!this.live) return n.z <= BASE || lay ? { main: [] } : null; let over = null;
    for (const s of this.past || []) if (this.#inside(s, n) && n.z >= s.min) { if (n.z <= s.max) { over = s; break; } let a = n; while (a.z > s.max) a = a.p; this.#fresh(a); if (a.pastHere === undefined) { this.#want(a, 0); return "wait"; } if (a.pastHere) return null; }
    const main = this.back ? [this.back] : USE.map((k) => SOURCES[k]).filter((s) => this.#fits(s, n)); if (n.p?.state === 3 && n.p.epoch === this.epoch && n.z > 6 && !over && !lay) return null; return over || lay || main.some((s) => this.#fits(s, n)) ? { over, main: main.filter((s) => this.#fits(s, n)) } : null;
  }
  #want(n, prio) { this.#fresh(n); n.asked = this.tick; if (n.state === 0) { n.prio = prio; this.wants.push(n); } }
  #start(n) {
    const plan = this.#plan(n); if (plan === "wait") return; if (!plan) { n.state = 3; return; } const epoch = this.epoch, go = { n, epoch, over: null, main: null, src: null, S: plan.over, at: this.now }; n.state = 1; if (!plan.over && !plan.main.length) { this.done.push(go); return; }
    const ctl = (n.ctl = new AbortController()); this.busy++; this.flight.add(n);
    (async () => {
      if (plan.over) { go.over = await this.#four(plan.over, n, ctl.signal); n.pastHere = !!go.over; } if (!go.over || (!plan.over.holes && (go.over.length < 4 || go.over.some((p) => this.#open(p.m))))) for (const s of plan.main) { go.main = await this.#four(s, n, ctl.signal); if (go.main) { go.src = s; break; } }
      if (n.epoch !== epoch) return; if (!go.over && !go.main && !this.#of(n).some((l) => l.over && n.z >= l.z0)) { n.state = 3; return; } this.done.push(go);
    })().catch(() => { if (n.epoch === epoch) { n.state = ++n.tries > 4 ? 3 : 0; if (n.state === 3) n.again = this.now + 25000; n.wait = this.now + (ctl.signal.aborted ? 0 : 1500 * 2 ** n.tries); if (ctl.signal.aborted) n.tries--; } }).finally(() => { this.busy--; this.flight.delete(n); if (n.ctl === ctl) n.ctl = null; });
  }
  /** One tile's picture is put together from the four source tiles below it, so that few meshes carry many dots. */
  async #four(s, n, signal) {
    const one = async () => { const m = await tile(s, n.z, n.x, n.y, signal); return m && [{ m, box: [0, 0, 1, 1] }]; }; if (n.z >= s.max) return one();
    const four = await Promise.allSettled([0, 1, 2, 3].map((i) => tile(s, n.z + 1, 2 * n.x + (i & 1), 2 * n.y + (i >> 1), signal))), bad = four.find((p) => p.status === "rejected"), got = four.map((p, i) => ({ m: p.value, box: [(i & 1) / 2, (i >> 1) / 2, 2, 2] })).filter((p) => p.m); if (bad) { for (const p of got) p.m.close(); throw bad.reason; }
    if (got.length === 4) return got; const low = await one(); return low || got.length ? [...(low || []), ...got] : null;
  }
  /** Has this picture see-through or empty white parts? */
  #open(m) { const x = (this.eyeX ||= Object.assign(document.createElement("canvas"), { width: 16, height: 16 }).getContext("2d", { willReadFrequently: true })); x.clearRect(0, 0, 16, 16); x.drawImage(m, 0, 0, 16, 16); const d = x.getImageData(0, 0, 16, 16).data; for (let i = 3; i < d.length; i += 4) if (d[i] < 250) return true; return false; }
  /** Paints finished tiles, a few per picture so that nothing stutters. */
  #finish(limit) {
    const t0 = performance.now(); let left = limit; this.done.sort((a, b) => a.n.z - b.n.z); for (let i = 0; i < this.done.length && left > 0; ) {
      const g = this.done[i], n = g.n; if (g.epoch !== this.epoch) { for (const p of [...(g.over || []), ...(g.main || [])]) p.m.close(); this.done.splice(i, 1); continue; } const old = !!this.past?.some((s) => this.#inside(s, n) && n.z >= s.min), grey = old && !g.over ? 0.85 : old ? 0.6 : 0, base = this.#base(n, g.S?.holes ? 0 : grey), lay = this.#layersOf(n); if (!base || (this.live && lay.some((l) => l.state === 1) && this.now - g.at < 6000)) { i++; continue; } this.done.splice(i, 1);
      const parts = base, tmp = [], names = new Set(), pic = (list, s, more) => { names.add(s.credit); for (const p of list) { const t = new T.Texture(p.m); t.flipY = false; t.colorSpace = T.NoColorSpace; t.generateMipmaps = false; t.minFilter = T.LinearFilter; t.needsUpdate = true; tmp.push(t); parts.push({ kind: 1, tex: t, box: p.box, ...more }); } };
      if (g.main) pic(g.main, g.src, { grey }); if (g.over) pic(g.over, g.S, { holes: g.S.holes }); if (!g.main && !g.over) names.add("NASA Blue Marble and Black Marble");
      let got = 0; for (const l of lay) if (l.state === 2) { parts.push(this.#part(l, n)); got++; names.add(this.credits[l.by] || l.by || ""); } n.painted = got; this.#compose(n, parts, [...names]); for (const t of tmp) { t.dispose(); t.image.close(); } n.state = 2; left--; if (performance.now() - t0 > 5 && left < limit - 1) break;
    }
  }

  // ---- choosing tiles ----
  #seen(n, P) { // inside the picture and not behind the Earth
    const e = P.e, hv = this.high.version; if (n.hv !== hv) { n.hv = hv; if (n.z < 6) { n.h = 0; n.slack = 0.0014; } else { let lo = 1e9, hi = -1e9; for (const i of SPREAD) for (const j of SPREAD) { const m = this.high.xy(n.X + i * n.half, n.Y + j * n.half); if (m < lo) lo = m; if (m > hi) hi = m; } const k = this.u.tall.value / EARTH; n.h = ((lo + hi) / 2) * k; n.slack = ((hi - lo) * 0.7 + 4) * k + n.w * n.w * 0.13; } } const R = 1 + n.h, x = n.n[0] * R - e[0], y = n.n[1] * R - e[1], z = n.n[2] * R - e[2], r = n.r + n.slack;
    const d = x * P.f[0] + y * P.f[1] + z * P.f[2]; if (d < -r) return false; const a = x * P.r[0] + y * P.r[1] + z * P.r[2], b = x * P.u[0] + y * P.u[1] + z * P.u[2]; if (n.z > 5) { // the four corners against the four sides of the picture
      let A = -1, B = -1, C = -1, D = -1; const s = n.slack; for (const q of n.c) { const X = q[0] * R - e[0], Y = q[1] * R - e[1], Z = q[2] * R - e[2], w = X * P.f[0] + Y * P.f[1] + Z * P.f[2], v = X * P.r[0] + Y * P.r[1] + Z * P.r[2], t = X * P.u[0] + Y * P.u[1] + Z * P.u[2]; A = Math.max(A, P.x1 * w - v); B = Math.max(B, v - P.x0 * w); C = Math.max(C, P.y1 * w - t); D = Math.max(D, t - P.y0 * w); } if (A < -s * P.kx1 || B < -s * P.kx0 || C < -s * P.ky1 || D < -s * P.ky0) return false;
    } else if ((a - P.x1 * d) / P.kx1 > r || (P.x0 * d - a) / P.kx0 > r || (b - P.y1 * d) / P.ky1 > r || (P.y0 * d - b) / P.ky0 > r) return false;
    const c = (n.n[0] * e[0] + n.n[1] * e[1] + n.n[2] * e[2]) / P.E; return Math.acos(clamp(c, -1, 1)) - n.r * 1.1 < P.reach + Math.acos(1 / (1 + Math.max(0, n.h) + n.slack));
  }
  /** Dots of the screen per dot of the picture, divided by what we aim for. Over 1: split. */
  #need(n, P) {
    let dx = P.X - n.X; dx -= Math.round(dx); const sx = clamp(dx, -n.half, n.half), y = clamp(P.Y, n.Y - n.half, n.Y + n.half), over = sx === dx && y === P.Y; let d = Math.max(P.E - 1 - n.h, 2e-6), c = 1; if (!over) { const p = vec(latOf(y), (n.X + sx) * 360 - 180, 1 + n.h), a = P.e[0] - p[0], b = P.e[1] - p[1], q = P.e[2] - p[2], L = Math.hypot(a, b, q); c = clamp((a * p[0] + b * p[1] + q * p[2]) / L, 0, 1); d = Math.max(d, L); } n.d = d; return ((n.w * this.focal) / (d * P.aim)) * (0.42 + 0.58 * c);
  }
  #choose(P) {
    const leaf = [], score = [], add = (n) => { if (!this.#seen(n, P)) return 0; this.#fresh(n); leaf.push(n); const q = this.#need(n, P); score.push(n.z < 3 ? 1e9 : n.z >= this.#deep(n) ? 0 : q); return 1; }; for (const r of this.roots) add(r);
    for (let guard = 0; guard < 600; guard++) { let b = 0, k = -1; for (let i = 0; i < score.length; i++) if (score[i] > b) { b = score[i]; k = i; } if (b <= 1 || leaf.length > this.max - 3) break; const n = leaf[k], m = leaf.length - 1; leaf[k] = leaf[m]; score[k] = score[m]; leaf.pop(); score.pop(); for (const q of n.split()) add(q); }
    // zooming out: keep the sharp children until the parent's own picture is there
    const out = []; const put = (n, deepest) => { if (!n.tex && n.state < 2 && n.kids && deepest > 0) { const v = n.kids.filter((k) => this.#seen(k, P)); if (v.length && v.every((k) => k.tex && k.seen > this.tick - 40)) { this.#want(n, 0.4); for (const k of v) { if (!k.d) k.d = n.d; put(k, deepest - 1); } return; } } out.push(n); }; for (const n of leaf) put(n, 2); return out;
  }
  #heights() { // asks for the height tiles under what is drawn
    if (!this.live || this.u.tall.value <= 0) return; const H = this.high; let ask = null; const look = (n) => { const z = Math.min(H.max, n.z - this.step); if (z < 3) return; const s = n.z - z, r = H.rec(z, n.x >> s, n.y >> s); r.seen = this.now; n.rec = r; if (r.state === 0 && r.wait < this.now && (!ask || n.d < ask.d)) { r.d = n.d; ask = { r, d: n.d }; } };
    for (const n of this.drawn) look(n); for (const n of this.path) look(n); if (this.hready?.length) { const [r, b] = this.hready.shift(); H.put(r, b); b.close(); }
    if (ask && this.hbusy < 4) { const r = ask.r; r.state = 1; this.hbusy++; tile(HEIGHTS, r.z, r.x, r.y).then((b) => { if (b) (this.hready ||= []).push([r, b]); else r.state = 3; }).catch(() => { r.state = ++r.tries > 3 ? 3 : 0; r.wait = this.now + 3000; }).finally(() => this.hbusy--); }
    if (H.map.size > (this.small ? 40 : 110)) for (const r of [...H.map.values()].sort((a, b) => a.seen - b.seen).slice(0, 12)) if (this.now - r.seen > 4000 && r.state !== 1) H.drop(r);
  }
  /** Gives a tile its mesh: corner points measured from the tile's own middle, so that nothing trembles. */
  #dress(n) {
    let s = n.slot; if (s) { s.seen = this.tick; return s; } s = this.free.pop(); if (!s) { let old = null; if (this.slots.length >= this.max * 1.6) for (const k of this.slots) if (k.seen < this.tick - 2 && (!old || k.seen < old.seen)) old = k; s = old || this.#slot(); if (s.node) s.node.slot = null; }
    s.node = n; n.slot = s; s.seen = this.tick; const N = this.N, m = N + 1, p = s.pos.array, [ox, oy, oz] = n.n, x0 = n.X - n.half, y0 = n.Y - n.half, d = (2 * n.half) / N, cl = [], sl = []; for (let i = 0; i <= N; i++) { const a = (x0 + i * d) * 2 * Math.PI - Math.PI; cl.push(Math.cos(a)); sl.push(Math.sin(a)); }
    for (let j = 0, k = 0; j <= N; j++) { const a = Math.PI * (1 - 2 * (y0 + j * d)), c = 1 / Math.cosh(a), y = Math.tanh(a); for (let i = 0; i <= N; i++) { p[k++] = c * cl[i] - ox; p[k++] = y - oy; p[k++] = -c * sl[i] - oz; } } const e = this.shape.edge; for (let i = 0, k = m * m; i < e.length; i++, k++) { const g = 3 * e[i]; p[3 * k] = p[g]; p[3 * k + 1] = p[g + 1]; p[3 * k + 2] = p[g + 2]; }
    s.pos.needsUpdate = true; s.mesh.position.set(ox, oy, oz); s.mesh.updateMatrix(); s.mesh.updateMatrixWorld(true); s.u.at.value.set(ox, oy, oz); s.hv = -1; s.hz = null; s.first = true; this.#raise(n, s); return s;
  }
  #raise(n, s) { // fills in the heights, and moves softly from the old ones when better ones came
    const H = this.high; if (s.hv === H.version || (!s.first && this.raised >= 4)) return; s.hv = H.version; const z = Math.min(H.max, n.z - this.step); let r = null, tag = "own" + H.own.length; if (!H.own.length) { r = z >= 0 ? H.best(z, n.x >> (n.z - z), n.y >> (n.z - z)) : null; tag = r ? r.k : 0; } if (s.hz === tag) return; s.hz = tag; this.raised++; const m = (this.N + 1) ** 2, a = s.h0.array, b = s.h1.array, e = this.shape.edge;
    if (!s.first) { const k = s.morph; for (let i = 0; i < a.length; i++) a[i] = mix(a[i], b[i], k); } H.grid(b, this.N, n.z, n.x, n.y, r); for (let i = 0; i < e.length; i++) b[m + i] = b[e[i]]; if (s.first || this.G.still) { a.set(b); s.morph = 1; } else s.morph = 0; s.first = false; s.h0.needsUpdate = s.h1.needsUpdate = true;
  }

  // ---- one picture ----
  frame(now, dt) {
    const G = this.G, P = G.pose, t0 = performance.now(), d = G.at.alt, high = P.E - 1; this.now = now; this.tick++; this.focal = (0.5 * G.h * G.gl.getPixelRatio()) / Math.tan((G.cam.fov * RAD) / 2);
    const from = this.live ? 0.27 : 0.17, full = this.live ? 0.13 : 0.085; let want = this.day ? 1 : 1 - smooth(Math.log(full), Math.log(from), Math.log(Math.max(1e-9, Math.min(d, high * 1.35)))); this.want = want; const go = G.dayT && (want > 0 || Math.min(d, high) < from * 1.3);
    this.#light(P, high); if (!go) { this.on = 0; for (const s of this.slots) s.mesh.visible = false; this.drawn = []; this.credit = ""; G.earth && ((G.earth.visible = true), (G.earth.renderOrder = 0), G.earth.scale.setScalar(1)); return; }
    // the view, as plain numbers
    P.X = mercX(P.lon); P.Y = mercY(P.lat); P.kx0 = Math.hypot(1, P.x0); P.kx1 = Math.hypot(1, P.x1); P.ky0 = Math.hypot(1, P.y0); P.ky1 = Math.hypot(1, P.y1); P.reach = Math.acos(Math.min(1, 1 / P.E)); P.aim = (G.gl.getPixelRatio() > 1.4 ? 740 : 560) * (this.small ? 1.1 : 1);
    const list = this.#choose(P); this.drawn = list; this.wants.length = 0; this.path = []; let ready = 0;
    for (const n of list) {
      n.seen = this.tick; this.#fresh(n); const c = (n.n[0] - P.e[0]) * P.f[0] + (n.n[1] - P.e[1]) * P.f[1] + (n.n[2] - P.e[2]) * P.f[2], off = 1 - c / Math.max(n.d, Math.hypot(n.n[0] - P.e[0], n.n[1] - P.e[1], n.n[2] - P.e[2]), 1e-9); const prio = 1 + off * 4 + (n.d / Math.max(high, 1e-6)) * 0.1;
      if (n.state === 3 && n.again && now > n.again) { n.again = 0; n.tries = 2; n.state = 0; }
      if (n.state === 2 && !this.live) { const k = this.#layersOf(n).filter((l) => l.state === 2).length; if (k > n.painted) n.state = 0; }
      if (n.state === 2) ready++; else { if (n.state === 3) { let a = n.p; while (a && (this.#fresh(a), a.state === 3)) a = a.p; if (a) { if (a.state === 2) ready++; else this.#want(a, prio - 0.5); } } else { this.#want(n, prio); if (n.z > 6 && !n.tex) { const t = this.#up(n); let a = n.p.p; if (!t || t.z < n.z - 2) { this.#want(a, prio * 0.3); if (n.z > 11) this.#want(a.p.p, prio * 0.2); } if (!t) { while (a.z > 4) a = a.p; this.#want(a, 0); } } } }
      for (let a = n; a; a = a.p) a.seen = this.tick;
    }
    if (this.aim) { const a = this.aim, X = mercX(a.lon), Y = mercY(a.lat); if (now > a.until) this.aim = null; else { let n = this.roots[(Math.floor(Y * 4) << 2) + Math.floor(X * 4)]; while (n.z < a.z && n.z < this.#deep(n)) { const k = n.split(), s = 2 ** (n.z + 1); n = k[(Math.floor(Y * s) & 1) * 2 + (Math.floor(X * s) & 1)]; n.seen = this.tick; n.d = 9; if (n.z >= 6 && (n.z % 2 === 0 || n.z >= a.z - 1)) { this.#want(n, 20 + (a.z - n.z)); this.path.push(n); } } if (n.p) for (const k of n.p.kids) if (k !== n) { k.d = 9; k.seen = this.tick; this.#want(k, 24); } } }
    this.wants.sort((a, b) => a.prio - b.prio); for (const n of this.wants) { if (n.state !== 0 || n.wait > now) continue; const local = !this.live && !this.day; if (!local && this.busy >= this.jobs) break; this.#start(n); if (local && this.done.length > 12) break; }
    for (const n of this.flight) if (n.asked < this.tick - 25 && n.ctl) n.ctl.abort();
    this.#finish(G.still ? 12 : this.small ? 2 : 4); this.#heights();
    // opacity: only as fast as pictures arrive, except when the globe pictures would be far too coarse anyway
    const share = list.length ? ready / list.length : 0; this.ready = share; const hurry = d < full * 0.6; if (want < this.on || G.still || hurry) this.on = hurry || G.still ? want : Math.max(want, this.on - dt * 4); else if (share > 0.7) this.on = Math.min(want, this.on + dt * 1.8); if (share < 0.2 && !hurry && this.on === 0) want = 0;
    const solid = this.on >= 0.999; this.u.alpha.value = this.on; this.u.skirtK.value = solid ? 1 : 0; const names = new Set();
    for (const s of this.slots) if (s.seen !== this.tick) s.mesh.visible = false; this.raised = 0;
    for (const n of list) {
      const s = this.#dress(n), u = s.u, m = s.mesh; this.#raise(n, s); s.seen = this.tick; m.visible = this.on > 0.002; if (s.morph < 1) s.morph = Math.min(1, s.morph + dt * 2.2); u.morph.value = smooth(0, 1, s.morph); u.skirt.value = solid ? n.w * 0.02 + 0.00004 * this.u.tall.value : 0; if (m.material.transparent === solid) m.material.transparent = !solid; m.renderOrder = solid ? 0 : 2.5;
      if (n.fade < 1) { n.fade = Math.min(1, n.fade + dt * 3.4); if (n.fade >= 1 && n.old) { this.#give(n.old); n.old = null; } } const own = n.tex ? n : this.#up(n.p) || n; this.#bind(u.a, u.boxA, own, n); u.fade.value = 1; if (n.tex && n.fade < 1) { if (n.old) { u.b.value = n.old.rt.texture; u.boxB.value.set(0, 0, 1, 1); u.fade.value = smooth(0, 1, n.fade); } else if (n.from?.tex) { this.#bind(u.b, u.boxB, n.from, n); u.fade.value = smooth(0, 1, n.fade); } }
      if (own.tex) for (const c of own.tex.credit) if (c) names.add(c); if (!u.b.value) u.b.value = u.a.value; if (!u.a.value) m.visible = false;
    }
    const line = this.on > 0.3 ? [...names].join(". ") + (this.live && this.u.tall.value > 0.5 ? (names.size ? ". " : "") + HEIGHTS.credit : "") : ""; if (line !== this.credit) { this.credit = line; G.dispatchEvent(new CustomEvent("credit", { detail: line })); }
    // the ball underneath: hidden by the ground, still there for the poles
    G.earth.renderOrder = solid ? 1 : 0; G.earth.scale.setScalar(solid ? 0.9994 : this.on > 0 ? 0.9999 : 1);
    if (this.have.size > this.keepPics && this.tick % 20 === 0) for (const n of [...this.have].sort((a, b) => a.seen - b.seen).slice(0, this.have.size - this.keepPics)) if (n.seen < this.tick - 60) { this.#give(n.tex); if (n.old) this.#give(n.old); n.tex = n.old = null; n.from = null; n.fade = 1; if (n.state === 2) n.state = 0; this.have.delete(n); }
    if (this.tick % 300 === 0) { this.#prune(this.roots); let L = this.layers.filter((l) => l.state === 2).sort((a, b) => a.seen - b.seen); const most = this.small ? 4 : 9; for (const l of L.slice(0, Math.max(0, L.length - most))) if (now - l.seen > 8000) { l.tex.dispose(); l.tex.image.close?.(); l.ratio.dispose(); l.tex = null; l.state = 0; } }
    const S = this.stats; S.tiles = list.length; S.loading = this.busy + this.done.length + this.wants.length; S.ready = share; S.pictures = this.have.size; S.ms = mix(S.ms, performance.now() - t0, 0.1);
  }
  #bind(tex, box, from, n) { if (!from.tex) { tex.value = null; return; } tex.value = from.tex.rt.texture; const s = 2 ** (from.z - n.z), x = n.x * s - from.x, y = n.y * s - from.y; box.value.set(x, 1 - y - s, s, s); }
  #prune(list) { let live = false; for (const n of list) { const k = n.kids ? this.#prune(n.kids) : false; if (n.kids && !k) n.kids = null; if (k || n.tex || n.slot || n.state === 1 || n.seen > this.tick - 600) live = true; } return live; }
  #light(P, high) {
    const G = this.G, u = this.u, deg = Math.asin(clamp((P.e[0] * G.u.sun.value.x + P.e[1] * G.u.sun.value.y + P.e[2] * G.u.sun.value.z) / P.E, -1, 1)) / RAD, eff = mix(deg, Math.min(deg, -17), G.dark), c = { zen: u.zen.value, hor: u.hor.value, sunny: u.sunny.value }; sky(eff, c);
    u.tall.value = 1 - smooth(0.05, 0.1, high); if (this.wasTall !== u.tall.value) { this.wasTall = u.tall.value; if (this.tick % 4 === 0 || u.tall.value === 0 || u.tall.value === 1) this.high.version++; }
    u.high.value = high * 796.4; u.low.value = 1 - smooth(Math.log(0.02), Math.log(0.12), Math.log(Math.max(high, 1e-7))); u.lampK.value = mix(0, 1, smooth(Math.log(0.006), Math.log(0.07), Math.log(Math.max(high, 1e-7)))); u.wide.value = smooth(Math.log(0.002), Math.log(0.03), Math.log(Math.max(high, 1e-7))); u.eyeN.value.set(P.e[0] / P.E, P.e[1] / P.E, P.e[2] / P.E);
    const w = G.cam.matrixWorldInverse; u.sunV.value.copy(G.u.sun.value).transformDirection(w); u.upV.value.copy(u.eyeN.value).transformDirection(w); this.sky.frame(u.low.value, G.cam); this.skyDeg = eff;
  }
}
/** The same colour change the globe pictures get, for matching close-ups to them. */
function grade(r, g, b) { const w = smooth(0.015, 0.11, b - r), l = r * 0.25 + g * 0.35 + b * 0.4, f = (d, a, c) => Math.pow(mix(d, l * a + d * c, w * 0.72), 1.03) * 1.1; return [f(r, 0.42, 0.1), f(g, 0.8, 0.22), f(b, 1.12, 0.22)]; }
