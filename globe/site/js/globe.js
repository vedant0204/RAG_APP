// The Earth: pictures, light, air, stars, sea lanes and ships. Everything you see behind the words.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth, wrap, vec, place, km, sunAt, turn } from "./geo.js";
import { Ground } from "./ground.js";
import { EARTH } from "./ground-high.js";
import { tint } from "./ground-air.js";

const url = (f) => new URL(`../${f}`, import.meta.url).href;
const HASH = `float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}`;
const EARTH_V = `varying vec2 vUv; varying vec3 vN; varying vec3 vP; void main(){ vUv=uv; vN=normalize(position); vP=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(vP,1.); }`;
const EARTH_F = `
precision highp float; ${HASH}
uniform sampler2D dayT, nightT, cloudT, whereT, stateT; uniform vec3 sun; uniform float dark, cloud, near, fade, seen; uniform vec4 box;
varying vec2 vUv; varying vec3 vN; varying vec3 vP;
void main(){
  vec3 n=normalize(vN), v=normalize(cameraPosition-vP); float s=dot(n,sun);
  #ifdef TILE
    vec2 q=clamp((vUv-box.xy)/box.zw,.0006,.9994); vec3 d=texture2D(dayT,vec2(q.x,.5+q.y*.5)).rgb, l=texture2D(dayT,vec2(q.x,clamp(q.y*.5,.0004,.4996))).rgb; vec3 halo=l;
  #else
    vec3 d=texture2D(dayT,vUv).rgb, l=texture2D(nightT,vUv).rgb, halo=texture2D(nightT,vUv,2.6).rgb;
  #endif
  float day=smoothstep(-.12,.16,s)*(1.-dark), dusk=smoothstep(-.16,.0,s)*(1.-smoothstep(.0,.3,s))*(1.-dark);
  // day side
  float water=smoothstep(.015,.11,d.b-d.r); vec3 g=mix(d,vec3(dot(d,vec3(.25,.35,.40)))*vec3(.42,.80,1.12)+d*vec3(.10,.22,.22),water*.72); g=mix(vec3(dot(g,vec3(.3,.59,.11))),g,1.08); g=pow(g,vec3(1.04))*1.12;
  vec3 col=g*(.05+1.05*pow(max(s,0.),.72)); col=mix(col,col*vec3(1.22,.83,.62),dusk*.85);
  vec3 h=normalize(sun+v); float nh=max(dot(n,h),0.); float spec=pow(nh,7.)*.035+pow(nh,26.)*.055+pow(nh,120.)*.05; float id=texture2D(whereT,vUv).r*255.; float sea=1.-step(.5,id); col+=vec3(1.,.95,.86)*spec*sea*max(s,0.)*day;
  // clouds and the shadow they throw
  float c=texture2D(cloudT,vUv).r*cloud; float sh=texture2D(cloudT,vUv+vec2(.0012,.0009)).r*cloud; col*=1.-sh*.42*day; vec3 cc=mix(vec3(1.,.74,.56),vec3(.97,.985,1.),smoothstep(.02,.34,s))*(.06+.98*pow(max(s,0.),.6)); col=mix(col,cc,c*.93);
  // night side: ground by starlight, then the lamps of every town
  vec4 st=texture2D(stateT,vec2((id+.5)/256.,.5)); float lamps=max(0.,l.r-l.b*.42-.035), glow=max(0.,halo.r-halo.b*.42-.05); lamps=lamps*lamps*1.5+lamps*.85;
  float keep=st.r, ember=smoothstep(1.,.35,keep); vec3 warm=mix(vec3(1.,.55,.22),vec3(1.,.90,.72),clamp(lamps*1.25,0.,1.)); warm=mix(warm,vec3(1.,.20,.07),ember*.85);
  vec3 ground=d*mix(vec3(.060,.078,.115),vec3(.022,.040,.068),water)*(1.+dark*.8);
  vec3 night=ground+warm*(1.-exp(-(lamps*1.75+glow*.40)))*1.12*mix(.05,1.,keep)*(1.-c*.72)+vec3(.05,.065,.09)*c*(1.-dark);
  col=mix(night,col,day);
  // the country in focus
  col+=vec3(.10,.17,.20)*st.g*mix(1.,.38,dark)*(1.-near);
  // air seen edge-on
  float rim=pow(1.-max(dot(n,v),0.),3.4); col+=mix(vec3(.95,.42,.17),vec3(.36,.60,.95),smoothstep(-.02,.30,s))*rim*(smoothstep(-.18,.22,s)*(1.-dark))*.62; col+=vec3(.10,.24,.30)*rim*mix(.34,.0,day);
  gl_FragColor=vec4(col+(hash(gl_FragCoord.xy)-.5)/255.,fade);
}`;
const AIR_V = `varying vec3 vP; void main(){ vP=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(vP,1.); }`;
const AIR_F = `precision highp float; ${HASH} uniform vec3 sun; uniform float dark,thin; varying vec3 vP;
void main(){ vec3 o=cameraPosition,d=normalize(vP-o); float t=-dot(o,d); vec3 p=o+d*t; float b=length(p); vec3 n=p/b; float s=dot(n,sun), h=max(b-1.,0.);
  float a=exp(-h*70.)*.80+exp(-h*20.)*.13; a*=smoothstep(1.13,1.0,b); float lit=smoothstep(-.32,.30,s)*(1.-dark);
  vec3 c=mix(vec3(1.,.46,.20),vec3(.40,.65,.98),smoothstep(-.12,.26,s))*lit; float glow=exp(-h*85.)*.26; c=c*a+vec3(.16,.40,.42)*glow*(1.-lit);
  gl_FragColor=vec4((c+(hash(gl_FragCoord.xy)-.5)/255.)*thin,1.); }`;
const LINE_V = `attribute vec3 p0,p1; attribute float w0,w1; uniform vec2 size; uniform float turnTo,wide,lift; varying float vSide,vW,vLost,vGain; varying vec3 vP;
void main(){ vec4 a=projectionMatrix*viewMatrix*vec4(p0*lift,1.), b=projectionMatrix*viewMatrix*vec4(p1*lift,1.); vec2 A=a.xy/a.w*size, B=b.xy/b.w*size; vec2 d=B-A; float L=max(length(d),1e-4); d/=L;
  float w=mix(w0,w1,turnTo); vW=w; vLost=clamp((w0-w1)/max(w0,.02),0.,1.)*turnTo; vGain=clamp((w1-w0)/max(w1,.02),0.,1.)*turnTo; float px=(max(w,w0*vLost*.75)*wide+1.2);
  vec4 e=position.x<.5?a:b; vP=position.x<.5?p0:p1; if(a.w<.0||b.w<.0||max(w0,w1)<.035){gl_Position=vec4(2.,2.,2.,1.);return;}
  vec2 off=vec2(-d.y,d.x)*position.y*px+d*(position.x*2.-1.)*.4; vSide=position.y; e.xy+=off/size*e.w; gl_Position=e; }`;
const LINE_F = `precision highp float; uniform float power,turnTo; uniform vec3 base; varying float vSide,vW,vLost,vGain; varying vec3 vP;
void main(){ float f=1.-abs(vSide); f=f*f*.55+smoothstep(.45,1.,f)*.75; vec3 v=normalize(cameraPosition-vP); float edge=smoothstep(.02,.28,dot(normalize(vP),v));
  vec3 c=mix(base,vec3(1.,.85,.52),smoothstep(.12,.6,vGain)); float a=(.05+vW*.95)*f*smoothstep(.03,.10,vW); a=mix(a,(.10+vW)*f*1.25,vGain); vec3 lost=vec3(1.,.20,.12); c=mix(c,lost,smoothstep(.25,.9,vLost)); a=mix(a,f*.30,smoothstep(.25,.9,vLost)); gl_FragColor=vec4(c*a*power*edge,1.); }`;
const DOT_V = `attribute vec4 tint; attribute float big; uniform float dpr,scale; varying vec4 vC; void main(){ vec4 p=viewMatrix*vec4(position,1.); gl_Position=projectionMatrix*p; float e=smoothstep(.0,.22,dot(normalize(position),normalize(cameraPosition-position))); vC=vec4(tint.rgb,tint.a*e); gl_PointSize=big*scale*dpr; }`;
const DOT_F = `precision mediump float; varying vec4 vC; void main(){ float r=length(gl_PointCoord-.5)*2.; float a=smoothstep(1.,.0,r); a=a*a*.55+smoothstep(.42,.22,r); gl_FragColor=vec4(vC.rgb*vC.a*a,1.); }`;
const THIN_V = `varying vec3 vP; void main(){ vP=position; gl_Position=projectionMatrix*viewMatrix*vec4(position,1.); }`;
const THIN_F = `precision mediump float; uniform vec3 ink; uniform float power; varying vec3 vP; void main(){ float e=smoothstep(.0,.35,dot(normalize(vP),normalize(cameraPosition-vP))); gl_FragColor=vec4(ink*power*e,1.); }`;

export class Globe extends EventTarget {
  constructor(canvas, { small = false, still = false, live, close } = {}) {
    super(); this.canvas = canvas; this.small = small; this.still = still;
    this.gl = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance", alpha: false }); this.gl.outputColorSpace = T.LinearSRGBColorSpace; this.gl.setClearColor(0, 1); this.gl.autoClear = true;
    this.scene = new T.Scene(); this.cam = new T.PerspectiveCamera(32, 1, 0.01, 120);
    this.at = { lat: 14, lon: 60, alt: 4.2, head: 0, pitch: null }; this.goal = null; this.spin = [0, 0]; this.zoomTo = null; this.shift = [0, 0]; this.shiftTo = [0, 0]; this.dark = 0; this.darkTo = 0; this.time = () => Date.now(); this.idle = !still;
    this.max = 3.4; this.min = 120 / EARTH; this.low = false; this.lift = 0; this.raise = 0; this.high = 0; this.daylight = 1; this.rider = null; this.ease = 900; this.pics = new Map(); this.pose = null; this.turning = 0; this.tiles = new Map(); this.ships = []; this.day = 0; this.moved = true; this.extras = [];
    this.state = new Uint8Array(256 * 4).fill(0); for (let i = 0; i < 256; i++) this.state[4 * i] = 255; this.keep = new Float32Array(256).fill(1); this.keepTo = new Float32Array(256).fill(1); this.focus = new Float32Array(256); this.focusTo = new Float32Array(256);
    this.options = { live, close }; this.#listen();
  }
  async load() {
    const L = new T.TextureLoader(), s = this.small ? "_s" : "", aniso = Math.min(8, this.gl.capabilities.getMaxAnisotropy());
    const tex = async (f, near) => { const t = await L.loadAsync(url(f)); t.colorSpace = T.NoColorSpace; t.wrapS = T.RepeatWrapping; if (near) { t.minFilter = t.magFilter = T.NearestFilter; t.generateMipmaps = false; } else t.anisotropy = aniso; return t; };
    const [day, night, clouds, where, coast, border] = await Promise.all([tex(`img/day${s}.webp`), tex(`img/night${s}.webp`), tex(`img/clouds${s}.webp`), tex("img/where.png", true), this.#lines("coast.json"), this.#lines("border.json")]);
    const st = new T.DataTexture(this.state, 256, 1, T.RGBAFormat); st.needsUpdate = true; this.stateT = st;
    this.dayT = day; this.nightT = night; this.aniso = aniso;
    this.u = { haze: { value: new T.Color() }, hazeK: { value: 0 }, tint: { value: new T.Color(1, 1, 1) }, thin: { value: 1 }, sun: { value: new T.Vector3(1, 0, 0) }, dark: { value: 0 }, cloud: { value: 1 }, near: { value: 0 }, seen: { value: 0 }, cloudT: { value: clouds }, whereT: { value: where }, stateT: { value: st }, nightT: { value: night } };
    const mat = (day, box, tile) => new T.ShaderMaterial({ vertexShader: EARTH_V, fragmentShader: EARTH_F, defines: tile ? { TILE: 1 } : {}, uniforms: { ...this.u, dayT: { value: day }, box: { value: box }, fade: { value: tile ? 0 : 1 } }, transparent: !!tile, depthWrite: !tile });
    this.mat = mat; this.earth = new T.Mesh(new T.SphereGeometry(1, 256, 128), mat(day, new T.Vector4(0, 0, 1, 1))); this.scene.add(this.earth);
    const air = new T.Mesh(new T.SphereGeometry(1.14, 128, 64), new T.ShaderMaterial({ vertexShader: AIR_V, fragmentShader: AIR_F, uniforms: this.u, side: T.BackSide, blending: T.AdditiveBlending, transparent: true, depthWrite: false })); air.renderOrder = -1; this.scene.add(air);
    const thin = (g, ink) => { const m = new T.LineSegments(g, new T.ShaderMaterial({ vertexShader: THIN_V, fragmentShader: THIN_F, uniforms: { ink: { value: new T.Color(...ink) }, power: { value: 0 } }, transparent: true, blending: T.AdditiveBlending, depthWrite: false })); m.renderOrder = 3; m.frustumCulled = false; this.scene.add(m); return m; };
    this.thin = thin; this.coast = thin(coast, [0.62, 0.80, 0.88]); this.border = thin(border, [0.86, 0.90, 0.95]);
    const c = document.createElement("canvas"); c.width = where.image.width; c.height = where.image.height; const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(where.image, 0, 0); const px = x.getImageData(0, 0, c.width, c.height).data; this.map = { w: c.width, h: c.height, id: new Uint8Array(c.width * c.height) }; for (let i = 0; i < this.map.id.length; i++) this.map.id[i] = px[4 * i];
    this.#stars(); fetch(url("data/sharp.json")).then((r) => r.json()).then((x) => (this.sharp = new Set(x))).catch(() => {});
    this.ground = new Ground(this, this.options); this.u.haze = this.ground.u.hor; this.ground.load(); return this;
  }
  countryAt(lat, lon) { const m = this.map; return m.id[clamp(Math.floor(((90 - lat) / 180) * m.h), 0, m.h - 1) * m.w + clamp(Math.floor(((wrap(lon) + 180) / 360) * m.w), 0, m.w - 1)] - 1; }
  async #lines(file) {
    const { packed } = await fetch(url(`data/${file}`)).then((r) => r.json()), b = Uint8Array.from(atob(packed), (c) => c.charCodeAt(0)).buffer, [n, m] = new Int32Array(b, 0, 2), head = new Int32Array(b, 8, n * 3), step = new Int16Array(b, 8 + n * 12, m); const out = []; let k = 0;
    for (let i = 0; i < n; i++) { let x = head[3 * i + 1], y = head[3 * i + 2], p = vec(y / 500, x / 500, 1.0006); for (let j = 1; j < head[3 * i]; j++) { x += step[k++]; y += step[k++]; const q = vec(y / 500, x / 500, 1.0006); out.push(...p, ...q); p = q; } }
    const g = new T.BufferGeometry(); g.setAttribute("position", new T.BufferAttribute(new Float32Array(out), 3)); return g;
  }
  async #stars() {
    const s = await fetch(url("data/stars.json")).then((r) => r.json()), p = [], c = [], b = [];
    for (const [ra, dec, mag, bv] of s) { p.push(...vec(dec, ra, 60)); const t = clamp((bv + 0.2) / 1.8, 0, 1), a = clamp(1.3 - mag * 0.15, 0.3, 1); c.push(mix(0.68, 1, smooth(0, 0.45, t)), mix(0.8, 0.8, t), mix(1, 0.62, t), a); b.push(clamp(5.4 - mag * 0.62, 1.9, 7)); }
    const g = new T.BufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute(p, 3)); g.setAttribute("tint", new T.Float32BufferAttribute(c, 4)); g.setAttribute("big", new T.Float32BufferAttribute(b, 1));
    const m = new T.ShaderMaterial({ vertexShader: DOT_V.replace(/float e=[^;]+;/, "float e=1.;").replace("viewMatrix*vec4(position,1.)", "viewMatrix*modelMatrix*vec4(position,1.)"), fragmentShader: DOT_F, uniforms: { dpr: { value: this.dpr || 1 }, scale: { value: 1 } }, blending: T.AdditiveBlending, transparent: true, depthWrite: false }); this.sky = new T.Points(g, m); this.sky.frustumCulled = false; this.sky.renderOrder = -2; this.scene.add(this.sky);
    new T.TextureLoader().load(url("img/milky.webp"), (x) => { const m = new T.Mesh(new T.SphereGeometry(62, 48, 24), new T.ShaderMaterial({ vertexShader: "varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }", fragmentShader: `precision highp float; ${HASH} uniform sampler2D t; varying vec2 vUv; void main(){ float a=texture2D(t,vUv).r; gl_FragColor=vec4(vec3(.50,.58,.76)*a*.23+(hash(gl_FragCoord.xy)-.5)/255.,1.); }`, uniforms: { t: { value: x } }, side: T.BackSide, blending: T.AdditiveBlending, transparent: true, depthWrite: false })); m.renderOrder = -3; m.frustumCulled = false; this.sky.add(m); });
  }
  // ---- sea lanes and ships ----
  sea({ lon, lat, a, b, load }) {
    const P = [], Q = [], id = []; this.nodes = { lon, lat }; this.peak = Math.max(...load);
    for (let e = 0; e < a.length; e++) { const A = [lat[a[e]], lon[a[e]]], B = [lat[b[e]], lon[b[e]]], n = Math.max(1, Math.ceil(km(A, B) / 220)); let p = vec(...A), end = vec(...B); const d = Math.acos(clamp(p[0] * end[0] + p[1] * end[1] + p[2] * end[2], -1, 1)), s0 = Math.sin(d) || 1, start = p; for (let i = 1; i <= n; i++) { const u = Math.sin((1 - i / n) * d) / s0, v = Math.sin((i / n) * d) / s0, q = i === n || d < 1e-5 ? end : [start[0] * u + end[0] * v, start[1] * u + end[1] * v, start[2] * u + end[2] * v]; P.push(...p); Q.push(...q); id.push(e); p = q; } }
    const g = new T.InstancedBufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute("p0", new T.InstancedBufferAttribute(new Float32Array(P), 3)); g.setAttribute("p1", new T.InstancedBufferAttribute(new Float32Array(Q), 3));
    this.lanes = { id, w0: new T.InstancedBufferAttribute(new Float32Array(id.length), 1), w1: new T.InstancedBufferAttribute(new Float32Array(id.length), 1) }; g.setAttribute("w0", this.lanes.w0); g.setAttribute("w1", this.lanes.w1); g.instanceCount = id.length;
    const m = (this.web = new T.Mesh(g, new T.ShaderMaterial({ vertexShader: LINE_V, fragmentShader: LINE_F, uniforms: { size: { value: new T.Vector2(1, 1) }, turnTo: { value: 0 }, wide: { value: 3 }, lift: { value: 1.0012 }, power: { value: 0 }, base: { value: new T.Color(0.42, 0.72, 0.86) } }, transparent: true, blending: T.AdditiveBlending, depthWrite: false, side: T.DoubleSide }))); m.frustumCulled = false; m.renderOrder = 4; this.scene.add(m); this.traffic(load, load); this.resize();
  }
  /** How busy each lane is, before and after; the picture moves from one to the other. */
  traffic(before, after) {
    const top = Math.max(...before, 1), f = (x) => Math.pow(x / top, 0.55), { id, w0, w1 } = this.lanes; for (let i = 0; i < id.length; i++) { w0.array[i] = f(before[id[i]]); w1.array[i] = f(after[id[i]]); } w0.needsUpdate = w1.needsUpdate = true; this.turnTo = 0; this.web.material.uniforms.turnTo.value = 0;
  }
  /** Puts ships on the water. Each stream gets ships in proportion to its tonnes. */
  fleet(streams, count = 1500) {
    const all = streams.reduce((s, x) => s + x.t * x.km, 0), way = (path) => { const n = path.length, xyz = new Float32Array(n * 3), at = new Float32Array(n); for (let i = 0; i < n; i++) { const k = path[i], p = vec(this.nodes.lat[k], this.nodes.lon[k], 1.0022); xyz.set(p, 3 * i); if (i) at[i] = at[i - 1] + km([this.nodes.lat[path[i - 1]], this.nodes.lon[path[i - 1]]], [this.nodes.lat[k], this.nodes.lon[k]]); } return { xyz, at, km: at[n - 1] }; };
    this.ships = []; for (const s of streams) { const n = (count * s.t * s.km) / all, k = Math.floor(n) + (Math.random() < n % 1 ? 1 : 0); if (!k) continue; const w = way(s.path), w2 = s.path2 ? way(s.path2) : null; let fork = 0; if (w2) { const m = Math.min(s.path.length, s.path2.length); while (fork < m - 1 && s.path[fork + 1] === s.path2[fork + 1]) fork++; fork = w.at[fork]; } for (let i = 0; i < k; i++) this.ships.push({ s, w, w2, fork, stop: s.stop, x: Math.random() * w.km, hold: Math.random() * 420, i: 0, on: w, state: 0, size: 2.1 + Math.min(2.2, Math.sqrt(s.t / 6e3)) }); }
    const N = Math.max(this.ships.length, 1); if (this.boats) { this.scene.remove(this.boats); this.boats.geometry.dispose(); } const g = new T.BufferGeometry(); this.pos = new T.BufferAttribute(new Float32Array(N * 3), 3); this.tint = new T.BufferAttribute(new Float32Array(N * 4), 4); g.setAttribute("position", this.pos); g.setAttribute("tint", this.tint); g.setAttribute("big", new T.BufferAttribute(Float32Array.from(this.ships, (s) => s.size), 1));
    this.boats = new T.Points(g, new T.ShaderMaterial({ vertexShader: DOT_V, fragmentShader: DOT_F, uniforms: { dpr: { value: this.dpr }, scale: { value: 1.5 } }, blending: T.AdditiveBlending, transparent: true, depthWrite: false })); this.boats.frustumCulled = false; this.boats.renderOrder = 5; this.scene.add(this.boats); this.#sail(0, true);
  }
  #sail(days, first) {
    const P = this.pos?.array, C = this.tint?.array; if (!P) return; const speed = 580, blocked = this.blocked;
    this.ships.forEach((h, n) => {
      const go = days * speed * (h.on.km < 2500 ? 0.7 : 1);
      if (h.state === 2) return; // gone: arrived, and none follow
      if (blocked && h.stop >= 0 && h.state === 0) { h.state = h.x > h.stop ? 3 : h.w2 ? (h.x <= h.fork ? 4 : 5) : 1; if (h.state === 4) { h.on = h.w2; h.i = 0; } if (h.state === 1) h.x = Math.max(h.x, Math.max(0, h.stop - 30 - h.hold) - Math.random() * 380); }
      if (h.state === 1) { const end = Math.max(0, h.stop - 30 - h.hold); if (h.x < end) h.x = Math.min(end, h.x + go); } // waits outside the closed strait
      else if (h.state === 5) { h.x -= go; if (h.x <= h.fork) { h.state = 4; h.on = h.w2; h.i = 0; } } // turns back to the fork, then takes the long way
      else { h.x += go; if (h.x >= h.on.km) { if (h.state === 3) { if (h.w2) { h.state = 4; h.on = h.w2; h.x = 0; h.i = 0; } else { h.state = 2; C[4 * n + 3] = 0; return; } } else { h.x %= h.on.km; h.i = 0; } } }
      const { at, xyz } = h.on; let i = h.i; if (at[i] > h.x) i = 0; while (i < at.length - 2 && at[i + 1] < h.x) i++; h.i = i; const f = clamp((h.x - at[i]) / (at[i + 1] - at[i] || 1), 0, 1); let x = mix(xyz[3 * i], xyz[3 * i + 3], f), y = mix(xyz[3 * i + 1], xyz[3 * i + 4], f), z = mix(xyz[3 * i + 2], xyz[3 * i + 5], f); const r = 1.0022 / Math.hypot(x, y, z); P[3 * n] = x * r; P[3 * n + 1] = y * r; P[3 * n + 2] = z * r;
      const end = Math.min(1, h.x / 150, (h.on.km - h.x) / 150), late = h.state === 4 || h.state === 5; C[4 * n] = h.state === 1 ? 1 : late ? 1 : 0.8; C[4 * n + 1] = h.state === 1 ? 0.27 : late ? 0.82 : 0.95; C[4 * n + 2] = h.state === 1 ? 0.18 : late ? 0.5 : 1; C[4 * n + 3] = h.state === 1 ? 0.95 : 0.82 * end + 0.05;
    });
    this.pos.needsUpdate = this.tint.needsUpdate = true;
  }
  /** Lets ships that were caught by a closure start again as normal. */
  free() { this.blocked = false; }
  // ---- what the view shows ----
  lights(values) { this.keepTo.fill(1); if (values) for (const [i, v] of values) this.keepTo[i + 1] = v; }
  pick(country) { this.focusTo.fill(0); if (country >= 0 && country < 254) this.focusTo[country + 1] = 1; }
  resize() {
    const w = this.canvas.clientWidth || innerWidth, h = this.canvas.clientHeight || innerHeight; this.w = w; this.h = h; this.dpr = Math.max(0.6, Math.min(devicePixelRatio || 1, this.small ? 1.75 : 1.5) * (this.fineness ?? 1)); this.gl.setPixelRatio(this.dpr); this.gl.setSize(w, h, false); this.cam.aspect = w / h; this.web?.material.uniforms.size.value.set(w / 2, h / 2); for (const m of [this.sky, this.boats]) if (m) m.material.uniforms.dpr.value = this.dpr; this.moved = true;
    this.home = 3.05 * Math.max(1, (0.98 * h) / w); this.max = this.home * 1.6; if (!this.pose) this.#place(0);
  }
  // ---- the camera ----
  /** The tilt when nobody chose one: none from far away, 40 degrees over a country, 54 near the ground. */
  #lean(alt) { return 40 * (1 - smooth(0.12, 0.62, alt)) + 14 * (1 - smooth(Math.log(4e-4), Math.log(0.012), Math.log(alt))); }
  /** The most tilt that still makes a picture at this height. */
  #most(alt) { const l = Math.log(alt); return mix(mix(mix(18, 42, 1 - smooth(Math.log(1.2), Math.log(3.2), l)), 62, 1 - smooth(Math.log(0.3), Math.log(1.2), l)), 86, 1 - smooth(Math.log(0.02), Math.log(0.3), l)); }
  /** Degrees away from straight down, as the camera stands now. */
  get tilt() { return this.at.pitch == null ? this.#lean(this.at.alt) : clamp(this.at.pitch, 0, this.#most(this.at.alt)); }
  #lens(alt) { return mix(42, 32, smooth(Math.log(5e-4), Math.log(2e-2), Math.log(alt))); }
  /** Where the camera stands for the place looked at: eye, right, up, forward, in doubles. */
  #rig(raise = this.raise) {
    const { lat, lon, alt } = this.at, a = lat * RAD, b = lon * RAD, h = (this.at.head || 0) * RAD, p = this.tilt * RAD, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), ch = Math.cos(h), sh = Math.sin(h), cp = Math.cos(p), sp = Math.sin(p), U = [ca * cb, sa, -ca * sb], N = [-sa * cb, ca, sa * sb], E = [-sb, 0, -cb], H = [0, 1, 2].map((i) => N[i] * ch + E[i] * sh), r = [0, 1, 2].map((i) => E[i] * ch - N[i] * sh);
    const T0 = U.map((x) => x * (1 + this.lift)); let e = T0.map((x, i) => x + alt * (cp * U[i] - sp * H[i])), f = [0, 1, 2].map((i) => sp * H[i] - cp * U[i]);
    if (raise > 0) { const L = Math.hypot(...e), k = 1 + raise / L; e = e.map((x) => x * k); f = T0.map((x, i) => x - e[i]); const l = Math.hypot(...f); f = f.map((x) => x / l); }
    return { e, r, f, u: cross(r, f), U, H, fov: this.#lens(alt) };
  }
  /** Puts the numbers of the picture's edges into a pose. */
  #edges(q) { const t = Math.tan((q.fov * RAD) / 2), a = this.w / this.h, X = 2 / this.w, Y = 2 / this.h; q.tx = t * a; q.ty = t; q.x0 = (this.shift[0] * X - 1) * t * a; q.x1 = q.x0 + 2 * t * a; q.y1 = (1 - this.shift[1] * Y) * t; q.y0 = q.y1 - 2 * t; return q; }
  #ray(q, x, y) { const X = mix(q.x0, q.x1, x / this.w), Y = mix(q.y1, q.y0, y / this.h), d = [0, 1, 2].map((i) => q.f[i] + q.r[i] * X + q.u[i] * Y), l = Math.hypot(...d); return d.map((v) => v / l); }
  #ground(p) { if (!this.ground?.u.tall.value) return 0; const [la, lo] = place(p); return this.ground.heightAt(la, lo) / EARTH; }
  #place(dt) {
    const c = this.cam; let q = this.#edges(this.#rig(0)); const E0 = Math.hypot(...q.e);
    // never into a hill: at least 25 metres above it, moved up softly, 12 metres without waiting
    let need = -1, hard = -1; if (E0 - 1 < 0.003) { const g = this.#ground(q.e); need = 1 + g + 25 / EARTH - E0; hard = 1 + g + 12 / EARTH - E0; } const to = Math.max(0, need); this.raise = this.still ? to : Math.max(0, hard, mix(this.raise, to, 1 - Math.exp(-(to > this.raise ? 9 : 1.6) * dt))); if (this.raise < 1e-8) this.raise = 0; if (this.raise) q = this.#edges(this.#rig());
    this.#set(q);
  }
  /** Gives a pose to the three.js camera. */
  #set(q, near) {
    const c = this.cam, was = this.pose; q.E = Math.hypot(...q.e); [q.lat, q.lon] = place(q.e); const over = Math.max(q.E - 1 - this.#ground(q.e), 1e-6); this.high = over * EARTH; this.pose = q; this.eye = q.e;
    c.position.set(...q.e); c.up.set(...q.u); c.quaternion.setFromRotationMatrix(BASIS.makeBasis(V1.set(...q.r), V2.set(...q.u), V3.set(-q.f[0], -q.f[1], -q.f[2]))); c.fov = q.fov; c.near = near ? near / EARTH : clamp(Math.min(over, this.at.alt) * 0.05, 4e-7, 1); c.far = 130; c.setViewOffset(this.w, this.h, this.shift[0], this.shift[1], this.w, this.h); c.updateMatrixWorld(); this.vp = VP.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse).elements;
    if (!was || was.fov !== q.fov || was.x0 !== q.x0 || was.y0 !== q.y0) this.moved = true; else for (let i = 0; i < 3; i++) if (was.e[i] !== q.e[i] || was.f[i] !== q.f[i] || was.r[i] !== q.r[i]) { this.moved = true; break; }
  }
  /** Where a point is on the screen, or null when it is behind the camera or behind the Earth. The point is taken as it is, with its own height. */
  spot(p) {
    const q = this.pose, e = q.e, x = p[0] - e[0], y = p[1] - e[1], z = p[2] - e[2], w = x * q.f[0] + y * q.f[1] + z * q.f[2]; if (w <= 1e-9) return null;
    if (p[0] * e[0] + p[1] * e[1] + p[2] * e[2] < 1) { const a = x * x + y * y + z * z, b = x * e[0] + y * e[1] + z * e[2], t = -b / a; if (t > 0 && t < 1 && q.E * q.E - (b * b) / a < 0.99999) return null; }
    return [(((x * q.r[0] + y * q.r[1] + z * q.r[2]) / w - q.x0) / (q.x1 - q.x0)) * this.w, ((q.y1 - (x * q.u[0] + y * q.u[1] + z * q.u[2]) / w) / (q.y1 - q.y0)) * this.h];
  }
  /** A point on the ground as it is drawn, `up` metres above it. */
  put(lat, lon, up = 0) { return vec(lat, lon, 1 + (this.heightAt(lat, lon) + up) / EARTH); }
  /** Like spot, for things that lie on the ground: whatever height the point was given, it is set on the drawn ground first. */
  spotOn(p, up = 0) { if (this.high > 6e5) return this.spot(p); const l = Math.hypot(p[0], p[1], p[2]), k = (1 + this.#ground(p) + up / EARTH) / l; return this.spot([p[0] * k, p[1] * k, p[2] * k]); }
  heightAt(lat, lon) { return this.ground ? this.ground.heightAt(lat, lon) : 0; }
  /** First point of the ground along a ray, hills included. */
  #hit(e, d) {
    const E2 = dot(e, e), b = dot(e, d), ball = (R) => { const c = E2 - R * R, D = b * b - c; if (D < 0) return -1; const s = Math.sqrt(D); return c >= 0 ? (b < 0 ? c / (-b + s) : -1) : -b + s; }, at = (t) => [e[0] + d[0] * t, e[1] + d[1] * t, e[2] + d[2] * t], tall = this.ground?.u.tall.value > 0;
    if (!tall) { const t = ball(1); return t < 0 ? null : at(t); }
    const top = 1 + 9000 / EARTH, E = Math.sqrt(E2); let t = E > top ? ball(top) : 0; if (t < 0) return null; let last = t;
    for (let i = 0; i < 260; i++) { const p = at(t), r = Math.hypot(...p), c = r - 1 - this.#ground(p); if (c <= 0) { let lo = last, hi = t; for (let k = 0; k < 40 && hi - lo > 1e-12; k++) { const m = (lo + hi) / 2, q = at(m); if (Math.hypot(...q) - 1 - this.#ground(q) > 0) lo = m; else hi = m; } return at(hi); } if (r > top && dot(p, d) > 0) return null; last = t; t += Math.max(c * 0.6, 2e-7 + t * 0.002); } return null;
  }
  /** The place under a point of the screen, or null when it is sky. */
  under(x, y) { const p = this.#under(x, y); return p && place(p); }
  #under(x, y) { const q = this.pose; return this.#hit(q.e, this.#ray(q, x, y)); }
  /** Moves the place looked at until point P of the ground lies under (x, y) again. */
  #keep(P, x, y) {
    const R = Math.hypot(...P); for (let i = 0; i < 14; i++) {
      const q = this.#edges(this.#rig()), d = this.#ray(q, x, y), e = q.e, b = dot(e, d), c = dot(e, e) - R * R, D = b * b - c; let t = D < 0 ? Math.max(0, -b) : c >= 0 ? (b < 0 ? c / (-b + Math.sqrt(D)) : 0) : -b + Math.sqrt(D), Q = [e[0] + d[0] * t, e[1] + d[1] * t, e[2] + d[2] * t]; const l = Math.hypot(...Q), k = cross(Q, P), s = Math.hypot(...k), co = dot(Q, P); let a = Math.atan2(s, co); if (a < 1e-13 || s === 0) break; a = Math.min(a, 0.4); if (D < 0) a = Math.min(a, 0.12); if (!(l > 0)) break;
      const n = k.map((v) => v / s), U = q.U, m = cross(n, U), g = dot(n, U) * (1 - Math.cos(a)), V = U.map((v, j) => v * Math.cos(a) + m[j] * Math.sin(a) + n[j] * g), [la, lo] = place(V); this.at.lat = clamp(la, -84, 84); this.at.lon = lo; if (a < this.at.alt * 1e-7) break;
    } this.moved = true;
  }
  /** Moves over the ground by dots of the screen, whatever the heading. */
  #slide(dx, dy, reach = 1) { const q = this.#rig(), k = (this.at.alt * Math.tan((q.fov * RAD) / 2) * 2 * reach) / this.h, a = -dx * k, b = (dy * k) / Math.max(0.35, Math.cos(this.tilt * RAD)), V = q.U.map((v, i) => v + q.r[i] * a + q.H[i] * b), [la, lo] = place(V); this.at.lat = clamp(la, -84, 84); this.at.lon = lo; this.moved = true; }
  /** Turns the view (degrees). Used by right-drag, two fingers and Shift with the arrow keys. */
  turn(head, pitch) { const a = this.at; a.head = wrap((a.head || 0) + head); if (pitch) a.pitch = clamp(this.tilt + pitch, 0, this.#most(a.alt)); this.moved = true; }
  /** Slow turning around the place looked at. on: true, false or degrees per second. */
  orbit(on = true) { this.turning = this.still ? 0 : on === true ? 4 : +on || 0; if (this.turning) this.idle = false; }
  /** Flies to a place: up, across, down, and comes to rest softly. Resolves with true on arrival, false when something else took over. */
  fly(lat, lon, alt, ms, { head = 0, pitch = null } = {}) {
    const a = this.at; alt = clamp(alt ?? a.alt, this.min, this.max); lat = clamp(lat, -84, 84); lon = wrap(lon); this.idle = false; this.handled = false; this.turning = 0; this.spin = [0, 0]; this.zoomTo = null; this.#end(false); this.ground?.ahead(lat, lon, alt); if (this.still) { Object.assign(a, { lat, lon, alt, head, pitch }); this.goal = null; this.moved = true; return Promise.resolve(true); }
    // the way that feels shortest to the eye (van Wijk and Nuij, 2003): w = how much is seen, u = way over the ground
    const from = { ...a, head: a.head || 0 }, tilt0 = this.tilt - this.#lean(from.alt), tilt1 = pitch == null ? 0 : pitch - this.#lean(alt), dist = km([from.lat, from.lon], [lat, lon]) / 6371, A = vec(from.lat, from.lon), B = vec(lat, lon), sin = Math.sin(dist), K = 0.75, rho = 1.3, w0 = from.alt * K, w1 = alt * K, r2 = rho * rho, top = Math.max(from.alt, alt, Math.min(2.4, this.home * 0.85)); let S, way;
    if (dist > 1e-7 * 1 && dist > Math.min(w0, w1) * 1e-3) { const b0 = (w1 * w1 - w0 * w0 + r2 * r2 * dist * dist) / (2 * w0 * r2 * dist), b1 = (w1 * w1 - w0 * w0 - r2 * r2 * dist * dist) / (2 * w1 * r2 * dist), q0 = -Math.asinh(b0), q1 = -Math.asinh(b1); S = (q1 - q0) / rho; way = (s) => [(w0 * (Math.cosh(q0) * Math.tanh(rho * s + q0) - Math.sinh(q0))) / r2 / dist, (w0 * Math.cosh(q0)) / Math.cosh(rho * s + q0) / K]; }
    else { S = Math.abs(Math.log(w1 / w0)) / rho; const g = Math.sign(w1 - w0) * rho; way = (s) => [S ? s / S : 1, from.alt * Math.exp(g * s)]; }
    const D = ms || clamp(850 + S * 470, 900, 9000), T0 = performance.now(), dh = wrap(head - from.head);
    return new Promise((ok) => {
      this.landed = ok; this.goal = (now) => {
        const t = clamp((now - T0) / D, 0, 1), k = glide(t); let [u, h] = way(S * k); u = clamp(u, 0, 1); if (t >= 1) { u = 1; h = alt; } else if (h > top * 0.7) h = top * (0.7 + 0.3 * Math.tanh((h / top - 0.7) / 0.3)); if (t < 1) h = mix(h, alt, smooth(0.985, 1, k)); // very long ways: do not leave the Earth behind
        if (u >= 1) { a.lat = lat; a.lon = lon; } else if (sin < 1e-9) { a.lat = mix(from.lat, lat, u); a.lon = wrap(from.lon + wrap(lon - from.lon) * u); } else { const x = Math.sin((1 - u) * dist) / sin, y = Math.sin(u * dist) / sin, q = place([0, 1, 2].map((i) => A[i] * x + B[i] * y)); a.lat = clamp(q[0], -84, 84); a.lon = q[1]; } a.alt = h;
        a.head = wrap(from.head + dh * smooth(0.1, 1, t)); a.pitch = clamp(this.#lean(h) + tilt0 * (1 - smooth(0, 0.35, k)) + tilt1 * smooth(0.55, 1, t), 0, this.#most(h)); if (t >= 1) { a.head = wrap(head); a.pitch = pitch; this.goal = null; this.#end(true); }
      };
    });
  }
  #end(ok) { const f = this.landed; this.landed = null; f?.(ok); }
  stop() { this.goal = null; this.idle = false; this.turning = 0; this.#end(false); }
  /** The closest view that still shows something here. `low = true` lifts the limit, for places where things are built in 3D. */
  least() { if (this.low || !this.ground || this.ground.live) return this.min; return clamp((this.ground.dots(this.at.lat, this.at.lon) * 280) / EARTH, this.min, 0.055); }
  zoom(f, x, y) {
    if (this.rider) { this.dispatchEvent(new CustomEvent("zoom", { detail: f })); return; } this.stop(); this.handled = true; const a = this.at.alt; this.zoomTo = clamp((this.zoomTo ?? a) * f, Math.min(a, this.least()), this.max);
    if (x === undefined) this.zoomAt = null; else if (!this.zoomAt || Math.hypot(this.zoomAt.x - x, this.zoomAt.y - y) > 3) this.zoomAt = { x, y, P: this.#under(x, y) };
  }
  #listen() {
    const c = this.canvas, on = new Map(); let last = null, first = null, travel = 0, two = null, t0 = 0, vel = [0, 0], tv = 0, how = "";
    const pair = () => { const [a, b] = [...on.values()]; return { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, d: Math.max(20, Math.hypot(a[0] - b[0], a[1] - b[1])), a: Math.atan2(b[1] - a[1], b[0] - a[0]) / RAD }; };
    const grab = (x, y) => { const P = this.#under(x, y), e = this.pose.e, D = P ? Math.hypot(P[0] - e[0], P[1] - e[1], P[2] - e[2]) : Infinity; this.held = P && D < this.at.alt * 7 ? { P, x, y } : null; this.reach = Math.min(4, D / this.at.alt); };
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId); on.set(e.pointerId, [e.offsetX, e.offsetY]); if (!this.rider) this.stop(); this.handled = true; this.spin = [0, 0]; this.zoomTo = null; this.zoomAt = null; last = first = [e.offsetX, e.offsetY]; travel = on.size > 1 ? 99 : 0; t0 = performance.now(); vel = [0, 0]; tv = t0; how = e.button === 2 || e.ctrlKey ? "turn" : "move"; this.held = null;
      if (this.rider) return; if (on.size === 2) { two = { ...pair(), s: pair(), how: "" }; grab(two.x, two.y); } else if (how === "move" && on.size === 1) grab(e.offsetX, e.offsetY);
    });
    c.addEventListener("pointermove", (e) => {
      if (!on.has(e.pointerId)) { this.dispatchEvent(new CustomEvent("hover", { detail: [e.offsetX, e.offsetY] })); return; }
      on.set(e.pointerId, [e.offsetX, e.offsetY]); if (this.rider) { if (last) { travel += Math.abs(e.offsetX - last[0]) + Math.abs(e.offsetY - last[1]); this.dispatchEvent(new CustomEvent("turn", { detail: [e.offsetX - last[0], e.offsetY - last[1]] })); } last = [e.offsetX, e.offsetY]; return; }
      if (on.size === 2 && two) {
        const p = pair(), s = two.s, da = wrap(p.a - s.a); if (!two.how) { const up = Math.abs(p.y - s.y), wide = Math.abs(p.d - s.d); if (up > 14 && wide < up * 0.5 && Math.abs(da) < 7) { two.how = "tilt"; two.p = this.tilt + (p.y - s.y) * 0.3; } else if (wide > 10 || Math.abs(da) > 7 || Math.abs(p.x - s.x) > 14) { two.how = "zoom"; if (Math.abs(da) < 7) two.flat = s.a; } }
        if (two.how === "tilt") this.turn(0, -(p.y - two.y) * 0.3); else if (two.how === "zoom") { this.at.alt = clamp((this.at.alt * two.d) / p.d, Math.min(this.at.alt, this.least()), this.max); if (two.flat === undefined || Math.abs(da) > 9) { two.flat = undefined; this.at.head = wrap((this.at.head || 0) - wrap(p.a - two.a)); } if (this.held) { this.held.x = p.x; this.held.y = p.y; this.#keep(this.held.P, p.x, p.y); } else this.#slide(p.x - two.x, p.y - two.y, this.reach); }
        Object.assign(two, p); last = null; return;
      }
      if (!last) { last = [e.offsetX, e.offsetY]; if (on.size === 1 && how === "move") grab(...last); return; } const dx = e.offsetX - last[0], dy = e.offsetY - last[1], now = performance.now(), dt = Math.max(8, now - tv); travel += Math.abs(dx) + Math.abs(dy); last = [e.offsetX, e.offsetY]; tv = now;
      if (how === "turn") { this.turn(dx * 0.3, -dy * 0.25); return; } const a = this.at, la = a.lat, lo = a.lon; if (this.held) { this.held.x = e.offsetX; this.held.y = e.offsetY; this.#keep(this.held.P, e.offsetX, e.offsetY); } else this.#slide(dx, dy, this.reach);
      vel = [mix(vel[0], (wrap(a.lon - lo) / dt) * 1000, 0.4), mix(vel[1], ((a.lat - la) / dt) * 1000, 0.4)];
    });
    const up = (e) => { if (!on.delete(e.pointerId)) return; two = null; last = null; this.held = null; const now = performance.now(); if (e.type === "pointerup" && travel < 7 && now - t0 < 600 && e.button !== 2) this.dispatchEvent(new CustomEvent("tap", { detail: [e.offsetX, e.offsetY, e.pointerType] })); else if (now - tv < 70 && !this.still && on.size === 0 && how === "move" && !this.rider) this.spin = vel; };
    c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up); c.addEventListener("pointerleave", () => this.dispatchEvent(new CustomEvent("hover", { detail: null })));
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.zoom(Math.exp(clamp(e.deltaY * (e.deltaMode ? 24 : 1), -160, 160) * (e.ctrlKey ? 0.009 : 0.0026)), e.offsetX, e.offsetY); }, { passive: false });
    c.addEventListener("dblclick", (e) => { this.zoom(0.5, e.offsetX, e.offsetY); });
    c.addEventListener("keydown", (e) => { if (this.rider) return; const m = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (m) { e.preventDefault(); this.stop(); this.handled = true; if (e.shiftKey) this.turn(-m[0] * 6, m[1] * 5); else this.#slide(m[0] * this.h * 0.2, m[1] * this.h * 0.2); } else if (e.key === "+" || e.key === "=") this.zoom(0.7); else if (e.key === "-") this.zoom(1.4); });
  }
  /** One of the globe's own finer pictures (day above, night below in one file). state: 1 loading, 2 there, 3 failed. */
  pic(id) {
    let p = this.pics.get(id); const now = performance.now(); if (p) { p.seen = now; return p; } p = { state: 1, tex: null, seen: now }; this.pics.set(id, p);
    this.#tilePic(id).then((x) => { x.colorSpace = T.NoColorSpace; x.anisotropy = 4; p.tex = x; p.state = 2; }).catch(() => { p.state = 3; }); return p;
  }
  /** Four neighbours share one file; the last few files stay in memory. */
  async #tilePic(id) {
    const [d, k] = id.split("/"), [q, r] = k.split("_"), f = `img/${d}/p${q >> 1}_${r >> 1}.json`, P = (this.packs ||= new Map()); let p = P.get(f); P.delete(f); p ||= fetch(url(f)).then((x) => { if (!x.ok) throw new Error(f); return x.json(); }); P.set(f, p); while (P.size > (this.small ? 4 : 10)) P.delete(P.keys().next().value);
    const t = await p.catch((e) => { P.delete(f); throw e; }); if (!t[k]) throw new Error(id); const raw = atob(t[k]), b = new Uint8Array(raw.length); for (let i = 0; i < b.length; i++) b[i] = raw.charCodeAt(i); const file = new Blob([b], { type: "image/webp" });
    // unpacked beside the drawing, and handed to the graphics card one picture at a time, so that the globe never stops while it sharpens
    try { const x = new T.Texture(await createImageBitmap(file, { imageOrientation: "flipY", premultiplyAlpha: "none", colorSpaceConversion: "none" })); x.flipY = false; x.needsUpdate = true; await (this.turnOf = (this.turnOf || Promise.resolve()).then(() => new Promise((ok) => setTimeout(ok, 50)))); return x; } catch {}
    const u = URL.createObjectURL(file); return new T.TextureLoader().loadAsync(u).finally(() => URL.revokeObjectURL(u));
  }
  /** Sharper pictures for what is on the screen: 22.5 degree squares first, then 11.25 degree ones where people live. */
  #tiles() {
    const c = this.cam, want = [], now = performance.now(), alt = this.at.alt, hide = this.ground?.on > 0.999, px = (0.5 * this.h * this.dpr) / Math.tan((c.fov * RAD) / 2) / alt; // screen dots for one Earth radius at the middle
    const seek = (dir, S) => { const w = [], my = Math.floor((90 - this.at.lat) / S), mx = Math.floor((wrap(this.at.lon) + 180) / S); for (let r = 0; r < 180 / S; r++) for (let q = 0; q < 360 / S; q++) { const id = `${dir}/${q}_${r}`; if (dir === "u" && !this.sharp?.has(`${q}_${r}`)) continue; let hit = r === my && q === mx ? 9 : 0; for (const i of [0.03, 0.35, 0.65, 0.97]) for (const j of [0.03, 0.35, 0.65, 0.97]) { const s = this.spot(vec(90 - (r + j) * S, -180 + (q + i) * S)); if (s && s[0] > -40 && s[0] < this.w + 40 && s[1] > -40 && s[1] < this.h + 40) hit++; } if (hit) w.push([hit, id, q, r, S]); } return w.sort((a, b) => b[0] - a[0]); };
    if (!(hide && alt < 0.06)) { if (px > (this.small ? 1700 : 1150)) want.push(...seek("t", 22.5).slice(0, this.small ? 8 : 22)); if (px > 3100) want.push(...seek("u", 11.25).slice(0, this.small ? 5 : 12)); }
    const on = new Set(want.map((w) => w[1])); for (const [, id, q, r, S] of want) { let t = this.tiles.get(id); const p = this.pic(id); if (!t) { t = {}; this.tiles.set(id, t); } if (!t.mesh && p.state === 2) this.#tile(p.tex, q, r, S, t); t.seen = now; }
    const old = this.small ? 1500 : 7000; for (const [id, t] of this.tiles) if (!on.has(id) && now - t.seen > old) { if (t.mesh) { this.scene.remove(t.mesh); t.mesh.geometry.dispose(); t.mesh.material.dispose(); } this.tiles.delete(id); }
    for (const [id, p] of this.pics) if (now - p.seen > old + 4000 && p.state > 1) { p.tex?.dispose(); this.pics.delete(id); }
  }
  #tile(x, q, r, S, t) {
    const w = S / 360, h = S / 180, up = S < 20, g = new T.SphereGeometry(up ? 1.0002 : 1.0001, 40, 40, q * w * Math.PI * 2, w * Math.PI * 2, r * h * Math.PI, h * Math.PI), uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, q * w + uv.getX(i) * w, 1 - (r + 1) * h + uv.getY(i) * h);
    t.mesh = new T.Mesh(g, this.mat(x, new T.Vector4(q * w, 1 - (r + 1) * h, w, h), true)); t.mesh.renderOrder = up ? 2 : 1; this.scene.add(t.mesh);
  }
  /** Hands the camera to whoever rides, and takes it back softly. */
  #ride(now, dt) {
    if (!!this.rider !== !!this.riding) { this.riding = !!this.rider; const p = this.pose; if (this.rider) { this.goal = null; this.#end(false); this.zoomTo = null; this.held = null; } else this.#home(p); if (p && !this.still && this.ease > 0) this.blend = { e: p.e, q: new T.Quaternion().copy(this.cam.quaternion), fov: p.fov, t: now, ms: this.ease }; } if (!this.rider) return false;
    const w = this.rider(now, dt); if (!w) return false; const { eye, look, up } = w, f = unit([look[0] - eye[0], look[1] - eye[1], look[2] - eye[2]]), r = unit(cross(f, up || eye)), q = this.#edges({ e: [...eye], f, r, u: cross(r, f), fov: w.fov || 42 }); this.#set(this.#soft(q, now), w.near || 3); this.raise = 0;
    const p = this.#under(this.w / 2, this.h / 2), a = this.at; [a.lat, a.lon] = p ? place(p) : [this.pose.lat, this.pose.lon]; a.lat = clamp(a.lat, -84, 84); a.alt = clamp(p ? Math.min(Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]), (this.high * 6) / EARTH) : (this.high * 2) / EARTH, this.min, this.max); return true;
  }
  #soft(q, now) { // from the pose before to this one
    const b = this.blend; if (!b) return q; const t = (now - b.t) / b.ms, d = Math.hypot(q.e[0] - b.e[0], q.e[1] - b.e[1], q.e[2] - b.e[2]); if (t >= 1 || d > 0.25) { this.blend = null; return q; } const k = smooth(0, 1, t), Q = new T.Quaternion().setFromRotationMatrix(BASIS.makeBasis(V1.set(...q.r), V2.set(...q.u), V3.set(-q.f[0], -q.f[1], -q.f[2]))), S = b.q.clone().slerp(Q, k), g = (x, y, z) => { V1.set(x, y, z).applyQuaternion(S); return [V1.x, V1.y, V1.z]; }; return this.#edges({ ...q, e: q.e.map((v, i) => mix(b.e[i], v, k)), r: g(1, 0, 0), u: g(0, 1, 0), f: g(0, 0, -1), fov: mix(b.fov, q.fov, k) });
  }
  /** Sets the place looked at, heading and pitch so that they match a free camera as well as they can. */
  #home(p) {
    if (!p) return; const a = this.at, U = unit(p.e); let hit = this.#hit(p.e, p.f), over = Math.max(this.high / EARTH, 2e-5); if (hit && Math.hypot(hit[0] - p.e[0], hit[1] - p.e[1], hit[2] - p.e[2]) > over * 9) hit = null; const g = unit(p.f.map((v, i) => v - U[i] * dot(p.f, U))); if (!hit) { const q = unit(p.e.map((v, i) => v + g[i] * over * 6)); hit = this.put(...place(q)); }
    const V = unit(hit), back = [0, 1, 2].map((i) => p.e[i] - hit[i]), L = Math.hypot(...back), [la, lo] = place(hit), A = la * RAD, B = lo * RAD, N = [-Math.sin(A) * Math.cos(B), Math.cos(A), Math.sin(A) * Math.sin(B)], E = [-Math.sin(B), 0, -Math.cos(B)]; a.lat = clamp(la, -84, 84); a.lon = lo; a.alt = clamp(L, this.min, this.max); a.pitch = clamp(Math.acos(clamp(dot(back, V) / L, -1, 1)) / RAD, 0, 86); a.head = Math.atan2(-dot(back, E), -dot(back, N)) / RAD; this.lift = this.#ground(hit);
  }
  // ---- one picture ----
  frame(now) {
    const dt = Math.min(0.08, (now - (this.last || now)) / 1000), a = this.at; this.last = now; const e = 1 - Math.exp(-5 * dt);
    for (const i of [0, 1]) this.shift[i] = this.still ? this.shiftTo[i] : Math.abs(this.shiftTo[i] - this.shift[i]) < 0.3 ? this.shiftTo[i] : mix(this.shift[i], this.shiftTo[i], e);
    if (!this.#ride(now, dt)) {
      const lift = this.#ground(vec(a.lat, a.lon)); this.lift = this.still || Math.abs(lift - this.lift) < 5e-8 ? lift : mix(this.lift, lift, 1 - Math.exp(-6 * dt));
      if (this.goal) this.goal(now); else {
        if (Math.abs(this.spin[0]) + Math.abs(this.spin[1]) > 0.02 * Math.min(1, a.alt)) { a.lon = wrap(a.lon + this.spin[0] * dt); a.lat = clamp(a.lat + this.spin[1] * dt, -84, 84); const f = Math.exp(-2.6 * dt); this.spin[0] *= f; this.spin[1] *= f; } else if (this.idle && !this.handled) a.lon = wrap(a.lon + 1.1 * dt);
        if (this.turning) a.head = wrap((a.head || 0) + this.turning * dt);
        if (this.zoomTo !== null) { const was = a.alt, z = this.zoomAt; a.alt = this.still ? this.zoomTo : Math.exp(mix(Math.log(a.alt), Math.log(this.zoomTo), 1 - Math.exp(-11 * dt))); if (Math.abs(a.alt / this.zoomTo - 1) < 0.002) { a.alt = this.zoomTo; this.zoomTo = null; } if (z?.P && (a.alt < was || a.alt < 0.5)) this.#keep(z.P, z.x, z.y); if (this.zoomTo === null) this.zoomAt = null; if (a.alt > was && a.alt > 0.5) { const k = 1 - Math.exp(-3 * dt); a.head = (a.head || 0) * (1 - k); if (a.pitch != null) { a.pitch = mix(a.pitch, this.#lean(a.alt), k); if (Math.abs(a.pitch - this.#lean(a.alt)) < 0.5) a.pitch = null; } } }
        else if (this.held) this.#keep(this.held.P, this.held.x, this.held.y);
      }
      this.#place(dt); if (this.blend) this.#set(this.#soft(this.pose, now));
    }
    if (!this.earth) return; const t = this.time(); { // from far away the side you look at lies in daylight; the moon button gives the night
      const S = vec(...sunAt(t)), k = (this.fairNow = mix(this.fairNow ?? 1, this.fair === false ? 0 : 1, this.still ? 1 : 1 - Math.exp(-2.5 * dt))) * smooth(0.03, 0.12, a.alt); if (k > 0.002) { const [la, lo] = place(this.eye || vec(a.lat, a.lon)), F = vec(clamp(la * 0.5 + 14, -60, 60), wrap(lo - 34)); for (const i of [0, 1, 2]) S[i] = mix(S[i], F[i], k); const l = Math.hypot(...S) || 1; for (const i of [0, 1, 2]) S[i] /= l; } this.u.sun.value.set(...S); }
    if (this.sky) this.sky.rotation.y = (-turn(t)) * RAD; const far = this.pose.E - 1;
    this.dark = this.still ? this.darkTo : Math.abs(this.darkTo - this.dark) < 0.002 ? this.darkTo : mix(this.dark, this.darkTo, 1 - Math.exp(-2.4 * dt)); this.u.dark.value = this.dark; const close = 1 - smooth(0.16, 0.95, a.alt); this.u.cloud.value = (1 - 0.94 * close) * (1 - this.dark) * smooth(0.01, 0.06, far); this.u.near.value = close;
    const s = dot(vec(a.lat, a.lon), [this.u.sun.value.x, this.u.sun.value.y, this.u.sun.value.z]); this.daylight = smooth(-0.14, 0.1, s) * (1 - this.dark); this.u.tint.value.setRGB(...tint(mix(s, Math.min(s, -0.35), this.dark)));
    let dirty = false; const f = this.still ? 1 : 1 - Math.exp(-3.2 * dt); for (let i = 0; i < 256; i++) { this.keep[i] = mix(this.keep[i], this.keepTo[i], f); this.focus[i] = mix(this.focus[i], this.focusTo[i], this.still ? 1 : 1 - Math.exp(-9 * dt)); const k = Math.round(this.keep[i] * 255), g = Math.round(this.focus[i] * 255); if (this.state[4 * i] !== k || this.state[4 * i + 1] !== g) { this.state[4 * i] = k; this.state[4 * i + 1] = g; dirty = true; } } if (dirty) this.stateT.needsUpdate = true;
    // glowing lines belong to the view from space: gone below 60 km
    const glow = smooth(Math.log(60e3 / EARTH), Math.log(170e3 / EARTH), Math.log(far)); this.glow = glow;
    this.coast.material.uniforms.power.value = (mix(0.05, 0.34, close) + this.dark * 0.12) * (this.ground?.live ? smooth(Math.log(0.05), Math.log(0.13), Math.log(far)) : glow); this.border.material.uniforms.power.value = (mix(0.09, 0.30, close) + this.dark * 0.06) * glow; this.coast.visible = this.border.visible = glow > 0.004;
    if (close > 0.55 && !this.small && !this.fine) { this.fine = true; for (const [k, file] of [["coast", "coast_fine.json"], ["border", "border_fine.json"]]) this.#lines(file).then((g) => { this[k].geometry.dispose(); this[k].geometry = g; }).catch(() => {}); }
    if (close > 0.12 && !this.inner) { this.inner = true; for (const [k, file, ink] of [["inside", "state_lines.json", [0.80, 0.84, 0.90]], ["rivers", "rivers.json", [0.30, 0.62, 0.95]]]) this.#lines(file).then((g) => { this[k] = this.thin(g, ink); }).catch(() => {}); }
    if (this.inside) { const p = (this.then ? 0 : 0.24) * smooth(0.3, 0.75, close) * glow; this.inside.material.uniforms.power.value = p; this.inside.visible = p > 0.004; } if (this.rivers) { const p = (this.then === "deep" ? 0 : 0.42) * smooth(0.12, 0.6, close) * glow; this.rivers.material.uniforms.power.value = p; this.rivers.visible = p > 0.004; }
    if (this.web) { const u = this.web.material.uniforms, w = this.webTo ?? 0; this.webNow = mix(this.webNow ?? 0, w * mix(1, 0.75, this.dark ? 0 : 1), this.still ? 1 : e); u.power.value = this.webNow * glow; if (this.blocked) u.turnTo.value = this.still ? 1 : mix(u.turnTo.value, 1, 1 - Math.exp(-1.3 * dt)); else u.turnTo.value = mix(u.turnTo.value, 0, e); this.web.visible = u.power.value > 0.004; }
    if (this.boats) { this.boats.material.uniforms.scale.value = mix(1.5, 2.3, close) * (this.small ? 0.85 : 1) * Math.min(1, glow * 1.4); this.boats.visible = glow > 0.02; this.#sail(this.still ? 0 : dt * (this.pace ?? 0.35)); }
    if (this.ground) { this.ground.frame(now, dt); this.u.thin.value = 1 - this.ground.u.low.value; const y = this.high / 8000; this.u.hazeK.value = 119 * (y < 0.01 ? 1 : (1 - Math.exp(-y)) / y) * this.ground.u.low.value; }
    if (now - (this.tiled || 0) > 220) { this.tiled = now; this.#tiles(); } const seen = !(this.ground?.on > 0.999); for (const t of this.tiles.values()) if (t.mesh) { const u = t.mesh.material.uniforms.fade; u.value = Math.min(1, u.value + dt * 3.2); t.mesh.visible = seen; }
    for (const x of this.extras) x.frame(now, dt);
    this.gl.render(this.scene, this.cam);
  }
}
const BASIS = new T.Matrix4(), VP = new T.Matrix4(), V1 = new T.Vector3(), V2 = new T.Vector3(), V3 = new T.Vector3();
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
/** Pace of a flight: picks up quickly, runs evenly, then takes the last two fifths to settle. */
const glide = (() => { const a = 0.22, b = 0.55, ramp = (x) => x * x * x - (x * x * x * x) / 2, all = a / 2 + (b - a) + (1 - b) / 2; return (t) => (t < a ? a * ramp(t / a) : t < b ? a / 2 + (t - a) : a / 2 + (b - a) + (1 - b) * (0.5 - ramp((1 - t) / (1 - b)))) / all; })();
