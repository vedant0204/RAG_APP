// The Earth: pictures, light, air, stars, sea lanes and ships. Everything you see behind the words.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth, wrap, vec, place, km, sunAt, turn } from "./geo.js";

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
const AIR_F = `precision highp float; ${HASH} uniform vec3 sun; uniform float dark; varying vec3 vP;
void main(){ vec3 o=cameraPosition,d=normalize(vP-o); float t=-dot(o,d); vec3 p=o+d*t; float b=length(p); vec3 n=p/b; float s=dot(n,sun), h=max(b-1.,0.);
  float a=exp(-h*70.)*.80+exp(-h*20.)*.13; a*=smoothstep(1.13,1.0,b); float lit=smoothstep(-.32,.30,s)*(1.-dark);
  vec3 c=mix(vec3(1.,.46,.20),vec3(.40,.65,.98),smoothstep(-.12,.26,s))*lit; float glow=exp(-h*85.)*.26; c=c*a+vec3(.16,.40,.42)*glow*(1.-lit);
  gl_FragColor=vec4(c+(hash(gl_FragCoord.xy)-.5)/255.,1.); }`;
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
  constructor(canvas, { small = false, still = false } = {}) {
    super(); this.canvas = canvas; this.small = small; this.still = still;
    this.gl = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance", alpha: false }); this.gl.outputColorSpace = T.LinearSRGBColorSpace; this.gl.setClearColor(0, 1); this.gl.autoClear = true;
    this.scene = new T.Scene(); this.cam = new T.PerspectiveCamera(32, 1, 0.01, 120);
    this.at = { lat: 14, lon: 60, alt: 4.2 }; this.goal = null; this.spin = [0, 0]; this.zoomTo = null; this.shift = [0, 0]; this.shiftTo = [0, 0]; this.dark = 0; this.darkTo = 0; this.time = () => Date.now(); this.idle = !still;
    this.max = 3.4; this.min = 0.075; this.tiles = new Map(); this.ships = []; this.day = 0; this.moved = true; this.extras = [];
    this.state = new Uint8Array(256 * 4).fill(0); for (let i = 0; i < 256; i++) this.state[4 * i] = 255; this.keep = new Float32Array(256).fill(1); this.keepTo = new Float32Array(256).fill(1); this.focus = new Float32Array(256); this.focusTo = new Float32Array(256);
    this.#listen();
  }
  async load() {
    const L = new T.TextureLoader(), s = this.small ? "_s" : "", aniso = Math.min(8, this.gl.capabilities.getMaxAnisotropy());
    const tex = async (f, near) => { const t = await L.loadAsync(url(f)); t.colorSpace = T.NoColorSpace; t.wrapS = T.RepeatWrapping; if (near) { t.minFilter = t.magFilter = T.NearestFilter; t.generateMipmaps = false; } else t.anisotropy = aniso; return t; };
    const [day, night, clouds, where, coast, border] = await Promise.all([tex(`img/day${s}.webp`), tex(`img/night${s}.webp`), tex(`img/clouds${s}.webp`), tex("img/where.png", true), this.#lines("coast.json"), this.#lines("border.json")]);
    const st = new T.DataTexture(this.state, 256, 1, T.RGBAFormat); st.needsUpdate = true; this.stateT = st;
    this.u = { sun: { value: new T.Vector3(1, 0, 0) }, dark: { value: 0 }, cloud: { value: 1 }, near: { value: 0 }, seen: { value: 0 }, cloudT: { value: clouds }, whereT: { value: where }, stateT: { value: st }, nightT: { value: night } };
    const mat = (day, box, tile) => new T.ShaderMaterial({ vertexShader: EARTH_V, fragmentShader: EARTH_F, defines: tile ? { TILE: 1 } : {}, uniforms: { ...this.u, dayT: { value: day }, box: { value: box }, fade: { value: tile ? 0 : 1 } }, transparent: !!tile, depthWrite: !tile });
    this.mat = mat; this.earth = new T.Mesh(new T.SphereGeometry(1, 256, 128), mat(day, new T.Vector4(0, 0, 1, 1))); this.scene.add(this.earth);
    const air = new T.Mesh(new T.SphereGeometry(1.14, 128, 64), new T.ShaderMaterial({ vertexShader: AIR_V, fragmentShader: AIR_F, uniforms: this.u, side: T.BackSide, blending: T.AdditiveBlending, transparent: true, depthWrite: false })); air.renderOrder = -1; this.scene.add(air);
    const thin = (g, ink) => { const m = new T.LineSegments(g, new T.ShaderMaterial({ vertexShader: THIN_V, fragmentShader: THIN_F, uniforms: { ink: { value: new T.Color(...ink) }, power: { value: 0 } }, transparent: true, blending: T.AdditiveBlending, depthWrite: false })); m.renderOrder = 3; m.frustumCulled = false; this.scene.add(m); return m; };
    this.coast = thin(coast, [0.62, 0.80, 0.88]); this.border = thin(border, [0.86, 0.90, 0.95]);
    const c = document.createElement("canvas"); c.width = where.image.width; c.height = where.image.height; const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(where.image, 0, 0); const px = x.getImageData(0, 0, c.width, c.height).data; this.map = { w: c.width, h: c.height, id: new Uint8Array(c.width * c.height) }; for (let i = 0; i < this.map.id.length; i++) this.map.id[i] = px[4 * i];
    this.#stars(); fetch(url("data/sharp.json")).then((r) => r.json()).then((x) => (this.sharp = new Set(x))).catch(() => {}); return this;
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
      if (blocked && h.stop >= 0 && h.state === 0) { h.state = h.x > h.stop ? 3 : h.w2 ? (h.x <= h.fork ? 4 : 5) : 1; if (h.state === 4) { h.on = h.w2; h.i = 0; } }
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
    const w = this.canvas.clientWidth || innerWidth, h = this.canvas.clientHeight || innerHeight; this.w = w; this.h = h; this.dpr = Math.min(devicePixelRatio || 1, this.small ? 2 : 2); this.gl.setPixelRatio(this.dpr); this.gl.setSize(w, h, false); this.cam.aspect = w / h; this.web?.material.uniforms.size.value.set(w / 2, h / 2); for (const m of [this.sky, this.boats]) if (m) m.material.uniforms.dpr.value = this.dpr; this.moved = true;
    this.home = 3.05 * Math.max(1, (0.98 * h) / w); this.max = this.home * 1.6;
  }
  #place() {
    const { lat, lon, alt } = this.at, U = vec(lat, lon), a = lat * RAD, b = lon * RAD, N = [-Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)], p = 40 * RAD * (1 - smooth(0.12, 0.62, alt)), c = this.cam; this.tilt = p;
    c.position.set(...[0, 1, 2].map((i) => U[i] + alt * (Math.cos(p) * U[i] - Math.sin(p) * N[i]))); c.up.set(...N); c.lookAt(U[0], U[1], U[2]); c.near = clamp(alt * 0.12, 0.004, 1); c.far = 130; c.setViewOffset(this.w, this.h, this.shift[0], this.shift[1], this.w, this.h); c.updateMatrixWorld(); this.vp = new T.Matrix4().multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse).elements; this.eye = [c.position.x, c.position.y, c.position.z];
  }
  /** Where a place is on the screen, or null when it is behind the Earth. */
  spot(p) {
    const e = this.eye, m = this.vp; if (p[0] * e[0] + p[1] * e[1] + p[2] * e[2] < 1.0) return null;
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]; if (w <= 0) return null; return [((m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w + 1) * 0.5 * this.w, (1 - (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w) * 0.5 * this.h];
  }
  /** The place under a point of the screen, or null when it is sky. */
  under(x, y) {
    const r = new T.Vector3((x / this.w) * 2 - 1, 1 - (y / this.h) * 2, 0.5).unproject(this.cam).sub(this.cam.position).normalize(), o = this.cam.position, b = o.dot(r), c = o.lengthSq() - 1, d = b * b - c; if (d < 0) return null; const t = -b - Math.sqrt(d); if (t < 0) return null; return place([o.x + r.x * t, o.y + r.y * t, o.z + r.z * t]);
  }
  fly(lat, lon, alt, ms) {
    this.idle = false; this.spin = [0, 0]; this.zoomTo = null; const from = { ...this.at }, dist = km([from.lat, from.lon], [lat, lon]) / 6371; if (this.still) { Object.assign(this.at, { lat, lon, alt }); this.goal = null; this.moved = true; return Promise.resolve(); }
    const T0 = performance.now(), D = ms || 850 + dist * 700 + Math.abs(Math.log(from.alt / alt)) * 260, hop = Math.max(0, Math.min(1.5, dist * 0.85) - Math.max(from.alt, alt) * 0.75), A = vec(from.lat, from.lon), B = vec(lat, lon), w = Math.max(dist, 1e-4), s = Math.sin(w);
    return new Promise((ok) => { this.goal = (now) => { const t = clamp((now - T0) / D, 0, 1), k = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2; const u = Math.sin((1 - k) * w) / s, v = Math.sin(k * w) / s, q = place([0, 1, 2].map((i) => A[i] * u + B[i] * v)); this.at.lat = clamp(q[0], -84, 84); this.at.lon = q[1]; this.at.alt = Math.exp(mix(Math.log(from.alt), Math.log(alt), k)) + hop * Math.sin(Math.PI * k); if (t >= 1) { this.goal = null; ok(); } }; });
  }
  stop() { this.goal = null; this.idle = false; }
  zoom(f, x, y) { this.stop(); const to = clamp((this.zoomTo ?? this.at.alt) * f, this.min, this.max); this.zoomTo = to; this.zoomAt = x === undefined ? null : [x, y]; }
  #listen() {
    const c = this.canvas, on = new Map(); let last = null, travel = 0, pinch = 0, t0 = 0, vel = [0, 0], tv = 0;
    const per = () => (2 * this.at.alt * Math.tan((this.cam.fov * RAD) / 2)) / this.h / RAD;
    c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); on.set(e.pointerId, [e.offsetX, e.offsetY]); this.stop(); this.spin = [0, 0]; this.zoomTo = null; last = [e.offsetX, e.offsetY]; travel = on.size > 1 ? 99 : 0; t0 = performance.now(); vel = [0, 0]; tv = t0; if (on.size === 2) { const [a, b] = [...on.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); } });
    c.addEventListener("pointermove", (e) => {
      if (!on.has(e.pointerId)) { this.dispatchEvent(new CustomEvent("hover", { detail: [e.offsetX, e.offsetY] })); return; }
      on.set(e.pointerId, [e.offsetX, e.offsetY]);
      if (on.size === 2) { const [a, b] = [...on.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) { this.at.alt = clamp((this.at.alt * pinch) / d, this.min, this.max); this.moved = true; } pinch = d; last = null; return; }
      if (!last) { last = [e.offsetX, e.offsetY]; return; } const dx = e.offsetX - last[0], dy = e.offsetY - last[1], k = per(), now = performance.now(), dt = Math.max(8, now - tv); travel += Math.abs(dx) + Math.abs(dy); last = [e.offsetX, e.offsetY]; tv = now;
      const lo = (-dx * k) / Math.max(0.3, Math.cos(this.at.lat * RAD)), la = dy * k * (1 + 0.35 * Math.sin(this.tilt || 0)); this.at.lon = wrap(this.at.lon + lo); this.at.lat = clamp(this.at.lat + la, -84, 84); vel = [mix(vel[0], (lo / dt) * 1000, 0.4), mix(vel[1], (la / dt) * 1000, 0.4)]; this.moved = true;
    });
    const up = (e) => { if (!on.delete(e.pointerId)) return; pinch = 0; last = null; const now = performance.now(); if (e.type === "pointerup" && travel < 7 && now - t0 < 600) this.dispatchEvent(new CustomEvent("tap", { detail: [e.offsetX, e.offsetY, e.pointerType] })); else if (now - tv < 70 && !this.still && on.size === 0) this.spin = vel; };
    c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up); c.addEventListener("pointerleave", () => this.dispatchEvent(new CustomEvent("hover", { detail: null })));
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.zoom(Math.exp(clamp(e.deltaY * (e.deltaMode ? 24 : 1), -160, 160) * (e.ctrlKey ? 0.009 : 0.0022)), e.offsetX, e.offsetY); }, { passive: false });
    c.addEventListener("dblclick", (e) => { this.zoom(0.5, e.offsetX, e.offsetY); });
    c.addEventListener("keydown", (e) => { const k = this.at.alt * 7, m = { ArrowLeft: [0, -k], ArrowRight: [0, k], ArrowUp: [k, 0], ArrowDown: [-k, 0] }[e.key]; if (m) { e.preventDefault(); this.stop(); this.at.lat = clamp(this.at.lat + m[0], -84, 84); this.at.lon = wrap(this.at.lon + m[1]); this.moved = true; } else if (e.key === "+" || e.key === "=") this.zoom(0.7); else if (e.key === "-") this.zoom(1.4); });
  }
  /** Sharper pictures for what is on the screen: 22.5 degree squares first, then 11.25 degree ones where people live. */
  #tiles() {
    const c = this.cam, want = [], px = (0.5 * this.h * this.dpr) / Math.tan((c.fov * RAD) / 2) / this.at.alt; // screen dots for one Earth radius at the middle
    const seek = (dir, S) => { const w = [], my = Math.floor((90 - this.at.lat) / S), mx = Math.floor((wrap(this.at.lon) + 180) / S); for (let r = 0; r < 180 / S; r++) for (let q = 0; q < 360 / S; q++) { const id = `${dir}/${q}_${r}`; if (dir === "u" && !this.sharp?.has(`${q}_${r}`)) continue; let hit = r === my && q === mx ? 9 : 0; for (const i of [0.03, 0.35, 0.65, 0.97]) for (const j of [0.03, 0.35, 0.65, 0.97]) { const s = this.spot(vec(90 - (r + j) * S, -180 + (q + i) * S)); if (s && s[0] > -40 && s[0] < this.w + 40 && s[1] > -40 && s[1] < this.h + 40) hit++; } if (hit) w.push([hit, id, q, r, S]); } return w.sort((a, b) => b[0] - a[0]); };
    if (px > (this.small ? 1700 : 1150)) want.push(...seek("t", 22.5).slice(0, this.small ? 8 : 22)); if (px > 3100) want.push(...seek("u", 11.25).slice(0, this.small ? 5 : 12));
    const now = performance.now(), on = new Set(want.map((w) => w[1])); for (const [, id, q, r, S] of want) { let t = this.tiles.get(id); if (!t) { t = {}; this.tiles.set(id, t); this.#tile(id, q, r, S, t); } t.seen = now; }
    for (const [id, t] of this.tiles) if (!on.has(id) && t.mesh && now - t.seen > (this.small ? 1500 : 7000)) { this.scene.remove(t.mesh); t.mesh.geometry.dispose(); t.mesh.material.uniforms.dayT.value.dispose(); t.mesh.material.dispose(); this.tiles.delete(id); }
  }
  async #tile(id, q, r, S, t) {
    try {
      const x = await new T.TextureLoader().loadAsync(url(`img/${id}.webp`)); x.colorSpace = T.NoColorSpace; x.anisotropy = 4; const w = S / 360, h = S / 180, up = S < 20, g = new T.SphereGeometry(up ? 1.0002 : 1.0001, 40, 40, q * w * Math.PI * 2, w * Math.PI * 2, r * h * Math.PI, h * Math.PI), uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, q * w + uv.getX(i) * w, 1 - (r + 1) * h + uv.getY(i) * h);
      t.mesh = new T.Mesh(g, this.mat(x, new T.Vector4(q * w, 1 - (r + 1) * h, w, h), true)); t.mesh.renderOrder = up ? 2 : 1; this.scene.add(t.mesh);
    } catch { this.tiles.delete(id); }
  }
  // ---- one picture ----
  frame(now) {
    const dt = Math.min(0.08, (now - (this.last || now)) / 1000), a = this.at, before = [a.lat, a.lon, a.alt, this.shift[0], this.shift[1]]; this.last = now;
    if (this.goal) this.goal(now); else {
      if (Math.abs(this.spin[0]) + Math.abs(this.spin[1]) > 0.02) { a.lon = wrap(a.lon + this.spin[0] * dt); a.lat = clamp(a.lat + this.spin[1] * dt, -84, 84); const f = Math.exp(-2.6 * dt); this.spin[0] *= f; this.spin[1] *= f; } else if (this.idle) a.lon = wrap(a.lon + 1.1 * dt);
      if (this.zoomTo !== null) { const was = a.alt, u = this.zoomAt && this.under(...this.zoomAt); a.alt = Math.exp(mix(Math.log(a.alt), Math.log(this.zoomTo), 1 - Math.exp(-11 * dt))); if (u && a.alt < was) { const k = (1 - a.alt / was) * 0.9; a.lat = clamp(mix(a.lat, u[0], k), -84, 84); a.lon = wrap(a.lon + wrap(u[1] - a.lon) * k); } if (Math.abs(a.alt / this.zoomTo - 1) < 0.002) this.zoomTo = null; }
    }
    const e = 1 - Math.exp(-5 * dt); for (const i of [0, 1]) this.shift[i] = this.still ? this.shiftTo[i] : Math.abs(this.shiftTo[i] - this.shift[i]) < 0.3 ? this.shiftTo[i] : mix(this.shift[i], this.shiftTo[i], e);
    this.#place(); this.moved = this.moved || before.some((x, i) => x !== [a.lat, a.lon, a.alt, this.shift[0], this.shift[1]][i]);
    if (!this.earth) return; const t = this.time(); this.u.sun.value.set(...vec(...sunAt(t))); if (this.sky) this.sky.rotation.y = (-turn(t)) * RAD;
    this.dark = this.still ? this.darkTo : Math.abs(this.darkTo - this.dark) < 0.002 ? this.darkTo : mix(this.dark, this.darkTo, 1 - Math.exp(-2.4 * dt)); this.u.dark.value = this.dark; const close = 1 - smooth(0.16, 0.95, a.alt); this.u.cloud.value = (1 - 0.94 * close) * (1 - this.dark); this.u.near.value = close;
    let dirty = false; const f = this.still ? 1 : 1 - Math.exp(-3.2 * dt); for (let i = 0; i < 256; i++) { this.keep[i] = mix(this.keep[i], this.keepTo[i], f); this.focus[i] = mix(this.focus[i], this.focusTo[i], this.still ? 1 : 1 - Math.exp(-9 * dt)); const k = Math.round(this.keep[i] * 255), g = Math.round(this.focus[i] * 255); if (this.state[4 * i] !== k || this.state[4 * i + 1] !== g) { this.state[4 * i] = k; this.state[4 * i + 1] = g; dirty = true; } } if (dirty) this.stateT.needsUpdate = true;
    this.coast.material.uniforms.power.value = mix(0.05, 0.34, close) + this.dark * 0.12; this.border.material.uniforms.power.value = mix(0.09, 0.30, close) + this.dark * 0.06;
    if (close > 0.55 && !this.small && !this.fine) { this.fine = true; for (const [k, file] of [["coast", "coast_fine.json"], ["border", "border_fine.json"]]) this.#lines(file).then((g) => { this[k].geometry.dispose(); this[k].geometry = g; }).catch(() => {}); }
    if (this.web) { const u = this.web.material.uniforms, w = this.webTo ?? 0; u.power.value = mix(u.power.value, w * mix(1, 0.75, this.dark ? 0 : 1), this.still ? 1 : e); if (this.blocked) u.turnTo.value = this.still ? 1 : mix(u.turnTo.value, 1, 1 - Math.exp(-1.3 * dt)); else u.turnTo.value = mix(u.turnTo.value, 0, e); this.web.visible = u.power.value > 0.004; }
    if (this.boats) { this.boats.material.uniforms.scale.value = mix(1.5, 2.3, close) * (this.small ? 0.85 : 1); this.#sail(this.still ? 0 : dt * (this.pace ?? 0.35)); }
    if (now - (this.tiled || 0) > 220) { this.tiled = now; this.#tiles(); } for (const t of this.tiles.values()) if (t.mesh) { const u = t.mesh.material.uniforms.fade; u.value = Math.min(1, u.value + dt * 3.2); }
    for (const x of this.extras) x.frame(now, dt);
    this.gl.render(this.scene, this.cam);
  }
}
