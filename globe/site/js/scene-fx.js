// Great blasts, eruptions and impacts near the ground: light on the land, shock ring, fireball, rolling cloud, and the measured rings of damage.
// Everything lives in a small local frame in kilometres (x east, y up, z south), so it stays steady when the camera is close.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth, vec } from "./geo.js";
const KM = 6371;
const BALL = `vec3 ball(float km,float az){ float a=km/6371.; float h=sin(a*.5); return vec3(sin(a)*cos(az),-2.*h*h,sin(a)*sin(az))*6371.; }
vec3 upAt(float km,float az){ float a=km/6371.; return vec3(sin(a)*cos(az),cos(a),sin(a)*sin(az)); }`;
const NOISE = `float hash(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float s=0.,a=.5;for(int i=0;i<4;i++){s+=a*noise(p);p=p*2.03+7.1;a*=.5;}return s;}`;
// a round sheet on the ground, bent with the Earth: position.x = share of the radius, position.y = direction
const DISC_V = `uniform float rad; uniform vec3 eye; varying float vR; varying vec2 vQ; varying float vFace; ${BALL}
void main(){ float km=position.x*rad; vec3 p=ball(km,position.y); vR=position.x; vQ=vec2(cos(position.y),sin(position.y))*position.x; vFace=dot(upAt(km,position.y),normalize(eye-p)); gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); }`;
const LIGHT_F = `precision highp float; uniform float power; uniform vec3 ink; varying float vR,vFace; void main(){ float f=1.-vR; f*=f; gl_FragColor=vec4(ink*power*f*smoothstep(0.,.12,vFace),1.); }`;
const DUST_F = `precision highp float; uniform float power,age; uniform vec3 ink; varying float vR,vFace; varying vec2 vQ; ${NOISE}
void main(){ float n=fbm(vQ*4.+3.), m=fbm(vQ*11.-age*.05); float a=smoothstep(1.,.25,vR+(n-.5)*.7)*(.62+.6*(m-.4)); a*=power*smoothstep(0.,.12,vFace); gl_FragColor=vec4(ink*(.75+.5*m)*a,a); }`;
const SHOCK_F = `precision highp float; uniform float power; uniform vec3 ink; varying float vR,vFace; varying vec2 vQ; ${NOISE}
void main(){ float d=1.-vR; float front=exp(-d*d*900.)*.55+exp(-d*11.)*.34; front*=.45+.8*fbm(vQ*9.); gl_FragColor=vec4(ink*front*power*smoothstep(0.,.12,vFace)*smoothstep(0.,.012,d),1.); }`;
const FILL_F = `precision highp float; uniform float power; uniform vec3 ink; varying float vR,vFace; void main(){ float a=(.035+.17*pow(vR,9.))*power*smoothstep(0.,.12,vFace); gl_FragColor=vec4(ink*a,a); }`;
// a circle of true size with a line of even width on the screen
const RING_V = `attribute float high; uniform float rad,wide; uniform vec2 size; uniform vec3 eye; varying float vSide,vFace; ${BALL}
vec4 at(float az,float h){ vec3 p=ball(rad,az); p+=upAt(rad,az)*h; return projectionMatrix*modelViewMatrix*vec4(p,1.); }
void main(){ vec4 a=at(position.x,high), b=at(position.x+.012,high); vec2 d=b.xy/b.w*size-a.xy/a.w*size; d/=max(length(d),1e-5); a.xy+=vec2(-d.y,d.x)*position.y*wide/size*a.w; vSide=position.y; vFace=dot(upAt(rad,position.x),normalize(eye-ball(rad,position.x))); gl_Position=a.w<=0.?vec4(2.,2.,2.,1.):a; }`;
const RING_F = `precision highp float; uniform float power,wide; uniform vec3 ink; varying float vSide,vFace; void main(){ float d=abs(vSide)*wide; float a=(smoothstep(1.35,.45,d)*.95+exp(-d*d*.09)*.22)*power*smoothstep(0.,.1,vFace); gl_FragColor=vec4(ink*a,a); }`;
// a soft ball of light that always faces the viewer
const GLOW_V = `uniform float wideKm,least; uniform vec2 size; uniform vec3 at; varying vec2 vQ; void main(){ vQ=position.xy; vec4 p=modelViewMatrix*vec4(at,1.); vec4 c=projectionMatrix*p; float px=wideKm/6371.*projectionMatrix[1][1]/c.w*size.y; vec2 r=position.xy*max(px,least); c.xy+=r/size*c.w; gl_Position=c.w<=0.?vec4(2.,2.,2.,1.):c; }`;
const GLOW_F = `precision highp float; uniform float power,core; uniform vec3 ink; varying vec2 vQ; void main(){ float r=length(vQ); float f=max(0.,1.-r); float a=exp(-r*r/(core*core)*1.5)*1.7+pow(f,2.6)*.6; gl_FragColor=vec4(mix(ink,vec3(1.),smoothstep(core*1.35,0.,r)*min(1.,power))*a*power,1.); }`;
// the cloud: many small lit puffs
const PUFF_V = `attribute vec4 spot,look,face; uniform vec3 sunV; varying vec2 vUv,vRot,vP; varying vec3 vN; varying vec4 vLook;
void main(){ vec4 p=modelViewMatrix*vec4(spot.xyz,1.); float s=sin(look.x),c=cos(look.x); vec2 q=position.xy; vP=q; p.xy+=vec2(c*q.x-s*q.y,s*q.x+c*q.y)*spot.w/6371.; vRot=vec2(c,s); vLook=look; vN=normalize((modelViewMatrix*vec4(face.xyz,0.)).xyz)*face.w; vec2 cell=vec2(mod(look.y,2.),floor(look.y*.5)); vUv=(cell+(q*.96+1.)*.5)*.5; gl_Position=projectionMatrix*p; }`;
const PUFF_F = `precision highp float; uniform sampler2D map; uniform vec3 sunV,upV,sunC,ambC,ink,ink2; uniform float power; varying vec2 vUv,vRot,vP; varying vec3 vN; varying vec4 vLook;
void main(){ vec4 x=texture2D(map,vUv); float o=clamp(vLook.z,0.,1.)*power, a=x.a*o*smoothstep(0.,1.,x.a+o*.9); if(a<.004) discard; vec2 q=x.rg*2.-1.; vec3 n=vec3(vRot.x*q.x-vRot.y*q.y,vRot.y*q.x+vRot.x*q.y,sqrt(max(.05,1.-dot(q,q)))); vec3 N=normalize(n*.62+vN);
  float shade=vLook.w<0.?1.+vLook.w:1., heat=max(vLook.w,0.); float l=smoothstep(-.45,1.05,dot(N,sunV)); float up=.5+.5*dot(N,upV); float deep=mix(.70,1.,x.b);
  vec3 base=mix(ink2,ink,clamp(shade*.6+.4*l,0.,1.)*mix(.72,1.,x.b)); vec3 col=base*(ambC*(.5+.7*up)+sunC*l*(.35+.65*shade))*deep;
  float ember=clamp(heat*(1.25-x.b*.95)*smoothstep(.1,.9,x.a),0.,1.5); vec3 fire=mix(vec3(.42,.07,.02),vec3(1.,.42,.11),smoothstep(.12,.55,ember)); fire=mix(fire,vec3(1.,.80,.48),smoothstep(.5,.95,ember)); fire=mix(fire,vec3(1.,.97,.9),smoothstep(.95,1.4,ember)); col=mix(col,fire,smoothstep(.03,.5,ember));
  gl_FragColor=vec4(min(col,vec3(1.))*a,a); }`;

let sheet; // four billows of smoke, made once: normals in red and green, depth in blue, edge in alpha
function billows() {
  if (sheet) return sheet; const S = 256, W = S * 2, out = new Uint8Array(W * W * 4); let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const G = 64, grid = Float32Array.from({ length: G * G }, rnd), val = (x, y) => { const i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, u = f * f * (3 - 2 * f), v = g * g * (3 - 2 * g), at = (a, b) => grid[((b % G) * G + (a % G))]; return mix(mix(at(i, j), at(i + 1, j), u), mix(at(i, j + 1), at(i + 1, j + 1), u), v); }, fbm = (x, y) => 0.5 * val(x, y) + 0.27 * val(x * 2.1 + 5, y * 2.1 + 9) + 0.15 * val(x * 4.3 + 2, y * 4.3 + 1) + 0.08 * val(x * 8.7 + 3, y * 8.7 + 4);
  for (let v = 0; v < 4; v++) {
    const wx = new Float32Array(S * S), wy = new Float32Array(S * S), ws = new Float32Array(S * S), top = new Float32Array(S * S), al = new Float32Array(S * S);
    const ball = (cx, cy, cz, r) => { const x0 = Math.max(0, Math.floor(((cx - r + 1) / 2) * S)), x1 = Math.min(S - 1, Math.ceil(((cx + r + 1) / 2) * S)), y0 = Math.max(0, Math.floor(((cy - r + 1) / 2) * S)), y1 = Math.min(S - 1, Math.ceil(((cy + r + 1) / 2) * S)); for (let j = y0; j <= y1; j++) for (let i = x0; i <= x1; i++) { const x = ((i + 0.5) / S) * 2 - 1 - cx, y = ((j + 0.5) / S) * 2 - 1 - cy, d = r * r - x * x - y * y; if (d <= 0) continue; const z = Math.sqrt(d), h = cz + z, k = j * S + i, w = Math.exp(11 * h) * smooth(0, 0.5, z / r); wx[k] += (w * x) / r; wy[k] += (w * y) / r; ws[k] += w; if (h > top[k]) top[k] = h; const e = smooth(0, 0.95, z / r); if (e > al[k]) al[k] = e; } };
    ball(0, 0, 0, 0.58); for (const [n, d0, r0, r1] of [[30, 0.56, 0.17, 0.17], [90, 0.68, 0.07, 0.09], [240, 0.72, 0.03, 0.045]]) for (let i = 0; i < n; i++) { const a = rnd() * 6.283, d = Math.sqrt(rnd()) * d0; ball(Math.cos(a) * d, Math.sin(a) * d, Math.sqrt(Math.max(0, 0.42 - d * d)) * 0.84, r0 + rnd() * r1); }
    const ox = (v % 2) * S, oy = (v >> 1) * S; for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) { const k = j * S + i, o = ((oy + j) * W + ox + i) * 4, w = ws[k] || 1, x = ((i + 0.5) / S) * 2 - 1, y = ((j + 0.5) / S) * 2 - 1, R = Math.hypot(x, y); const u = i / 26 + v * 13, t = j / 26 + v * 7, f = fbm(u, t), gx = (fbm(u + 0.12, t) - f) * 2.6, gy = (fbm(u, t + 0.12) - f) * 2.6; out[o] = 127.5 + 127.5 * clamp((wx[k] / w) * 0.82 - gx, -1, 1); out[o + 1] = 127.5 + 127.5 * clamp((wy[k] / w) * 0.82 - gy, -1, 1); out[o + 2] = 255 * clamp(((top[k] - 0.18) / 0.62) * (0.72 + 0.56 * f), 0, 1); out[o + 3] = 255 * al[k] * (1 - smooth(0.42, 0.95, R + (f - 0.5) * 0.75)); }
  }
  sheet = new T.DataTexture(out, W, W, T.RGBAFormat); sheet.magFilter = T.LinearFilter; sheet.minFilter = T.LinearMipmapLinearFilter; sheet.generateMipmaps = true; sheet.needsUpdate = true; return sheet;
}
let disc, circle; // shared shapes
function shapes() {
  if (disc) return; const p = [], ix = [], A = 96, B = 14; for (let j = 0; j <= B; j++) for (let i = 0; i <= A; i++) p.push(1 - (1 - j / B) ** 1.6, (i / A) * 2 * Math.PI, 0); // closer together near the rim
  for (let j = 0; j < B; j++) for (let i = 0; i < A; i++) { const a = j * (A + 1) + i, b = a + A + 1; ix.push(a, b, a + 1, a + 1, b, b + 1); } disc = new T.BufferGeometry(); disc.setAttribute("position", new T.Float32BufferAttribute(p, 3)); disc.setIndex(ix);
  circle = { p: [], ix: [], n: 192 }; for (let i = 0; i <= circle.n; i++) { const a = (i / circle.n) * 2 * Math.PI; circle.p.push(a, -1, 0, a, 1, 0); if (i < circle.n) { const k = 2 * i; circle.ix.push(k, k + 1, k + 2, k + 2, k + 1, k + 3); } }
}
const LOOKS = { // ink = lit side, ink2 = deep side; top = height of the cloud in km if the scene does not say
  nuclear: { ink: [0.95, 0.9, 0.85], ink2: [0.52, 0.42, 0.38], dust: [0.36, 0.31, 0.27], cap: 170, stem: 110, skirt: 70, ring: 0.135, tube: 0.095, neck: 0.024, cool: 1.9, grow: 5.2 },
  bomb: { ink: [0.52, 0.49, 0.46], ink2: [0.13, 0.12, 0.12], dust: [0.30, 0.27, 0.23], cap: 60, stem: 50, skirt: 26, ring: 0.13, tube: 0.15, neck: 0.075, cool: 0.9, grow: 3.6 },
  volcano: { ink: [0.74, 0.70, 0.66], ink2: [0.27, 0.245, 0.235], dust: [0.25, 0.23, 0.21], cap: 110, stem: 130, skirt: 26, ring: 0.3, tube: 0.075, neck: 0.03, cool: 1e9, grow: 6 },
  impact: { ink: [0.60, 0.50, 0.43], ink2: [0.19, 0.14, 0.12], dust: [0.27, 0.21, 0.17], cap: 120, stem: 80, skirt: 90, ring: 0.2, tube: 0.13, neck: 0.08, cool: 4.2, grow: 5.5 },
};
const INKS = [[1, 0.29, 0.2], [1, 0.6, 0.36], [1, 0.84, 0.55], [0.9, 0.92, 0.94]];

export class Blast {
  /** thing = one "blast" of a scene. rings must be sorted from small to large. */
  constructor(G, thing) {
    shapes(); this.G = G; this.thing = thing; this.kind = LOOKS[thing.power] ? thing.power : "bomb"; const L = (this.L = LOOKS[this.kind]), rings = (this.rings = thing.rings || []), most = rings.length ? rings[rings.length - 1].km : 0;
    this.top = thing.top || { nuclear: clamp(most * 1.8, 8, 64), bomb: clamp(most * 0.9, 0.4, 6), volcano: 25, impact: clamp(most * 0.4, 8, 220) }[this.kind]; this.hob = (thing.hob ?? { nuclear: 560, bomb: 0, volcano: 0, impact: 0 }[this.kind]) / 1000;
    const [lat, lon] = thing.at, U = vec(lat, lon), E = vec(0, lon + 90), S = [E[1] * U[2] - E[2] * U[1], E[2] * U[0] - E[0] * U[2], E[0] * U[1] - E[1] * U[0]]; this.U = U; this.E = E; this.S = S;
    const g = (this.group = new T.Group()); g.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(new T.Vector3(...E), new T.Vector3(...U), new T.Vector3(...S))); g.scale.setScalar(1 / KM); this.lift(0);
    this.eye = { value: new T.Vector3() }; this.size = { value: new T.Vector2(1, 1) }; const col = (c) => ({ value: new T.Vector3(...c) }), num = (n = 0) => ({ value: n });
    const add = (geo, vs, fs, u, blend, order) => { const m = new T.Mesh(geo, new T.ShaderMaterial({ vertexShader: vs, fragmentShader: fs, uniforms: { eye: this.eye, size: this.size, ...u }, transparent: true, depthTest: false, depthWrite: false, side: T.DoubleSide, ...blend })); m.frustumCulled = false; m.renderOrder = order; m.visible = false; g.add(m); return m; };
    const soft = { blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor, blendEquation: T.AddEquation }, plus = { blending: T.AdditiveBlending, premultipliedAlpha: true }, lit = { blending: T.CustomBlending, blendSrc: T.DstColorFactor, blendDst: T.OneFactor, blendEquation: T.AddEquation }; // lit: the ground itself gets brighter
    this.light = add(disc, DISC_V, LIGHT_F, { rad: num(1), power: num(), ink: col([1, 0.95, 0.85]) }, lit, 10); this.dust = add(disc, DISC_V, DUST_F, { rad: num(1), power: num(), age: num(), ink: col(L.dust) }, soft, 11); this.shock = add(disc, DISC_V, SHOCK_F, { rad: num(1), power: num(), ink: col([0.9, 0.93, 0.95]) }, plus, 14);
    this.marks = rings.map((r, i) => { const ink = INKS[Math.min(i + (rings.length > 3 ? 0 : 0), 3)], geo = new T.BufferGeometry(); geo.setAttribute("position", new T.Float32BufferAttribute(circle.p, 3)); const high = new T.BufferAttribute(new Float32Array(circle.p.length / 3), 1); geo.setAttribute("high", high); geo.setIndex(circle.ix); return { km: r.km, high, a: 0, ink, fill: add(disc, DISC_V, FILL_F, { rad: num(r.km), power: num(), ink: col(ink) }, soft, 12), line: add(geo, RING_V, RING_F, { rad: num(r.km), wide: num(5), power: num(), ink: col(ink) }, soft, 13) }; });
    const quad = new T.BufferGeometry(); quad.setAttribute("position", new T.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); quad.setIndex([0, 1, 2, 0, 2, 3]); this.glow = add(quad, GLOW_V, GLOW_F, { wideKm: num(1), least: num(0), at: { value: new T.Vector3() }, power: num(), core: num(0.3), ink: col([1, 0.8, 0.5]) }, plus, 21);
    const few = G.small ? 0.62 : 1; this.n = [L.cap, L.stem, L.skirt].map((n) => Math.round(n * few)); const N = (this.N = this.n[0] + this.n[1] + this.n[2]), ig = new T.InstancedBufferGeometry(); ig.setAttribute("position", quad.getAttribute("position")); ig.setIndex(quad.index);
    this.at = {}; for (const k of ["spot", "look", "face"]) { const a = (this.at[k] = new T.InstancedBufferAttribute(new Float32Array(N * 4), 4)); a.setUsage(T.DynamicDrawUsage); ig.setAttribute(k, a); } ig.instanceCount = N;
    this.cloud = add(ig, PUFF_V, PUFF_F, { map: { value: billows() }, sunV: col([0, 1, 0]), upV: col([0, 1, 0]), sunC: col([1, 1, 1]), ambC: col([0.4, 0.45, 0.5]), ink: col(L.ink), ink2: col(L.ink2), power: num(1) }, soft, 20);
    this.tmp = { spot: new Float32Array(N * 4), look: new Float32Array(N * 4), face: new Float32Array(N * 4), far: new Float32Array(N), order: new Uint16Array(N) }; for (let i = 0; i < N; i++) this.tmp.order[i] = i;
    let seed = Math.round(Math.abs(lat * 1000 + lon * 77)) + 11; const rnd = () => ((seed = (seed * 16807 + 13) % 2147483647) / 2147483647); this.rnd = new Float32Array(N * 6); for (let i = 0; i < N * 6; i++) this.rnd[i] = rnd(); this.up = this.low = 1; this.smoke = false; this.m = new T.Matrix4(); G.scene.add(g);
  }
  /** Height of the ground here, in km. */
  lift(km) { this.ground = km; const r = 1 + km / KM; this.group.position.set(this.U[0] * r, this.U[1] * r, this.U[2] * r); }
  /** Lays the rings over hills. high(lat, lon) in km above sea. */
  drape(high) { this.lift(high(this.thing.at[0], this.thing.at[1])); for (const m of this.marks) { const n = circle.n, a = m.high.array, U = this.U, E = this.E, S = this.S, w = m.km / KM, c = Math.cos(w), s = Math.sin(w); if (m.km > 60) continue; for (let i = 0; i <= n; i++) { const t = ((i % n) / n) * 2 * Math.PI, x = s * Math.cos(t), z = s * Math.sin(t), p = [U[0] * c + E[0] * x + S[0] * z, U[1] * c + E[1] * x + S[1] * z, U[2] * c + E[2] * x + S[2] * z]; a[2 * i] = a[2 * i + 1] = Math.max(0, high(Math.asin(clamp(p[1], -1, 1)) / RAD, Math.atan2(-p[2], p[0]) / RAD) - this.ground) + 0.004; } m.high.needsUpdate = true; } }
  /** How strong the white flash is, 0..1. One single flash, no flicker. */
  flash(age) { if (this.kind !== "nuclear" && this.kind !== "impact") return 0; return age <= 0 ? 0 : age < 0.1 ? age / 0.1 : Math.exp(-(age - 0.1) / 0.5); }
  /** Where the shock ring is, in km. */
  front(age) { const s = this.kind === "nuclear" ? this.top / 8 : this.kind === "impact" ? this.top / 5 : this.top / 2.2; return age <= 0 ? 0 : s * (0.3 + 1.75 * age ** 0.86); }
  /**
   * age = seconds of film since the blast; a = how visible it is (0..1); still = show the end state.
   * sun = direction of the sun, eye = place of the camera (both as the globe counts).
   */
  frame(age, a, { sun, eye, w, h, dpr, vis, still }) {
    const k = this.kind, L = this.L, top = this.top, on = a > 0.003 && vis > 0.003 && age > 0; this.group.visible = a > 0.003 && vis > 0.003; if (!this.group.visible) return; const v = a * vis;
    const dx = eye[0] - this.group.position.x, dy = eye[1] - this.group.position.y, dz = eye[2] - this.group.position.z, dot = (b) => (dx * b[0] + dy * b[1] + dz * b[2]) * KM; this.eye.value.set(dot(this.E), dot(this.U), dot(this.S)); this.size.value.set(w / 2, h / 2);
    const set = (m, p) => { m.visible = p > 0.003; m.material.uniforms.power.value = p; }, sunUp = this.U[0] * sun[0] + this.U[1] * sun[1] + this.U[2] * sun[2], day = smooth(-0.14, 0.2, sunUp);
    // light on the land, dust, shock ring
    const fl = still ? 0 : this.flash(age), hot = still || !on ? 0 : k === "volcano" ? 0 : Math.exp(-age / (L.cool * 0.8)), F = this.front(age); this.light.material.uniforms.rad.value = top * (k === "bomb" ? 1.2 : 2.6); set(this.light, on ? v * (fl * 7 + hot * (k === "bomb" ? 2.2 : 3)) : 0);
    this.dust.material.uniforms.rad.value = top * 0.34 * (0.25 + 0.75 * (1 - Math.exp(-age / 3))); this.dust.material.uniforms.age.value = still ? 9 : age; set(this.dust, on ? v * 0.62 * smooth(0.4, 3, age) * mix(0.35, 1, day) * (0.45 + 0.55 * this.low) : 0);
    const end = top * (k === "bomb" ? 1.6 : 1.25); this.shock.material.uniforms.rad.value = Math.max(F, 0.01); set(this.shock, on && !still && k !== "volcano" ? v * 0.5 * smooth(0, 0.25, age) * (1 - smooth(end * 0.35, end, F)) * mix(0.55, 1, day) : 0);
    // rings of damage: each one appears when the shock has passed it
    for (const m of this.marks) { m.a = !on ? 0 : still || k === "volcano" ? 1 : smooth(0.15, 1.1, age - ((m.km / (top / (k === "nuclear" ? 8 : k === "impact" ? 5 : 2.2)) - 0.3) / 1.75 > 0 ? Math.min(6, ((m.km / (top / (k === "nuclear" ? 8 : k === "impact" ? 5 : 2.2)) - 0.3) / 1.75) ** 1.16) : 0)); m.line.material.uniforms.wide.value = 5; set(m.line, v * m.a * 0.95); set(m.fill, v * m.a); }
    // the cloud
    const px = (top * h) / (2 * 0.2867 * Math.max(1e-6, Math.hypot(dx, dy, dz) * KM)); this.px = px; const seen = on && px > 5 && this.up + this.low > 0.01; if (seen) { this.#puffs(age, still, hot, eye); const u = this.cloud.material.uniforms, m = this.m.multiplyMatrices(this.G.cam.matrixWorldInverse, this.group.matrixWorld); u.sunV.value.set(sun[0], sun[1], sun[2]).transformDirection(this.G.cam.matrixWorldInverse); u.upV.value.set(0, 1, 0).transformDirection(m); const low = smooth(0.35, 0.02, sunUp); u.sunC.value.set(mix(0.98, 1.05, low), mix(0.95, 0.74, low), mix(0.9, 0.5, low)).multiplyScalar(day); u.ambC.value.set(mix(0.055, 0.42, day), mix(0.065, 0.46, day), mix(0.09, 0.54, day)); if (fl > 0.01) u.ambC.value.addScalar(fl * 0.8); this.cloud.material.uniforms.power.value = v * smooth(0.05, 0.5, still ? 9 : age); } this.cloud.visible = seen;
    // the fireball
    const g = this.glow.material.uniforms; if (k === "volcano") { g.at.value.set(0, top * 0.012, 0); g.wideKm.value = top * 0.07; g.core.value = 0.12; g.least.value = 0; g.ink.value.set(1, 0.34, 0.1); set(this.glow, on ? v * 0.5 : 0); }
    else { const r = top * (k === "bomb" ? 0.16 : 0.05) * (0.55 + 1.5 * (1 - Math.exp(-age / 1.1))); g.at.value.set(0, this.rise, 0); if (!seen) g.at.value.y = this.hob; g.wideKm.value = r * 3.4; g.core.value = 0.3; g.least.value = k === "bomb" ? 7 + 9 * hot : 10 + 46 * hot; g.ink.value.set(1, mix(0.3, 0.86, hot), mix(0.06, 0.66, hot * hot)); set(this.glow, on ? v * Math.min(1.25, hot * 1.5) * (1 - smooth(L.cool * 1.1, L.cool * 2.2, age)) : 0); }
  }
  #puffs(age, still, hot, eye) {
    const { L, top, n, N, rnd, tmp, hob, kind } = this, { spot, look, face, far, order } = tmp, vol = kind === "volcano", imp = kind === "impact", t = still ? Math.max(age, 14) : age, move = still ? 14 : age;
    const g = 1 - Math.exp(-t / L.grow), early = 1 - Math.exp(-t / 1.4), H = hob + (top - hob) * g * 0.93 + top * 0.07 * (1 - Math.exp(-t / 14)), rc = Math.min(top * L.tube * (0.42 + 0.58 * g), H * 0.5), Rc = top * L.ring * (0.12 * early + 0.88 * (vol ? 1 - Math.exp(-Math.max(0, t - 2) / 9) : g)), Hc = Math.max(H - rc * 0.9, hob); this.rise = Hc; const heat = still || vol ? 0 : Math.exp(-t / L.cool), wind = ((this.thing.wind ?? 90) - 90) * RAD, wx = Math.cos(wind), wz = Math.sin(wind), blow = vol ? 0.55 * top * (1 - Math.exp(-t / 16)) : top * 0.06 * (1 - Math.exp(-t / 20)); let i = 0;
    const put = (x, y, z, s, a, h, nx, ny, nz, nw, turn, r) => { const o = 4 * i; spot[o] = x; spot[o + 1] = y; spot[o + 2] = z; spot[o + 3] = s; look[o] = turn; look[o + 1] = Math.floor(r * 3.999); look[o + 2] = a; look[o + 3] = h; face[o] = nx; face[o + 1] = ny; face[o + 2] = nz; face[o + 3] = nw; i++; };
    // cap: a ring of smoke that keeps rolling, up through the middle and down on the outside
    for (let j = 0; j < n[0]; j++) {
      const q = 6 * i, az = rnd[q] * 6.2832, roll = rnd[q + 1] * 6.2832 - move * (vol ? 0.1 : 0.42) * (1 - 0.6 * g), tube = Math.sqrt(0.18 + 0.82 * rnd[q + 2]), co = Math.cos(roll), si = Math.sin(roll), ca = Math.cos(az), sa = Math.sin(az); let R = Math.max(0, Rc * (vol ? Math.sqrt(rnd[q + 3]) : 1) + rc * tube * co), y = Hc + rc * tube * si * (vol ? 0.55 : 0.82) + (j % 5 === 0 && !vol ? rc * 0.45 : 0); if (j % 5 === 0 && !vol) R *= 0.45; // some puffs close the top of the dome
      const share = clamp(R / (Rc + rc), 0, 1), drift = blow * (vol ? 0.25 + share * 0.75 : 1), s = rc * (0.62 + 0.42 * rnd[q + 4]) * (vol ? 1.15 : 1), low = clamp((Hc - y) / rc, 0, 1); put(R * ca + wx * drift, y, R * sa + wz * drift, s, this.up * (vol ? 0.72 : 0.86) * smooth(vol ? 1.5 : 0.1, vol ? 5 : 0.8, t), heat > 0.03 ? heat * 1.5 * (1 - 0.35 * rnd[q + 5]) : -low * 0.5, ca * (0.4 + 0.6 * co), si * 0.9 + 0.25, sa * (0.4 + 0.6 * co), 0.85, rnd[q + 5] * 6.28 + move * 0.05 * (rnd[q + 4] - 0.5), rnd[q + 3]);
    }
    // stem: dust drawn up from the ground, or the column of an eruption
    const reach = Hc * (vol ? 1 : smooth(0.5, 2.6, t)), neck = top * L.neck;
    for (let j = 0; j < n[1]; j++) {
      const q = 6 * i, f = (rnd[q] + move * (vol ? 0.075 : 0.05) * (0.7 + 0.6 * rnd[q + 1])) % 1, y = f * reach, wide = vol ? neck * (0.55 + 3.4 * f ** 1.5) : neck * (0.9 + 1.9 * Math.exp(-f * 9) + 1.25 * f ** 3), az = rnd[q + 2] * 6.2832 + y * 0.5 / top * 6 + move * 0.08, R = wide * Math.sqrt(rnd[q + 3]) * 0.8, ca = Math.cos(az), sa = Math.sin(az), drift = blow * f * f * (vol ? 0.35 : 0.8), s = wide * (0.6 + 0.95 * rnd[q + 4] ** 1.6) + top * 0.006, sway = vol ? 0 : neck * 0.55 * smooth(0.05, 0.3, f), edge = smooth(0, 0.05, f) * (1 - smooth(0.93, 1, f)), warm = vol ? Math.max(0, 1 - f * 16) * 1.1 : heat * (0.3 + 0.9 * f * f) * 1.1;
      put(R * ca + wx * drift + sway * Math.sin(f * 7 + 1), y + s * 0.3, R * sa + wz * drift + sway * Math.cos(f * 5.3), s, this.up * 0.8 * edge * smooth(0.5, 1.6, t), warm > 0.03 ? warm : -(0.18 + 0.42 * smooth(0.6, 0.95, f)), ca, 0.12, sa, 0.9, rnd[q + 5] * 6.28 + move * 0.06 * (rnd[q + 4] - 0.5), rnd[q + 1]);
    }
    // skirt: dust rolling out over the ground; at an impact, rock thrown up in a wide curtain
    for (let j = 0; j < n[2]; j++) {
      const q = 6 * i, az = rnd[q] * 6.2832, f = Math.sqrt(rnd[q + 1]), out = 1 - Math.exp(-t / (imp ? 6 : 3.2)), R = top * (imp ? 0.14 + 0.62 * out * (0.35 + 0.65 * f) : (0.04 + 0.13 * out) * (0.3 + 0.7 * f)), ca = Math.cos(az), sa = Math.sin(az), hi = imp ? top * 0.42 * f * Math.sin(Math.PI * clamp(0.08 + out * 0.86, 0, 1)) : top * 0.008 * rnd[q + 2], s = top * (imp ? 0.06 + 0.05 * rnd[q + 3] : 0.016 + 0.02 * rnd[q + 3] * (0.6 + out)), bend = (R * R) / (2 * KM), fire = imp ? 0 : (1 - this.up) * (this.smoke ? 1 : 0), G = 1 + fire * 0.9 * rnd[q + 5], lean = fire * top * 0.13 * rnd[q + 2] ** 2;
      put(R * ca * (1 - 0.25 * fire) + wx * lean, hi + s * 0.4 * G - bend + lean * 0.8, R * sa * (1 - 0.25 * fire) + wz * lean, s * G, this.low * (imp ? 0.55 : 0.4) * smooth(0.3, 1.4, t) * (1 - (imp ? 0.6 : 0.45) * smooth(6, 22, t) * (1 - fire)), heat * (imp ? 1.2 : 0.35) > 0.03 ? heat * (imp ? 1.2 : 0.35) : fire > 0.5 && rnd[q + 2] < 0.3 ? 0.17 * rnd[q + 4] + 0.04 : -0.3 - 0.55 * fire, ca * 0.6, 0.6, sa * 0.6, 0.8, rnd[q + 4] * 6.28, rnd[q + 5]);
    }
    // from far to near, so that the soft edges lie over each other in the right order (the order hardly changes from one picture to the next)
    const e = this.eye.value; for (let j = 0; j < N; j++) { const o = 4 * j, x = spot[o] - e.x, y = spot[o + 1] - e.y, z = spot[o + 2] - e.z; far[j] = x * x + y * y + z * z; } for (let j = 1; j < N; j++) { const c = order[j], d = far[c]; let m = j - 1; while (m >= 0 && far[order[m]] < d) { order[m + 1] = order[m]; m--; } order[m + 1] = c; }
    for (const key of ["spot", "look", "face"]) { const a = tmp[key], b = this.at[key].array; for (let j = 0; j < N; j++) { const o = 4 * order[j], p = 4 * j; b[p] = a[o]; b[p + 1] = a[o + 1]; b[p + 2] = a[o + 2]; b[p + 3] = a[o + 3]; } this.at[key].needsUpdate = true; }
  }
  gone() { this.G.scene.remove(this.group); for (const m of this.group.children) { if (m.geometry !== disc) m.geometry.dispose(); m.material.dispose(); } }
}
