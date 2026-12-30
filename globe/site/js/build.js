// Real buildings in 3D: outlines and heights from Overture Maps stand up when the person comes near one of the places.
// Everything is drawn in metres around a local origin, so that nothing shakes close to the ground.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth, vec, km } from "./geo.js";

const url = (f) => new URL(`../${f}`, import.meta.url).href;
export const R = 6371000;

/** A flat metre grid that touches the ball at a place: x east, y up, z south. */
export class Spot {
  constructor(lat, lon) {
    this.lat = lat; this.lon = lon; const a = lat * RAD, b = lon * RAD;
    this.E = [-Math.sin(b), 0, -Math.cos(b)]; this.U = vec(lat, lon); this.N = [-Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)];
    this.turn = new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(new T.Vector3(...this.E), new T.Vector3(...this.U), new T.Vector3(...this.N.map((v) => -v))));
  }
  /** Puts a mesh whose corners are metres on the ball. */
  stand(m) { m.position.set(...this.U); m.quaternion.copy(this.turn); m.scale.setScalar(1 / R); m.updateMatrixWorld(true); m.matrixAutoUpdate = false; m.frustumCulled = false; return m; }
  /** A direction or, with far, a point of the ball as local metres. */
  dir(v, out) { const d = (a) => a[0] * v.x + a[1] * v.y + a[2] * v.z; return out.set(d(this.E), d(this.U), -d(this.N)); }
  point(v, out) { const x = v.x - this.U[0], y = v.y - this.U[1], z = v.z - this.U[2], d = (a) => (a[0] * x + a[1] * y + a[2] * z) * R; return out.set(d(this.E), d(this.U), -d(this.N)); }
  /** Local metres (east, north) of a place, and back. */
  to(lat, lon) { const a = lat * RAD, o = (lon - this.lon) * RAD, l = this.lat * RAD; return [R * Math.cos(a) * Math.sin(o), R * (Math.sin(a) * Math.cos(l) - Math.cos(a) * Math.sin(l) * Math.cos(o))]; }
  from(e, n) { const x = e / R, y = n / R, u = Math.sqrt(1 - x * x - y * y), l = this.lat * RAD; return [Math.asin(y * Math.cos(l) + u * Math.sin(l)) / RAD, this.lon + Math.atan2(x, u * Math.cos(l) - y * Math.sin(l)) / RAD]; }
}

// ---- shared pieces of shader ----
export const NOISE = `float h21(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }`;
/** Sun light and shade, the same for buildings, ground and festival. */
export const LIGHT = `
uniform vec3 sun; uniform float day, power, shadeOn; uniform highp sampler2DShadow shadeT; uniform mat4 shadeM; uniform float shadeStep;
float shade(vec3 p, vec3 n){ if(shadeOn<.5) return 1.; vec4 q=shadeM*vec4(p+n*1.2,1.); if(abs(q.x)>.995||abs(q.y)>.995) return 1.; vec3 s=q.xyz*.5+.5; s.z-=.0004; float a=0.;
  a+=texture(shadeT,s+vec3(-.6,-.2,0.)*shadeStep)+texture(shadeT,s+vec3(.6,.2,0.)*shadeStep)+texture(shadeT,s+vec3(-.2,.6,0.)*shadeStep)+texture(shadeT,s+vec3(.2,-.6,0.)*shadeStep); return a*.25; }
/** 1 on flat ground in the sun, less on sides turned away and in the shade. */
float lit(vec3 p, vec3 n){ float up=max(sun.y,.12), d=clamp(dot(n,sun)/up,0.,1.7); return .40+.10*n.y-.10+.60*min(d,1.35)*shade(p,n); }`;

/** Shade map: the place as the sun sees it, drawn again only when the sun has moved. */
export class Shade {
  constructor(G, reach, size) {
    this.G = G; this.reach = reach; const d = new T.DepthTexture(size, size, T.UnsignedIntType); d.compareFunction = T.LessEqualCompare; d.minFilter = d.magFilter = T.LinearFilter;
    this.map = new T.WebGLRenderTarget(size, size, { depthTexture: d, depthBuffer: true, generateMipmaps: false }); this.cam = new T.OrthographicCamera(-reach, reach, reach, -reach, 0, 1); this.scene = new T.Scene(); this.scene.matrixWorldAutoUpdate = false; this.was = new T.Vector3(); this.turn = new T.Matrix4();
    this.u = { shadeT: { value: d }, shadeM: { value: new T.Matrix4() }, shadeOn: { value: 0 }, shadeStep: { value: 1.3 / size } };
    const old = G.gl.getRenderTarget(); G.gl.setRenderTarget(this.map); G.gl.clear(); G.gl.setRenderTarget(old); // the picture must exist before it is first used, also at night
  }
  add(geometry, material) { const m = new T.Mesh(geometry, material); m.frustumCulled = false; m.matrixAutoUpdate = false; this.scene.add(m); this.stale = true; return m; }
  draw(sun) {
    const up = sun.y > 0.07; this.u.shadeOn.value = up ? 1 : 0; if (!up || (!this.stale && this.was.angleTo(sun) < 0.004)) return; this.was.copy(sun); this.stale = false; const c = this.cam, L = this.reach;
    c.near = 0; c.far = 4 * L; c.position.copy(sun).multiplyScalar(2 * L); c.up.set(0, 0, -1); if (Math.abs(sun.z) > 0.9) c.up.set(0, 1, 0); c.lookAt(0, 0, 0); c.updateMatrixWorld(true); c.updateProjectionMatrix();
    this.u.shadeM.value.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse); const gl = this.G.gl, t = gl.getRenderTarget(); gl.setRenderTarget(this.map); gl.clear(); gl.render(this.scene, c); gl.setRenderTarget(t);
  }
  dispose() { this.map.dispose(); this.map.depthTexture.dispose(); }
}

const GROW = `uniform float rise, reach; float grown(vec2 at, float seed){ float t=clamp(rise*1.7-length(at)/reach*.5-seed*.2,0.,1.); return 1.-(1.-t)*(1.-t)*(1.-t); }`;
const VERT = `${GROW}
attribute vec4 side, wall, info; uniform vec3 eye; varying vec3 vP, vN; varying vec3 vQ; flat varying vec4 vI; varying float vG;
void main(){ float v=wall.y*.1, g=grown(position.xz,info.x/255.); vG=g; vec3 p=vec3(position.x,position.y+v*g-(v<.05?5.:0.),position.z);
  vP=p; vN=side.xyz; vQ=vec3(wall.x*.1,v,wall.z*.1); vI=info; gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); if(g<.004) gl_Position=vec4(2.,2.,2.,1.); }`;
const FRAG = `precision highp float; precision highp sampler2DShadow; ${NOISE} ${LIGHT}
uniform vec3 ink[48]; uniform vec3 eye, air; uniform float lamps, fade, reach, airK; uniform sampler2D glowT; varying vec3 vP, vN; varying vec3 vQ; flat varying vec4 vI; varying float vG;
float band(float f, float a, float b, float w){ w=max(w,1e-4); return clamp((f-a)/w+.5,0.,1.)*clamp((b-f)/w+.5,0.,1.); }
void main(){
  float seed=vI.x/255., kind=mod(vI.y,8.), tone=.90+.20*h21(vec2(vI.x,vI.z)); vec3 n=normalize(vN), base=ink[int(vI.z+.5)]; float roof=step(.5,n.y), grey=dot(base,vec3(.3,.59,.11));
  // walls take a lighter, quieter version of the roof tone
  float pick=h21(vec2(vI.x*1.7,vI.z+3.)); vec3 paint=pick<.34?vec3(.80,.77,.71):pick<.56?vec3(.76,.70,.60):pick<.70?vec3(.72,.62,.53):pick<.86?vec3(.70,.71,.71):vec3(.66,.68,.62);
  vec3 skin=mix(mix(base,vec3(grey),.45),paint,.55)*tone; base=mix(base,vec3(grey)*vec3(1.04,1.,.95),.35)*1.12;  if(kind>.5&&kind<1.5) skin=mix(skin,vec3(.40,.47,.54),.62); if(kind>3.5&&kind<4.5) skin=mix(skin,vec3(.80,.74,.64),.55);
  vec3 col=mix(skin,base*mix(.98,1.10,tone-.4)*(1.+.05*step(12.,vQ.z)),roof); vec3 glow=vec3(0.); float away=length(eye-vP);
  if(kind>4.5){ // stadium seats, in rows
    float row=fract(vQ.y*.9), w=fwidth(vQ.y*.9); col=mix(vec3(.46,.50,.56)*tone,vec3(.34,.37,.42)*tone,band(row,.5,1.,w)*(1.-smoothstep(.3,.9,w))); }
  else if(roof<.5&&kind<2.5){
    float odd=h21(vec2(vI.x*2.3,7.)), odd2=h21(vec2(vI.x*3.1,17.)); vec2 cell=kind<.5?vec2(2.7+odd*1.7,3.15):kind<1.5?vec2(odd<.4?1.5:3.2+odd,3.9):vec2(6.+odd*3.,5.4), c=vQ.xy/cell, id=floor(c), f=fract(c), w=fwidth(c); float many=max(w.x,w.y), far=smoothstep(.35,.9,many);
    vec2 m=kind<.5?vec2(odd2<.25?.06:.16+odd2*.14,.24+odd*.08):kind<1.5?vec2(odd2<.5?.0:.07,.12+odd2*.12):vec2(.18,.34); float full=(1.-2.*m.x)*(1.-2.*m.y), pane=mix(band(f.x,m.x,1.-m.x,w.x)*band(f.y,m.y,1.-m.y+.04,w.y),full,far); float top=smoothstep(vQ.z,vQ.z-1.4,vQ.y)*smoothstep(1.,2.,vQ.y); pane*=mix(1.,top,1.-far*.5);
    vec3 glass=mix(vec3(.10,.13,.17),vec3(.42,.53,.64),pow(clamp(1.-abs(dot(n,normalize(eye-vP))),0.,1.),2.)*.7+.12*h21(id+seed*77.)); col=mix(col,glass,pane*(kind>.5&&kind<1.5?.74:.55)*day+pane*.55*(1.-day));
    // lit windows: each has its own fixed value; far away whole groups of windows share one, so nothing flickers
    float part=(kind<.5?.36:kind<1.5?.30:.16)*(.45+1.1*h21(vec2(seed*913.,vI.z))), L=max(0.,log2(max(many,.001)*2.2)), l0=floor(L), k=L-l0; vec2 off=vec2(seed*131.,seed*57.); vec2 s0=vec2(exp2(l0)), s1=s0*2.;
    float a0=h21(floor(c/s0)+off+l0*17.), a1=h21(floor(c/s1)+off+(l0+1.)*17.), sharp=step(1.-part,h21(id+off)), b0=l0<.5?sharp:part*(.25+2.6*a0*a0*a0), b1=part*(.25+2.6*a1*a1*a1), on=mix(b0,b1,k);
    float cool=h21(id*1.7+off+3.1); vec3 warm=mix(vec3(1.,.62,.27),vec3(1.,.82,.55),cool); if(kind>.5&&kind<1.5) warm=mix(warm,vec3(.86,.92,1.),step(.55,cool)*.8); glow=warm*on*pane*(.55+.75*h21(id+off+9.))*1.05;
    if(kind<.5&&vQ.z<9.) glow*=.8;
  }
  float foot=mix(.52,1.,smoothstep(0.,mix(7.,16.,step(30.,vQ.z)),vQ.y)); col*=mix(foot,1.,roof);
  vec3 street=texture2D(glowT,vec2(vP.x,-vP.z)/reach*.5+.5).rgb; // light of the street lamps on the lower floors
  float L=lit(vP,n); vec3 sunny=mix(vec3(1.10,.96,.80),vec3(1.),smoothstep(.05,.5,sun.y)); vec3 bright=col*L*power*sunny+col*vec3(.03,.045,.07)*(1.-roof)*day;
  vec3 dim=col*vec3(.050,.060,.088)*(.8+.4*n.y)+col*street*(roof>.5?.10:.75*exp(-vQ.y/9.)+.06)+glow*lamps*smoothstep(.55,1.,vG);
  vec3 o=mix(dim,bright+glow*lamps*.6,day); o=mix(o,air,1.-exp(-away*airK)); gl_FragColor=vec4(o,fade);
}`;
const DARK_V = `${GROW} attribute vec4 wall, info; void main(){ float v=wall.y*.1; gl_Position=projectionMatrix*viewMatrix*vec4(position.x,position.y+v*grown(position.xz,info.x/255.)-(v<.05?5.:0.),position.z,1.); }`;
// a cloth over the ground: takes light away in the shade, adds the light of the street lamps
const CLOTH_V = `uniform vec3 eye; uniform float reach; varying vec3 vP; void main(){ vP=position; vec4 m=modelViewMatrix*vec4(position,1.); float d=length(eye-position); m.xyz*=1.-min(.4,(3.+d*.004)/d); gl_Position=projectionMatrix*m; }`;
const CLOTH_F = `precision highp float; precision highp sampler2DShadow; ${LIGHT} uniform sampler2D glowT; uniform float reach, lamps, fade, rise; varying vec3 vP;
void main(){ float edge=1.-smoothstep(.93,1.,length(vP.xz)/reach); float s=(1.-shade(vP,vec3(0.,1.,0.)))*day*.62*edge*fade*rise; vec3 g=texture2D(glowT,vec2(vP.x,-vP.z)/reach*.5+.5).rgb*lamps*(1.-day)*edge*fade; if(s+g.r<.004) discard; gl_FragColor=vec4(g*.55,s); }`;
// light of the roads, drawn once into a picture from above
const ROAD_V = `attribute vec4 way; varying vec3 vR; void main(){ vR=vec3(position.z,way.xy); gl_Position=projectionMatrix*viewMatrix*vec4(position.xy,0.,1.); }`;
const ROAD_F = `precision highp float; varying vec3 vR; void main(){ float x=abs(vR.x), kind=vR.z; float a=exp(-x*x*5.5), pool=.55+.45*cos(vR.y*6.2832); vec3 c=mix(vec3(1.,.60,.24),vec3(1.,.74,.44),kind); gl_FragColor=vec4(c*a*mix(.55,1.,pool)*mix(1.,.30,kind),1.); }`;
const LAMP_V = `attribute vec4 lamp; uniform vec3 eye; uniform float dpr, rise, lamps, day, high; varying vec3 vC; void main(){ vec3 p=position; float d=length(eye-p); vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m; float px=lamp.w*high/d; gl_PointSize=clamp(px,1.6,9.)*dpr; vC=lamp.rgb*lamps*(1.-day)*rise*min(1.,px/1.1+.12)*(1.-smoothstep(9e3,2e4,d)); if(vC.r<.004) gl_Position=vec4(2.,2.,2.,1.); }`;
const LAMP_F = `precision mediump float; varying vec3 vC; void main(){ float r=length(gl_PointCoord-.5)*2., a=smoothstep(1.,0.,r); gl_FragColor=vec4(vC*(a*a*.6+smoothstep(.45,.1,r)*.8),1.); }`;
const CAR_V = `attribute vec4 a0, a1; uniform vec3 eye; uniform float now, dpr, rise, lamps, day, high; varying vec3 vC; void main(){ float L=a1.w, t=fract(a0.w+now*a1.y/L); vec2 q=mix(a0.xy,vec2(a1.x,a1.z),t), w=vec2(a1.x,a1.z)-a0.xy; vec3 p=vec3(q.x,position.x,q.y); float d=length(eye-p); float to=dot(normalize(vec3(w.x,0.,w.y)),normalize(eye-p));
  gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); float px=2.4*high/d; gl_PointSize=clamp(px,1.5,7.)*dpr; vec3 c=to>0.?vec3(1.,.95,.84):vec3(1.,.13,.06); vC=c*(.25+.75*abs(to))*lamps*(1.-day)*rise*smoothstep(0.,.06,t)*smoothstep(1.,.94,t)*min(1.,px+.1)*(1.-smoothstep(5e3,1.1e4,d))*1.1; if(vC.r<.004) gl_Position=vec4(2.,2.,2.,1.); }`;

// ---- one place ----
class Town {
  constructor(B, row) { this.B = B; this.G = B.G; this.row = row; this.spot = new Spot(...row.at); this.rise = 0; this.ready = false; this.eye = new T.Vector3(); this.sun = new T.Vector3(); }
  async read() { const r = await fetch(url(`data/build/${this.row.id}.json`)); if (!r.ok) throw new Error(this.row.id); this.data = await r.json(); this.job = this.#make(); }
  /** Builds the mesh in small steps. Call until it says true. */
  step(ms) { const t = performance.now(); while (performance.now() - t < ms) if (this.job.next().done) { this.job = null; this.data = null; this.ready = true; return true; } return false; }
  *#make() {
    const d = this.data, G = this.G, b = Uint8Array.from(atob(d.b), (c) => c.charCodeAt(0)), count = G.small ? d.phone : d.count, S = this.spot; yield; let i = 0;
    const u = () => { let v = 0, s = 1, c; do { c = b[i++]; v += (c & 127) * s; s *= 128; } while (c > 127); return v; }, z = () => { const v = u(); return v & 1 ? -(v + 1) / 2 : v / 2; };
    let V = 0, I = 0, max = d.corners * 7 + 4000, pos = new Float32Array(max * 3), side = new Int8Array(max * 4), wall = new Uint16Array(max * 4), info = new Uint8Array(max * 4), idx = new Uint32Array(d.corners * 14 + 9000); const homes = (this.homes = []), red = [];
    const grow = (n, m) => { if (V + n > max) { max = Math.ceil(max * 1.4) + n; const c = (A, k) => { const x = new A.constructor(max * k); x.set(A); return x; }; pos = c(pos, 3); side = c(side, 4); wall = c(wall, 4); info = c(info, 4); } if (I + m > idx.length) { const x = new Uint32Array(Math.ceil(idx.length * 1.4) + m); x.set(idx); idx = x; } };
    const put = (x, z, v, nx, ny, nz, ul, H, seed, kind, ink) => { pos[3 * V] = x; pos[3 * V + 1] = 0; pos[3 * V + 2] = z; side[4 * V] = nx * 127; side[4 * V + 1] = ny * 127; side[4 * V + 2] = nz * 127; wall[4 * V] = Math.min(65535, ul * 10); wall[4 * V + 1] = Math.max(0, v * 10); wall[4 * V + 2] = H * 10; info[4 * V] = seed; info[4 * V + 1] = kind; info[4 * V + 2] = ink; return V++; };
    // small rooms on the roof (stairs, lifts, tanks), drawn so that a roof is not a bare plate
    const corner = (R0, k) => { for (const r of R0) { if (k < r.length) return r[k]; k -= r.length; } }, at2 = (R0, t) => { const [p, o, e] = [corner(R0, t[0]), corner(R0, t[1]), corner(R0, t[2])]; return (o.x - p.x) * (e.y - p.y) - (e.x - p.x) * (o.y - p.y); };
    const box = (x, y, ex, ey, wx, wy, lo, hi, seed, kind, ink) => { const c = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b2]) => [x + ex * wx * a - ey * wy * b2, y + ey * wx * a + ex * wy * b2]); for (let k = 0; k < 4; k++) { const p = c[k], o = c[(k + 1) % 4], L = Math.hypot(o[0] - p[0], o[1] - p[1]), nx = (o[1] - p[1]) / L, nz = (o[0] - p[0]) / L, a = put(p[0], -p[1], lo, nx, 0, nz, 0, hi, seed, kind, ink); put(o[0], -o[1], lo, nx, 0, nz, L, hi, seed, kind, ink); put(o[0], -o[1], hi, nx, 0, nz, L, hi, seed, kind, ink); put(p[0], -p[1], hi, nx, 0, nz, 0, hi, seed, kind, ink); idx[I++] = a; idx[I++] = a + 1; idx[I++] = a + 2; idx[I++] = a; idx[I++] = a + 2; idx[I++] = a + 3; } const a = V; for (const p of c) put(p[0], -p[1], hi, 0, 1, 0, 0, hi, seed, kind, ink); idx[I++] = a; idx[I++] = a + 1; idx[I++] = a + 2; idx[I++] = a; idx[I++] = a + 2; idx[I++] = a + 3; };
    let ax = 0, ay = 0;
    for (let q = 0; q < count; q++) {
      const f = b[i++], ink = b[i++], h = u() / 2, lo = f & 16 ? u() / 2 : 0, roof = f >> 5, rh = roof ? u() / 2 : 0, m = u(), sizes = [m >> 1]; if (m & 1) { const k = u(); for (let j = 0; j < k; j++) sizes.push(u()); }
      const rings = []; let x = ax, y = ay, first = true; for (const n of sizes) { const r = []; if (!first) { x = ax; y = ay; } for (let j = 0; j < n; j++) { x += z(); y += z(); if (first && !j) { ax = x; ay = y; } r.push(new T.Vector2(x / 2, y / 2)); } rings.push(r); first = false; }
      const kind = (f & 7) | (f & 8), seed = (q * 97 + (ax & 255) * 13) & 255, start = V, corners = sizes.reduce((s, n) => s + n, 0); grow(24 + corners * 5 + (roof === 2 || roof === 3 ? sizes[0] * 9 : roof === 1 ? sizes[0] * 3 : 0), 36 + corners * 9 + (roof === 2 || roof === 3 ? sizes[0] * 54 : 0));
      const eave = roof && roof < 4 ? Math.max(lo, h - rh) : h; let cx = 0, cy = 0;
      // walls
      if (eave > lo + 0.05) for (let ri = 0; ri < rings.length; ri++) { const r = rings[ri], n = r.length, top = roof === 4 && ri ? Math.max(0.5, h - rh) : eave; let run = 0; for (let j = 0; j < n; j++) { const p = r[j], o = r[(j + 1) % n], dx = o.x - p.x, dy = o.y - p.y, L = Math.hypot(dx, dy) || 1, nx = dy / L, nz = dx / L; if (top - lo < 0.1) continue; const a = put(p.x, -p.y, lo, nx, 0, nz, run, top, seed, kind, ink); put(o.x, -o.y, lo, nx, 0, nz, run + L, top, seed, kind, ink); put(o.x, -o.y, top, nx, 0, nz, run + L, top, seed, kind, ink); put(p.x, -p.y, top, nx, 0, nz, run, top, seed, kind, ink); idx[I++] = a; idx[I++] = a + 1; idx[I++] = a + 2; idx[I++] = a; idx[I++] = a + 2; idx[I++] = a + 3; run += L; } }
      for (const p of rings[0]) { cx += p.x / sizes[0]; cy += p.y / sizes[0]; }
      if (!roof || roof === 4) { // flat roof, or seats that fall towards the pitch
        const tri = T.ShapeUtils.triangulateShape(rings[0], rings.slice(1)), a = V; let ri = 0; for (const r of rings) { const fall = roof === 4 && ri++ ? rh : 0; for (const p of r) put(p.x, -p.y, h - fall, 0, 1, 0, 0, h, seed, kind, ink); } let big = 0, bt = null; for (const t of tri) { idx[I++] = a + t[0]; idx[I++] = a + t[1]; idx[I++] = a + t[2]; const A2 = Math.abs(at2(rings, t)); if (A2 > big) { big = A2; bt = t; } }
        if (!roof && big > 90 && h > 8 && h - lo > 5 && (kind & 7) < 2 && q < 6000) { const p = [0, 1, 2].map((k) => corner(rings, bt[k])), per = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) + Math.hypot(p[1].x - p[2].x, p[1].y - p[2].y) + Math.hypot(p[2].x - p[0].x, p[2].y - p[0].y), room = big / per, mx = (p[0].x + p[1].x + p[2].x) / 3, my = (p[0].y + p[1].y + p[2].y) / 3, e = p[1].clone().sub(p[0]).normalize(), wx = Math.min(room * 0.8, 2 + (seed % 5) * 0.5), wy = Math.min(room * 0.6, 1.6 + (seed % 3) * 0.6), up = h + 2 + (seed % 4) * 0.5; if (room > 2) box(mx, my, e.x, e.y, wx, wy, h, up, seed, (kind & 8) | 3, ink); }
      } else if (roof === 1) { const r = rings[0], n = r.length; for (let j = 0; j < n; j++) { const p = r[j], o = r[(j + 1) % n], dx = o.x - p.x, dy = o.y - p.y, L = Math.hypot(dx, dy) || 1, run = Math.max(1, Math.abs((cx - p.x) * dy - (cy - p.y) * dx) / L), s = Math.hypot(run, rh), ny = Math.max(0.52, run / s), nx = (dy / L) * Math.sqrt(1 - ny * ny), nz = (dx / L) * Math.sqrt(1 - ny * ny), a = put(p.x, -p.y, eave, nx, ny, nz, 0, h, seed, kind, ink); put(o.x, -o.y, eave, nx, ny, nz, 0, h, seed, kind, ink); put(cx, -cy, h, nx, ny, nz, 0, h, seed, kind, ink); idx[I++] = a; idx[I++] = a + 1; idx[I++] = a + 2; } }
      else { const r = rings[0], n = r.length, K = 8, line = roof === 2 ? (t) => [Math.cos(t * 1.5708), Math.sin(t * 1.5708)] : (t) => [t < 0.35 ? 1 + 0.16 * Math.sin((t / 0.35) * 3.1416 * 0.62) : (1 + 0.16 * Math.sin(3.1416 * 0.62)) * Math.pow(1 - (t - 0.35) / 0.65, 0.72), t]; const a = V;
        for (let k = 0; k <= K; k++) { const [w, up] = line(k / K), [w1, up1] = line(Math.min(1, k / K + 0.03)), [w0, up0] = line(Math.max(0, k / K - 0.03)); for (let j = 0; j < n; j++) { const px = r[j].x - cx, py = r[j].y - cy, L = Math.hypot(px, py) || 1, dr = (w1 - w0) * L, du = (up1 - up0) * rh, D = Math.hypot(dr, du) || 1; put(cx + px * w, -(cy + py * w), eave + rh * up, (px / L) * (du / D), Math.max(0.51, -dr / D), -(py / L) * (du / D), 0, h, seed, 4 | (kind & 8), ink); } }
        for (let k = 0; k < K; k++) for (let j = 0; j < n; j++) { const p = a + k * n + j, o = a + k * n + ((j + 1) % n); idx[I++] = p; idx[I++] = o; idx[I++] = o + n; idx[I++] = p; idx[I++] = o + n; idx[I++] = p + n; } }
      homes.push(start, V, cx, cy); if (h > 130 && lo < 5) red.push([cx, -cy, h, homes.length - 4]); if (q % 40 === 39) yield;
    }
    yield; const g = new T.BufferGeometry(), A = (n, a, k, norm) => { const x = new T.BufferAttribute(a.slice(0, V * k), k, norm); g.setAttribute(n, x); return x; }; this.pos = A("position", pos, 3); A("side", side, 4, true); yield; A("wall", wall, 4); A("info", info, 4); g.setIndex(new T.BufferAttribute(idx.slice(0, I), 1)); this.geometry = g; this.tris = I / 3; yield; this.#base(); yield;
    // light of the streets, seen from above
    const reach = d.r, w = Uint8Array.from(atob(d.roads), (c) => c.charCodeAt(0)); const rp = [], rw = [], ri = [], lamps = [], cars = [], wide = [30, 24, 19, 16, 12, 9]; let j = 0, X = 0, Y = 0, vn = 0;
    const ru = () => { let v = 0, s = 1, c; do { c = w[j++]; v += (c & 127) * s; s *= 128; } while (c > 127); return v; }, rz = () => { const v = ru(); return v & 1 ? -(v + 1) / 2 : v / 2; }; let rnd = 7; const dice = () => ((rnd = (rnd * 16807) % 2147483647) / 2147483647);
    while (j < w.length) { const c = w[j++], n = ru(), p = []; for (let k = 0; k < n; k++) { X += rz(); Y += rz(); p.push([X, Y]); } [X, Y] = p[0]; let run = 0, next = 14; const gap = [42, 36, 36, 38, 44, 40][c], W = wide[c];
      for (let k = 0; k + 1 < n; k++) { const [x0, y0] = p[k], [x1, y1] = p[k + 1], dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy); if (L < 0.5) continue; const nx = -dy / L, ny = dx / L, ex = (dx / L) * W * 0.35, ey = (dy / L) * W * 0.35, a = vn; for (const [sx, sy, r2, s] of [[x0 - ex, y0 - ey, run, -1], [x0 - ex, y0 - ey, run, 1], [x1 + ex, y1 + ey, run + L, 1], [x1 + ex, y1 + ey, run + L, -1]]) { rp.push(sx + nx * W * s, sy + ny * W * s, s); rw.push(r2 / gap, c / 5, 0, 0); vn++; } ri.push(a, a + 3, a + 2, a, a + 2, a + 1);
        while (next < run + L) { const t = (next - run) / L, s = c < 2 ? (Math.round(next / gap) % 2 ? 1 : -1) * 8 : 4.5; lamps.push(x0 + dx * t + nx * s, -(y0 + dy * t + ny * s), c); next += gap; }
        if (c < 4 && L > 25) { let k2 = L / [55, 60, 85, 130][c]; k2 = Math.floor(k2) + (dice() < k2 % 1 ? 1 : 0); for (let e = 0; e < k2; e++) { const back = dice() < 0.5, s = [7, 5, 3.5, 2.5][c], ox = -ny * 0 + nx * s * (back ? 1 : -1), oy = ny * s * (back ? 1 : -1), A0 = back ? [x1, y1] : [x0, y0], A1 = back ? [x0, y0] : [x1, y1]; cars.push([A0[0] + ox, -(A0[1] + oy), A1[0] + ox, -(A1[1] + oy), dice(), [19, 13, 11, 9][c] * (0.75 + dice() * 0.5), L]); } } run += L; }
      if (vn % 400 < 4) yield; }
    yield; const rg = new T.BufferGeometry(); rg.setAttribute("position", new T.Float32BufferAttribute(rp, 3)); rg.setAttribute("way", new T.Float32BufferAttribute(rw, 4)); rg.setIndex(ri);
    const gs = G.small ? 1024 : 2048, glow = new T.WebGLRenderTarget(gs, gs, { depthBuffer: false, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter }); this.glow = glow;
    const rs = new T.Scene(), rm = new T.Mesh(rg, new T.ShaderMaterial({ vertexShader: ROAD_V, fragmentShader: ROAD_F, blending: T.CustomBlending, blendEquation: T.MaxEquation, blendSrc: T.OneFactor, blendDst: T.OneFactor, depthTest: false, depthWrite: false, side: T.DoubleSide, transparent: true })); rm.frustumCulled = false; rs.add(rm); const rc = new T.OrthographicCamera(-reach, reach, reach, -reach, -1, 1); const old = G.gl.getRenderTarget(); G.gl.setRenderTarget(glow); G.gl.clear(); G.gl.render(rs, rc); G.gl.setRenderTarget(old); rg.dispose(); rm.material.dispose(); yield;
    // the meshes
    this.shade = new Shade(G, reach * 1.02, G.small ? 2048 : 4096); const pal = Array.from({ length: 48 }, (_, k) => { const s = d.ink.slice(6 * k, 6 * k + 6) || "808080", v = (o) => parseInt(s.slice(o, o + 2) || "80", 16) / 255; return new T.Vector3(v(0), v(2), v(4)); }), U = (this.u = { ...this.shade.u, sun: { value: this.sun }, eye: { value: this.eye }, day: { value: 1 }, power: { value: 1 }, lamps: { value: 1 }, fade: { value: 1 }, rise: { value: 0 }, reach: { value: reach }, ink: { value: pal }, glowT: { value: glow.texture }, air: { value: new T.Vector3() }, airK: { value: 0 }, dpr: { value: 1 }, high: { value: 1 }, now: { value: 0 } });
    const sh = (vertexShader, fragmentShader, o) => new T.ShaderMaterial({ vertexShader, fragmentShader, uniforms: U, ...o }), group = (this.group = new T.Group()); this.spot.stand(group);
    const M = (geo, mat, order, C = T.Mesh) => { const m = new C(geo, mat); m.frustumCulled = false; m.renderOrder = order; m.matrixAutoUpdate = false; group.add(m); return m; };
    this.body = M(g, sh(VERT, FRAG, { transparent: true, blending: T.NoBlending }), 21); this.shade.add(g, sh(DARK_V, "void main(){ gl_FragColor=vec4(1.); }", { side: T.DoubleSide, colorWrite: false }));
    const n = 72, cg = new T.PlaneGeometry(2 * reach, 2 * reach, n, n); cg.rotateX(-Math.PI / 2); this.cloth = M(cg, sh(CLOTH_V, CLOTH_F, { transparent: true, depthWrite: false, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor }), 20); yield;
    const lp = new Float32Array(lamps.length + red.length * 3), lc = new Float32Array(((lamps.length + red.length * 3) / 3) * 4); for (let k = 0; k < lamps.length / 3; k++) { lp[3 * k] = lamps[3 * k]; lp[3 * k + 2] = lamps[3 * k + 1]; const c = lamps[3 * k + 2], cold = dice() < 0.24; lc.set(cold ? [0.92, 0.94, 1, 2.2] : [1, 0.70, 0.38, 2.4], 4 * k); if (c > 3) lc.set([lc[4 * k] * 0.62, lc[4 * k + 1] * 0.62, lc[4 * k + 2] * 0.62, 1.7], 4 * k); }
    red.forEach(([x, z2, h, home], e) => { const k = lamps.length / 3 + e; lp[3 * k] = x; lp[3 * k + 2] = z2; lc.set([1, 0.10, 0.06, 5], 4 * k); }); this.red = red; this.nl = lamps.length / 3;
    const lg = new T.BufferGeometry(); this.lp = new T.BufferAttribute(lp, 3); lg.setAttribute("position", this.lp); lg.setAttribute("lamp", new T.BufferAttribute(lc, 4)); const add = { transparent: true, depthWrite: false, blending: T.AdditiveBlending }; this.lights = M(lg, sh(LAMP_V, LAMP_F, add), 24, T.Points);
    const few = G.small ? 900 : 2600; if (cars.length > few) { cars.sort((a, b2) => a[4] - b2[4]); cars.length = few; for (const c of cars) c[4] = dice(); } const cg2 = new T.BufferGeometry(), a0 = [], a1 = []; this.cp = new T.BufferAttribute(new Float32Array(cars.length * 3), 3); this.cars = cars; for (const c of cars) { a0.push(c[0], c[1], 0, c[4]); a1.push(c[2], c[5], c[3], c[6]); } cg2.setAttribute("position", this.cp); cg2.setAttribute("a0", new T.Float32BufferAttribute(a0, 4)); cg2.setAttribute("a1", new T.Float32BufferAttribute(a1, 4)); this.traffic = M(cg2, sh(CAR_V, LAMP_F, add), 24, T.Points);
    this.#base(true); this.G.scene.add(group);
  }
  /** Height of the drawn ground at a local place, with the bend of the Earth. */
  ground(x, y) { const G = this.G, p = this.spot.from(x, y); return (G.heightAt ? G.heightAt(p[0], p[1]) || 0 : 0) - (x * x + y * y) / (2 * R); }
  #base(rest) {
    const P = this.pos.array, H = this.homes; for (let k = 0; k < H.length; k += 4) { const y = this.ground(H[k + 2], H[k + 3]); for (let v = H[k]; v < H[k + 1]; v++) P[3 * v + 1] = y; } this.pos.needsUpdate = true;
    this.probe = [[0, 0], [900, 500], [-1200, 700], [600, -1300], [-700, -900]].map(([x, y]) => [x, y, this.ground(x, y)]); if (!rest) return;
    const c = this.cloth.geometry.attributes.position; for (let k = 0; k < c.count; k++) c.setY(k, this.ground(c.getX(k), -c.getZ(k)) + 0.4); c.needsUpdate = true;
    for (let k = 0; k < this.nl; k++) this.lp.array[3 * k + 1] = this.ground(this.lp.array[3 * k], -this.lp.array[3 * k + 2]) + 8.5; this.red.forEach(([x, z, h], e) => (this.lp.array[3 * (this.nl + e) + 1] = this.ground(x, -z) + h + 3)); this.lp.needsUpdate = true;
    this.cars.forEach((r, k) => (this.cp.array[3 * k] = this.ground((r[0] + r[2]) / 2, -(r[1] + r[3]) / 2) + 1)); this.cp.needsUpdate = true; this.shade.stale = true;
  }
  /** The ground picture may arrive later than the buildings: then they are set down again. */
  settle() { if (this.probe.some(([x, y, h]) => Math.abs(this.ground(x, y) - h) > 0.5)) this.#base(true); }
  frame(now, dt, want) {
    const G = this.G, u = this.u; this.rise = G.still ? want : clamp(this.rise + Math.sign(want - this.rise) * dt * (want ? 0.42 : 0.9), 0, 1); if (Math.abs(this.rise - want) < 0.012) this.rise = want; this.group.visible = this.rise > 0; if (!this.group.visible) return;
    this.spot.dir(G.u.sun.value, this.sun); this.spot.point(G.cam.position, this.eye); const s = this.sun.y; u.day.value = smooth(-0.12, 0.16, s) * (1 - (G.dark || 0)); u.power.value = 0.05 + 1.05 * Math.pow(Math.max(s, 0), 0.72); u.lamps.value = 1 - smooth(0.02, 0.12, s) * (1 - (G.dark || 0));
    u.rise.value = this.rise; u.dpr.value = G.dpr || 1; u.high.value = (G.h || 900) / (2 * Math.tan((G.cam.fov * RAD) / 2)); u.now.value = G.still ? 0 : (now / 1000) % 36000; if (G.u.haze) { u.air.value.set(G.u.haze.value.r, G.u.haze.value.g, G.u.haze.value.b); u.airK.value = (G.u.hazeK?.value || 0) / R; }
    if (this.rise !== this.drawn && (this.rise === 1 || Math.abs(this.rise - (this.drawn || 0)) > 0.08)) { this.shade.stale = true; this.drawn = this.rise; } if (u.day.value > 0.01) this.shade.draw(this.sun);
    this.lights.visible = this.traffic.visible = u.day.value < 0.98; if (now - (this.looked || 0) > 700) { this.looked = now; this.settle(); }
  }
  drop() { if (!this.group) return; this.G.scene.remove(this.group); this.group.traverse((m) => { m.geometry?.dispose(); m.material?.dispose(); }); this.shade.dispose(); this.glow.dispose(); }
}

export class Build {
  constructor(G) { this.G = G; this.on = true; this.near = null; this.places = []; this.towns = new Map(); this.reach = 9000; }
  async load() { const x = await fetch(url("data/build/index.json")).then((r) => r.json()); this.release = x.release; this.places = x.places; return this; }
  /** Text for the page about one place. */
  #tell(p) { return { id: p.id, name: p.name, buildings: p.buildings, estimated: p.estimated, credit: "Buildings and roads: Overture Maps Foundation, OpenStreetMap contributors (ODbL)" + (p.space ? ". Heights: Google Open Buildings 2.5D (CC BY 4.0)" : ""), note: "Outlines are real. Windows, street lights and cars are drawn." }; }
  frame(now, dt) {
    const G = this.G, at = G.at, up = at.alt * R; let best = null, far = 1e9; if (this.on && up < 30000) for (const p of this.places) { const d = km([at.lat, at.lon], p.at) * 1000; if (d < p.r + Math.max(1500, up * 0.9) && d < far) { far = d; best = p; } }
    if (best && !this.towns.has(best.id)) { const t = new Town(this, best); this.towns.set(best.id, t); t.read().catch(() => (t.bad = true)); }
    const show = best && up < this.reach * (this.near?.id === best.id ? 1.12 : 1) ? best : null; let busy = false;
    for (const [id, t] of this.towns) { t.used = best?.id === id ? now : t.used || now; if (t.job && !busy) { busy = true; t.step(G.goal ? 2.5 : 5); } if (t.ready) { t.frame(now, dt, show?.id === id ? 1 : 0); if (this.towns.size > (G.small ? 1 : 3) && best?.id !== id && now - t.used > 6000 && t.rise === 0) { t.drop(); this.towns.delete(id); } } }
    const t = show && this.towns.get(show.id); if (t?.ready) { if (this.near?.id !== show.id) this.near = this.#tell(show); } else this.near = null;
  }
}
