// The globe in other times: states and empires, the lights of old cities, and the Earth itself before people.
import * as T from "../vendor/three.module.js";
import { clamp, mix, smooth, wrap, vec } from "./geo.js";

const url = (f) => new URL(`../${f}`, import.meta.url).href, get = (f) => fetch(url(f)).then((r) => (r.ok ? r.json() : null)).catch(() => null);
const W = 4096, H = 2048, FIRST = -3400, LAMPS = 2000; // size of a state picture, first year with states, first year today's night picture is fair
const BALL_V = `varying vec3 vN,vP; void main(){ vN=normalize(position); vP=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(vP,1.); }`;
const BASE = `precision highp float; precision highp int; varying vec3 vN,vP; uniform vec3 sun; uniform float dark; const float PI=3.14159265;
float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
vec2 at(vec3 n){ return vec2(atan(-n.z,n.x)/(2.*PI)+.5,.5-asin(clamp(n.y,-1.,1.))/PI); }`;

// Each dot of a state picture holds the number of a state. Sixteen dots around a place vote with smooth weights, which gives round borders from a coarse picture.
const REALM_F = `${BASE}
uniform sampler2D idA,idB,palA,palB,landT; uniform float turn,power,body; uniform int rich;
const vec2 SIZE=vec2(${W}.,${H}.);
void vote(float id,float w,inout vec4 c,inout vec4 k){ if(id==c.x) k.x+=w; else if(id==c.y||k.y==0.){ c.y=id; k.y+=w; } else if(id==c.z||k.z==0.){ c.z=id; k.z+=w; } else { c.w=id; k.w+=w; } }
vec4 count(sampler2D t,vec2 uv,vec2 s){ // the strongest state here, its share, the second one, its share
  vec2 p=uv*SIZE/s-.5,b=floor(p),f=p-b,g=1.-f,f2=f*f,f3=f2*f; mat4 m; vec2 a0=g*g*g/6.,a1=(4.-6.*f2+3.*f3)/6.,a2=(1.+3.*f+3.*f2-3.*f3)/6.,a3=f3/6.; vec4 wx=vec4(a0.x,a1.x,a2.x,a3.x),wy=vec4(a0.y,a1.y,a2.y,a3.y);
  vec4 c=vec4(-1.),k=vec4(0.); for(int j=0;j<4;j++) for(int i=0;i<4;i++){ vec2 q=(b+vec2(float(i),float(j))-.5)*s; float id=floor(texelFetch(t,ivec2(mod(q.x,SIZE.x),clamp(q.y,0.,SIZE.y-1.)),0).r*255.+.5); if(k.x==0.) c.x=id; vote(id,wx[i]*wy[j],c,k); }
  vec4 r=vec4(c.x,k.x,-1.,0.); for(int i=1;i<4;i++){ if(k[i]>r.y){ r.zw=r.xy; r.xy=vec2(c[i],k[i]); } else if(k[i]>r.w) r.zw=vec2(c[i],k[i]); } return r; }
vec4 realm(sampler2D t,sampler2D pal,vec2 uv,vec2 foot,float land,float shore){
  vec2 s=max(vec2(1.),foot); vec4 v=count(t,uv,s); float d=.75*(v.y-v.w)*sqrt(s.x*s.y/(foot.x*foot.y)); // dots of the screen to the nearest border
  float wide=1.; if(rich==1){ vec2 S=max(foot*7.,vec2(2.)); vec4 o=count(t,uv,S); wide=clamp((o.x==v.x?1.:-1.)*(o.y-o.w),0.,1.); }
  vec4 a=texelFetch(pal,ivec2(int(v.x),0),0), b=texelFetch(pal,ivec2(int(max(v.z,0.)),0),0); float cross=.5*(1.-smoothstep(0.,.9,d)), own=step(.5,v.x), other=step(.5,v.z), lit=a.a*2.-1.;
  vec3 ink=mix(a.rgb,b.rgb,cross*other*own); float full=v.x<.5?cross*other:mix(1.,1.-cross,1.-other); if(v.x<.5) ink=b.rgb;
  float seam=(1.-smoothstep(.35,1.7,d))*mix(.45,1.,own*other), halo=pow(1.-wide,1.6);
  float fill=mix(.42,.22,1.-body)+halo*.26+shore*.10; fill=mix(fill,mix(fill*.45,min(fill+.30,.8),step(0.,lit)),step(.02,abs(lit)));
  float A=clamp(fill*full+seam*.42,0.,.92)*land; vec3 c=mix(ink,ink*1.25+.16,clamp(seam*.75+halo*.25+shore*.2+max(lit,0.)*.22,0.,1.)); return vec4(c*A,min(1.,A+.10*full*land)); }
void main(){ vec3 n=normalize(vN),v=normalize(cameraPosition-vP); vec2 uv=at(n); float px=sqrt(length(dFdx(vN))*length(dFdy(vN))), fy=max(px*SIZE.y/PI,1e-5); vec2 foot=vec2(fy/max(.08,sqrt(1.-n.y*n.y)),fy);
  float lod=max(0.,log2(fy)), l0=textureLod(landT,uv,lod).r; if(l0<.02){ gl_FragColor=vec4(0.); return; } float land=smoothstep(.32,.62,l0), shore=1.-smoothstep(.55,.98,textureLod(landT,uv,lod+3.2).r);
  vec4 o=turn>=1.?realm(idB,palB,uv,foot,land,shore):turn<=0.?realm(idA,palA,uv,foot,land,shore):mix(realm(idA,palA,uv,foot,land,shore),realm(idB,palB,uv,foot,land,shore),turn);
  float s=dot(n,sun), day=smoothstep(-.14,.30,s)*(1.-dark), edge=smoothstep(.0,.22,dot(n,v)); o*=power*edge; o.rgb*=mix(.42,1.02,day); gl_FragColor=o; }`;

// The Earth of deep time, lit like the real one. Two pictures of different ages slide towards each other along the way the plates moved.
const DEEP_F = `${BASE}
uniform sampler2D picA,picB,flowT,cloudT; uniform vec4 flow; uniform float turn,power,cloud; uniform vec2 have;
vec4 pic(sampler2D t,vec3 n){ vec2 u=at(n),x=dFdx(u),y=dFdy(u); x.x-=floor(x.x+.5); y.x-=floor(y.x+.5); vec4 c=textureGrad(t,u,x,y); return vec4(c.rgb*c.a,c.a); }
vec3 drift(vec2 u){ vec2 q=vec2(u.x,clamp(u.y,.008,.992)); return (texture(flowT,vec2(q.x,(q.y+flow.x)*flow.y)).rgb*255.-128.)/127.*flow.z; }
void main(){ vec3 n=normalize(vN),v=normalize(cameraPosition-vP); vec3 go=flow.z>0.?drift(at(n)):vec3(0.); vec4 a=pic(picA,normalize(n+go*turn)),b=pic(picB,normalize(n-go*(1.-turn))); float k=have.x<.5?1.:have.y<.5?0.:smoothstep(.12,.88,turn); vec4 o=mix(a,b,k); if(o.a<.003){ gl_FragColor=vec4(0.); return; } vec3 d=o.rgb/o.a;
  float s=dot(n,sun),day=smoothstep(-.12,.16,s)*(1.-dark),dusk=smoothstep(-.16,.0,s)*(1.-smoothstep(.0,.3,s))*(1.-dark); vec2 cu=vec2(at(n).x,1.-at(n).y);
  float water=smoothstep(.015,.11,d.b-d.r); vec3 g=mix(d,vec3(dot(d,vec3(.25,.35,.40)))*vec3(.42,.80,1.12)+d*vec3(.10,.22,.22),water*.72); g=mix(vec3(dot(g,vec3(.3,.59,.11))),g,1.08); g=pow(g,vec3(1.04))*1.12;
  vec3 col=g*(.05+1.05*pow(max(s,0.),.72)); col=mix(col,col*vec3(1.22,.83,.62),dusk*.85);
  vec3 h=normalize(sun+v); float nh=max(dot(n,h),0.); col+=vec3(1.,.95,.86)*(pow(nh,7.)*.035+pow(nh,26.)*.055+pow(nh,120.)*.05)*water*max(s,0.)*day;
  vec2 dx=dFdx(cu),dy=dFdy(cu); dx.x-=floor(dx.x+.5); dy.x-=floor(dy.x+.5); float c=textureGrad(cloudT,cu,dx,dy).r*cloud,sh=textureGrad(cloudT,cu+vec2(.0012,.0009),dx,dy).r*cloud; col*=1.-sh*.42*day; vec3 cc=mix(vec3(1.,.74,.56),vec3(.97,.985,1.),smoothstep(.02,.34,s))*(.06+.98*pow(max(s,0.),.6)); col=mix(col,cc,c*.93);
  vec3 night=d*mix(vec3(.060,.078,.115),vec3(.022,.040,.068),water)*(1.+dark*.8)+vec3(.05,.065,.09)*c*(1.-dark); col=mix(night,col,day);
  float rim=pow(1.-max(dot(n,v),0.),3.4); col+=mix(vec3(.95,.42,.17),vec3(.36,.60,.95),smoothstep(-.02,.30,s))*rim*(smoothstep(-.18,.22,s)*(1.-dark))*.62; col+=vec3(.10,.24,.30)*rim*mix(.34,.0,day);
  float A=o.a*power; gl_FragColor=vec4((col+(hash(gl_FragCoord.xy)-.5)/255.)*A,A); }`;
const TOWN_V = `attribute float big; uniform float dpr,scale,dark; uniform vec3 sun; varying float vA; void main(){ vec3 n=normalize(position); vec4 p=viewMatrix*vec4(position,1.); gl_Position=projectionMatrix*p; float day=smoothstep(-.12,.2,dot(n,sun))*(1.-dark); vA=smoothstep(.0,.22,dot(n,normalize(cameraPosition-position)))*mix(1.,.62,day)*clamp(big*.16+.25,0.,1.); gl_PointSize=(2.4+big*2.3)*scale*dpr; if(big<=0.) gl_Position=vec4(2.,2.,2.,1.); }`;
const TOWN_F = `precision mediump float; uniform float power; varying float vA; void main(){ float r=length(gl_PointCoord-.5)*2.; float halo=pow(max(0.,1.-r),2.4),core=exp(-r*r*34.); gl_FragColor=vec4((vec3(1.,.60,.25)*halo*.62+vec3(1.,.90,.68)*core)*vA*power,1.); }`;

/** Position of the last entry that is not above x, or -1. */
const before = (list, x) => { let a = 0, b = list.length; while (a < b) { const m = (a + b) >> 1; if (list[m] <= x) a = m + 1; else b = m; } return a - 1; };
const CALL = { "Union of Soviet Socialist Republics": "Soviet Union", "United States of America": "United States", "Republic of India": "India", "People's Republic of China": "China" }; // long names said short
const num = (n) => Math.round(n).toLocaleString("en-GB");

export class Past {
  constructor(G) { this.G = G; this.year = null; this.picked = null; this.on = 0; this.want = null; this.deepOn = 0; this.townOn = 0; this.pics = new Map(); this.olds = new Map(); this.shown = null; this.next = null; this.turn = 1; this.way = 1; this.hidden = false; }
  async load() {
    const [map, deep, towns] = await Promise.all([get("data/past/map/index.json"), get("data/past/deep.json"), get("data/past/cities.json")]); this.map = map; this.deep = deep; this.towns = towns; const G = this.G, ball = new T.SphereGeometry(1.0004, 192, 96), u = G.u;
    const blank = (this.blank = new T.DataTexture(new Uint8Array(4), 1, 1)); blank.needsUpdate = true; const over = { transparent: true, depthTest: false, depthWrite: false, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor };
    if (map) {
      map.span = map.states.map(() => [9999, -9999, 0]); for (const r of map.rows) { const s = map.span[r[0]]; s[0] = Math.min(s[0], r[1]); s[1] = Math.max(s[1], r[2]); s[2] = Math.max(s[2], r[6]); }
      map.wide = new Map(); for (const r of map.wholes) { const n = map.states[r[0]][0], s = map.wide.get(n) || [9999, -9999, 0]; map.wide.set(n, [Math.min(s[0], r[1]), Math.max(s[1], r[2]), Math.max(s[2], r[6])]); }
      const land = new T.Texture(await this.#bitmap("data/past/map/land.webp")); Object.assign(land, { format: T.RedFormat, flipY: false, wrapS: T.RepeatWrapping, minFilter: T.LinearMipmapLinearFilter, anisotropy: 1, needsUpdate: true });
      this.realm = new T.Mesh(ball, new T.ShaderMaterial({ vertexShader: BALL_V, fragmentShader: REALM_F, uniforms: { sun: u.sun, dark: u.dark, idA: { value: blank }, idB: { value: blank }, palA: { value: blank }, palB: { value: blank }, landT: { value: land }, turn: { value: 1 }, power: { value: 0 }, body: { value: 1 }, rich: { value: G.small ? 0 : 1 } }, ...over })); this.realm.renderOrder = 2.6; this.realm.visible = false; G.scene.add(this.realm);
    }
    if (deep) {
      this.ages = deep.maps.map((m) => m.year); const flow = deep.flow ? new T.Texture(await this.#bitmap(deep.flow.file)) : blank; if (deep.flow) Object.assign(flow, { flipY: false, wrapS: T.RepeatWrapping, minFilter: T.LinearFilter, generateMipmaps: false, needsUpdate: true });
      this.balls = [0, 1].map((i) => { const m = new T.Mesh(ball, new T.ShaderMaterial({ vertexShader: BALL_V, fragmentShader: DEEP_F, uniforms: { sun: u.sun, dark: u.dark, cloud: u.cloud, cloudT: u.cloudT, picA: { value: blank }, picB: { value: blank }, flowT: { value: flow }, flow: { value: new T.Vector4(0, 1, 0, 0) }, turn: { value: 0 }, power: { value: 0 }, have: { value: new T.Vector2(1, 1) } }, ...over })); m.renderOrder = 2.4 + i * 0.05; m.visible = false; m.pair = null; G.scene.add(m); return m; });
    }
    if (towns) {
      const n = towns.cities.length, p = new Float32Array(3 * n), g = new T.BufferGeometry(); towns.cities.forEach((c, i) => { const v = vec(c[1], c[2], 1.0008); p[3 * i] = v[0]; p[3 * i + 1] = v[1]; p[3 * i + 2] = v[2]; }); this.big = new T.BufferAttribute(new Float32Array(n), 1); this.people = new Float32Array(n); g.setAttribute("position", new T.BufferAttribute(p, 3)); g.setAttribute("big", this.big);
      this.lamps = new T.Points(g, new T.ShaderMaterial({ vertexShader: TOWN_V, fragmentShader: TOWN_F, uniforms: { sun: u.sun, dark: u.dark, dpr: { value: 1 }, scale: { value: 1 }, power: { value: 0 } }, transparent: true, depthTest: false, depthWrite: false, blending: T.AdditiveBlending })); this.lamps.frustumCulled = false; this.lamps.renderOrder = 4.5; this.lamps.visible = false; G.scene.add(this.lamps);
    }
    return this;
  }
  /** One border map out of its pack of twelve. The last four packs stay in memory. */
  async #border(year) {
    const i = this.map.years.indexOf(year), k = Math.floor(i / this.map.pack), P = (this.packs ||= new Map()); let p = P.get(k); P.delete(k); p ||= fetch(url(`data/past/map/p${k}.json`)).then((r) => { if (!r.ok) throw new Error(`borders ${k} ${r.status}`); return r.json(); }); P.set(k, p); while (P.size > 4) P.delete(P.keys().next().value);
    const text = await p.catch((e) => { P.delete(k); throw e; }); return createImageBitmap(new Blob([Uint8Array.from(atob(text[i % this.map.pack]), (c) => c.charCodeAt(0))], { type: "image/webp" }), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  }
  async #bitmap(f) { const r = await fetch(url(f)); if (!r.ok) throw new Error(`${f} ${r.status}`); return createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" }); }

  // ---- the year ----
  /** Decimal year, BC negative. null or the present: the normal globe. */
  set(year) {
    if (year !== null && (!Number.isFinite(year) || year >= 2026)) year = null; if (year === this.year) return; if (year !== null && this.year !== null) this.way = year >= this.year ? 1 : -1; this.year = year; if (year === null) this.picked = null;
    this.want = this.map && year !== null && year >= FIRST ? this.map.years[before(this.map.years, Math.floor(year + 1e-6))] ?? null : null; this.#towns(); this.#feed();
  }
  /** The rows of the state table that are on the map of a year, in the order of their numbers in the picture. */
  #rows(y) { if (this.rowsOf !== y) { this.rowsOf = y; this.rows = this.map.rows.filter((r) => r[1] <= y && y <= r[2]); } return this.rows; }
  #say(name, y) { return (y >= 1947 && this.map.short[name]) || CALL[name] || name; }
  #dates(i) { const s = this.map.states[i], d = this.map.dates[`${s[0]}|${s[1] || s[0]}`], a = this.map.span[i]; return d || a; }
  /** The states of the current year with a place for the name, largest first. */
  names() {
    const y = this.want; if (y === null) return this.#lands(); if (this.namesOf === y) return this.named; const M = this.map, out = [], all = [];
    for (const r of M.wholes) if (r[1] <= y && y <= r[2] && r[7]) all.push(["w" + r[0], r]); for (const r of this.#rows(y)) all.push([r[0], r]);
    for (const [id, r] of all) { const s = M.states[r[0]], [from, to] = this.#dates(r[0]); if (all.some((q) => q[1] !== r && typeof q[0] === "string" && M.states[q[1][0]][0] === s[0] && r[5] <= q[1][5])) continue; out.push({ name: this.#say(s[0], y), at: [r[3], r[4]], km: r[5], id, from, to, wiki: s[1] || s[0], ink: M.inks[s[3]], km2: r[6] * 1000 }); }
    this.namesOf = y; return (this.named = out.sort((a, b) => b.km - a.km));
  }
  /** Lands of deep time, moved with their plates. */
  #lands() {
    const y = this.year, out = []; if (y === null || y > -3e6) return out;
    for (const [i, p] of (this.deep?.places || []).entries()) { const w = p.way, n = w.length; if (y < p.from || y > p.to || !n) continue; let k = 0; while (k < n - 2 && w[k + 1][0] <= y) k++; const a = w[k], b = w[Math.min(k + 1, n - 1)], t = b[0] > a[0] ? clamp((y - a[0]) / (b[0] - a[0]), 0, 1) : 0; out.push({ name: p.name, at: [mix(a[1], b[1], t), wrap(a[2] + wrap(b[2] - a[2]) * t)], km: p.km, id: "land" + i, from: p.from, to: p.to, wiki: p.wiki, ink: [230, 236, 240] }); }
    return out.sort((a, b) => b.km - a.km);
  }
  /** Which state held this place in the current year. */
  at(lat, lon) {
    if (this.want === null) return null; const y = this.pics.get(this.want)?.bits ? this.want : this.shown?.bits ? this.shown.year : null; if (y === null) return null; if (!this.pen) this.pen = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
    const x = Math.floor(((wrap(lon) + 180) / 360) * W) % W, j = clamp(Math.floor(((90 - lat) / 180) * H), 0, H - 1); this.pen.drawImage(this.pics.get(y).bits, x, j, 1, 1, 0, 0, 1, 1); const n = this.pen.getImageData(0, 0, 1, 1).data[0]; if (!n || this.G.countryAt(lat, lon) < 0) return null;
    const M = this.map, r = M.rows.filter((q) => q[1] <= y && y <= q[2])[n - 1]; if (!r) return null; const s = M.states[r[0]], [from, to] = this.#dates(r[0]), notes = M.relations.filter((q) => q[0] === s[0] && q[1] <= y && y <= q[2]).map((q) => q[3]); return { id: r[0], name: this.#say(s[0], y), from, to, wiki: s[1] || s[0], km2: r[6] * 1000, of: s[2] || null, notes };
  }
  /** Lifts one state out of the others; null ends it. */
  pick(id) { this.picked = id ?? null; for (const p of this.pics.values()) this.#paint(p); }
  /** A title and one line for the year. */
  describe(year) {
    if (year === null) return { title: "Now", sub: "" }; const y = Math.floor(year + 1e-6), title = y < -1e6 ? `${(-y / 1e6).toFixed(-y < 2e7 ? 1 : 0).replace(".0", "")} million years ago` : y < -10500 ? `${num(-y / 1000)},000 years ago` : y < 0 ? `${-y} BC` : y < 1000 ? `AD ${Math.max(1, y)}` : String(y);
    if (y < FIRST || !this.map) { const m = this.moment(year), p = this.period(year); return { title, sub: m ? m.title : p?.name || "" }; }
    const M = this.map, f = M.years[before(M.years, y)]; if (this.saidOf === f) return { title, sub: this.said }; let top = null, peak = null;
    const look = (name, r, span) => { if (!top || r[6] > top[1]) top = [name, r[6]]; if (r[6] >= span[2] && span[1] - span[0] > 20 && r[6] >= 1500 && (!peak || r[6] > peak[1])) peak = [name, r[6]]; };
    for (const r of M.rows) if (r[1] <= f && f <= r[2] && !M.states[r[0]][2]) look(this.#say(M.states[r[0]][0], f), r, M.span[r[0]]); for (const r of M.wholes) if (r[1] <= f && f <= r[2]) look(M.states[r[0]][0], r, M.wide.get(M.states[r[0]][0]));
    const the = (n) => (/(Empire|Dynasty|Caliphate|Union|Kingdom|Sultanate|Khanate|Republic|Horde|Confederation|Confederacy|States|Commonwealth|Raj)$|^(Kingdom|Republic|Empire|Duchy|Sultanate) /.test(n) ? "the " : "") + n, cap = (s) => s[0].toUpperCase() + s.slice(1);
    this.saidOf = f; this.said = !top ? "" : peak && peak[1] > top[1] * 0.45 && f < 1946 ? cap(`${the(peak[0])} at its largest on this map`) : `Largest state: ${top[0]}, ${top[1] >= 1000 ? (top[1] / 1000).toFixed(1).replace(".0", "") + " million" : num(top[1] * 1000)} square km`; return { title, sub: this.said };
  }
  /** The span of Earth's history a year lies in, and a great moment close to it. */
  period(year) { return this.deep?.periods.find((p) => p.from <= year && year < p.to) || null; }
  moment(year) { let best = null, d = Math.abs(year) * 0.012 + 60; for (const m of this.deep?.moments || []) { const e = Math.abs(m.year - year); if (e < d) { d = e; best = m; } } return best; }

  // ---- cities ----
  #towns() {
    const C = this.towns; if (!C) return; const y = this.year; this.topOf = null; if (y === null || y < -3700) return; const P = this.people, B = this.big.array;
    for (let i = 0; i < P.length; i++) { const t = C.cities[i][3], n = t.length; let v = 0; if (y >= t[0] && y <= t[n - 2] + C.after) { let k = 0; while (k < n - 2 && t[k + 2] <= y) k += 2; v = k >= n - 2 ? t[n - 1] : t[k + 1] * Math.pow(t[k + 3] / t[k + 1], (y - t[k]) / (t[k + 2] - t[k])); } P[i] = v; B[i] = v > 0 ? Math.pow(v / 40, 0.36) : 0; } // thousands of people; the glow grows more slowly than the town
    this.big.needsUpdate = true;
  }
  /** The largest cities of the current year: name, place, people. */
  cities(limit = 60) {
    const C = this.towns, y = this.year; if (!C || y === null || y < -3700) return []; if (this.topOf) return this.topOf; const P = this.people, ids = []; for (let i = 0; i < P.length; i++) if (P[i] > 0 && C.cities[i][5] !== 1) ids.push(i); ids.sort((a, b) => P[b] - P[a]);
    return (this.topOf = ids.slice(0, limit).map((i) => { const c = C.cities[i]; let name = c[0]; for (const [from, n] of c[4] || []) if (y >= from) name = n; return { name, at: [c[1], c[2]], people: Math.round(P[i] < 100 ? P[i] : Math.round(P[i] / 10) * 10) * 1000 }; }));
  }

  // ---- pictures, loaded when needed ----
  #paint(p) {
    const d = p.pal.image.data, M = this.map, k = this.picked, rows = M.rows.filter((r) => r[1] <= p.year && p.year <= r[2]), whole = typeof k === "string" && k[0] === "w" ? M.states[+k.slice(1)][0] : null; let any = false; const mine = (r) => k !== null && (whole ? M.states[r[0]][2] === whole || M.states[r[0]][0] === whole : r[0] === k); if (k !== null) any = rows.some(mine);
    rows.forEach((r, i) => { const s = M.states[r[0]], c = M.inks[s[3]], j = 4 * (i + 1), f = 1 + s[4] * 0.13; for (let q = 0; q < 3; q++) d[j + q] = clamp((c[q] * 0.8 - 100) * 1.08 + 100, 0, 255) * f; d[j + 3] = !any ? 128 : mine(r) ? 255 : 0; }); p.pal.needsUpdate = true;
  }
  #feed() { this.#fetch(); this.#fetchOld(); }
  async #fetch() {
    const y = this.want; if (this.busy || y === null) return; const p = this.pics.get(y), go = (z) => z !== undefined && !this.pics.has(z) && z; let f = p ? null : y; if (p) { p.used = performance.now(); const i = this.map.years.indexOf(y); f = go(this.map.years[i + this.way]) || null; if (this.pics.size > 2 && f) { const seen = [...this.pics.values()].filter((q) => q !== p && q !== this.shown && q !== this.next); if (!seen.length) return; } } if (f === null) return;
    this.busy = true; try {
      const bits = await this.#border(f), ids = new T.Texture(bits); Object.assign(ids, { format: T.RedFormat, flipY: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter, generateMipmaps: false, unpackAlignment: 1, needsUpdate: true }); const pal = new T.DataTexture(new Uint8Array(1024), 256, 1), q = { year: f, bits, ids, pal, used: performance.now() }; this.#paint(q); this.G.gl.initTexture(ids); this.pics.set(f, q); const most = this.G.small ? 3 : 4;
      for (const o of [...this.pics.values()].sort((a, b) => a.used - b.used)) { if (this.pics.size <= most) break; if (o === this.shown || o === this.next || o.year === this.want) continue; o.ids.dispose(); o.pal.dispose(); o.bits.close(); this.pics.delete(o.year); }
    } catch (e) { console.warn("past", e.message); this.lost = f; } this.busy = false; if (this.lost !== this.want) this.#fetch();
  }
  /** The two pictures around a year of deep time. */
  #pair(y) { const A = this.ages; if (!A || y === null || y >= A.at(-1)) return null; const i = Math.max(0, before(A, y)); return i >= A.length - 1 ? null : { i, t: clamp((y - A[i]) / (A[i + 1] - A[i]), 0, 1) }; }
  async #fetchOld() {
    if (this.busyOld || this.year === null) return; const p = this.#pair(this.year); if (!p) return; const M = this.deep.maps, n = [p.t < 0.5 ? p.i : p.i + 1, p.t < 0.5 ? p.i + 1 : p.i, this.way > 0 ? p.i + 2 : p.i - 1].find((i) => M[i] && !this.olds.has(i) && !M[i].bad); if (n === undefined) return;
    this.busyOld = true; try {
      const m = M[n]; let t = this.blank; if (m.file) { const b = await this.#bitmap(`img/deep/${m.file}`); t = new T.Texture(b); Object.assign(t, { flipY: false, wrapS: T.RepeatWrapping, minFilter: T.LinearMipmapLinearFilter, anisotropy: this.G.small ? 2 : 6, needsUpdate: true }); this.G.gl.initTexture(t); b.close(); } this.olds.set(n, t); const now = this.#pair(this.year)?.i ?? n, used = new Set(this.balls.flatMap((b) => (b.visible && b.pair ? [b.pair.a, b.pair.b] : [])));
      for (const i of [...this.olds.keys()].sort((a, b) => Math.abs(b - now) - Math.abs(a - now))) { if (this.olds.size <= (this.G.small ? 4 : 6)) break; if (used.has(i) || Math.abs(i - now) < 2) continue; if (this.olds.get(i) !== this.blank) this.olds.get(i).dispose(); this.olds.delete(i); }
    } catch (e) { console.warn("past", e.message); this.deep.maps[n].bad = true; } this.busyOld = false; this.#fetchOld();
  }

  // ---- one picture of the page ----
  frame(now, dt) {
    const G = this.G, y = this.year, still = G.still, ease = (v, to, k) => (still || Math.abs(to - v) < 0.004 ? to : v + (to - v) * (1 - Math.exp(-k * dt)));
    // states
    if (this.realm) {
      const u = this.realm.material.uniforms, ready = this.want !== null ? this.pics.get(this.want) : null;
      if (this.next) { this.turn = still ? 1 : Math.min(1, this.turn + dt * (ready && ready !== this.next ? 5.5 : 2.6)); if (this.turn >= 1) { this.shown = this.next; this.next = null; } }
      if (!this.next && ready && ready !== this.shown) { if (!this.shown || this.on < 0.01) { this.shown = ready; this.turn = 1; } else { this.next = ready; this.turn = 0; } }
      const A = this.shown, B = this.next || A; if (A) { u.idA.value = A.ids; u.palA.value = A.pal; u.idB.value = B.ids; u.palB.value = B.pal; u.turn.value = this.next ? smooth(0, 1, this.turn) : 1; }
      this.on = ease(this.on, this.want !== null && A ? 1 : 0, 5); const near = smooth(0.018, 0.05, G.at.alt); u.power.value = this.on * near; u.body.value = smooth(0.1, 0.7, G.at.alt); this.realm.visible = this.on * near > 0.004; G.u.cloud.value *= 1 - 0.62 * this.on;
    }
    // the old Earth
    if (this.balls) {
      const p = y === null ? null : this.#pair(y), [back, front] = this.balls, M = this.deep.maps; let a = -1, b = -1, t = 0;
      if (p) { const A = this.olds.has(p.i), B = this.olds.has(p.i + 1); if (A && B) { a = p.i; b = p.i + 1; t = p.t; } else { let best = -1; for (const i of this.olds.keys()) if (best < 0 || Math.abs(i - p.i - p.t) < Math.abs(best - p.i - p.t)) best = i; a = b = best; } }
      if (a >= 0) {
        const f = front.pair; if (!f || f.a !== a || f.b !== b) { // a neighbour goes on without a seam, anything else fades over
          const flows = f && front.fade >= 1 && ((f.b === a && f.a !== f.b && front.t > 0.94) || (f.a === b && f.a !== f.b && front.t < 0.06)); if (f && !flows && this.deepOn > 0.02) { if (front.fade < 1 && back.fade > 0 && now - (this.swapAt || 0) < 260) a = -2; else { this.#dress(back, f.a, f.b, front.t); back.fade = front.fade; front.fade = still ? 1 : 0; this.swapAt = now; } } else if (!f) front.fade = 1; }
        if (a >= 0) this.#dress(front, a, b, t); else if (f) this.#dress(front, f.a, f.b, p.i > f.a ? 1 : p.i < f.a ? 0 : p.t);
      }
      this.deepOn = ease(this.deepOn, a !== -1 && p ? 1 : 0, 5); front.fade = Math.min(1, (front.fade ?? 1) + dt * 3.2); const k = this.deepOn; front.material.uniforms.power.value = k * smooth(0, 1, front.fade); back.material.uniforms.power.value = k * (back.fade ?? 0); if (front.fade >= 1) back.fade = 0; front.visible = k > 0.004 && !!front.pair; back.visible = front.visible && back.fade > 0; if (!front.visible && !p) front.pair = null;
      const solid = p && M[p.i].solid; if (solid && k > 0.3) { G.min0 ??= G.min; G.min = 0.12; if (G.at.alt < 0.12 && !G.goal) G.at.alt = mix(G.at.alt, 0.121, 1 - Math.exp(-4 * dt)); } else if (G.min0 !== undefined) { G.min = G.min0; delete G.min0; }
    }
    // city lights
    if (this.lamps) { const u = this.lamps.material.uniforms, want = y !== null && y >= -3700 && y < LAMPS + 12 ? 1 - smooth(LAMPS, LAMPS + 12, y) : 0; this.townOn = ease(this.townOn, want, 5); u.power.value = this.townOn * smooth(0.015, 0.05, G.at.alt); u.dpr.value = G.dpr; u.scale.value = mix(1.7, 1, smooth(0.3, 2.6, G.at.alt)) * (G.small ? 0.8 : 1); this.lamps.visible = u.power.value > 0.004; }
    // what belongs to today steps aside
    if (y !== null) { this.hidden = true; const old = y < LAMPS ? 0 : 1; for (let i = 0; i < 256; i++) G.keepTo[i] = old; G.border.visible = false; G.coast.visible = !(this.#pair(y) && this.deepOn > 0.25) || y > -9500; } else if (this.hidden) { this.hidden = false; G.lights(null); G.border.visible = G.coast.visible = true; }
  }
  /** Gives one ball its two pictures and the way between them. */
  #dress(m, a, b, t) { const u = m.material.uniforms, F = this.deep.flow, A = this.olds.get(a), B = this.olds.get(b); if (!A || !B) return; (m.pair ||= {}).a = a; m.pair.b = b; m.t = t; u.picA.value = A; u.picB.value = B; u.turn.value = t; u.have.value.set(A === this.blank && this.deep.maps[a].solid ? 0 : 1, 1); const k = a !== b && F ? F.pairs[a] : null; if (k) u.flow.value.set(k[0], 1 / F.rows, k[1], 0); else u.flow.value.set(0, 1, 0, 0); }
}
