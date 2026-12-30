// Air near the ground: the sky above a low camera, the haze in front of far ground, and the colour of daylight.
import * as T from "../vendor/three.module.js";
import { RAD, clamp, mix, smooth } from "./geo.js";
// Colours by the sun's height in degrees: straight up, at the horizon, at the horizon towards the sun.
const DAY = [
  [40, [0.17, 0.37, 0.72], [0.67, 0.78, 0.89], [0.76, 0.84, 0.91]],
  [15, [0.16, 0.35, 0.68], [0.68, 0.76, 0.85], [0.88, 0.85, 0.79]],
  [4, [0.14, 0.28, 0.54], [0.62, 0.61, 0.67], [0.99, 0.74, 0.48]],
  [0, [0.10, 0.18, 0.37], [0.42, 0.39, 0.49], [0.98, 0.55, 0.28]],
  [-4, [0.050, 0.085, 0.20], [0.21, 0.21, 0.32], [0.74, 0.36, 0.20]],
  [-9, [0.014, 0.026, 0.070], [0.060, 0.078, 0.145], [0.24, 0.145, 0.135]],
  [-16, [0.0035, 0.0075, 0.019], [0.013, 0.023, 0.048], [0.016, 0.025, 0.050]],
];
/** Sky colours for a height of the sun. */
export function sky(deg, out) {
  let i = 0; while (i < DAY.length - 2 && deg < DAY[i + 1][0]) i++; const a = DAY[i], b = DAY[i + 1], t = clamp((a[0] - deg) / (a[0] - b[0]), 0, 1);
  for (const [k, n] of [[1, "zen"], [2, "hor"], [3, "sunny"]]) out[n].setRGB(mix(a[k][0], b[k][0], t), mix(a[k][1], b[k][1], t), mix(a[k][2], b[k][2], t)); return out;
}
/** What daylight does to a picture of the ground (multiply), by the sine of the sun's height. The shader below does the same. */
export function tint(s) { const n = [0.13, 0.19, 0.335], d = smooth(-0.14, 0.1, s), w = smooth(0, 0.35, s), l = 0.62 + 0.38 * smooth(0, 0.4, s); return [0.84, 0.70, 0.60].map((c, i) => mix(n[i], mix(c, 1, w) * l, d)); }
/** One air for sky and ground. Lengths in units of 8 km, the height over which air thins out. */
export const AIR = `
uniform vec3 zen, hor, sunny, sunV, upV; uniform float high;
vec3 rimOf(vec3 d){ vec3 f=d-upV*dot(d,upV), g=sunV-upV*dot(sunV,upV); float a=dot(f,g)/max(1e-4,length(f)*length(g)); return mix(hor,sunny,pow(.5+.5*a,3.)*min(1.,length(g)*1.6)); }`;
const H = 796.4; // Earth radius in units of 8 km

export class Sky {
  constructor(u) {
    this.u = u; const g = new T.BufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    this.mesh = new T.Mesh(g, new T.ShaderMaterial({
      uniforms: { ...u, amount: { value: 0 }, back: { value: new T.Matrix4() } }, transparent: true, depthWrite: false, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor,
      vertexShader: "uniform mat4 back; varying vec3 vD; void main(){ vec4 p=back*vec4(position.xy,-1.,1.); vD=p.xyz/p.w; gl_Position=vec4(position.xy,.9999999,1.); }",
      fragmentShader: `precision highp float; varying vec3 vD; uniform float amount; ${AIR}
float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
float thick(float c){ float X=${H.toFixed(1)}+high; float q=sqrt(1.5708*X); if(c>=0.) return q/((q-1.)*c+1.)*exp(-high); float x0=max(X*sqrt(max(0.,1.-c*c)),${H.toFixed(1)}); return 2.*sqrt(1.5708*x0)*exp(${H.toFixed(1)}-x0)-q/((q-1.)*-c+1.)*exp(-high); }
void main(){ vec3 d=normalize(vD); float t=thick(dot(d,upV)), white=1.-exp(-.26*max(0.,t-exp(-high))), full=1.-exp(-2.3*t); vec3 rim=rimOf(d); vec3 c=mix(zen,rim,white)*full; float s=max(0.,dot(d,sunV));
  c+=sunny*(pow(s,1800.)*3.+pow(s,90.)*.22*full+pow(s,9.)*.07*full); float lum=dot(zen,vec3(.4)); float a=max(full*smoothstep(.004,.16,lum),1.-exp(-.10*t));
  gl_FragColor=vec4(c+(hash(gl_FragCoord.xy)-.5)/255.,a)*amount; }`,
    })); this.mesh.frustumCulled = false; this.mesh.renderOrder = -1.5; this.mesh.visible = false;
  }
  /** amount 0..1; cam = the camera of this picture. */
  frame(amount, cam) { const m = this.mesh; m.visible = amount > 0.002; if (!m.visible) return; m.material.uniforms.amount.value = amount; m.material.uniforms.back.value.copy(cam.projectionMatrixInverse); }
}
