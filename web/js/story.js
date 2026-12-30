// The front page as one moving picture: a storm of paper that becomes a checked list.
// The page scrolls, this file turns the scroll position into a place in the story.
import * as THREE from "../vendor/three.module.min.js";
import { applyDecisions, VERDICTS } from "./rules.js";

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (x) => { const t = clamp(x); return t * t * t * (t * (t * 6 - 15) + 10); };
const mix = (a, b, t) => a + (b - a) * t;
function random(seed) { return () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }; }

const INK = "#14252f", GREY = "#8d979d", PAPER = "#fdfdfb";
const COLOURS = { met: "#1fa06c", partly: "#f2ab27", conflict: "#e5483a", missing: "#e5483a", check: "#8c7be0", todo: "#3f86d9" };
const SERIF = '"Source Serif 4", Georgia, serif', SANS = '"Host Grotesk", sans-serif';

function wrap(g, text, x, y, width, line, most = 99) {
  let row = "", rows = 0;
  for (const word of text.split(/\s+/)) {
    const next = row ? `${row} ${word}` : word;
    if (g.measureText(next).width > width && row) { g.fillText(row, x, y); y += line; row = word; if (++rows >= most) return y; } else row = next;
  }
  g.fillText(row, x, y);
  return y + line;
}

/** One picture that holds every page and every coloured back. */
function pageAtlas(rows, texts, size) {
  const canvas = document.createElement("canvas"), g = canvas.getContext("2d"), cols = 8, tw = size / cols, th = tw;
  canvas.width = canvas.height = size;
  g.fillStyle = PAPER; g.fillRect(0, 0, size, size);
  const tile = (n, draw) => { g.save(); g.translate((n % cols) * tw, Math.floor(n / cols) * th); g.beginPath(); g.rect(0, 0, tw, th); g.clip(); g.scale(tw / 500, th / 707); draw(); g.restore(); };
  rows.forEach((row, n) => tile(n, () => {
    g.fillStyle = GREY; g.font = `500 17px ${SANS}`; g.fillText(row.section || "", 44, 62);
    g.fillRect(44, 78, 412, 1.5);
    g.fillStyle = INK; g.font = `500 39px ${SERIF}`; let y = wrap(g, row.text, 44, 140, 412, 48, 9);
    g.fillStyle = GREY; g.font = `400 17px ${SERIF}`;
    y += 14; for (let k = 1; y < 610 && k < 5; k++) y = wrap(g, rows[(n + k) % rows.length].text, 44, y, 412, 25, Math.floor((630 - y) / 25)) + 12;
    g.font = `500 17px ${SANS}`; g.fillText(`page ${row.page || 1}`, 44, 668);
  }));
  for (let n = 0; n < 16; n++) tile(39 + n, () => {
    const text = texts.slice(n * 9).concat(texts);
    g.fillStyle = INK;
    if (n % 4 === 3) { g.font = `600 40px ${SANS}`; wrap(g, text[0].split(" ").slice(0, 6).join(" "), 44, 110, 412, 46, 3); }
    g.fillStyle = "#5d6a72"; g.font = `400 ${15 + (n % 3) * 2}px ${SERIF}`;
    let y = n % 4 === 3 ? 270 : 74; for (const part of text) { if (y > 640) break; y = wrap(g, part, 44, y, 412, 23 + (n % 3) * 2, Math.ceil((650 - y) / 24)) + 13; }
  });
  Object.keys(COLOURS).forEach((verdict, n) => tile(56 + n, () => {
    g.fillStyle = COLOURS[verdict]; g.fillRect(-9, -9, 600, 800);
    g.fillStyle = "#fff"; g.font = `600 230px ${SANS}`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(VERDICTS[verdict].icon, 250, 360);
  }));
  const map = new THREE.CanvasTexture(canvas); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
  return map;
}

/** A page for the close-up, and a second picture that says where the marker runs. */
function bigPage(draw) {
  const make = () => { const c = document.createElement("canvas"); c.width = 1200; c.height = 1697; return c; };
  const page = make(), marker = make(), g = page.getContext("2d"), m = marker.getContext("2d");
  g.fillStyle = PAPER; g.fillRect(0, 0, 1200, 1697); m.fillStyle = "#000"; m.fillRect(0, 0, 1200, 1697);
  const strokes = []; draw(g, (x, y, w, h) => strokes.push([x, y, w, h]));
  strokes.forEach(([x, y, w, h], i) => { const f = m.createLinearGradient(x, 0, x + w, 0); const v = (k) => { const n = Math.round(40 + 215 * ((i + k) / strokes.length)); return `rgb(${n},${n},${n})`; }; f.addColorStop(0, v(0)); f.addColorStop(1, v(1)); m.fillStyle = f; m.fillRect(x, y, w, h); });
  const map = new THREE.CanvasTexture(page); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
  return { map, marker: new THREE.CanvasTexture(marker) };
}
function linesOf(g, text, width) { const out = []; let row = ""; for (const word of text.split(" ")) { const next = row ? `${row} ${word}` : word; if (g.measureText(next).width > width && row) { out.push(row); row = word; } else row = next; } out.push(row); return out; }

function stampPicture() {
  const c = document.createElement("canvas"); c.width = 1024; c.height = 420; const g = c.getContext("2d"), r = random(9);
  g.translate(512, 210); g.strokeStyle = g.fillStyle = "#d3271b"; g.lineWidth = 15; g.beginPath(); g.roundRect(-480, -178, 960, 356, 34); g.stroke();
  g.textAlign = "center"; g.font = `800 138px ${SANS}`; g.fillText("Ends too early", 0, 8, 880); g.font = `700 66px ${SANS}`; g.fillText("26 days before the deadline", 0, 108, 880);
  g.globalCompositeOperation = "destination-out"; for (let i = 0; i < 2600; i++) { g.globalAlpha = r() * 0.55; g.beginPath(); g.arc(r() * 1024 - 512, r() * 420 - 210, r() * 2.8, 0, 7); g.fill(); }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

const BEND = /* glsl */ `
  uniform float uTime;
  vec3 paperBend(vec3 p, vec4 b, out vec3 n) {
    vec2 dir = vec2(cos(b.y), sin(b.y)); float d = dot(p.xy, dir);
    float w = d * 5.0 + uTime * b.z + b.y * 7.0;
    float z = b.x * (d * d * 1.5 + 0.10 * sin(w)), dz = b.x * (3.0 * d + 0.5 * cos(w));
    n = normalize(vec3(-dz * dir, 1.0)); return vec3(p.xy - dir * d * b.x * b.x * d * d * 0.9, p.z + z);
  }`;

export async function startStory(root) {
  const canvas = root.querySelector("canvas"), small = Math.min(innerWidth, innerHeight) < 600;
  const [review, layout] = await Promise.all([fetch("samples/council_it.json").then((r) => r.json()), fetch("img/story.json").then((r) => r.json())]);
  await Promise.all([document.fonts.load(`500 39px ${SERIF}`, "a"), document.fonts.load(`600 39px ${SANS}`, "a")]);
  const rows = applyDecisions(review, {}).filter((row) => row.kind !== "none"), texts = [...review.rest.map((x) => x.text), ...rows.map((x) => x.text)];
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(35, 1, 0.1, 120);
  const time = { value: 0 }, clear = { value: 0 }, horizon = new THREE.Color();
  scene.fog = new THREE.Fog(horizon, 10, 40);

  // The sky: heavy weather at the start, a clear morning at the end.
  const sky = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    depthTest: false, depthWrite: false, uniforms: { uTime: time, uClear: clear, uAspect: { value: 1 }, uLook: { value: new THREE.Vector2() } },
    vertexShader: "varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }",
    fragmentShader: /* glsl */ `
      varying vec2 v; uniform float uTime, uClear, uAspect; uniform vec2 uLook;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
      float fbm(vec2 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 5; i++) { s += a * noise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p; a *= 0.5; } return s; }
      void main() {
        vec2 p = vec2((v.x - 0.5) * uAspect, v.y) + uLook;
        vec3 storm = mix(vec3(0.36, 0.45, 0.51), vec3(0.09, 0.15, 0.21), smoothstep(0.0, 0.95, v.y));
        vec3 day = mix(vec3(0.90, 0.95, 0.97), vec3(0.36, 0.62, 0.86), smoothstep(-0.05, 1.15, v.y));
        vec2 q = vec2(p.x * 1.5, p.y * 2.6); float t = uTime * 0.018;
        float n = fbm(q + vec2(t * 2.0, 0.0) + 1.6 * fbm(q * 0.8 - vec2(t, t * 0.6)));
        storm = mix(storm, vec3(0.66, 0.72, 0.75), smoothstep(0.62, 1.05, n) * 0.55); storm *= 0.72 + 0.5 * smoothstep(0.3, 0.95, n);
        float c = smoothstep(0.62, 1.02, n); day = mix(day, vec3(1.0, 0.995, 0.985), c * 0.8);
        vec2 s = vec2(p.x + 0.20 * uAspect, v.y - 1.02); float glow = exp(-dot(s, s) * 3.2); day = 1.0 - (1.0 - day) * (1.0 - glow * vec3(0.96, 0.86, 0.72)); storm = mix(storm, vec3(0.62, 0.66, 0.67), glow * 0.38);
        gl_FragColor = vec4(mix(storm, day, uClear), 1.0);
      }` }));
  sky.frustumCulled = false; sky.renderOrder = -1; scene.add(sky);

  const sun = new THREE.DirectionalLight("#fff1dc", 2.4); sun.position.set(-7, 9, 12); sun.castShadow = true; sun.shadow.mapSize.set(small ? 1024 : 2048, small ? 1024 : 2048); sun.shadow.bias = -0.002; sun.shadow.normalBias = 0.03; sun.shadow.radius = 5;
  const air = new THREE.HemisphereLight("#cfe3f2", "#8fa3ad", 1.5); scene.add(sun, sun.target, air);

  // --- Paper ---------------------------------------------------------------
  const many = small ? 150 : 270, geometry = new THREE.PlaneGeometry(1, 1.414, 10, 14), bend = new THREE.InstancedBufferAttribute(new Float32Array(many * 4), 4), front = new THREE.InstancedBufferAttribute(new Float32Array(many * 2), 2);
  bend.setUsage(THREE.DynamicDrawUsage); geometry.setAttribute("aBend", bend); geometry.setAttribute("aFront", front);
  const atlas = pageAtlas(rows, texts, small ? 2048 : 4096);
  const bendable = (material, { attribute = "attribute vec4 aBend;", inside } = {}) => { material.onBeforeCompile = (s) => {
    s.uniforms.uTime = time; Object.assign(s.uniforms, inside?.uniforms);
    s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>\n${attribute}\n${inside?.vertexHead || ""}${BEND}`)
      .replace("#include <beginnormal_vertex>", material.isMeshDepthMaterial ? "#include <beginnormal_vertex>" : "vec3 bentNormal; vec3 bent = paperBend(position, aBend, bentNormal); vec3 objectNormal = bentNormal;")
      .replace("#include <begin_vertex>", `${!material.isMeshDepthMaterial ? "" : "vec3 bentNormal; vec3 bent = paperBend(position, aBend, bentNormal);"} vec3 transformed = bent; ${inside?.vertex || ""}`);
    if (inside) s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>\n${inside.fragmentHead}`).replace("#include <map_fragment>", inside.fragment).replace("#include <opaque_fragment>", `${GLOW}\n#include <opaque_fragment>`);
  }; return material; };
  // Light that comes through a thin sheet from behind.
  const GLOW = `#if NUM_DIR_LIGHTS > 0
    outgoingLight += diffuseColor.rgb * directionalLights[0].color * 0.13 * max(0.0, -dot(normal, directionalLights[0].direction));
  #endif`;
  const depthOf = () => bendable(new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide }));
  const paper = new THREE.InstancedMesh(geometry, bendable(new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, roughness: 0.85, map: atlas }), { inside: {
    uniforms: {}, vertexHead: "attribute vec2 aFront; varying vec2 vFront; varying vec2 vPage;", vertex: "vFront = aFront; vPage = uv;",
    fragmentHead: "varying vec2 vFront; varying vec2 vPage;",
    fragment: "vec2 at = gl_FrontFacing ? vPage : vec2(1.0 - vPage.x, vPage.y); float tile = floor((gl_FrontFacing ? vFront.x : vFront.y) + 0.5); vec2 cell = vec2(mod(tile, 8.0), floor(tile / 8.0)); vec2 inset = clamp(at, 0.004, 0.996); vec2 st = vec2(cell.x + inset.x, 8.0 - cell.y - 1.0 + inset.y) / 8.0; diffuseColor *= texture2D(map, st);" } }), many);
  paper.customDepthMaterial = depthOf(); paper.castShadow = paper.receiveShadow = true; paper.frustumCulled = false; scene.add(paper);

  const order = Object.keys(COLOURS), r = random(20270226), sheets = [];
  for (let i = 0; i < many; i++) {
    const main = i < rows.length, near = r();
    front.setXY(i, main ? i : 39 + (i % 16), main ? 56 + order.indexOf(rows[i].verdict) : 39 + ((i * 7) % 16));
    sheets.push({ main, angle: r() * 6.283, radius: 2.1 + Math.pow(near, 0.7) * 9.5, height: (r() - 0.5) * 9.5, speed: 0.05 + r() * 0.08, axis: new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5).normalize(), spin: 0.12 + r() * 0.35, turn: r() * 6.283, late: r(), curl: 0.35 + r() * 0.55, way: r() * 6.283, flap: 1.2 + r() * 2.2 });
  }
  front.needsUpdate = true;
  const star = rows.findIndex((row) => row.id === "R14");
  let coloured = true; // in the storm only one sheet shows its colour: the line that loses the contract
  const colourBacks = (on) => { if (on === coloured) return; coloured = on; rows.forEach((row, i) => front.setY(i, on || i === star ? 56 + order.indexOf(row.verdict) : 39 + ((i * 7) % 16))); front.needsUpdate = true; };

  // --- The close-up ---------------------------------------------------------
  const amount = { value: 0 };
  const closeUp = (draw) => {
    const { map, marker } = bigPage(draw), own = { value: new THREE.Vector4(0.12, 0.9, 0.7, 0) };
    const inside = { uniforms: { uOwn: own, uMarker: { value: marker }, uAmount: amount }, vertexHead: "varying vec2 vPage;", vertex: "vPage = uv;", fragmentHead: "varying vec2 vPage; uniform sampler2D uMarker; uniform float uAmount;",
      fragment: "diffuseColor *= gl_FrontFacing ? texture2D(map, vPage) : vec4(0.98, 0.98, 0.97, 1.0); if (gl_FrontFacing) { float m = texture2D(uMarker, vPage).r; if (m > 0.1 && m < 0.12 + uAmount) diffuseColor.rgb *= vec3(1.0, 0.79, 0.36); }" };
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1.414, 24, 34), bendable(new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, roughness: 0.85, map }), { attribute: "uniform vec4 uOwn;\n#define aBend uOwn", inside }));
    mesh.customDepthMaterial = bendable(new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide }), { attribute: "uniform vec4 uOwn;\n#define aBend uOwn", inside: { uniforms: { uOwn: own }, vertexHead: "", vertex: "", fragmentHead: "", fragment: "#include <map_fragment>" } });
    mesh.castShadow = mesh.receiveShadow = true; mesh.userData.bend = own.value; scene.add(mesh); return mesh;
  };
  const asks = closeUp((g, mark) => {
    g.fillStyle = INK; g.font = `600 38px ${SANS}`; g.fillText("Invitation to Tender", 105, 150); g.fillStyle = GREY; g.font = `500 34px ${SANS}`; g.textAlign = "right"; g.fillText("Northmere City Council", 1095, 150); g.textAlign = "left"; g.fillRect(105, 185, 990, 3);
    g.fillStyle = INK; g.font = `600 52px ${SANS}`; g.fillText("3.2 Certificates", 105, 300);
    g.fillStyle = "#6c777e"; g.font = `400 47px ${SERIF}`; let y = wrap(g, rows[star - 1].text, 105, 395, 990, 66) + 36;
    g.font = `500 68px ${SERIF}`; for (const line of linesOf(g, rows[star].text, 970)) { mark(92, y - 48, g.measureText(line).width + 26, 84); g.fillStyle = INK; g.fillText(line, 105, y + 12); y += 92; }
    g.fillStyle = "#6c777e"; g.font = `400 47px ${SERIF}`; y += 48; for (const row of rows.slice(star + 1, star + 5)) { if (y > 1430) break; y = wrap(g, row.text, 105, y, 990, 66) + 36; }
    g.fillStyle = GREY; g.font = `500 34px ${SANS}`; g.fillText("page 2", 105, 1610);
  });
  const says = closeUp((g, mark) => {
    g.fillStyle = INK; g.font = `600 38px ${SANS}`; g.fillText("certificate_register.pdf", 105, 150); g.fillStyle = GREY; g.font = `500 34px ${SANS}`; g.textAlign = "right"; g.fillText("Your company", 1095, 150); g.textAlign = "left"; g.fillRect(105, 185, 990, 3);
    g.fillStyle = INK; g.font = `600 72px ${SANS}`; g.fillText("Certificate register", 105, 330);
    g.fillStyle = GREY; g.font = `500 36px ${SANS}`; g.fillText("Certificate", 105, 450); g.textAlign = "right"; g.fillText("Valid until", 1095, 450); g.textAlign = "left";
    [["ISO/IEC 27001:2022", "14 October 2028"], ["Cyber Essentials Plus", "31 January 2027"], ["ISO 14001:2015", "22 May 2028"]].forEach(([a, b], i) => { const y = 565 + i * 138, hit = i === 1; g.fillStyle = "#d8dddf"; g.fillRect(105, y - 82, 990, 2); g.font = `500 54px ${SERIF}`; if (hit) { mark(92, y - 50, g.measureText(a).width + 26, 72); const w = g.measureText(b).width; mark(1082 - w, y - 50, w + 26, 72); } g.fillStyle = hit ? INK : "#6c777e"; g.fillText(a, 105, y); g.textAlign = "right"; g.fillText(b, 1095, y); g.textAlign = "left"; });
  });
  const stamp = new THREE.Mesh(new THREE.PlaneGeometry(0.86, 0.353), new THREE.MeshBasicMaterial({ map: stampPicture(), transparent: true, depthWrite: false, depthTest: false, fog: false })); stamp.renderOrder = 5; stamp.position.set(0.03, -0.3, 0.03); stamp.rotation.z = 0.13; says.add(stamp);

  // --- The app, where every sheet lands ---------------------------------------
  const [shot, done] = await Promise.all([layout.image, layout.done].map((name) => new THREE.TextureLoader().loadAsync(name)));
  for (const picture of [shot, done]) { picture.colorSpace = THREE.SRGBColorSpace; picture.anisotropy = 8; }
  const W = 10, H = (W * layout.height) / layout.width, screen = new THREE.Group();
  const glass = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshBasicMaterial({ map: shot, transparent: true, opacity: 0, fog: false })); const soft = document.createElement("canvas"); soft.width = 512; soft.height = 340; { const g = soft.getContext("2d"); g.filter = "blur(22px)"; g.fillStyle = "rgba(24,52,74,.55)"; g.fillRect(70, 62, 372, 216); }
  const shade = new THREE.Mesh(new THREE.PlaneGeometry(W * 512 / 372, H * 340 / 216), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(soft), transparent: true, opacity: 0, depthWrite: false, fog: false })); shade.position.set(0, -0.22, -0.05);
  const last = new THREE.Mesh(glass.geometry, new THREE.MeshBasicMaterial({ map: done, transparent: true, opacity: 0, fog: false })); last.position.z = 0.06; screen.add(shade, glass, last); scene.add(screen);
  const cells = layout.cells.map(([x, y, w, h]) => ({ x: ((x + w / 2) / layout.width - 0.5) * W, y: (0.5 - (y + h / 2) / layout.height) * H, w: (w / layout.width) * W, h: (h / layout.height) * H }));

  // --- Where everything is at a moment of the story ----------------------------
  let width = 1, height = 1, aspect = 1, cols = 13, lines = 3, sharp = small ? 1.6 : 1.8, wallTop = 0.4, appTop = 0.3;
  const under = (...names) => Math.max(...names.map((name) => { const last = root.querySelectorAll(`${name} > *`); return Math.max(...[...last].map((el) => el.offsetTop + el.offsetHeight)); })) / height; // where the words end
  const mapEnds = (Math.max(...layout.cells.map(([, y, , h]) => y + h)) + 64) / layout.height;
  const tan = Math.tan((35 / 2) * Math.PI / 180);
  const far = (w, h, partW, partH) => Math.max(w / (2 * tan * aspect * partW), h / (2 * tan * partH));
  function resize() {
    width = canvas.clientWidth; height = canvas.clientHeight; aspect = width / height; cols = aspect > 1.15 ? 13 : aspect > 0.75 ? 8 : 6; lines = Math.ceil(39 / cols);
    renderer.setPixelRatio(Math.min(devicePixelRatio, sharp)); renderer.setSize(width, height, false); camera.aspect = aspect; sky.material.uniforms.uAspect.value = aspect; camera.updateProjectionMatrix();
    wallTop = under(".c1", ".c2") + (wide() ? 44 : 30) / height; appTop = under(".c4") + (wide() ? 34 : 26) / height;
  }
  const q1 = new THREE.Quaternion(), q2 = new THREE.Quaternion(), e = new THREE.Euler(), pos = new THREE.Vector3(), to = new THREE.Vector3(), size = new THREE.Vector3(), matrix = new THREE.Matrix4(), look = new THREE.Vector3(), cam = new THREE.Vector3(), starAt = new THREE.Vector3(), starSize = new THREE.Vector3(1, 1, 1), starTurn = new THREE.Quaternion();
  const day = [new THREE.Color("#4d626f"), new THREE.Color("#d7e7f1")];
  const pointer = { x: 0, y: 0, sx: 0, sy: 0 };
  const wide = () => aspect > 1.15;

  function draw(s, t) {
    time.value = t;
    const calm = ease((s - 0.05) / 0.95), front = ease(s - 2) * (1 - ease((s - 3) / 0.45)), landing = clamp(s - 3);
    clear.value = ease(s / 1.35); horizon.lerpColors(day[0], day[1], clear.value);
    
    sun.intensity = mix(2.3, 2.5, clear.value); air.intensity = mix(1.15, 2.2, clear.value) + front * 0.3;

    // the camera
    const gapX = 1.13, gapY = 1.56, wallW = cols * gapX, wallH = lines * gapY;
    const wallEnd = 1 - 34 / height, back = far(wallW, wallH, wide() ? 0.92 : 0.9, (wallEnd - wallTop) * 0.95), wallY = ((wallTop + wallEnd) / 2 - 0.5) * back * tan * 2;
    const appBack = far(W, H, wide() ? 0.8 : 1.75, wide() ? (0.99 - appTop) / mapEnds : 9);
    scene.fog.near = mix(9, back * 1.1, calm); scene.fog.far = mix(26, back * 4.5, calm);
    const views = [[0, 0, wide() ? 11 : 13, 0, 0], [0, wallY, back, 0, wallY], [0, wallY, back, 0, wallY], [0, 0, wide() ? 6.4 : 8, 0, 0], [wide() ? 0 : W * -0.03, 0, appBack, wide() ? 0 : W * -0.03, 0]];
    const k = Math.min(3, Math.floor(s)), f = ease(s - k), a = views[k], b = views[Math.min(4, k + 1)];
    const sway = mix(1, 0.35, calm);
    cam.set(mix(a[0], b[0], f) + pointer.sx * 0.9 * sway, mix(a[1], b[1], f) - pointer.sy * 0.55 * sway, mix(a[2], b[2], f)); look.set(mix(a[3], b[3], f), mix(a[4], b[4], f), 0);
    camera.position.copy(cam); camera.lookAt(look); sky.material.uniforms.uLook.value.set(pointer.sx * 0.03, 0);
    const reach = mix(8, 13, calm); Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: 40 }); sun.shadow.camera.updateProjectionMatrix();

    // the app rises from below
    const rise = ease((landing - 0.05) / 0.6);
    const appY = appBack * tan * (1 - 2 * appTop) - H / 2;
    screen.position.set(0, mix(appY - 6, appY, rise), 0); screen.rotation.x = mix(-0.9, 0, rise); glass.material.opacity = clamp(landing * 5); shade.material.opacity = rise; last.material.opacity = clamp((landing - 0.94) / 0.05); last.visible = landing > 0.94; screen.visible = landing > 0; screen.updateMatrixWorld();

    // the sheets
    colourBacks(s > 1); paper.count = s < 1.25 ? many : rows.length;
    const cx = wide() ? 3.9 : 0, cy = wide() ? 0.2 : 3.4;
    for (let i = 0; i < paper.count; i++) {
      const p = sheets[i], red = i === star, angle = p.angle + t * p.speed * (1.4 - p.radius * 0.05), radius = p.radius * (wide() ? 1 : 0.62);
      pos.set(cx + Math.cos(angle) * radius * 0.95, cy + p.height * (wide() ? 0.82 : 0.9) + Math.sin(t * 0.35 + p.turn) * 0.35, Math.sin(angle) * radius * 0.95 - 3.2);
      if (red) pos.set((wide() ? 2.5 : 0.3) + Math.sin(t * 0.21) * 0.35, (wide() ? -1.15 : 1.75) + Math.sin(t * 0.33) * 0.2, wide() ? 2.8 : 2);
      else { // keep the words free: a sheet that would cross them is pushed aside
        const depth = 11 - pos.z, half = depth * tan * aspect, sx = pos.x / half, sy = pos.y / (depth * tan);
        if (wide()) { const line = 0.2 + 0.1 * Math.sin(p.turn * 3) - 0.45 * clamp((sy - 0.45) * 2.2); if (sx < line) pos.x = half * (line + (line - sx) * 0.4); }
        else { const line = 0.5 + 0.1 * Math.sin(p.turn * 3); if (sy < line) pos.y = depth * tan * (line + (line - sy) * 0.3); }
      }
      if (red) q1.setFromEuler(e.set(-0.35 + Math.sin(t * 0.4) * 0.25, Math.PI - 0.5 + Math.sin(t * 0.3) * 0.35, 0.35 + Math.sin(t * 0.23) * 0.2)); else q1.setFromAxisAngle(p.axis, p.turn + t * p.spin); size.set(1, 1, 1); let curl = p.curl;
      if (!p.main) {
        const gone = ease((s - 0.05 - p.late * 0.25) / 0.85); // the rest is blown away
        pos.x += gone * (pos.x > cx ? 24 : -24); pos.y += gone * (6 + p.late * 9); pos.z += gone * 5;
      } else {
        const col = i % cols, line = Math.floor(i / cols), left = lines * cols - 39, shift = line === lines - 1 ? left / 2 : 0;
        const settle = ease((s - 0.12 - p.late * 0.3) / 0.58), x = (col + shift - (cols - 1) / 2) * gapX;
        const flip = ease((s - 1.06 - (col / cols) * 0.38 - line * 0.05) / 0.42), away = i === star ? 0 : ease(front * 1.5 - p.late * 0.5);
        to.set(x, ((lines - 1) / 2 - line) * gapY, x * x * 0.018 - away * 6); to.y += away * (9 + p.late * 5);
        to.z += Math.sin(flip * Math.PI) * 0.7;
        pos.lerp(to, settle); pos.y += Math.sin(settle * Math.PI) * 1.2;
        q2.setFromEuler(e.set(0, -x * 0.034 + flip * Math.PI, 0)); q1.slerp(q2, settle); curl = mix(curl, 0.05 + 0.05 * p.late + Math.sin(flip * Math.PI) * 0.55, settle);
        if (landing > 0) { // into the map of the real app
          const go = ease((landing - 0.12 - (i / 39) * 0.32) / 0.5), cell = cells[i];
          to.set(cell.x, cell.y, 0.012 + Math.sin(go * Math.PI) * 1.6).applyMatrix4(screen.matrixWorld); pos.lerp(to, go);
          q2.setFromEuler(e.set(screen.rotation.x, Math.PI, 0)); q1.slerp(q2, go); size.set(mix(1, cell.w, go), mix(1, cell.h / 1.414, go), mix(1, 0.02, go)); curl = mix(curl, 0, go) + Math.sin(go * Math.PI) * 0.3;
        }
        if (i === star) { starAt.copy(pos); starTurn.copy(q1); starSize.copy(size); if (front > 0.02) size.setScalar(0.0001); } // the large copy takes over
      }
      paper.setMatrixAt(i, matrix.compose(pos, q1, size)); bend.setXYZW(i, curl, p.way, mix(p.flap, 0.6, calm), 0);
    }
    paper.instanceMatrix.needsUpdate = bend.needsUpdate = true;

    // the two pages next to each other
    asks.visible = says.visible = front > 0.02;
    if (asks.visible) {
      const up = 2 * (wide() ? 6.4 : 8) * tan;
      const here = wide() ? new THREE.Vector3(0.045 * up * aspect, 0.015 * up, 0.1) : new THREE.Vector3(-0.17 * up * aspect, -0.01 * up, 0), there = wide() ? new THREE.Vector3(0.285 * up * aspect, -0.045 * up, 0.5) : new THREE.Vector3(0.15 * up * aspect, -0.2 * up, 0.5);
      const scale = wide() ? Math.min(2.25, 0.25 * up * aspect) : 0.54 * up * aspect;
      const wave = Math.sin(t * 0.5) * 0.02;
      asks.position.lerpVectors(starAt, here, front); asks.scale.set(mix(starSize.x, scale, front), mix(starSize.y, scale, front), mix(starSize.z, scale, front)); asks.quaternion.slerpQuaternions(starTurn, q2.setFromEuler(e.set(wave, 0.13, 0.035)), ease(front * 1.15));
      const come = ease((s - 2.25) / 0.6) * (1 - ease((s - 3) / 0.4)); says.position.set(there.x + (1 - come) * 7, there.y - (1 - come) * 2.5, there.z); says.scale.setScalar(scale); says.rotation.set(-wave, -0.17 + (1 - come) * 1.6, -0.045);
      amount.value = ease((s - 2.62) / 0.24) * 0.92;
      const hit = clamp((s - 2.87) / 0.09); stamp.visible = hit > 0; stamp.scale.setScalar(mix(2.1, 1, hit * hit)); stamp.material.opacity = hit;
      says.userData.bend.x = 0.1; asks.userData.bend.x = 0.12 + (1 - front) * 0.5;
    }
    renderer.render(scene, camera);
  }

  // --- Scroll to story ------------------------------------------------------------
  const chapters = [...root.querySelectorAll(".chapter")], stops = chapters.length - 1;
  const target = () => { const box = root.getBoundingClientRect(), part = clamp(-box.top / (box.height - innerHeight)) * (stops + 0.3), n = Math.floor(part); return Math.min(stops, n + clamp((part - n - 0.26) / 0.74)); };
  const pass = root.querySelector(".pass");
  const words = (s) => { pass.style.visibility = s > 0.5 ? "hidden" : ""; chapters.forEach((el, i) => { const d = s - i, show = i === stops ? clamp((d + 0.3) / 0.25) : clamp(1 - Math.abs(d) * 4.2); el.style.opacity = show; el.style.transform = `translateY(${(-d * 60).toFixed(1)}px)`; for (const link of el.querySelectorAll("a")) link.style.pointerEvents = show < 0.5 ? "none" : ""; }); };
  new ResizeObserver(resize).observe(canvas); resize();

  return {
    /** One picture of the story, for the still version of the page and for tests. */
    still(at, seconds = 26, onlySky = false) { paper.visible = !onlySky; words(at); draw(at, seconds); },
    /** Moves with the page. Calls tooSlow when this computer cannot draw it, so that the page can show pictures. */
    play(tooSlow) {
      let s = target(), last = performance.now(), clock = 20, seen = true, frames = -5, slow = 0;
      const lighter = (ms) => {
        if (ms < 30) return true;
        const now = Math.min(devicePixelRatio, sharp);
        if (now > 0.7) { sharp = Math.max(0.7, now * 0.72); resize(); return true; }
        if (sun.castShadow) { sun.castShadow = false; return true; }
        return ms < 140;
      };
      const frame = (now) => {
        if (!seen) return;
        if (++frames > 0) slow += now - last;
        if (frames === 24) { if (!lighter(slow / frames)) return tooSlow?.(); frames = -3; slow = 0; }
        const step = Math.min(0.05, (now - last) / 1000); last = now; clock += step;
        pointer.sx += (pointer.x - pointer.sx) * Math.min(1, step * 3); pointer.sy += (pointer.y - pointer.sy) * Math.min(1, step * 3);
        const next = target(); s = Math.abs(next - s) < 0.0005 ? next : s + (next - s) * Math.min(1, step * 7);
        words(s); document.documentElement.classList.toggle("storm", s < 0.5 && root.getBoundingClientRect().bottom > 80); draw(s, clock); requestAnimationFrame(frame);
      };
      addEventListener("pointermove", (event) => { if (event.pointerType === "touch") return; pointer.x = (event.clientX / innerWidth) * 2 - 1; pointer.y = (event.clientY / innerHeight) * 2 - 1; }, { passive: true });
      new IntersectionObserver(([entry]) => { const was = seen; seen = entry.isIntersecting; if (seen && !was) { last = performance.now(); frames = -5; slow = 0; requestAnimationFrame(frame); } }).observe(canvas);
      chapters[0].addEventListener("focusin", () => { if (s > 0.3) root.scrollIntoView(); }); // a link of the first scene must be visible when it has the focus
      requestAnimationFrame(frame);
    },
  };
}
