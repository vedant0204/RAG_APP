// Where ground pictures and ground heights come from. Plain settings first, then the small code that fetches them.
// A source: url(z, x, y), lowest and highest level, box [W, S, E, N] in degrees, credit line.
const ign = (layer, style, format) => (z, x, y) => `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=${layer}&STYLE=${style}&TILEMATRIXSET=PM&TILEMATRIX=${z}&TILEROW=${y}&TILECOL=${x}&FORMAT=${format}`;
export const SOURCES = {
  esri: { url: (z, x, y) => `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`, min: 1, max: 19, empty: 2521, credit: "Powered by Esri. Sources: Esri, Vantor, Earthstar Geographics, and the GIS User Community" },
  // open national pictures, ready to use: put their names into USE
  france: { url: ign("ORTHOIMAGERY.ORTHOPHOTOS", "normal", "image/jpeg"), min: 6, max: 19, box: [-5.2, 41.3, 9.6, 51.1], credit: "© IGN, BD ORTHO (Etalab open licence)" },
  spain: { url: (z, x, y) => `https://tms-pnoa-ma.idee.es/1.0.0/pnoa-ma/${z}/${x}/${2 ** z - 1 - y}.jpeg`, min: 6, max: 19, box: [-9.4, 35.9, 4.4, 43.9], credit: "PNOA CC-BY 4.0 scne.es" },
  japan: { url: (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/${z}/${x}/${y}.jpg`, min: 5, max: 18, box: [122.8, 24, 146, 45.7], credit: "Geospatial Information Authority of Japan" },
  netherlands: { url: (z, x, y) => `https://service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0/Actueel_orthoHR/EPSG:3857/${z}/${x}/${y}.jpeg`, min: 8, max: 19, box: [3.2, 50.7, 7.3, 53.6], credit: "Luchtfoto: Beeldmateriaal Nederland, PDOK (CC BY 4.0)" },
};
/** The pictures of today, first choice first. One line to change. */
export const USE = ["esri"];
/** Pictures of an earlier time: used while the time line stands inside `years`. */
export const PAST = [
  { key: "japan1945", url: (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/${z}/${x}/${y}.png`, min: 10, max: 17, box: [122.8, 24, 146, 45.7], years: [1945, 1950], what: "Air photos of 1945 to 1950", credit: "Air photos 1945 to 1950: Geospatial Information Authority of Japan (taken by the US Army)" },
  { key: "france1950", url: ign("ORTHOIMAGERY.ORTHOPHOTOS.1950-1965", "BDORTHOHISTORIQUE", "image/png"), min: 8, max: 18, box: [-5.2, 41.3, 9.6, 51.1], years: [1950, 1965], what: "Air photos of 1950 to 1965", credit: "Air photos 1950 to 1965: © IGN, BD ORTHO Historique (Etalab open licence)" },
];
const WAYBACK = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json";
let releases = null;
/** The world picture as Esri published it nearest to a moment, from February 2014 on. */
export async function wayback(year) {
  releases ||= fetch(WAYBACK).then((r) => r.json()).then((d) => Object.entries(d).map(([id, v]) => ({ id, day: /(\d{4}-\d\d-\d\d)/.exec(v.itemTitle)?.[1] })).filter((x) => x.day).map((x) => ({ ...x, at: +x.day.slice(0, 4) + (+x.day.slice(5, 7) - 1) / 12 + +x.day.slice(8) / 366 })).sort((a, b) => a.at - b.at)).catch(() => (releases = null));
  const all = await releases; if (!all?.length) return null; let best = all[0]; for (const r of all) if (r.at <= year) best = r; const { id, day } = best;
  return { ...SOURCES.esri, key: "wayback" + id, what: `World picture as published on ${day}`, day, url: (z, x, y) => `https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/${id}/${z}/${y}/${x}` };
}
/** One day as NASA's Terra satellite saw it, from 24 February 2000 on. */
export const daily = (day) => ({ key: "terra" + day, url: (z, x, y) => `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Terra_CorrectedReflectance_TrueColor/default/${day}/GoogleMapsCompatible_Level9/${z}/${y}/${x}.jpg`, min: 1, max: 9, holes: true, what: `Satellite picture of ${day}`, credit: `Satellite picture of ${day}: NASA GIBS, Terra MODIS` });
export const HEIGHTS = { url: (z, x, y) => `https://elevation-tiles-prod.s3.amazonaws.com/terrarium/${z}/${x}/${y}.png`, max: 14, credit: "Heights: Mapzen Terrain Tiles on AWS (SRTM, GMTED2010, ETOPO1 and others)" };

/** May this page show pictures from other hosts? Reads the page's own rules first, so that a refused try never shows up as an error. */
export async function outside() {
  if (/(^|\.)claudeusercontent\.com$/.test(location.hostname)) return false;
  const shut = (rules) => { const m = /(?:^|;)\s*connect-src([^;]*)/.exec(rules) || /(?:^|;)\s*default-src([^;]*)/.exec(rules); return !!m && !/(^|\s)(\*|https:)(\s|$)/.test(m[1]) && !m[1].includes("arcgisonline.com"); };
  for (const m of document.querySelectorAll('meta[http-equiv="Content-Security-Policy" i]')) if (shut(m.content)) return false;
  try { const h = (await fetch(location.href.split("#")[0], { method: "HEAD" })).headers.get("content-security-policy"); if (h && h.split(",").some(shut)) return false; } catch { return false; }
  try { const s = SOURCES[USE[0]], r = await fetch(s.url(3, 5, 3), { credentials: "omit" }); return r.ok && /^image/.test(r.headers.get("content-type") || ""); } catch { return false; }
}
/** Loads one picture tile. Gives null where the source has none. */
export async function tile(src, z, x, y, signal) {
  const r = await fetch(src.url(z, x, y), { signal, credentials: "omit" }); if (r.status === 404 || r.status === 204 || r.status === 400) return null; if (!r.ok) throw new Error(String(r.status));
  const b = await r.blob(); if (b.size === src.empty || !/^image/.test(b.type)) return null; return createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
}
