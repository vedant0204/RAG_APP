"""The places that carry their own close-up pictures. km = width on the ground, px = width of the picture. Layers go from wide to sharp."""
def s2(km, px, date, **k): return dict(src="sentinel", km=km, px=px, date=date, **k)
def ref(id, n=1, **k): return dict(ref=(id, n), **k)
def sn(km, px, city="mumbai", date="2018-01-06", **k): return dict(src="spacenet", km=km, px=px, date=date, urls=CITY[city], **k)
def sat(km, px, days, **k): return dict(src="satellogic", km=km, px=px, days=days, date=days[0], **k)
def pic(src, km, px, date, **k): return dict(src=src, km=km, px=px, date=date, **k)
def wide(id, lat, lon, km, date, px=1024, **k): return dict(id=id, name=id, lat=lat, lon=lon, kind="city", about="", hidden=True, layers=[s2(km, px, date, **{"cap": 230, **k})])
CITY = {"mumbai": ["AOI_8_Mumbai/PS-RGB/AOI_8_Mumbai_PS-RGB_COG.tif"]}
PLACES = [
    wide("wide-mumbai", 19.02, 72.98, 84, "2026-12-12", 2048, cap=900),
    dict(id="loud-park", name="Loud Park, Kharghar", lat=19.0620, lon=73.0747, kind="festival", when=None, layers=[ref("wide-mumbai"), s2(20, 2048, "2026-12-12", cap=1100, h=True), s2(5, 1024, "2026-12-12", cap=420)],
        about="Loud Park on the morning of 12 December 2026, a few hours before Rolling Loud India opened. One dot is 10 metres: the pink and blue festival floor, the roads and the metro line can be seen, but no stage, tent or person."),
    dict(id="bom", name="Mumbai airport (BOM)", lat=19.0887, lon=72.8679, kind="airport", layers=[ref("wide-mumbai"), s2(14, 1280, "2026-12-12"), sn(4.4, 2048, cap=800), sn(1.3, 2048, lat=19.0985, lon=72.8745, cap=700)],
        about="Mumbai airport with its two crossing runways and Terminal 2. The sharp picture is from January 2018."),
    dict(id="wankhede", name="Wankhede Stadium, Mumbai", lat=18.9389, lon=72.8258, kind="stadium", layers=[ref("wide-mumbai"), sn(3, 1536, cap=500), sn(.6, 2048, cap=650)],
        about="Wankhede Stadium between the railway and Marine Drive, in January 2018. India won the cricket World Cup final here on 2 April 2011."),
]
