"""The places that carry their own close-up pictures. km = width on the ground, px = width of the picture, cap = largest size in KB. Layers go from wide to sharp."""
def s2(km, px, date, **k): return dict(src="sentinel", km=km, px=px, date=date, **k)
def ref(id, n=1, **k): return dict(ref=(id, n), **k)
def pic(src, km, px, date, **k): return dict(src=src, km=km, px=px, date=date, **k)
def sn(km, px, city="mumbai", date="2018-01-06", **k): return pic("spacenet", km, px, date, urls=CITY[city], **k)
def sat(km, px, days, **k): days = days.split(); return pic("satellogic", km, px, days[0], days=days, **k)
def eox(km, px, **k): return pic("eox", km, px, "2016", cap=k.pop("cap", 260), **k)
def old(src, km, px, date, **k): return pic(src, km, px, date, grey=True, cap=k.pop("cap", 700), **k)
def wide(id, lat, lon, *layers): return dict(id=id, name=id, lat=lat, lon=lon, kind="city", about="", hidden=True, layers=list(layers))
def P(id, name, lat, lon, kind, about, *layers, **k): return dict(id=id, name=name, lat=lat, lon=lon, kind=kind, about=about, layers=list(layers), **k)
CITY = {"mumbai": ["AOI_8_Mumbai/PS-RGB/AOI_8_Mumbai_PS-RGB_COG.tif"]}
NAIP = dict(jfk="2019-08-09", manhattan="2019-08-30", metlife="2023-08-09", rosebowl="2022-05-11", lax="2022-05-11", sfo="2022-05-18", cape="2023-01-09", canyon="2023-07-15", liberty="2023-08-20", gate="2022-05-18")
RECENT = "recent, day not given by the source"
def naip(km, px, k, **q): return pic("naip", km, px, NAIP[k], **q)

A = [   # what people ask for first
    wide("wide-mumbai", 19.02, 72.98, s2(110, 2048, "2026-12-12", cap=900, fill=["2026-12-09"])),
    P("loud-park", "Loud Park, Kharghar", 19.0620, 73.0747, "festival", "Loud Park on the morning of 12 December 2026, a few hours before Rolling Loud India opened. One dot is 10 metres: the pink and blue festival floor, the roads and the metro line can be seen, but not the stages or people.",
      ref("wide-mumbai"), s2(20, 2048, "2026-12-12", cap=1100, h=True), s2(5, 1280, "2026-12-12", cap=420)),
    P("loud-park-before", "Loud Park before the festival", 19.0620, 73.0747, "festival", "The same field on 9 November 2025, two weeks before the first festival: bare ground.", ref("wide-mumbai"), s2(4, 1024, "2025-11-09"), when=[2025.80, 2025.885]),
    P("loud-park-2025", "Loud Park, first festival", 19.0620, 73.0747, "festival", "Loud Park on the morning of 22 November 2025, the first day of the first Rolling Loud India. One dot is 10 metres: the blue and pink floor can be seen, but not the stages or people.", ref("wide-mumbai"), s2(4, 1024, "2025-11-22"), when=[2025.885, 2025.905]),
    P("loud-park-after", "Loud Park after the festival", 19.0620, 73.0747, "festival", "Loud Park on 14 December 2026, the day after the second festival. Part of the floor has already been lifted.", ref("wide-mumbai"), s2(4, 1024, "2026-12-14"), when=[2026.951, 2026.985]),
    P("bom", "Mumbai airport (BOM)", 19.0887, 72.8679, "airport", "Mumbai airport with its two crossing runways and Terminal 2. The sharp picture is from January 2018.", ref("wide-mumbai"), s2(14, 1280, "2026-12-12"), sn(4.4, 2048, cap=850), sn(1.2, 2048, lat=19.0985, lon=72.8745, cap=650)),
    P("wankhede", "Wankhede Stadium, Mumbai", 18.9389, 72.8258, "stadium", "Wankhede Stadium between the railway and Marine Drive, in January 2018. The final of the 2011 cricket World Cup was played here.", ref("wide-mumbai"), sn(3.2, 1600, cap=600), sn(.6, 2048, cap=600)),
    P("gateway", "Gateway of India, Mumbai", 18.9220, 72.8347, "wonder", "The Gateway of India and the Taj Mahal Palace hotel in January 2018.", ref("wide-mumbai"), sn(.7, 2048, cap=600)),
    P("dypatil", "D Y Patil Stadium, Navi Mumbai", 19.0418, 73.0266, "stadium", "The stadium at Nerul from space. One dot is 10 metres, so the bowl and the field can be seen, but not the seats.", ref("wide-mumbai"), s2(5, 1024, "2026-12-12")),
    P("nmi", "Navi Mumbai airport (NMI)", 18.9846, 73.0653, "airport", "The new airport of Navi Mumbai in December 2026, with its terminal and runway. One dot is 10 metres.", ref("wide-mumbai"), s2(7, 1408, "2026-12-12")),

    P("ath", "Athens airport (ATH)", 37.9364, 23.9445, "airport", "Athens airport and its two parallel runways. One dot is 10 metres.", s2(70, 1408, "2026-09-18", lat=37.95, lon=23.75, cap=420), s2(12, 1536, "2026-09-18", h=True, cap=520)),
    P("athens", "Acropolis, Athens", 37.9715, 23.7257, "wonder", "Athens and the hill of the Acropolis. One dot is 10 metres.", ref("ath"), s2(8, 1280, "2026-09-18", h=True)),

    wide("wide-dubai", 25.17, 55.27, s2(64, 1408, "2025-12-03", cap=420)),
    P("dxb", "Dubai airport (DXB)", 25.2532, 55.3657, "airport", "Dubai airport on 3 December 2022, with parked and taxiing planes.", ref("wide-dubai"), s2(14, 1280, "2025-12-03"), sat(5.4, 2048, "2022-12-03", cap=850)),
    P("burj", "Burj Khalifa, Dubai", 25.1972, 55.2744, "wonder", "Burj Khalifa, the tallest building in the world, with the lake and the mall beside it, in September 2022.", ref("wide-dubai"), sat(3, 2048, "2022-09-23 2022-09-19", cap=800)),
    P("palm", "Palm Jumeirah, Dubai", 25.1130, 55.1330, "wonder", "Palm Jumeirah, an island built by people in the shape of a palm tree, on 23 September 2022.", ref("wide-dubai"), sat(6.4, 2048, "2022-09-23", cap=750)),

    wide("wide-delhi", 28.60, 77.16, s2(60, 1408, "2026-10-25", cap=480)),
    P("del", "Delhi airport (DEL)", 28.5562, 77.0980, "airport", "Delhi airport and its four runways. The sharp picture is from 5 December 2022.", ref("wide-delhi"), s2(14, 1280, "2026-10-25"), sat(5.6, 2048, "2022-12-05", lon=77.092, cap=850)),
    P("delhi", "India Gate, New Delhi", 28.6129, 77.2295, "city", "India Gate and the straight avenue to the President's house in New Delhi. One dot is 10 metres.", ref("wide-delhi"), s2(9, 1408, "2026-10-25", lat=28.6135, lon=77.215)),

    P("taj", "Taj Mahal, Agra", 27.1751, 78.0421, "wonder", "The Taj Mahal and its garden beside the Yamuna river. One dot is 10 metres.", s2(24, 1408, "2026-11-26", cap=480), s2(4, 1024, "2026-11-26")),
    P("giza", "Pyramids of Giza", 29.9792, 31.1342, "wonder", "The pyramids of Khufu, Khafre and Menkaure early on 29 December 2022, with long shadows.", s2(36, 1408, "2026-11-18", cap=480), sat(3.2, 2048, "2022-12-29", lat=29.977, lon=31.133, cap=800, gamma=1.6)),

    wide("wide-paris", 48.88, 2.40, s2(54, 1536, "2026-08-12", cap=520)),
    P("eiffel", "Eiffel Tower, Paris", 48.8584, 2.2945, "wonder", "The Eiffel Tower and the Seine in August 2024.", ref("wide-paris"), pic("ign", 5, 2048, "2024-08-22", lat=48.859, lon=2.315, cap=1000), pic("ign", .7, 2048, "2024-08-22", cap=750)),
    P("stade-de-france", "Stade de France, Saint-Denis", 48.9245, 2.3602, "stadium", "The national stadium of France in August 2024, the month of the Paris Olympic Games.", ref("wide-paris"), pic("ign", 3, 1408, "2024-08-27", cap=480), pic("ign", .6, 2048, "2024-08-27", cap=600)),
    P("bernabeu", "Santiago Bernabeu, Madrid", 40.4531, -3.6883, "stadium", "The stadium of Real Madrid with its closing roof, seen from a plane.", s2(50, 1408, "2026-09-14", lat=40.46, lon=-3.64, cap=480), pic("pnoa", 3, 1536, RECENT, cap=560), pic("pnoa", .6, 2048, RECENT, cap=600)),
    P("camp-nou", "Camp Nou, Barcelona", 41.3809, 2.1228, "stadium", "The stadium of FC Barcelona, seen from a plane.", s2(30, 1408, "2026-07-30", lat=41.39, lon=2.15, cap=480), pic("pnoa", 3, 1536, RECENT, cap=560), pic("pnoa", .6, 2048, RECENT, cap=600)),
    P("johan-cruijff", "Johan Cruijff Arena, Amsterdam", 52.3143, 4.9419, "stadium", "The stadium of Ajax in Amsterdam, photographed in 2026.", s2(44, 1408, "2026-07-13", lat=52.33, lon=4.85, cap=480), pic("pdok", 3, 1536, "2026", cap=560), pic("pdok", .6, 2048, "2026", cap=600)),

    wide("wide-newyork", 40.72, -73.95, s2(64, 1536, "2024-09-03", cap=520)),
    P("manhattan", "Manhattan, New York", 40.7484, -73.9857, "city", "The middle of Manhattan with the Empire State Building in the centre, on 30 August 2019.", ref("wide-newyork"), naip(10, 2048, "manhattan", lat=40.745, lon=-73.985, cap=1000), naip(1.6, 2048, "manhattan", cap=800)),
    P("liberty", "Statue of Liberty, New York", 40.6892, -74.0445, "wonder", "Liberty Island on 20 August 2023. The long shadow is that of the statue.", ref("wide-newyork"), naip(.7, 1408, "liberty", cap=350)),
]
B = [   # ground for the films
    P("cape", "Pad 39A, Cape Canaveral", 28.6083, -80.6041, "history", "The launch pad from which Apollo 11 left for the Moon, on 9 January 2023.", s2(50, 1408, "2025-12-28", cap=400), s2(14, 1408, "2025-12-28", cap=480), naip(3, 2048, "cape", cap=600)),
    P("berlin", "Brandenburg Gate, Berlin", 52.5163, 13.3777, "history", "Berlin from space. One dot is 10 metres. The wall that cut the city in two ran just in front of the gate.", s2(140, 1536, "2026-05-25", lat=52.51, lon=13.33, cap=520), s2(26, 2048, "2026-08-13", lat=52.52, lon=13.385, cap=1100), s2(6, 1280, "2026-08-13", lat=52.527, lon=13.385, cap=480)),
    P("chernobyl", "Chernobyl nuclear power plant", 51.3892, 30.0992, "history", "The plant, its cooling lake and the empty town of Pripyat. The steel arch over reactor 4 is the bright shape at the west end.", s2(180, 1536, "2026-07-18", lat=51.39, lon=30.1, cap=480), s2(20, 2048, "2026-08-02", lat=51.395, lon=30.08, cap=900), s2(5, 1280, "2026-08-02", lat=51.396, lon=30.085, cap=420)),
    P("normandy", "Landing beaches, Normandy", 49.36, -0.85, "history", "The coast of Normandy where the Allies landed on 6 June 1944, as it is today.", eox(200, 1536, lat=49.33, lon=-0.75, cap=420), s2(84, 2048, "2026-06-24", lat=49.36, lon=-0.80, cap=900)),
    P("omaha", "Omaha Beach, Normandy", 49.3690, -0.8730, "history", "Omaha Beach in May 2026. The white crosses of the American cemetery stand above the sand at Colleville.", ref("normandy", 1), ref("normandy", 2), s2(18, 1536, "2026-06-24", cap=520, h=True), pic("ign", 5, 2048, "2026-05-23", lat=49.363, lon=-0.865, cap=850)),
    P("omaha-1947", "Omaha Beach in 1947", 49.3690, -0.8730, "history", "Omaha Beach on aerial photos of 1947, three years after the landing. The coloured part is of today.", ref("normandy", 1), ref("normandy", 2), old("ign1950", 5, 2048, "1947", lat=49.363, lon=-0.865), when=[1944, 1950]),
    P("arromanches", "Mulberry harbour, Arromanches", 49.3450, -0.6200, "history", "The remains of the harbour that the Allies brought across the sea in pieces still lie in the water. Photo of May 2026.", ref("normandy", 1), ref("normandy", 2), pic("ign", 6, 2048, "2026-05-22", cap=850)),
    P("arromanches-1947", "Mulberry harbour in 1947", 49.3450, -0.6200, "history", "The harbour of Arromanches on aerial photos of 1947, with many more of its parts still standing in the sea. The coloured sea is of today.", ref("normandy", 1), ref("normandy", 2), old("ign1950", 6, 2048, "1947"), when=[1944, 1950]),
    P("pointe-du-hoc", "Pointe du Hoc, Normandy", 49.3970, -0.9890, "history", "The cliff that American Rangers climbed on 6 June 1944. The round holes are bomb craters, still there in May 2026.", ref("normandy", 1), ref("normandy", 2), pic("ign", .7, 1792, "2026-05-23", cap=600)),
    P("pointe-du-hoc-1947", "Pointe du Hoc in 1947", 49.3970, -0.9890, "history", "Pointe du Hoc on an aerial photo of 1947, three years after the bombing. The ground is covered with craters.", ref("normandy", 1), ref("normandy", 2), old("ign1950", .9, 1536, "1947", cap=450), when=[1944, 1950]),
    P("tinian", "Tinian, Northern Mariana Islands", 15.0730, 145.6380, "history", "The island from which the planes to Hiroshima and Nagasaki took off. The old runways in the north can still be seen.", eox(100, 1024, lat=15.03, lon=145.63), s2(22, 1408, "2022-12-03", lat=15.02, lon=145.63, cap=420)),
    P("hiroshima", "Hiroshima today", 34.3955, 132.4536, "history", "Hiroshima today, with the Peace Memorial Park between the two rivers.", s2(30, 1792, "2026-10-09", cap=900, h=True), pic("gsi", 2.6, 2048, RECENT, cap=850)),
    P("hiroshima-1945", "Hiroshima, 1945 to 1950", 34.3955, 132.4536, "history", "Hiroshima on photos the United States Army took between 1945 and 1950, after the atomic bomb. The colour picture around it is of today.", ref("hiroshima", 1), old("gsi1945", 8.6, 2048, "1945-1950", lat=34.392, lon=132.456, cap=950), old("gsi1945", 2.4, 2048, "1945-1950", cap=800), when=[1945, 1950]),
    P("nagasaki", "Nagasaki today", 32.7737, 129.8634, "history", "Nagasaki today. The bomb exploded over the Urakami valley in the middle of the picture.", s2(30, 1792, "2026-10-17", cap=900, h=True), pic("gsi", 3.4, 2048, RECENT, cap=850)),
    P("nagasaki-1960s", "Nagasaki in the 1960s", 32.7737, 129.8634, "history", "Nagasaki on aerial photos taken between 1961 and 1969. No open photo map of 1945 was found.", ref("nagasaki", 1), old("gsi1960", 4, 2048, "1961-1969", cap=800), when=[1961, 1969]),
    P("pearl-harbor", "Pearl Harbor, Hawaii", 21.3649, -157.9500, "history", "Pearl Harbor in September 2022. The white memorial of the USS Arizona crosses the sunken ship beside Ford Island.", eox(130, 1408, lat=21.47, lon=-157.95), s2(22, 1536, "2024-02-17", lat=21.36, lon=-157.955, cap=520), sat(5.4, 2048, "2022-09-15", lat=21.36, lon=-157.952, cap=850)),
    P("pahalgam", "Pahalgam, Kashmir", 34.02, 75.32, "history", "The valleys around Pahalgam in October 2026.", s2(76, 2048, "2026-10-03", cap=900, h=True)),
    P("muridke", "Muridke, Punjab", 31.802, 74.255, "history", "Muridke and the fields around it, north of Lahore, on 17 November 2026. One dot is 10 metres.", s2(110, 1536, "2026-11-17", cap=700), s2(20, 2048, "2026-11-17", cap=1100)),
    P("muzaffarabad", "Muzaffarabad", 34.360, 73.475, "history", "Muzaffarabad where the rivers Jhelum and Neelum meet, on 31 October 2026. One dot is 10 metres.", s2(20, 2048, "2026-10-31", cap=1100, h=True)),
    P("kashmir", "Line of Control, Kashmir", 33.75, 74.08, "history", "The hills along the Line of Control on 31 October 2026.", s2(124, 2048, "2026-10-31", cap=900, h=True)),
    P("volgograd", "Volgograd, once Stalingrad", 48.7414, 44.5353, "history", "Volgograd stretched along the Volga. The statue The Motherland Calls stands on the hill Mamayev Kurgan. One dot is 10 metres.", s2(130, 1536, "2026-08-24", lat=48.73, lon=44.3, cap=480), s2(48, 2048, "2026-08-24", lat=48.73, lon=44.52, cap=1000), s2(5, 1280, "2026-08-24", cap=420)),
    P("dhaka", "Dhaka, Bangladesh", 23.7350, 90.3990, "history", "Dhaka and its rivers. The open green in the middle is the park where the war of 1971 ended.", s2(52, 2048, "2026-12-01", lat=23.735, lon=90.4, cap=1000)),
    P("sarajevo", "Latin Bridge, Sarajevo", 43.8577, 18.4289, "history", "Sarajevo in its valley. The Latin Bridge, near which Franz Ferdinand was shot in 1914, crosses the river in the middle.", s2(24, 1408, "2026-08-16", cap=480, h=True), s2(6, 1280, "2026-08-16", cap=460)),
    P("compiegne", "Forest of Compiegne", 49.4272, 2.9064, "history", "The clearing in the forest where the armistice of 1918 was signed in a railway carriage.", s2(64, 1792, "2026-08-12", cap=700), pic("ign", 1.6, 1408, "2024-06-25", cap=480)),
]
C = [   # more, while there is room
    wide("wide-london", 51.50, -0.24, s2(54, 1408, "2026-07-29", cap=460)),
    P("lhr", "London Heathrow airport (LHR)", 51.4706, -0.4619, "airport", "Heathrow and its two parallel runways, west of London. One dot is 10 metres.", ref("wide-london"), s2(8, 1408, "2026-07-29", cap=460)),
    P("wembley", "Wembley Stadium, London", 51.5560, -0.2796, "stadium", "Wembley and its stadium from space. One dot is 10 metres.", ref("wide-london"), s2(4, 1024, "2026-07-29", cap=320)),
    P("jfk", "New York JFK airport", 40.6413, -73.7781, "airport", "John F. Kennedy airport beside Jamaica Bay, on 9 August 2019.", ref("wide-newyork"), naip(7, 2048, "jfk", lat=40.643, lon=-73.784, cap=850)),
    P("metlife", "MetLife Stadium, New Jersey", 40.8135, -74.0745, "stadium", "The stadium of the final of the 2026 football World Cup, photographed on 9 August 2023.", ref("wide-newyork"), naip(.8, 2048, "metlife", cap=600)),
    P("cdg", "Paris Charles de Gaulle airport (CDG)", 49.0097, 2.5479, "airport", "Charles de Gaulle airport north of Paris, on 12 August 2024.", ref("wide-paris"), pic("ign", 8, 2048, "2024-08-12", lat=49.010, lon=2.560, cap=850)),
    P("mad", "Madrid Barajas airport (MAD)", 40.4934, -3.5722, "airport", "The four runways of Madrid airport.", ref("bernabeu", 1), pic("pnoa", 9, 2048, RECENT, lat=40.494, lon=-3.560, cap=850)),
    P("ams", "Amsterdam Schiphol airport (AMS)", 52.3086, 4.7639, "airport", "Schiphol airport in 2026. It lies on the floor of a former lake.", ref("johan-cruijff", 1), pic("pdok", 8.6, 2048, "2026", lat=52.324, lon=4.760, cap=850)),
    P("doh", "Doha Hamad airport (DOH)", 25.2731, 51.6081, "airport", "Hamad airport on land won from the sea, on 4 December 2022.", s2(44, 1408, "2025-11-04", lat=25.29, lon=51.52, cap=460), sat(6, 2048, "2022-12-04 2022-08-05", cap=800)),
    P("hnd", "Tokyo Haneda airport (HND)", 35.5494, 139.7798, "airport", "Haneda airport on islands in Tokyo Bay.", s2(60, 1536, "2026-11-19", lat=35.64, lon=139.76, cap=560), pic("gsi", 7, 2048, RECENT, lat=35.545, lon=139.790, cap=850)),
    P("tokyo-stadium", "National Stadium, Tokyo", 35.6779, 139.7145, "stadium", "The stadium of the Tokyo Olympic Games held in 2021.", ref("hnd", 1), pic("gsi", 2, 2048, RECENT, cap=750)),
    P("tokyo-1945", "Tokyo, 1945 to 1950", 35.7000, 139.7950, "history", "The east of Tokyo on photos the United States Army took between 1945 and 1950, after the air raids. The colour picture around it is of today.", ref("hnd", 1), old("gsi1945", 9, 2048, "1945-1950", cap=950), when=[1945, 1950]),
    P("syd", "Sydney airport (SYD)", -33.9461, 151.1772, "airport", "Sydney airport, with two runways built into Botany Bay.", s2(44, 1408, "2026-08-31", lat=-33.90, lon=151.20, cap=460), sat(6, 2048, "2022-08-30 2022-12-25 2022-08-23", lat=-33.950, cap=800)),
    P("sydney-opera", "Sydney Opera House", -33.8568, 151.2153, "wonder", "The harbour of Sydney with the Opera House and the bridge.", ref("syd", 1), sat(3, 2048, "2022-08-30 2022-12-25 2022-08-23", cap=750)),
    P("sfo", "San Francisco airport (SFO)", 37.6189, -122.3750, "airport", "The crossing runways of San Francisco airport at the edge of the bay, on 18 May 2022.", s2(56, 1536, "2026-04-05", lat=37.72, lon=-122.38, cap=520), naip(5, 2048, "sfo", cap=750)),
    P("golden-gate", "Golden Gate Bridge", 37.8199, -122.4783, "wonder", "The Golden Gate Bridge on 18 May 2022.", ref("sfo", 1), naip(3.4, 2048, "gate", cap=700)),
    P("lax", "Los Angeles airport (LAX)", 33.9425, -118.4080, "airport", "Los Angeles airport between the city and the ocean, on 11 May 2022.", s2(56, 1536, "2026-10-14", lat=34.02, lon=-118.32, cap=560), naip(6, 2048, "lax", cap=850)),
    P("rose-bowl", "Rose Bowl, Pasadena", 34.1613, -118.1676, "stadium", "The Rose Bowl stadium on 11 May 2022.", ref("lax", 1), naip(1, 1792, "rosebowl", cap=600)),
    P("sin", "Singapore Changi airport (SIN)", 1.3592, 103.9894, "airport", "Changi airport at the eastern end of Singapore. One dot is 10 metres.", s2(24, 1536, "2025-09-06", lat=1.33, lon=103.92, cap=560)),
    P("ist", "Istanbul airport (IST)", 41.2753, 28.7519, "airport", "The new airport of Istanbul beside the Black Sea. One dot is 10 metres.", s2(64, 1408, "2026-07-22", lat=41.13, lon=28.92, cap=460), s2(10, 1408, "2026-07-22", lat=41.276, lon=28.735, cap=460)),
    P("blr", "Bengaluru airport (BLR)", 13.1986, 77.7066, "airport", "Bengaluru airport and its two parallel runways. One dot is 10 metres.", s2(46, 1408, "2026-02-06", lat=13.08, lon=77.63, cap=460), s2(8, 1280, "2026-02-06", cap=420)),
    P("goi", "Goa Dabolim airport (GOI)", 15.3808, 73.8314, "airport", "Dabolim airport on the coast of Goa. One dot is 10 metres.", s2(64, 1408, "2026-12-24", lat=15.52, lon=73.88, cap=460), s2(7, 1280, "2026-12-24", cap=420)),
    P("gox", "Goa Mopa airport (GOX)", 15.7443, 73.8606, "airport", "Mopa airport in the north of Goa. One dot is 10 metres.", ref("goi", 1), s2(7, 1280, "2026-12-24", cap=420)),
    P("mle", "Male airport, Maldives (MLE)", 4.1918, 73.5291, "airport", "The airport of the Maldives fills an island of its own. The city of Male is on the island to the south.", s2(20, 1536, "2026-01-25", cap=420)),
    P("ahmedabad", "Narendra Modi Stadium, Ahmedabad", 23.0918, 72.5975, "stadium", "The stadium beside the Sabarmati river. One dot is 10 metres, so the ring of the roof and the field can be seen.", s2(24, 1408, "2026-12-12", cap=480), s2(4, 1024, "2026-12-12", cap=320)),
    P("eden", "Eden Gardens, Kolkata", 22.5646, 88.3433, "stadium", "Kolkata and the Hooghly river, with the round stadium of Eden Gardens. One dot is 10 metres.", s2(30, 1408, "2026-12-09", cap=480), s2(5, 1152, "2026-12-09", cap=400)),
    P("maracana", "Maracana, Rio de Janeiro", -22.9122, -43.2302, "stadium", "The Maracana stadium in Rio de Janeiro on 16 July 2022.", s2(44, 1536, "2026-07-16", lat=-22.93, lon=-43.24, cap=540, h=True), sat(2.6, 1792, "2022-07-16", cap=650)),
    P("colosseum", "Colosseum, Rome", 41.8902, 12.4922, "wonder", "The Colosseum and the old centre of Rome in July 2022.", s2(34, 1408, "2026-08-12", cap=480), sat(3.6, 2048, "2022-07-05 2022-07-01", lat=41.893, lon=12.482, cap=850)),
    P("sagrada", "Sagrada Familia, Barcelona", 41.4036, 2.1744, "wonder", "The church of Antoni Gaudi among the square blocks of Barcelona.", ref("camp-nou", 1), pic("pnoa", 1.1, 2048, RECENT, cap=750)),
    P("venice", "Venice", 45.4340, 12.3390, "wonder", "Venice and its Grand Canal in October 2022.", s2(34, 1408, "2026-09-04", cap=460), sat(4.6, 2048, "2022-10-20 2022-10-24 2022-10-13", cap=850)),
    P("everest", "Mount Everest", 27.9881, 86.9250, "wonder", "Mount Everest, the highest mountain on Earth, on 4 December 2025.", s2(44, 2048, "2025-12-04", cap=850), s2(14, 1408, "2025-12-04", cap=460, h=True)),
    P("fuji", "Mount Fuji", 35.3606, 138.7274, "wonder", "Mount Fuji with its crater, on 27 November 2026.", s2(40, 1536, "2026-11-27", cap=540, h=True), s2(9, 1280, "2026-11-27", cap=400)),
    P("santorini", "Santorini, Greece", 36.4000, 25.4300, "wonder", "The ring of islands left by a great volcano, with the young lava island in the middle.", s2(26, 2048, "2026-06-30", cap=700, h=True)),
    P("grand-canyon", "Grand Canyon, Arizona", 36.0600, -112.1100, "wonder", "The Grand Canyon and the Colorado River.", s2(70, 1792, "2026-05-16", lat=36.15, cap=780), s2(20, 1792, "2026-05-16", lat=36.09, cap=780, h=True)),
    P("mecca", "Great Mosque of Mecca", 21.4225, 39.8262, "wonder", "Mecca, with the Great Mosque in the middle. One dot is 10 metres.", s2(24, 1408, "2026-11-21", cap=520, h=True), s2(4, 1024, "2026-11-21", cap=320)),
    P("machu-picchu", "Machu Picchu, Peru", -13.1631, -72.5450, "wonder", "The ridge of Machu Picchu above a bend of the Urubamba river. One dot is 10 metres.", s2(16, 1536, "2026-06-12", cap=540, h=True), s2(4, 1024, "2026-06-12", cap=320)),
    P("mont-blanc", "Mont Blanc", 45.8326, 6.8652, "wonder", "Mont Blanc and its glaciers.", s2(34, 1536, "2026-07-24", cap=540, h=True), pic("ign", 6, 1792, "2025-06-25", cap=600, h=False)),
    P("reef", "Great Barrier Reef, Australia", -18.2870, 147.7000, "wonder", "Coral reefs off the coast of Queensland on 7 May 2026.", s2(44, 1792, "2026-05-07", cap=600)),
    P("suez", "Suez Canal", 30.4500, 32.4000, "wonder", "The Suez Canal between the desert and the fields, with ships in the lakes.", s2(70, 1536, "2026-09-14", lat=30.45, cap=520), s2(14, 1408, "2026-09-14", lat=30.60, lon=32.33, cap=460)),
    P("panama", "Panama Canal", 9.2000, -79.9000, "wonder", "The Atlantic end of the Panama Canal with the locks at Gatun and the lake behind them. Some small clouds remain.", s2(30, 1536, "2024-01-29", cap=540)),
    P("hormuz", "Strait of Hormuz", 26.7500, 56.3000, "wonder", "The islands and capes of the Strait of Hormuz on 23 December 2026.", s2(96, 1792, "2026-12-23", cap=560)),
    P("sriharikota", "Sriharikota launch site, India", 13.7200, 80.2300, "wonder", "The island from which India launches its rockets. One dot is 10 metres.", s2(24, 1408, "2025-02-13", cap=460)),
    P("douaumont", "Fort Douaumont, Verdun", 49.2167, 5.4390, "history", "The fort of Douaumont in August 2025. The ground around it is still rough from the shells of 1916.", s2(24, 1408, "2026-08-14", cap=460), pic("ign", 1.4, 2048, "2025-08-10", cap=750)),
    P("paris-1949", "Paris around 1950", 48.8584, 2.2945, "history", "Paris on aerial photos taken between 1949 and 1954.", ref("wide-paris"), old("ign1950", 5, 2048, "1949-1954", lat=48.859, lon=2.315, cap=950), when=[1949, 1959]),
]
PLACES = A + B + C
