# Anywhen

A globe of the real Earth that goes to any place and any time. Type a place, a year, an event or a flight. Zoom from space down to a stadium. Watch Hiroshima on 6 August 1945, see the borders of the year 1700, ride along from Mumbai to Athens, or close the Strait of Hormuz and see who runs out of what.

![Ready for take-off in Mumbai, on the way to Athens](docs/flight.webp)

![The Mughal Empire in the year 1700](docs/1700.webp)

![Wankhede Stadium in Mumbai, from above](docs/stadium.webp)

## What it does

- **One search box for everything.** Places, years, 18,500 events, 14 stories, flights, sea routes and six weeks of news. It understands spelling slips ("sindhur operation") and corrects a wrong year ("ww2 1964").
- **Time line.** 500 million years: moving continents, ice ages, 508 maps of old borders from 3400 BC to today, city sizes, and what happened in each year.
- **Stories.** 14 events told step by step on the globe, with routes, times and sources: Hiroshima, Nagasaki, D-Day, Stalingrad, Pearl Harbor, the 1971 war, Operation Sindoor, Apollo 11, the Titanic and others. Where accounts differ, both are shown.
- **The real Earth on 14 days.** Whole-globe satellite pictures of the day itself, such as 11 September 2001 or the day before Hurricane Katrina reached New Orleans.
- **Close-ups.** Satellite and aeroplane pictures of 47 places, some from 1945 to 1947, with 3D buildings in 19 of them.
- **Flights.** Type "Mumbai to Greece" and ride along, from runway to runway.
- **Planes and ships.** 4,343 real flights at one saved moment. Ships are drawn from yearly trade.
- **Downstream.** Close one or more of 28 sea routes. Every cargo looks for another way, and each country shows what it loses, when, and who else sells it.

## How right is the sea route model?

Two closures really happened, so the result can be checked against ships that were counted. Nothing was tuned to fit. Run `node tools/check.mjs` to repeat it.

| Test | Result |
|---|---|
| Order of the 28 sea routes by tonnes, calculated against counted | 0.90 rank agreement |
| Red Sea attacks, December 2023: change at 18 other routes | 0.91 correlation, right direction at 7 of 9 |
| Strait of Hormuz, March 2026: change at 19 other routes | 0.23 correlation, right direction at 5 of 7 |

The Hormuz row is weak for a reason. When goods are lost and not only delayed, buyers find other sellers, and that moves ships on routes far away. This model does not do that yet. It also treats all gas from the United Arab Emirates as if it could load outside the strait, so India's loss of cooking gas comes out at 76%, below the 90% or so in news reports.

## What is real, what is estimated and what is drawn

The page says this itself, under "What is real here".

- **Real:** satellite pictures, sun and stars, outlines of buildings, ship counts, trade, news, earthquakes, and the positions of planes at the saved moment.
- **Estimated:** old borders, city sizes, heights of most buildings, the path of each cargo. Dates and places of events come from Wikidata. In a check of 45 random events, about 4 were wrong.
- **Drawn:** explosions, armies and vehicles in the stories, the stages and crowd at Rolling Loud, the colours of the Earth millions of years ago, and the path of a flight you ride.

Not live: the planes are a snapshot, and only the 47 places are sharp when you come close.

## How it is built

There is no server, no key and no build step. `site/` is the whole product: plain JavaScript modules, three.js, and data files.

| File | Job |
|---|---|
| `site/js/engine.js` | Trade, sea lanes and closures. Runs in a worker so the globe never stutters. |
| `site/js/globe.js` | The Earth, its light, ships and lanes, drawn on the graphics card |
| `site/js/ground.js` and `ground-*.js` | Close-up pictures, hills, air and sky |
| `site/js/build.js` | 3D buildings |
| `site/js/past.js` | Old borders, cities and continents. `tools/past-pack.py` puts the border maps 12 to a file |
| `site/js/then.js` | Search in the events of history |
| `site/js/scene*.js`, `film.js` | Stories, played step by step |
| `site/js/journey.js`, `airliner.js`, `ride.js` | Flights |
| `site/js/traffic.js` | Planes and ships on the globe |
| `site/js/when.js` | Brings all of this together with the time line |
| `site/js/labels.js` | Names and event marks that never cover each other |
| `site/js/find.js` | Search |
| `site/js/app.js` | Cards, days, links |
| `tools/` | Scripts that download the public data and shrink it |

Look at it on your own computer:

```bash
node globe/tools/serve.mjs 8123
```

Test it like a person would use it, in a real browser:

```bash
npm install --no-save --ignore-scripts playwright-core@1.63.0
```

```bash
node globe/tests/page.mjs
```

## Sources and licences

| What | From | Terms |
|---|---|---|
| Earth by day and night, clouds | NASA Blue Marble, Black Marble, NOAA-20 through NASA GIBS | Free to use, with credit to NASA |
| Trade | CEPII BACI 2024 | Etalab 2.0 |
| Ship counts and ports | IMF PortWatch | Free, with credit |
| Sea lanes | searoute, from Eurostat data | Apache 2.0 |
| News text (`site/data/events.json`) | Wikipedia, Portal: Current events | CC BY-SA 4.0 |
| Earthquakes, storms and fires | USGS, NASA EONET | Public domain |
| Borders | Natural Earth, view of India | Public domain |
| Cities | GeoNames | CC BY 4.0 |
| Stars | d3-celestial | BSD 3-Clause |
| Time zones | tz-lookup | CC0 |
| Letters | Mukta, Ek Type | Open Font License |
| 3D library | three.js | MIT |
| Contains modified Copernicus Sentinel data 2022 to 2026 | [Copernicus Sentinel-2](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | Copernicus open licence (free, full and open use with credit) |
| Sentinel-2 cloudless by EOX (contains modified Copernicus Sentinel data 2016 and 2017) | [EOX IT Services GmbH](https://s2maps.eu) | CC BY 4.0 (the 2016 edition) |
| SpaceNet Dataset, Mumbai, 6 January 2018, colours adjusted | [SpaceNet Dataset](https://spacenet-dataset.s3.amazonaws.com/LICENSE.md) | CC BY-SA 4.0 |
| Satellogic EarthView dataset 2022, colours adjusted | [Satellogic EarthView](https://satellogic-earthview.s3.us-west-2.amazonaws.com/index.html) | CC BY 4.0 |
| IGN, BD ORTHO and BD ORTHO Historique | [IGN France](https://geoservices.ign.fr/bdortho) | Licence Ouverte Etalab 2.0 |
| PNOA-MA CC BY 4.0 scne.es | [PNOA, Sistema Cartografico Nacional de Espana](https://pnoa.ign.es) | CC BY 4.0 |
| Luchtfoto Beeldmateriaal Nederland / PDOK 2026 | [Beeldmateriaal Nederland, PDOK](https://www.pdok.nl) | CC BY 4.0 |
| Geospatial Information Authority of Japan (GSI tiles), joined and cut by us | [Geospatial Information Authority of Japan](https://maps.gsi.go.jp/development/ichiran.html) | GSI terms of use, open with credit |
| USGS The National Map, USDA NAIP | [USGS and USDA, National Agriculture Imagery Program](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer) | Public domain |
| NASA Global Imagery Browse Services (GIBS), part of EOSDIS | [NASA GIBS](https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api) | Open, no restriction |
| Terrain Tiles: SRTM and GMTED2010 (USGS), ETOPO1 (NOAA), EU-DEM (Copernicus) and national height data | [Terrain Tiles on AWS (Mapzen, Tilezen Joerd)](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) | Open data, credits by source |
| States and empires: Cliopatria v0.2.2, Seshat Global History Databank, changed: a few mistakes mended, borders from 1947 fitted to today's map | [Seshat, Cliopatria](https://zenodo.org/records/24518977) | CC BY 4.0 |
| First and last years of states. Dates, places and links between events from Wikidata | [Wikidata](https://www.wikidata.org/) | CC0 |
| Land and sea floor of the past: PALEOMAP PaleoDEMs, 2018. Colours are drawn | [Scotese and Wright](https://zenodo.org/records/5460860) | CC BY 4.0 |
| Movement of the continents: PALEOMAP plate model | [Kocsis and Scotese](https://zenodo.org/records/7994000) | CC BY 4.0 |
| Warmth of the past | [Scotese](https://zenodo.org/records/8238875) | CC BY 4.0 |
| Rain of the past: HadCM3L model runs | [Judd, Tierney, Lunt and others](https://zenodo.org/records/8237751) | CC BY 4.0 |
| Ice sheets of the last ice age: ICE-NADI-1 with ICE-7G | [Lucas and others](https://zenodo.org/records/24204118) | CC BY 4.0 |
| Sizes of cities through time, cleaned set | [Reba, Reitsma and Seto, after Chandler and Modelski, with UN World Urbanization Prospects](https://zenodo.org/records/24134676) | CC BY 4.0, UN data CC BY 3.0 IGO |
| First sentences of the articles on past events, shortened. Snapshot of 13 May 2026, published by Wikimedia Enterprise | [English Wikipedia contributors](https://huggingface.co/datasets/wikimedia/structured-wikipedia) | CC BY-SA 4.0 |
| Airports and runways: OurAirports | [OurAirports](https://ourairports.com/data/) | Public domain |
| Routes behind flight numbers: Virtual Radar Server standing data, served by adsb.lol | [Virtual Radar Server standing data](https://vrs-standing-data.adsb.lol/) | CC0 1.0 |
| Aircraft positions: adsb.lol contributors | [adsb.lol and its volunteers](https://www.adsb.lol/docs/open-data/api/) | ODbL 1.0 |
| Destination lists in the airport articles: Wikipedia, changed by us into a table of links | [Wikipedia authors](https://en.wikipedia.org/) | CC BY-SA 4.0 |
| Names and codes of airlines: Wikidata | [Wikidata](https://www.wikidata.org/) | CC0 1.0 |
| Ships in the Baltic Sea: Fintraffic, digitraffic.fi | [Fintraffic](https://www.digitraffic.fi/en/marine-traffic/) | CC BY 4.0 |
| Outlines of buildings and roads | Overture Maps Foundation, OpenStreetMap contributors | ODbL |
| Heights of buildings | Google Open Buildings 2.5D | CC BY 4.0 |
