# Downstream

A globe of the real Earth. Spin it, zoom from space down to a city, search for a place or a news event. Then close a sea route, such as the Strait of Hormuz, and watch day by day which countries stop getting fuel, food and goods.

![The globe by day, with sea lanes, clouds and news](docs/globe.webp)

![Four days into a closure of the Strait of Hormuz](docs/hormuz.webp)

## What it does

- Search 46,569 cities, all countries and states, 28 sea routes, 2,000 ports and six weeks of news, earthquakes and storms in one box. Old names (Bombay) and Hindi names of countries work too.
- Click a city for its local time, its nearest port, news close by, and what its country buys from abroad.
- Close one sea route or several. Every cargo looks for another way. If there is one, it arrives late. If there is none, it stops once the last ship that got through has landed.
- The city lights of each country fade with the share of goods it loses. This is a way to show the number, not a forecast of power cuts.
- For a country that loses a product, it lists who else sells it and how many days away they are.

## How right is it?

Two closures really happened, so the result can be checked against ships that were counted. Nothing was tuned to fit. Run `node tools/check.mjs` to repeat it.

| Test | Result |
|---|---|
| Order of the 28 sea routes by tonnes, calculated against counted | 0.90 rank agreement |
| Red Sea attacks, December 2023: change at 18 other routes | 0.91 correlation, right direction at 7 of 9 |
| Strait of Hormuz, March 2026: change at 19 other routes | 0.23 correlation, right direction at 5 of 7 |

The Hormuz row is weak for a reason. When goods are lost and not only delayed, buyers find other sellers, and that moves ships on routes far away. This model does not do that yet. It also treats all gas from the United Arab Emirates as if it could load outside the strait, so India's loss of cooking gas comes out at 76%, below the 90% or so in news reports.

## What is real and what is estimated

Real: satellite pictures, the position of the sun and stars, ship counts, trade between countries, news, earthquakes. Estimated: the path of each cargo, and the moving ships, which are drawn from yearly trade and are not live positions. The data is a snapshot taken on 30 December 2026.

## How it is built

There is no server, no key and no build step. `site/` is the whole product: plain JavaScript modules, three.js, and data files.

| File | Job |
|---|---|
| `site/js/engine.js` | Trade, sea lanes and closures. Runs in a worker so the globe never stutters. |
| `site/js/globe.js` | The Earth, its light, ships and lanes, drawn on the graphics card |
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
