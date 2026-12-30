"""Whole-Earth pictures: day, city lights, and a cloud layer taken from one real satellite day."""
import numpy as np, pathlib
from PIL import Image, ImageFilter
Image.MAX_IMAGE_PIXELS = None; D = pathlib.Path(__file__).parent.parent; I = D / "site/img"
for a, b, q in (("b_day.jpg", "day", 84), ("b_night.jpg", "night", 86)):
    im = Image.open(D / "dl" / a).convert("RGB").resize((4096, 2048), Image.LANCZOS); im.save(I / f"{b}.webp", quality=q, method=5); im.resize((2048, 1024), Image.LANCZOS).save(I / f"{b}_s.webp", quality=80, method=5)
sat = np.asarray(Image.open(D / "dl/b_true2.jpg").convert("RGB").resize((4096, 2048), Image.LANCZOS), np.float32) / 255
land = np.asarray(Image.open(D / "dl/b_day.jpg").convert("RGB").resize((4096, 2048), Image.LANCZOS).filter(ImageFilter.GaussianBlur(6)), np.float32) / 255
lo = sat.min(2); sat_range = sat.max(2) - lo
# sun glare on the sea: wide, smooth, not very bright. Take away what stays when small bright things are removed.
small = Image.fromarray((lo * 255).astype("uint8")).resize((1024, 512), Image.LANCZOS); ground = small.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
ground = np.asarray(ground.resize((4096, 2048), Image.BICUBIC), np.float32) / 255; row = np.linspace(90, -90, 2048)[:, None]; zone = np.clip((8 - row) / 8, 0, 1) * np.clip((row + 48) / 8, 0, 1); lo = lo - np.clip(ground, 0, 1) * zone * np.clip((.62 - ground) / .2, 0, 1) * 1.0
           # clouds are bright and grey; sand is bright and yellow
bright_ground = np.clip(land.min(2) * .75, 0, .6)
c = np.clip((lo - .29 - bright_ground * .8) / (.70 - bright_ground * .5), 0, 1); c = c * c * (3 - 2 * c) * .55 + c * .45; c *= np.clip(1.25 - sat_range * 2.6, 0, 1)
lat = np.linspace(90, -90, 2048)[:, None]; c *= np.clip((57 - lat) / 7, 0, 1) * np.clip((lat + 66) / 8, 0, 1)  # no daylight in the north in December, only ice in the far south
im = Image.fromarray((c * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(.8)); im.save(I / "clouds.webp", quality=72, method=5); im.resize((2048, 1024), Image.LANCZOS).save(I / "clouds_s.webp", quality=70)
im.resize((1400, 700)).save(D / "dl/look_clouds.png"); print({p.name: p.stat().st_size // 1024 for p in I.iterdir() if p.is_file()})
