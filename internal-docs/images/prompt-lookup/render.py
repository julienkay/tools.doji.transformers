"""Renders the figures of figures.html to WebP with headless Microsoft Edge.

Usage: python -I render.py   (from any directory)
Each figure is shown alone (?fig=N), captured at twice the CSS size, and cropped to the figure's border.
"""
import pathlib, subprocess, tempfile
from PIL import Image

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
HERE = pathlib.Path(__file__).resolve().parent
NAMES = {1: "1-idea.webp", 2: "2-run-cost.webp", 3: "3-result.webp"}
BG = (0x0E, 0x12, 0x17)

def crop(img):
    # Keep everything that differs from the page background, with a margin.
    px = img.load()
    w, h = img.size
    rows = [y for y in range(h) if any(max(abs(a - b) for a, b in zip(px[x, y][:3], BG)) > 6 for x in range(0, w, 3))]
    cols = [x for x in range(w) if any(max(abs(a - b) for a, b in zip(px[x, y][:3], BG)) > 6 for y in range(rows[0], rows[-1], 3))]
    m = 24
    return img.crop((max(cols[0] - m, 0), max(rows[0] - m, 0), min(cols[-1] + m, w), min(rows[-1] + m, h)))

for n, name in NAMES.items():
    with tempfile.TemporaryDirectory() as tmp:
        png = pathlib.Path(tmp) / "shot.png"
        url = (HERE / "figures.html").as_uri() + f"?fig={n}"
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=960,1400", "--virtual-time-budget=4000", f"--screenshot={png}", url],
                       check=True, capture_output=True)
        img = crop(Image.open(png).convert("RGB"))
        img.save(HERE / name, "WEBP", quality=90, method=6)
        print(name, img.size)
