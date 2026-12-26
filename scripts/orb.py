"""Generate the animated ASCII orb used in the profile README.

    python scripts/orb.py photo.jpg

Writes assets/orb-dark.svg and assets/orb-light.svg. The orb turns once with
the name wrapped around it, dissolves into the portrait, then starts again.
Needs numpy and Pillow. No JavaScript: GitHub only runs CSS inside an SVG.
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

NAME = "AARON  VYALEVEKA  "
FONT = "arialbd.ttf"
COLS, ROWS, CW, CH = 100, 50, 5, 10
SPIN, FADE, HOLD, TICK = 72, 7, 34, 0.12  # frames, frames, ticks, seconds

# Portrait crop (centre x, centre y, half size) and silhouette, in pixels of a
# photo PHOTO_W wide.
PHOTO_W = 960
CROP = (488, 505, 440)
SILHOUETTE = [
    (455, 74), (545, 85), (625, 125), (690, 185), (722, 238), (755, 265),
    (764, 305), (745, 310), (760, 390), (752, 480), (752, 545), (738, 590),
    (720, 690), (686, 765), (690, 860), (758, 925), (850, 960), (960, 1000),
    (960, 1091), (60, 1091), (60, 980), (190, 925), (278, 905), (303, 850),
    (305, 765), (258, 660), (228, 570), (230, 460), (216, 340), (235, 245),
    (290, 165), (365, 105),
]

THEMES = {
    "dark": dict(a="#3d4a5c", b="#8b98a9", n="#58a6ff", p="#5b6b80", q="#a9b7c6", r="#f0f6fc", invert=False),
    "light": dict(a="#b6c0cc", b="#6e7b8b", n="#0969da", p="#93a1b0", q="#4d5b6a", r="#0d1117", invert=True),
}
RAMP = " .:-=+*#%@"

gx, gy = np.meshgrid(
    (np.arange(COLS) + 0.5) / COLS * 2 - 1, (np.arange(ROWS) + 0.5) / ROWS * 2 - 1
)
R = 0.98
sx, sy = gx / R, gy / R
inside = sx**2 + sy**2 < 1
sz = np.sqrt(np.clip(1 - sx**2 - sy**2, 0, 1))


def name_texture(w=2880, h=1440):
    """Equirectangular map with the name on the equator."""
    step, tex = w / len(NAME), Image.new("L", (w, h))
    font = ImageFont.truetype(FONT, 400)
    for i, ch in enumerate(NAME):
        if ch == " ":
            continue
        box = font.getbbox(ch)
        glyph = Image.new("L", (box[2] - box[0], box[3] - box[1]))
        ImageDraw.Draw(glyph).text((-box[0], -box[1]), ch, 255, font)
        glyph = glyph.resize((int(step * 0.80), int(h * 0.27)), Image.LANCZOS)
        tex.paste(glyph, (int(i * step + step * 0.1), (h - glyph.height) // 2))
    return np.asarray(tex.filter(ImageFilter.GaussianBlur(5))) / 255


def orb(tex, turn):
    tilt = np.radians(-10)
    x = sx * np.cos(tilt) - sy * np.sin(tilt)
    y = sx * np.sin(tilt) + sy * np.cos(tilt)
    start = 2.5 / len(NAME)  # "AARON" faces the viewer on the first frame
    u = (np.arctan2(x, sz) / (2 * np.pi) + start + turn) % 1
    v = np.arcsin(np.clip(y, -1, 1)) / np.pi + 0.5
    h, w = tex.shape
    ink = tex[(v * (h - 1)).astype(int), (u * (w - 1)).astype(int)] > 0.5
    light = np.clip(-0.45 * sx - 0.55 * sy + 0.7 * sz, 0, 1)
    halo = np.zeros_like(ink)
    for dy in (-1, 0, 1):
        for dx in (-2, -1, 0, 1, 2):
            halo |= np.roll(ink, (dy, dx), (0, 1))
    base = np.where(halo, 0, 1 + (light * 2.6).astype(int))
    level = np.where(ink, 7 + (light * 2.4).astype(int), base)
    layer = np.where(ink, "n", np.where(base >= 2, "b", "a"))
    chars = np.array(list(RAMP))[np.clip(level, 0, 9)]
    return np.where(inside, chars, " "), layer


def portrait(path, invert):
    img = Image.open(path).convert("L")
    k = img.width / PHOTO_W
    cx, cy, half = (v * k for v in CROP)
    box = tuple(int(v) for v in (cx - half, cy - half, cx + half, cy + half))
    mask = Image.new("L", img.size)
    ImageDraw.Draw(mask).polygon([(x * k, y * k) for x, y in SILHOUETTE], fill=255)
    size = (COLS, ROWS)
    m = np.asarray(mask.crop(box).resize(size, Image.LANCZOS)) > 127
    img = img.filter(ImageFilter.MedianFilter(9))  # smooth the hatching
    solid = Image.composite(img, Image.new("L", img.size, 20), mask)
    face = solid.crop(box).resize((COLS * 5, ROWS * 10), Image.LANCZOS)
    face = face.filter(ImageFilter.UnsharpMask(20, 110, 0)).resize(size, Image.LANCZOS)
    g = np.asarray(face).astype(float)
    lo, hi = np.percentile(g[m & inside], (4, 97))
    tone = np.clip((g - lo) / (hi - lo), 0, 1) ** (0.55 if invert else 0.7)
    if invert:
        tone = 1 - tone
    chars = np.where(m, np.array(list(RAMP))[(1 + tone * 8).astype(int)], ".")
    shade = np.where(tone > 0.66, "r", np.where(tone > 0.33, "q", "p"))
    return np.where(inside, chars, " "), np.where(m, shade, "a")


def svg_frame(chars, layer, attrs):
    out = [f"<g {attrs}>"]
    for name in "abnpqr":
        rows = []
        for r in range(ROWS):
            line = "".join(np.where(layer[r] == name, chars[r], " ")).rstrip()
            text = line.lstrip()
            if text:
                x = (len(line) - len(text)) * CW
                size = f' textLength="{len(text) * CW}"' if len(text) > 1 else ""
                rows.append(f'<text x="{x}" y="{r * CH + 8}"{size}>{escape(text)}</text>')
        if rows:
            out.append(f'<g class="{name}">{"".join(rows)}</g>')
    return "".join(out) + "</g>"


def build(theme, photo, tex):
    c = THEMES[theme]
    face = portrait(photo, c["invert"])
    first = orb(tex, 0)
    noise = np.random.default_rng(7).random((ROWS, COLS))

    def mix(t):
        pick = noise < t
        return np.where(pick, face[0], first[0]), np.where(pick, face[1], first[1])

    steps = [(i + 1) / (FADE + 1) for i in range(FADE)]
    frames = [(orb(tex, i / SPIN), 1) for i in range(SPIN)]
    frames += [(mix(t), 1) for t in steps] + [(face, HOLD)]
    frames += [(mix(t), 1) for t in reversed(steps)]
    ticks = sum(n for _, n in frames)
    total = ticks * TICK

    body, at = [], 0
    for i, ((chars, layer), n) in enumerate(frames):
        cls = "f h" if n > 1 else "f s" if i == 0 else "f"
        body.append(svg_frame(chars, layer, f'class="{cls}" style="animation-delay:{at * TICK:.2f}s"'))
        at += n
    css = (
        "text{font:700 9px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:pre}"
        + "".join(f".{k}{{fill:{c[k]}}}" for k in "abnpqr")
        + f".f{{visibility:hidden;animation:f {total:.2f}s step-end infinite}}.h{{animation-name:h}}"
        + f"@keyframes f{{0%{{visibility:visible}}{100 / ticks:.4f}%,to{{visibility:hidden}}}}"
        + f"@keyframes h{{0%{{visibility:visible}}{100 * HOLD / ticks:.4f}%,to{{visibility:hidden}}}}"
        + "@media(prefers-reduced-motion:reduce){.f{animation:none}.s{visibility:visible}}"
    )
    w, h = COLS * CW, ROWS * CH
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'xml:space="preserve" role="img" aria-label="ASCII orb"><style>{css}</style>{"".join(body)}</svg>'
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(__file__).resolve().parent.parent / "assets"
    out.mkdir(exist_ok=True)
    texture = name_texture()
    for theme in THEMES:
        target = out / f"orb-{theme}.svg"
        target.write_text(build(theme, sys.argv[1], texture), encoding="utf-8")
        print(target.name, target.stat().st_size // 1024, "KB")
