"""365-day challenge progress bar.

Usage:  python mit_progress_bar.py 16                 -> progress_day_016.png
        python mit_progress_bar.py 16 --transparent   -> no background, for overlays
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ---- edit these ----
DAY = 16
TOTAL = 365
TITLE = "365-Days Gateway to MIT Challenge"
SUBTITLE = "The International Conference"
WIDTH, HEIGHT = 1080, 320
BACKGROUND = (17, 20, 28, 255)
TRACK = (58, 64, 80, 255)
FILL = (255, 107, 74, 255)
TEXT = (245, 246, 250, 255)
MUTED = (174, 181, 198, 255)
# --------------------

S = 4  # draw at 4x, then shrink for smooth edges
FONTS = {
    True: ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"],
    False: ["/System/Library/Fonts/Supplemental/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"],
}


def font(size, bold=False):
    for path in FONTS[bold]:
        try:
            return ImageFont.truetype(path, size * S)
        except OSError:
            pass
    return ImageFont.load_default(size * S)


def make_bar(day, transparent=False):
    if not 0 <= day <= TOTAL:
        raise SystemExit(f"Day must be between 0 and {TOTAL}")
    ratio = day / TOTAL
    # start from the background colour so transparent edges have no dark fringe
    bg = (*TEXT[:3], 0) if transparent else BACKGROUND
    img = Image.new("RGBA", (WIDTH * S, HEIGHT * S), bg)
    d = ImageDraw.Draw(img)

    left, right = 60 * S, (WIDTH - 60) * S
    d.text((left, 82 * S), TITLE, font=font(44, True), fill=TEXT, anchor="ls")
    d.text((left, 126 * S), SUBTITLE, font=font(28), fill=MUTED, anchor="ls")

    top, bottom = 164 * S, 204 * S
    h = bottom - top
    d.rounded_rectangle((left, top, right, bottom), radius=h // 2, fill=TRACK)
    if day:
        # true length, but never narrower than a circle so day 1 is visible
        end = left + max(h, round((right - left) * ratio))
        d.rounded_rectangle((left, top, end, bottom), radius=h // 2, fill=FILL)

    d.text((left, 264 * S), f"Day {day} / {TOTAL}", font=font(36, True), fill=TEXT, anchor="ls")
    d.text((right, 264 * S), f"{ratio:.1%}", font=font(36, True), fill=FILL, anchor="rs")
    return img.resize((WIDTH, HEIGHT), Image.LANCZOS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("day", type=int, nargs="?", default=DAY)
    p.add_argument("--transparent", action="store_true")
    a = p.parse_args()
    out = Path(__file__).resolve().parent / f"progress_day_{a.day:03d}.png"
    make_bar(a.day, a.transparent).save(out)
    print(f"Saved {out}")
