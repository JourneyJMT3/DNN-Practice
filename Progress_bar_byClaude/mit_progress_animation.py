"""Animated 365-day progress bar (GIF, plus MP4 if ffmpeg is installed).

Keep this file in the same folder as mit_progress_bar.py.
Usage:  python mit_progress_animation.py 16
        python mit_progress_animation.py 16 --hold 2   -> stay on the last frame 2 s longer
        python mit_progress_animation.py 16 --loop     -> GIF repeats forever
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from mit_progress_bar import (BACKGROUND, DAY, FILL, HEIGHT, MUTED, S, SUBTITLE,
                              TEXT, TITLE, TOTAL, TRACK, WIDTH, font)

FPS = 8
T = 1.6  # seconds


def progress(t):
    """l(t) / L.  From dl/dt = k t (T - t), l(0) = 0, l(T) = L."""
    u = t / T
    return 3 * u**2 - 2 * u**3


def draw_frame(day, t):
    f = progress(t)
    P = day / TOTAL
    d_t, p_t = day * f, P * f

    size = (WIDTH * S, HEIGHT * S)
    img = Image.new("RGB", size, BACKGROUND[:3])
    d = ImageDraw.Draw(img)
    left, right = 60 * S, (WIDTH - 60) * S
    d.text((left, 82 * S), TITLE, font=font(44, True), fill=TEXT[:3], anchor="ls")
    d.text((left, 126 * S), SUBTITLE, font=font(28), fill=MUTED[:3], anchor="ls")

    top, bottom = 164 * S, 204 * S
    h = bottom - top
    track = Image.new("L", size, 0)
    ImageDraw.Draw(track).rounded_rectangle((left, top, right, bottom), radius=h // 2, fill=255)
    img.paste(TRACK[:3], mask=track)

    # the fill slides in from the left, cut to the track shape, so its length is exactly l(t)
    length = round((right - left) * p_t)
    if length:
        fill = Image.new("L", size, 0)
        ImageDraw.Draw(fill).rounded_rectangle(
            (left - 2 * h, top, left + length, bottom), radius=h // 2, fill=255)
        img.paste(FILL[:3], mask=ImageChops.multiply(track, fill))

    d.text((left, 264 * S), f"Day {round(d_t)} / {TOTAL}", font=font(36, True), fill=TEXT[:3], anchor="ls")
    d.text((right, 264 * S), f"{p_t:.1%}", font=font(36, True), fill=FILL[:3], anchor="rs")
    return img.resize((WIDTH, HEIGHT), Image.LANCZOS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("day", type=int, nargs="?", default=DAY)
    p.add_argument("--hold", type=float, default=0, help="extra seconds on the last frame")
    p.add_argument("--loop", action="store_true")
    a = p.parse_args()
    if not 0 <= a.day <= TOTAL:
        raise SystemExit(f"Day must be between 0 and {TOTAL}")

    n = round(FPS * T)  # 1.6 s x 8 fps = 12.8 -> 13 frames
    times = [T * i / (n - 1) for i in range(n)]
    frames = [draw_frame(a.day, t) for t in times]
    for t in times:
        f = progress(t)
        print(f"t={t:.2f}s  day={a.day * f:5.2f}  {a.day / TOTAL * f:.2%}")

    out = Path(__file__).resolve().parent / f"progress_day_{a.day:03d}"

    # GIF timing works in 10 ms steps, so mix 120 and 130 ms to total exactly T
    ticks = [round(T * 100 * i / n) for i in range(n + 1)]
    durations = [(b - c) * 10 for c, b in zip(ticks, ticks[1:])]
    durations[-1] += round(a.hold * 1000)
    palette = frames[-1].quantize(256, dither=Image.Dither.NONE)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    options = {"loop": 0} if a.loop else {}
    gif[0].save(f"{out}.gif", save_all=True, append_images=gif[1:],
                duration=durations, disposal=1, **options)
    print(f"Saved {out}.gif")

    if shutil.which("ffmpeg"):
        video = frames + [frames[-1]] * round(a.hold * FPS)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{out}.mp4"],
            input=b"".join(f.tobytes() for f in video), check=True)
        print(f"Saved {out}.mp4")
    else:
        print("ffmpeg not found, so only the GIF was made")


if __name__ == "__main__":
    main()
