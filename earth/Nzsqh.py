"""
the earth turning, day and night side
all of it is just text characters, drawn with numpy + pillow

    pip install numpy pillow
    python Nzsqh.py            preview window (renders first, then plays)
    python Nzsqh.py --save     writes Nzsqh.mp4 (pip install imageio-ffmpeg)
"""
import argparse, base64, io, math, re, shutil, subprocess, sys, time, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --- canvas
W, H, FPS = 720, 1280, 30
SIGNATURE = "@you · 2026"
CW, CH = 5, 9
COLS, ROWS = W // CW, H // CH
OX = (W - COLS * CW) // 2
RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

def find_font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSansMono-Bold.ttf", "consolab.ttf"] if bold else []
    names += ["DejaVuSansMono.ttf", "consola.ttf", "Consolas.ttf", "Menlo.ttc",
              "LiberationMono-Regular.ttf", "cour.ttf", "Courier New.ttf"]
    for name in names:
        for base in ["", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/",
                     "/System/Library/Fonts/", "/Library/Fonts/", "/usr/share/fonts/truetype/liberation/"]:
            try:
                return ImageFont.truetype(base + name, size)
            except OSError:
                pass
    return ImageFont.load_default()

FONT_HUD = find_font(14)
CHARS = " " + "".join(sorted(set(RAMP + "".join(map(chr, range(33, 127))) + "·✦♥✿❀°●") - {" "}))
IDX = {c: i for i, c in enumerate(CHARS)}
RAMP_IDX = np.array([IDX[c] for c in RAMP])

def build_atlas():
    f = find_font(9)
    a = np.zeros((len(CHARS), CH, CW), np.float32)
    for c, i in IDX.items():
        im = Image.new("L", (CW, CH))
        ImageDraw.Draw(im).text((CW / 2, CH / 2), c, font=f, fill=255, anchor="mm")
        a[i] = np.asarray(im) / 255.0
    return a

ATLAS = build_atlas()

def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return float(x * x * (3 - 2 * x)) if np.ndim(x) == 0 else x * x * (3 - 2 * x)

def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def cells(px, py):
    return np.floor((px - OX) / CW).astype(int), np.floor(py / CH).astype(int)

def accumulate(px, py, lum, col):
    ix, iy = cells(px, py)
    ok = (ix >= 0) & (ix < COLS) & (iy >= 0) & (iy < ROWS)
    key = iy[ok] * COLS + ix[ok]
    n = ROWS * COLS
    L = np.bincount(key, lum[ok], n)
    C = np.stack([np.bincount(key, lum[ok] * col[ok, k], n) for k in range(3)], -1)
    return L.reshape(ROWS, COLS), C.reshape(ROWS, COLS, 3)

def tone(L, C, exposure, gamma=0.8):
    v = 1 - np.exp(-L * exposure)
    chars = RAMP_IDX[np.clip((v ** gamma * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
    cols = C / (L[..., None] + 1e-9) * (0.25 + 1.0 * v[..., None])
    return chars, cols.astype(np.float32)

def zbuffer(px, py, z):
    ix, iy = cells(px, py)
    ok = (ix >= 0) & (ix < COLS) & (iy >= 0) & (iy < ROWS)
    key = iy[ok] * COLS + ix[ok]
    order = np.lexsort((-z[ok], key))
    _, first = np.unique(key[order], return_index=True)
    sel = np.flatnonzero(ok)[order[first]]
    return sel, ix[sel], iy[sel]

def to_pixels(chars, cols):
    img = ATLAS[chars][..., None] * cols[:, :, None, None, :]
    img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[:ROWS * CH, OX:OX + COLS * CW] = img
    return canvas

def glow(img, k=0.9, blur=5):
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    p = p.filter(ImageFilter.GaussianBlur(blur)).resize((W, H), Image.BILINEAR)
    img = img + k * np.asarray(p, np.float32) / 255
    return 1 - np.exp(-1.3 * img)

def caption(dr, text, t, t0, y, colour, size=34, spacing=4):
    if t < t0: return
    f = find_font(size)
    n = min(len(text), int((t - t0) * 12))
    widths = [f.getlength(c) + spacing for c in text]
    x = W / 2 - (sum(widths) - spacing) / 2
    a = smooth(t0, t0 + 0.6, t)
    for i in range(n):
        dr.text((x, y), text[i], font=f, fill=tuple(int(c * a) for c in colour), anchor="lm")
        x += widths[i]

def hud(dr, t, code, lines):
    grey = (120, 120, 132)
    y = 970
    for k, l in enumerate(lines):
        dr.text((16, y + 22 * k), l, font=FONT_HUD, fill=grey)
    dr.text((8, y + 76), "py Nzsqh.py", font=FONT_HUD, fill=(172, 172, 182))
    dr.text((W - 8, y + 76), f"running · {FPS} fps", font=FONT_HUD, fill=(108, 108, 118), anchor="ra")
    dr.line([(0, y + 100), (W, y + 100)], fill=(40, 40, 52))
    type_code(dr, code, t, y + 110)

def source_from(marker):
    lines = open(__file__, encoding="utf-8").read().splitlines()
    return lines[next(i for i, l in enumerate(lines) if l.startswith(marker)):]


# --- the scene
DURATION, TITLE = 20.0, "earth"
CX, CY = W / 2, 470.0
RADIUS = 285.0
TILT = math.radians(23.4)                 # Earth's axial tilt

OCEAN_DEEP, OCEAN = np.array([0.02, 0.10, 0.35]), np.array([0.08, 0.35, 0.80])
FOREST, PLAIN, DESERT = np.array([0.12, 0.45, 0.18]), np.array([0.40, 0.55, 0.22]), np.array([0.85, 0.70, 0.42])
ICE, CLOUD = np.array([0.92, 0.96, 1.00]), np.array([1.0, 1.0, 1.0])
CITY, AIR = np.array([1.00, 0.70, 0.30]), np.array([0.35, 0.65, 1.00])

def land_mask():
    lon, lat = np.meshgrid(np.arange(-180, 180) + 0.5, 90 - np.arange(180) - 0.5)
    inside = np.zeros(lon.shape, bool)
    for poly in LAND.values():
        p = np.array(poly, float)
        x0, y0, x1, y1 = p[:, 0], p[:, 1], np.roll(p[:, 0], -1), np.roll(p[:, 1], -1)
        for a, b, c, d in zip(x0, y0, x1, y1):
            inside ^= ((b > lat) != (d > lat)) & (lon < (c - a) * (lat - b) / (d - b + 1e-9) + a)
    return inside | (lat < -70)


def hash3(x, y, z):
    h = np.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453
    return h - np.floor(h)

def noise3(p):
    i = np.floor(p); f = p - i; u = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[..., 0] if dx else 1 - u[..., 0]) * (u[..., 1] if dy else 1 - u[..., 1]) * (u[..., 2] if dz else 1 - u[..., 2])
                out = out + w * hash3(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz)
    return out

def clouds(p, t):
    q = p * 2.3 + np.array([0.0, 0.0, 0.05 * t])
    n = 0.55 * noise3(q) + 0.3 * noise3(q * 2.1 + 3) + 0.15 * noise3(q * 4.3 + 7)
    lat = np.abs(p[..., 1])
    bands = 0.65 + 0.35 * np.cos(lat * 9)                      # storms gather in some latitudes
    return np.clip((n * bands - 0.42) * 3.0, 0, 1)

class Renderer:
    def __init__(self):
        self.land = land_mask()
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.u = (OX + (xx + 0.5) * CW - CX) / RADIUS
        self.v = -((yy + 0.5) * CH - CY) / RADIUS
        self.stars = rng.uniform(0, 1, (ROWS, COLS))
        self.code = source_from("def land_mask")

    def image(self, t):
        zoom = 0.82 + 0.18 * smooth(0, 6, t)
        u, v = self.u / zoom, self.v / zoom
        d2 = u * u + v * v
        inside = d2 < 1
        n = np.zeros(u.shape + (3,))
        n[..., 0], n[..., 1] = u, v
        n[..., 2] = np.sqrt(np.clip(1 - d2, 0, 1))
        # view -> planet: undo the tilt, then the spin
        spin = 0.38 * t + 1.6
        M = rot_z(-TILT) @ rot_x(math.radians(12)) @ rot_y(-spin)
        p = n @ M                                                   # world position on the unit sphere
        lat = np.degrees(np.arcsin(np.clip(p[..., 1], -1, 1)))
        lon = np.degrees(np.arctan2(p[..., 0], p[..., 2]))
        row = np.clip((90 - lat).astype(int), 0, 179)
        col = np.clip((lon + 180).astype(int), 0, 359)
        land = self.land[row, col]
        alat = np.abs(lat)

        # surface colours
        dry = np.clip(1 - np.abs(alat - 24) / 12, 0, 1) * (noise3(p * 6) > 0.35)
        ground = np.where((alat > 52)[..., None], PLAIN * 0.8, FOREST) * (1 - dry[..., None]) + DESERT * dry[..., None]
        ground = ground * (0.8 + 0.4 * noise3(p * 18)[..., None])
        sea = OCEAN_DEEP + (OCEAN - OCEAN_DEEP) * noise3(p * 4)[..., None] * 0.6
        col_s = np.where(land[..., None], ground, sea)
        ice = (alat > 72) | ((alat > 60) & land & (lat < 0)) | (lat < -66)
        col_s = np.where(ice[..., None], ICE * 0.9, col_s)
        cl = clouds(p, t)
        col_s = col_s * (1 - cl[..., None] * 0.9) + CLOUD * cl[..., None] * 0.95

        # sunlight comes from the left and slowly sweeps in at the start
        sun = normalize(np.array([-0.9 + 0.5 * smooth(0, 5, t), 0.25, 0.55]))
        diff = n @ sun
        day = np.clip(diff * 1.3 + 0.08, 0, 1)
        refl = 2 * diff[..., None] * n - sun
        spec = np.clip(refl[..., 2], 0, 1) ** 45 * (~land & ~ice) * (1 - cl) * 1.6
        light = col_s * day[..., None] + np.array([1.0, 0.9, 0.7]) * spec[..., None]
        # cities glow on the night side
        night = np.clip(-diff * 4, 0, 1)
        cities = land & ~ice & (hash3(np.floor(p[..., 0] * 90), np.floor(p[..., 1] * 90), np.floor(p[..., 2] * 90)) > 0.93) & (alat < 62)
        light = light + CITY * (cities * night * (1 - cl) * 0.9)[..., None]
        limb = n[..., 2] ** 0.25
        light = light * (0.35 + 0.65 * limb[..., None])

        # thin blue atmosphere around the edge
        r = np.sqrt(d2)
        rim = np.clip(1 - np.abs(r - 1.0) / 0.06, 0, 1) ** 2 * np.clip(0.3 + (u * sun[0] + v * sun[1]) / max(r.max(), 1) * 1.2, 0, 1.2)
        light = light + AIR[None, None] * (rim * 0.9 + np.where(inside, (1 - limb) * 0.5 * day, 0))[..., None]

        bright = np.clip(light.max(-1), 0, None)
        chars = RAMP_IDX[np.clip((bright ** 0.75 * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
        cols = light.astype(np.float32) * 1.05
        shown = inside | (rim > 0.02)
        stars = ~shown & (self.stars > 0.988)
        chars = np.where(shown, chars, 0)
        chars[stars] = IDX["·"]
        cols[stars] = 0.35 + 0.3 * self.stars[stars, None]
        appear = smooth(0, 1.5, t)
        cols *= appear
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.8, 5) * 255).astype(np.uint8))
        hud(ImageDraw.Draw(im), t, self.code, [])
        return np.asarray(im)

LAND = {
    "north_america": [(-168, 66), (-162, 70), (-140, 70), (-120, 72), (-95, 72), (-80, 70), (-75, 62), (-65, 60), (-55, 52),
                      (-60, 46), (-70, 43), (-76, 35), (-81, 30), (-80, 25), (-82, 27), (-84, 30), (-90, 29), (-97, 26),
                      (-97, 21), (-92, 18), (-87, 21), (-88, 16), (-83, 10), (-78, 8), (-80, 8), (-85, 12), (-92, 15),
                      (-105, 20), (-110, 24), (-112, 30), (-117, 33), (-123, 38), (-124, 46), (-128, 51), (-135, 58),
                      (-145, 60), (-152, 58), (-158, 57), (-165, 60)],
    "south_america": [(-78, 8), (-72, 12), (-62, 10), (-52, 5), (-50, 0), (-35, -5), (-38, -13), (-41, -22), (-48, -26),
                      (-53, -33), (-58, -38), (-65, -41), (-66, -47), (-69, -52), (-73, -53), (-75, -46), (-73, -37),
                      (-71, -28), (-70, -18), (-76, -14), (-81, -5), (-80, 0)],
    "africa": [(-17, 21), (-16, 28), (-10, 33), (-5, 36), (10, 37), (11, 33), (20, 31), (32, 31), (34, 28), (43, 12),
               (51, 12), (51, 10), (41, -2), (40, -11), (35, -20), (33, -26), (27, -34), (20, -35), (18, -32), (12, -18),
               (13, -8), (9, -1), (9, 4), (5, 5), (-8, 4), (-13, 8), (-17, 14)],
    "eurasia": [(-9, 37), (-9, 43), (-1, 46), (-4, 48), (2, 51), (8, 54), (10, 57), (5, 59), (5, 62), (15, 69), (25, 71),
                (40, 67), (45, 68), (60, 69), (70, 73), (80, 73), (100, 77), (115, 74), (130, 71), (140, 72), (160, 70),
                (180, 68), (180, 65), (170, 60), (163, 57), (156, 51), (142, 59), (140, 54), (135, 43), (128, 38),
                (127, 35), (122, 40), (121, 31), (117, 24), (108, 21), (106, 11), (100, 13), (104, 1), (98, 8), (98, 16),
                (92, 22), (87, 21), (80, 15), (77, 8), (73, 18), (68, 23), (57, 25), (56, 27), (50, 30), (48, 29),
                (55, 24), (59, 22), (52, 16), (43, 13), (39, 21), (35, 28), (34, 31), (36, 36), (28, 36), (26, 40),
                (23, 37), (20, 40), (13, 45), (17, 40), (12, 38), (9, 44), (3, 43), (-2, 37)],
    "australia": [(114, -22), (114, -34), (118, -35), (124, -33), (132, -32), (137, -35), (140, -38), (146, -39),
                  (150, -37), (153, -30), (153, -25), (146, -19), (142, -11), (140, -17), (136, -12), (130, -12),
                  (126, -14), (122, -18)],
    "greenland": [(-55, 60), (-44, 60), (-38, 65), (-20, 70), (-20, 78), (-30, 83), (-55, 82), (-70, 78), (-60, 75),
                  (-55, 70), (-52, 65)],
    "britain": [(-5, 50), (1, 51), (2, 53), (-2, 56), (-3, 59), (-6, 58), (-5, 54), (-3, 53)],
    "madagascar": [(44, -25), (47, -25), (50, -15), (49, -12), (44, -17)],
    "borneo": [(109, 1), (117, 7), (119, 1), (116, -4), (110, -3)],
    "sumatra": [(95, 5), (106, -6), (102, -4)],
    "japan": [(130, 31), (135, 34), (141, 38), (142, 44), (140, 41), (133, 34)],
}


KEYWORDS = {"def", "for", "in", "return", "if", "else", "import", "np", "range", "not", "class", "self"}

def type_code(dr, code, t, y0):
    left, lines = int(t * 40), []
    for l in code:
        if left <= 0: break
        lines.append(l[:left]); left -= len(l) + 1
    first = max(0, len(lines) - 7)
    for k, l in enumerate(lines[first:]):
        y = y0 + k * 24
        dr.text((10, y), f"{first + k + 70:3d}", font=FONT_HUD, fill=(70, 70, 80))
        x = 52
        for word in re.split(r"(\W)", l):
            if not word: continue
            c = (220, 110, 150) if word in KEYWORDS else (110, 160, 210) if word[:1].isdigit() else (165, 165, 175)
            dr.text((x, y), word, font=FONT_HUD, fill=c); x += FONT_HUD.getlength(word)
        if k == len(lines[first:]) - 1 and int(t * 3) % 2 == 0:
            dr.rectangle([x + 1, y + 2, x + 8, y + 17], fill=(230, 120, 160))

# --- playback / export
# too slow to draw live, so render everything first on all cores then play it back at 30fps
_RENDERER, _SIZE = None, None

def _init_worker(size):
    global _RENDERER, _SIZE
    _RENDERER, _SIZE = Renderer(), size

def _render(i):
    im = Image.fromarray(_RENDERER.image(i / FPS))
    if _SIZE is None:
        return im.tobytes()
    buf = io.BytesIO()
    im.resize(_SIZE, Image.BILINEAR).save(buf, "JPEG", quality=92)
    return buf.getvalue()

def render_parallel(size):
    import multiprocessing as mp
    n = int(DURATION * FPS)
    cores = max(1, (mp.cpu_count() or 2) - 1)
    pool = mp.get_context("spawn").Pool(cores, _init_worker, (size,))
    return n, cores, pool.imap(_render, range(n), chunksize=4)

def window():
    import threading
    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title(TITLE)
    root.configure(bg="black")
    k = min(1.0, (root.winfo_screenheight() - 120) / H)
    size = (int(W * k), int(H * k))
    blank = tk.PhotoImage(width=1, height=1)
    view = tk.Label(root, bg="black", fg="#ff5a78", bd=0, font=("Consolas", 14),
                    width=size[0], height=size[1], image=blank, compound="center")
    view.image = blank
    view.pack()
    n, cores, stream = render_parallel(size)
    frames, started = [], time.time()
    threading.Thread(target=lambda: [frames.append(b) for b in stream], daemon=True).start()
    state = {"play": None}

    def far_enough():
        done = len(frames)
        if done >= n: return True
        if done < 30: return False
        speed = done / (time.time() - started)
        return done >= n * (1 - speed / FPS) * 1.1 + 30

    def tick():
        if state["play"] is None:
            if not far_enough():
                view.configure(text=f"rendering...  {100 * len(frames) // n} %\n\n({cores} cores working)")
                root.after(100, tick); return
            state["play"] = time.time()
            view.configure(text="")
        i = int((time.time() - state["play"]) * FPS)
        if i >= n + 2 * FPS:
            state["play"], i = time.time(), 0
        i = min(i, n - 1)
        if i >= len(frames):
            state["play"] += 1 / FPS
            i = len(frames) - 1
        photo = ImageTk.PhotoImage(Image.open(io.BytesIO(frames[i])))
        view.configure(image=photo); view.image = photo
        root.after(5, tick)

    root.bind("<Escape>", lambda e: root.destroy())
    root.after(50, tick)
    root.mainloop()
    import os
    os._exit(0)

def save(name):
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg") or sys.exit("To export the video, first run:  pip install imageio-ffmpeg")
    proc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", name],
                            stdin=subprocess.PIPE)
    n, cores, stream = render_parallel(None)
    for i, b in enumerate(stream):
        proc.stdin.write(b)
        print(f"\rframe {i + 1}/{n}  ({cores} cores)", end="", flush=True)
    proc.stdin.close(); proc.wait()
    print(f"\nVideo ready -> {name}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", nargs="?", const="Nzsqh.mp4")
    a = ap.parse_args()
    save(a.save) if a.save else window()
