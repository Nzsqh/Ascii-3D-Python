"""
saturn and its rings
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
DURATION, TITLE = 20.0, "saturn"
CX, CY = W / 2, 470.0
UNIT = 140.0                               # one planet radius on screen (pixels)
FLAT = 0.90                                # Saturn is squashed at the poles

BANDS = [np.array([0.95, 0.85, 0.62]), np.array([0.85, 0.68, 0.45]), np.array([0.98, 0.92, 0.75]), np.array([0.75, 0.58, 0.40])]
RING = np.array([0.95, 0.86, 0.70])
POLE = np.array([0.55, 0.62, 0.70])

def ring_density(r):
    d = np.zeros_like(r)
    d = np.where((r > 1.24) & (r < 1.53), 0.25, d)                        # C ring: faint
    d = np.where((r >= 1.53) & (r < 1.95), 0.95, d)                       # B ring: bright and thick
    d = np.where((r >= 1.95) & (r < 2.03), 0.05, d)                       # Cassini division
    d = np.where((r >= 2.03) & (r < 2.27), 0.7, d)                        # A ring
    d = np.where((r > 2.205) & (r < 2.22), 0.08, d)                       # Encke gap
    ringlets = 0.75 + 0.25 * np.sin(r * 140) * np.sin(r * 57 + 1)         # thousands of fine ringlets
    return d * ringlets

def band_colour(lat):
    k = np.clip((np.sin(lat * 14) * 0.5 + 0.5) * 3.99, 0, 3.99)
    i = k.astype(int); f = (k - i)[..., None]
    c = np.stack(BANDS)[i] * (1 - f) + np.stack(BANDS)[(i + 1) % 4] * f
    pole = np.clip((np.abs(lat) - 1.15) / 0.3, 0, 1)[..., None]
    return c * (1 - pole) + POLE * pole

def hit_planet(o, d):
    s = np.array([1, 1, 1 / FLAT])
    oo, dd = o * s, d * s
    a = (dd * dd).sum(-1); b = 2 * (oo * dd).sum(-1); c = (oo * oo).sum(-1) - 1
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.clip(disc, 0, None))) / (2 * a)
    return np.where((disc > 0) & (t > 0), t, np.inf)

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(6)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.su = (OX + (xx + 0.5) * CW - CX) / UNIT
        self.sv = -((yy + 0.5) * CH - CY) / UNIT
        self.stars = rng.uniform(0, 1, (ROWS, COLS))
        self.code = source_from("def ring_density")

    def image(self, t):
        # the camera swings from almost edge-on to looking down on the rings
        tilt = math.radians(4 + 24 * smooth(1, 12, t))
        roll = math.radians(-14 + 6 * math.sin(0.2 * t))
        M = rot_z(roll) @ rot_x(-math.pi / 2 + tilt)                         # planet frame -> view
        Mi = M.T
        zoom = 0.85 + 0.15 * smooth(0, 8, t)
        o = np.stack([self.su / zoom, self.sv / zoom, np.full_like(self.su, 10.0)], -1) @ Mi.T
        d = np.broadcast_to(np.array([0, 0, -1.0]) @ Mi.T, o.shape)
        sun = normalize(np.array([0.9, -0.35, 0.45]))                         # in the planet frame

        # planet
        tp = hit_planet(o, d)
        on_p = np.isfinite(tp)
        P = o + d * np.where(on_p, tp, 0)[..., None]
        N = normalize(P * np.array([1, 1, 1 / FLAT ** 2]))
        lat = np.arcsin(np.clip(N[..., 2], -1, 1))
        swirl = 0.03 * np.sin(np.arctan2(P[..., 1], P[..., 0]) * 6 + lat * 20 + 0.6 * t)
        col_p = band_colour(lat + swirl)
        diff = np.clip((N * sun).sum(-1), 0, 1)
        # shadow of the rings on the planet
        tr = -P[..., 2] / np.where(np.abs(sun[2]) > 1e-6, sun[2], 1e-6)
        rr = np.hypot(P[..., 0] + sun[0] * tr, P[..., 1] + sun[1] * tr)
        ring_shadow = np.where(tr > 0, ring_density(rr), 0)
        light_p = col_p * (0.04 + 1.15 * diff * (1 - 0.85 * ring_shadow))[..., None]

        # rings: where the ray crosses the ring plane (z = 0)
        dz = np.where(np.abs(d[..., 2]) > 1e-6, d[..., 2], 1e-6)
        tg = -o[..., 2] / dz
        G = o + d * tg[..., None]
        r = np.hypot(G[..., 0], G[..., 1])
        grow = smooth(1.5, 6.5, t)
        ang = (np.arctan2(G[..., 1], G[..., 0]) + 0.05 * t) % (2 * np.pi)
        dens = ring_density(r) * (ang < grow * 2 * np.pi + 0.001) * (tg > 0)
        # shadow of the planet on the rings
        shadowed = np.isfinite(hit_planet(G + sun * 1e-3, np.broadcast_to(sun, G.shape)))
        lit = np.where(shadowed, 0.05, 0.55 + 0.6 * abs(sun[2]))
        col_r = RING * (0.75 + 0.25 * np.sin(r * 23))[..., None] * lit[..., None]
        front = tg < np.where(on_p, tp, np.inf)
        dens_f = np.where(front, dens, 0)
        dens_b = np.where(~front & ~on_p, dens, 0)
        light = np.where(on_p[..., None], light_p, col_r * dens_b[..., None])
        light = light * (1 - dens_f[..., None]) + col_r * dens_f[..., None]
        shown = on_p | (dens > 0.01)

        bright = np.clip(light.max(-1), 0, None)
        chars = RAMP_IDX[np.clip((bright ** 0.7 * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
        chars = np.where(shown, chars, 0)
        cols = (light * 1.1).astype(np.float32)
        stars = ~shown & (self.stars > 0.988)
        chars[stars] = IDX["·"]; cols[stars] = 0.35 + 0.3 * self.stars[stars, None]
        cols *= smooth(0, 1.5, t)
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.7, 5) * 255).astype(np.uint8))
        hud(ImageDraw.Draw(im), t, self.code, [])
        return np.asarray(im)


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
