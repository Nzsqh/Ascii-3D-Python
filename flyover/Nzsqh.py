"""
flying over a terrain at sunset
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
DURATION, TITLE = 18.0, "flyover"
HORIZON = 330.0                            # screen y of the horizon (pixels)
FOCAL = 520.0
SPEED = 9.0                                # world units per second
WATER = 0.0

SKY_TOP, SKY_LOW = np.array([0.10, 0.08, 0.30]), np.array([1.00, 0.45, 0.30])
SUN = np.array([1.00, 0.85, 0.55])
ROCK, GRASS, SNOW = np.array([0.42, 0.30, 0.38]), np.array([0.25, 0.35, 0.35]), np.array([1.0, 0.92, 0.95])
FOG = np.array([0.85, 0.42, 0.42])

def hash2(ix, iz):
    h = np.sin(ix * 127.1 + iz * 311.7) * 43758.5453
    return h - np.floor(h)

def noise(x, z):
    ix, iz = np.floor(x), np.floor(z)
    fx, fz = x - ix, z - iz
    ux, uz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    a, b = hash2(ix, iz), hash2(ix + 1, iz)
    c, d = hash2(ix, iz + 1), hash2(ix + 1, iz + 1)
    return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz

def height(x, z):
    h, amp, f = 0.0, 1.0, 0.035
    for _ in range(5):
        n = 1 - np.abs(noise(x * f, z * f) * 2 - 1)               # ridged noise
        h = h + amp * n * n
        amp *= 0.5; f *= 2.05
    valley = np.clip(np.abs(x - 14 * np.sin(z / 40)) / 22, 0, 1) ** 1.6
    return h * 16 * valley - 2.0

def camera(t):
    z = t * SPEED
    x = 14 * math.sin(z / 40)                                       # follow the river valley
    dx = 14 / 40 * math.cos(z / 40)
    bank = -math.atan(dx) * 0.9
    return x, z, math.atan(dx), bank

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(8)
        # sample the ground in camera space: denser near the camera, sparser far away
        d = np.exp(np.linspace(np.log(2.0), np.log(170.0), 260))
        self.dz = np.repeat(d, 360)
        self.dx = np.tile(np.linspace(-1, 1, 360), len(d)) * self.dz * 1.25
        self.jit = rng.uniform(-0.5, 0.5, (len(self.dz), 2))
        self.code = source_from("def hash2")

    def image(self, t):
        cxw, czw, yaw, bank = camera(t)
        cam_h = 6.5 + 1.2 * math.sin(0.4 * t)
        cy, sy = math.cos(yaw), math.sin(yaw)
        # world positions of the samples
        lx = self.dx + self.jit[:, 0] * self.dz * 0.01
        lz = self.dz + self.jit[:, 1] * self.dz * 0.01
        wx = cxw + lx * cy + lz * sy
        wz = czw - lx * sy + lz * cy
        hy = height(wx, wz)
        water = hy < WATER
        y = np.where(water, WATER, hy)
        e = 0.3
        nx = height(wx + e, wz) - height(wx - e, wz)
        nz = height(wx, wz + e) - height(wx, wz - e)
        N = normalize(np.stack([-nx, np.full_like(nx, 2 * e), -nz], 1))
        sun_dir = normalize(np.array([0.35 * cy - 0.0, 0.18, 1.0]))
        diff = np.clip(N @ sun_dir, 0, 1)
        slope = N[:, 1]
        alt = np.clip((hy - 5) / 6, 0, 1)
        base = np.where((alt > 0.4)[:, None] & (slope > 0.7)[:, None], SNOW, np.where((slope > 0.82)[:, None], GRASS, ROCK))
        col = base * (0.18 + 1.1 * diff[:, None])
        # water: reflects the sky, with a glitter path under the sun
        dist = self.dz
        glitter = np.exp(-(lx / dist - 0.0) ** 2 / 0.004) * (hash2(np.floor(wx * 3), np.floor(wz * 3 + t * 8)) > 0.6)
        water_col = SKY_LOW * 0.45 + SUN * 1.6 * glitter[:, None]
        col = np.where(water[:, None], water_col, col)
        fog = 1 - np.exp(-dist / 70)
        col = col * (1 - fog[:, None]) + FOG * fog[:, None]
        # project (camera looks forward, slightly down, and banks in the turns)
        vy = y - cam_h
        sx = FOCAL * lx / lz
        syy = -FOCAL * vy / lz + 40
        cb, sb = math.cos(bank), math.sin(bank)
        X = W / 2 + sx * cb - syy * sb
        Y = HORIZON + sx * sb + syy * cb

        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        # sky behind everything
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        px, py = OX + (xx + 0.5) * CW - W / 2, (yy + 0.5) * CH - HORIZON
        up = -(px * sb + py * cb)                                    # height above the horizon line
        g = np.clip(up / 380, 0, 1)
        sky = SKY_LOW * (1 - g[..., None]) ** 1.5 + SKY_TOP * g[..., None]
        sun_xy = np.array([0.0, -95.0])
        d_sun = np.hypot(px - sun_xy[0], (up - 95))
        sky = sky + SUN * (np.exp(-d_sun / 22) * 2.2 + np.exp(-d_sun / 120) * 0.5)[..., None]
        clouds = noise(xx / 9 + t * 0.15, yy / 2.5) * np.clip(1 - np.abs(up - 170) / 70, 0, 1)
        sky = sky * (1 - 0.35 * clouds[..., None]) + np.array([1.0, 0.6, 0.6]) * 0.25 * clouds[..., None] ** 2
        lum = sky.max(-1)
        chars[:] = RAMP_IDX[np.clip((lum ** 0.8 * 0.55 * (len(RAMP) - 1)).astype(int), 1, len(RAMP) - 1)]
        cols[:] = sky * 0.9

        sel, ix, iy = zbuffer(X, Y, -lz)
        lum = col[sel].max(1)
        lvl = np.clip((lum ** 0.75 * 0.85 * (len(RAMP) - 1)).astype(int), 2, len(RAMP) - 1)
        # the terrain hides the sky below its silhouette: fill each column down from its top
        chars[iy, ix] = RAMP_IDX[lvl]
        cols[iy, ix] = col[sel]
        top = np.full(COLS, ROWS)
        np.minimum.at(top, ix, iy)
        filled = np.zeros((ROWS, COLS), bool); filled[iy, ix] = True
        for c in range(COLS):
            last = None
            for r in range(top[c], ROWS):
                if filled[r, c]: last = r
                elif last is not None: chars[r, c] = chars[last, c]; cols[r, c] = cols[last, c]
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.7, 6) * 255).astype(np.uint8))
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
