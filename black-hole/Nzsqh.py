"""
black hole with a lensed accretion disk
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
DURATION, TITLE = 18.0, "event horizon"
MESSAGE = "you pull me in"
T_FORM, T_LENS, T_MESSAGE = 0.4, 3.5, 12.4
CX, CY = W / 2, 470.0
DIST, FOCAL = 30.0, 930.0
EINSTEIN = 102.0                     # radius of the light ring on screen (pixels)
SHADOW = 84.0                        # the black hole itself

HOT = np.array([[1.0, 0.97, 0.92], [1.0, 0.80, 0.45], [1.0, 0.45, 0.14], [0.70, 0.12, 0.04]])

def disk_colour(f):
    f = np.clip(f, 0, 1) * (len(HOT) - 1)
    i = np.minimum(f.astype(int), len(HOT) - 2)
    w = (f - i)[:, None]
    return HOT[i] * (1 - w) + HOT[i + 1] * w

def accretion_disk(rng, n=110_000):
    r = 2.9 + 8.5 * rng.uniform(0, 1, n) ** 1.7
    a = rng.uniform(0, 2 * np.pi, n)
    h = rng.normal(0, 0.035, n) * r ** 0.6
    clumps = rng.lognormal(0, 0.55, n) * (0.7 + 0.3 * np.sin(5 * a + 3 * r))
    light = (r / 2.9) ** -1.9 * clumps
    return r, a, h, light, disk_colour((r - 2.9) / 8.5)

def lens(u, v, e2):
    b = np.hypot(u, v) + 1e-6
    root = np.sqrt(b * b + 4 * e2)
    outer, inner = (b + root) / 2, (b - root) / 2
    return u / b * outer, v / b * outer, u / b * inner, v / b * inner

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(42)
        self.rng = np.random.default_rng(1)
        self.r, self.a0, self.h, self.light, self.col = accretion_disk(rng)
        n = len(self.r)
        self.born = T_FORM + 3.0 * rng.uniform(0, 1, n) ** 0.7
        self.r_far = self.r + rng.uniform(8, 30, n)
        self.su = rng.uniform(-W / 2, W / 2, 1600)
        self.sv = rng.uniform(-CY, H - CY - 330, 1600)
        self.slum = rng.uniform(0.02, 0.25, 1600) ** 1.5
        self.scol = np.where(rng.uniform(0, 1, (1600, 1)) > 0.7, [0.7, 0.8, 1.0], [1.0, 0.95, 0.9])
        self.code = source_from("def accretion_disk")

    def image(self, t):
        on = smooth(T_LENS, T_LENS + 2.5, t)
        pitch = math.radians(32 - 24 * smooth(1.5, 10, t))
        M = rot_x(pitch) @ rot_y(0.04 * t)

        # orbits: Kepler, inner gas spins faster; new gas spirals in from far away
        age = t - self.born
        vis = age > 0
        r = self.r[vis] + (self.r_far[vis] - self.r[vis]) * np.exp(-1.6 * age[vis])
        a = self.a0[vis] + 2.2 * r ** -1.5 * t * 6 - 0.15 * (r - self.r[vis])
        P = np.stack([r * np.cos(a), self.h[vis], r * np.sin(a)], 1) @ M.T
        V = np.stack([-np.sin(a), 0 * a, np.cos(a)], 1) @ M.T
        doppler = np.clip(1 + 1.6 * V[:, 0] * r ** -0.5, 0.25, 3) ** 2.2   # the side coming at us is brighter
        lum = self.light[vis] * doppler * np.clip(age[vis] / 0.8, 0, 1)
        col = self.col[vis]

        s = FOCAL / (DIST - P[:, 2])
        u, v = P[:, 0] * s, -P[:, 1] * s
        behind = P[:, 2] < 0
        e2 = (EINSTEIN ** 2) * on * np.clip(-P[:, 2] / 4, 0, 1)
        u1, v1, u2, v2 = lens(u, v, e2)
        main_u, main_v = np.where(behind, u1, u), np.where(behind, v1, v)
        keep = ~(behind & (np.hypot(main_u, main_v) < SHADOW * on))
        second = behind & (on > 0) & (np.hypot(u2, v2) > SHADOW * on)

        # background stars, bent around the hole too
        su1, sv1, _, _ = lens(self.su, self.sv, EINSTEIN ** 2 * 1.3 * on)
        sk = np.hypot(su1, sv1) > SHADOW * on

        X = np.concatenate([main_u[keep], u2[second], su1[sk]]) + CX
        Y = np.concatenate([main_v[keep], v2[second], sv1[sk]]) + CY
        Lm = np.concatenate([lum[keep], lum[second] * 0.45, self.slum[sk] * (1 - 0.4 * on)])
        Cm = np.concatenate([col[keep], col[second] * [1, 0.85, 0.75], self.scol[sk]])

        # the photon ring: a thin, flickering circle of light
        if on > 0:
            th = np.linspace(0, 2 * np.pi, 900)
            rr = SHADOW * on * (1.03 + 0.012 * np.sin(9 * th + 4 * t))
            X = np.concatenate([X, CX + rr * np.cos(th)])
            Y = np.concatenate([Y, CY + rr * np.sin(th)])
            Lm = np.concatenate([Lm, np.full(900, 0.9 * on) * (1 + 0.6 * np.cos(th))])
            Cm = np.concatenate([Cm, np.tile([1.0, 0.85, 0.6], (900, 1))])

        L, C = accumulate(X, Y, Lm, Cm)
        chars, cols = tone(L, C, 0.55)
        im = Image.fromarray((glow(to_pixels(chars, cols), 1.1, 6) * 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        caption(dr, MESSAGE, t, T_MESSAGE, 880, (255, 170, 90))
        hud(dr, t, self.code, [SIGNATURE,
                               f"disk  {int(vis.sum()):,} particles   lensing {'on' if on > 0.5 else 'off'}",
                               f"view  {math.degrees(pitch):5.1f}°   letters {(chars > 0).sum():,}"])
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
