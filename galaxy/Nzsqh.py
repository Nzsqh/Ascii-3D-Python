"""
spiral galaxy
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
DURATION, TITLE = 18.0, "galaxy"
MESSAGE = "you are my universe"
T_BANG, T_SPREAD, T_MESSAGE = 0.4, 1.0, 12.4
CX, CY = W / 2, 470.0
FOCAL = 1150.0

ARM = np.array([0.62, 0.74, 1.00])
DUST = np.array([0.95, 0.80, 0.65])
CORE = np.array([1.00, 0.80, 0.52])
NEBULA = np.array([1.00, 0.42, 0.72])

def spiral_galaxy(rng):
    parts = []
    n = 95_000                                                   # arm stars
    r = 0.6 + rng.exponential(3.4, n)
    r = r[r < 14]; n = len(r)
    arm = rng.integers(0, 2, n)
    th = arm * np.pi + np.log(r / 0.6) / math.tan(math.radians(14)) + rng.normal(0, 0.32, n) * (1 + 2 / r)
    parts.append((r, th, rng.normal(0, 0.12, n), rng.uniform(0.3, 1.0, n) ** 2, np.tile(ARM, (n, 1))))
    n = 30_000                                                   # faint disk between the arms
    r = rng.uniform(0.5, 13, n) ** 1.0
    parts.append((r, rng.uniform(0, 2 * np.pi, n), rng.normal(0, 0.15, n), rng.uniform(0.05, 0.35, n), np.tile(DUST, (n, 1))))
    n = 26_000                                                   # bulge
    b = np.abs(rng.normal(0, 1.1, n))
    parts.append((b, rng.uniform(0, 2 * np.pi, n), rng.normal(0, 0.55, n) * np.exp(-b / 3), 1.6 * np.exp(-b / 1.3), np.tile(CORE, (n, 1))))
    n = 1_800                                                    # pink nebulae on the arms
    r = 1.5 + rng.exponential(3.5, n)
    arm = rng.integers(0, 2, n)
    th = arm * np.pi + np.log(r / 0.6) / math.tan(math.radians(14)) + rng.normal(0, 0.12, n)
    parts.append((r, th, rng.normal(0, 0.06, n), rng.uniform(1.0, 2.2, n), np.tile(NEBULA, (n, 1))))
    return [np.concatenate(p) for p in zip(*parts)]

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(7)
        self.r, self.th, self.h, self.light, self.col = spiral_galaxy(rng)
        self.col = self.col * rng.uniform(0.85, 1.15, (len(self.r), 1))
        self.delay = 0.35 * self.r / 14 + rng.uniform(0, 0.4, len(self.r))
        self.su = rng.uniform(0, W, 900); self.sv = rng.uniform(0, 960, 900)
        self.slum = rng.uniform(0.02, 0.4, 900) ** 2 * 3
        self.code = source_from("def spiral_galaxy")

    def image(self, t):
        # the galaxy unfolds from a single point of light
        grow = smooth(T_SPREAD, T_SPREAD + 6.5, t - self.delay * 6)
        r = self.r * grow
        spin = 0.9 * t / (1 + 0.35 * self.r) + (1 - grow) * 2.5           # inner parts turn faster
        th = self.th + spin
        P = np.stack([r * np.cos(th), self.h * (0.3 + 0.7 * grow), r * np.sin(th)], 1)
        pitch = math.radians(78 - 22 * smooth(4, 13, t))
        dist = 34 - 6 * smooth(4, 13, t)
        M = rot_z(math.radians(-12 * smooth(4, 13, t))) @ rot_x(pitch) @ rot_y(-0.05 * t)
        Q = P @ M.T
        s = FOCAL / (dist - Q[:, 2])
        lum = self.light * smooth(T_BANG, T_BANG + 1.0, t) * (0.4 + 0.6 * grow)
        X, Y = CX + Q[:, 0] * s, CY - Q[:, 1] * s
        # the first flash
        flash = math.exp(-((t - T_BANG - 0.4) / 0.35) ** 2)
        L, C = accumulate(np.concatenate([X, self.su]), np.concatenate([Y, self.sv]),
                          np.concatenate([lum, self.slum * smooth(2, 5, t)]),
                          np.concatenate([self.col, np.tile([0.85, 0.88, 1.0], (900, 1))]))
        if flash > 0.01:
            yy, xx = np.mgrid[0:ROWS, 0:COLS]
            d = np.hypot(OX + xx * CW - CX, yy * CH - CY)
            L += 60 * flash * np.exp(-d / 40)
            C += (60 * flash * np.exp(-d / 40))[..., None] * np.array([1.0, 0.9, 0.95])
        chars, cols = tone(L, C, 0.22, 0.85)
        im = Image.fromarray((glow(to_pixels(chars, cols), 1.0, 6) * 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        caption(dr, MESSAGE, t, T_MESSAGE, 880, (200, 175, 255))
        hud(dr, t, self.code, [SIGNATURE,
                               f"stars {len(self.r):,}   arms 2   age {float(np.max(grow)) * 13.6:4.1f} Gyr",
                               f"tilt  {90 - math.degrees(pitch):4.1f}°   letters {(chars > 0).sum():,}"])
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
