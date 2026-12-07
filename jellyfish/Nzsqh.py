"""
jellyfish in the deep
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
DURATION, TITLE = 18.0, "abyss"
CX, CY = W / 2, 330.0
DIST, FOCAL = 9.0, 1300.0
PERIOD = 2.6                               # seconds per swim stroke

BELL = np.array([0.45, 0.85, 1.00])
RIM = np.array([1.00, 0.45, 0.90])
INNER = np.array([1.00, 0.70, 0.35])
TENTACLE = np.array([0.55, 0.60, 1.00])
PULSE = np.array([0.80, 1.00, 1.00])

def stroke(t):
    p = (t / PERIOD) % 1
    return np.where(p < 0.25, np.sin(p / 0.25 * np.pi / 2), np.cos((p - 0.25) / 0.75 * np.pi / 2) ** 2)

def bell(t, nu=150, nv=46):
    c = stroke(t)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(0, 1, nv), indexing="ij")
    wobble = 1 + 0.04 * np.sin(8 * u + 3 * t) * v
    r = 1.15 * np.sin(v * np.pi * 0.55) ** 0.8 * (1 - 0.28 * c * v ** 1.5) * wobble
    y = 0.85 * np.cos(v * np.pi * 0.55) * (1 + 0.15 * c) - 0.1
    P = np.stack([r * np.cos(u), y, r * np.sin(u)], -1).reshape(-1, 3)
    canals = (np.abs(np.sin(4 * u)) < 0.12).ravel()            # the four radial canals
    return P, v.ravel(), u.ravel(), canals

def tentacles(t, rng_phase, rim_r, n=26, m=70):
    k = np.arange(n)[:, None]
    s = np.linspace(0, 1, m)[None, :]
    a = 2 * np.pi * k / n
    delay = t - s * 1.6
    sway = 0.35 * s * np.sin(1.3 * delay + rng_phase[:, None]) + 0.12 * s * np.sin(3.1 * delay + 2 * rng_phase[:, None])
    rr = rim_r * (1 - 0.5 * s) + 0.25 * s * np.sin(2 * a)
    x = rr * np.cos(a) + sway
    z = rr * np.sin(a) + 0.35 * s * np.cos(1.1 * delay + rng_phase[:, None])
    y = -0.15 - s * (3.4 + 0.5 * np.sin(k)) * (1 - 0.15 * stroke(delay))
    return np.stack([x, y, z], -1).reshape(-1, 3), np.broadcast_to(s, (n, m)).ravel(), np.broadcast_to(k, (n, m)).ravel()

def oral_arms(t, n=4, m=60):
    k = np.arange(n)[:, None, None]
    s = np.linspace(0, 1, m)[None, :, None]
    w = np.linspace(-1, 1, 6)[None, None, :]
    a = 2 * np.pi * k / n + 0.4 * s
    ruffle = 0.12 * np.sin(14 * s - 3 * t + k) * (0.5 + s)
    x = (0.18 + 0.15 * s) * np.cos(a) + w * (0.08 + ruffle) * -np.sin(a)
    z = (0.18 + 0.15 * s) * np.sin(a) + w * (0.08 + ruffle) * np.cos(a)
    y = -0.05 - 1.6 * s + 0 * w
    x, y, z, sh = np.broadcast_arrays(x, y, z, s)
    return np.stack([x, y, z], -1).reshape(-1, 3), sh.ravel()

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(5)
        self.phase = rng.uniform(0, 6.28, 26)
        self.snow = rng.uniform([-4, -9, -6], [4, 3, 3], (1500, 3))
        self.snow_l = rng.uniform(0.02, 0.18, 1500) ** 1.3
        self.code = source_from("def stroke")

    def image(self, t):
        c = float(stroke(t))
        # the jellyfish moves up a bit on every stroke and drifts back down
        rise = 0.18 * math.sin(2 * math.pi * t / PERIOD - 0.6)
        appear = smooth(0, 2.5, t)
        M = rot_x(math.radians(14 + 6 * math.sin(0.3 * t))) @ rot_y(0.25 * t) @ rot_z(math.radians(5 * math.sin(0.4 * t)))
        lift = np.array([0, rise, 0])

        P1, v, u, canals = bell(t)
        rim = v > 0.93
        l1 = (0.25 + 0.6 * v ** 3) * (1 + 0.5 * c)
        l1 = np.where(canals, l1 + 0.5, l1)
        l1 = np.where(rim, 1.6 + 0.8 * c, l1)
        col1 = np.where(rim[:, None], RIM, np.where(canals[:, None], INNER, BELL))

        rim_r = 1.15 * math.sin(np.pi * 0.55) ** 0.8 * (1 - 0.28 * c)
        P2, s2, k2 = tentacles(t, self.phase, rim_r * 0.92)
        # light pulses running down the tentacles after each stroke
        wave = (t / PERIOD) % 1 * 1.6 - s2
        pulse = np.exp(-(wave / 0.06) ** 2) * (np.sin(k2 * 1.7) > -0.3)
        l2 = 0.35 * (1 - s2) ** 0.7 + 2.2 * pulse
        col2 = TENTACLE * (1 - pulse[:, None]) + PULSE * pulse[:, None]
        col2 = col2 * (1 - 0.3 * s2[:, None]) + RIM * 0.25 * (1 - s2[:, None])

        P3, s3 = oral_arms(t)
        l3 = 0.5 * (1 - s3) + 0.25
        col3 = np.tile(INNER * 0.6 + RIM * 0.4, (len(P3), 1))

        P = np.concatenate([P1, P2, P3]) + lift
        Q = P @ M.T
        s = FOCAL / (DIST - Q[:, 2])
        X, Y = CX + Q[:, 0] * s, CY - Q[:, 1] * s
        Lm = np.concatenate([l1, l2, l3]) * appear * np.clip(0.7 + Q[:, 2] / 4, 0.4, 1.2)
        Cm = np.concatenate([col1, col2, col3])

        # marine snow drifting upwards, and light from the surface
        sn = self.snow.copy()
        sn[:, 1] = (sn[:, 1] + 0.12 * t + 9) % 12 - 9
        sn[:, 0] += 0.1 * np.sin(0.5 * t + sn[:, 2])
        Qs = sn @ rot_y(0.05 * t).T
        ss = FOCAL / (DIST - Qs[:, 2])
        X = np.concatenate([X, CX + Qs[:, 0] * ss]); Y = np.concatenate([Y, CY - Qs[:, 1] * ss])
        Lm = np.concatenate([Lm, self.snow_l * np.clip(1 + Qs[:, 2] / 3, 0.2, 1.5)])
        Cm = np.concatenate([Cm, np.tile([0.55, 0.75, 0.9], (len(sn), 1))])

        L, C = accumulate(X, Y, Lm, Cm)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        px, py = OX + xx * CW, yy * CH
        rays = sum(np.clip(np.sin((px - 0.35 * py) / 38 + k * 1.3 + 0.2 * t * (k + 1)), 0, 1) ** 6 for k in range(3))
        L += 0.05 * rays * np.clip(1 - py / 950, 0, 1) ** 1.5
        C += (0.05 * rays * np.clip(1 - py / 950, 0, 1) ** 1.5)[..., None] * np.array([0.3, 0.6, 0.9])
        L[int(955 / CH):] = 0
        chars, cols = tone(L, C, 0.45, 0.9)
        im = Image.fromarray((glow(to_pixels(chars, cols), 1.2, 6) * 255).astype(np.uint8))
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
