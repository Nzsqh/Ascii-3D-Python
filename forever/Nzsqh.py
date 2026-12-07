"""
two rings drawn in light, "forever"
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
DURATION, TITLE = 18.0, "forever"
MESSAGE = "F O R E V E R"
T_DRAW, T_DONE, T_MESSAGE = 0.6, 5.6, 11.6
CX, CY = W / 2, 440.0
DIST, FOCAL = 7.0, 1050.0
FLOOR = -1.45

GOLD = np.array([1.00, 0.74, 0.32])
PLATINUM = np.array([0.86, 0.90, 1.00])

def band(center, axis, tint, rng, nu=900, nv=46):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(0, 2 * np.pi, nv, endpoint=False), indexing="ij")
    cu, su, cv, sv = np.cos(u), np.sin(u), np.cos(v), np.sin(v)
    radial = 1.0 + 0.075 * np.sign(cv) * np.abs(cv) ** 0.6     # thickness
    across = 0.17 * np.sign(sv) * np.abs(sv) ** 0.6            # width
    P = np.stack([radial * cu, radial * su, across], -1)
    N = normalize(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
    P, N = P.reshape(-1, 3), N.reshape(-1, 3)
    out = np.stack([np.cos(u).ravel(), np.sin(u).ravel(), 0 * u.ravel()], 1) * np.sign(cv).ravel()[:, None]
    N *= np.sign((N * (out + np.array([0, 0, 1.0]) * np.sign(sv).ravel()[:, None] * 0.01)).sum(1) + 1e-9)[:, None]
    R = {"z": np.eye(3), "y": rot_x(math.pi / 2)}[axis]
    return P @ R.T + center, N @ R.T, u.ravel(), np.tile(tint, (len(P), 1))

def studio(Rv, t):
    k1 = normalize(np.array([math.sin(0.7 * t) * 0.8, 0.6, 0.5]))
    k2 = normalize(np.array([-0.7, 0.2, 0.6 + 0.3 * math.cos(0.5 * t)]))
    sky = 0.12 + 0.55 * np.clip(Rv[:, 1], 0, 1)
    horizon = 0.5 * np.exp(-(Rv[:, 1] / 0.12) ** 2)
    boxes = 3.0 * np.exp(-((Rv - k1) ** 2).sum(1) / 0.03) + 1.8 * np.exp(-((Rv - k2) ** 2).sum(1) / 0.05)
    return sky + horizon + boxes

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(11)
        self.rng = np.random.default_rng(4)
        a = band(np.array([-0.45, 0, 0]), "z", GOLD, rng)
        b = band(np.array([0.45, 0, 0]), "y", PLATINUM, rng)
        self.P, self.N, self.u, self.tint = [np.concatenate(x) for x in zip(a, b)]
        n = len(self.P)
        which = np.r_[np.zeros(len(a[0])), np.ones(len(b[0]))]
        # each ring is "drawn" around its circle, the second one slightly later
        self.t_in = T_DRAW + 3.6 * self.u / (2 * np.pi) + 0.7 * which + rng.uniform(0, 0.25, n)
        self.start = normalize(rng.normal(0, 1, (n, 3))) * rng.uniform(2, 5, (n, 1))
        self.code = source_from("def band")

    def image(self, t):
        f = np.clip((t - self.t_in) / 0.7, 0, 1)
        vis = f > 0
        e = 1 - (1 - f[vis]) ** 3
        P = self.start[vis] * (1 - e)[:, None] + self.P[vis] * e[:, None]
        tumble = smooth(T_DONE - 0.5, T_DONE + 1.5, t)
        M = rot_x(math.radians(18 + 10 * math.sin(0.35 * t))) @ rot_y(0.45 * t + 0.6) @ rot_z(math.radians(12 * math.sin(0.3 * t) * tumble))
        Q = P @ M.T
        N = self.N[vis] @ M.T
        Vv = normalize(np.array([0, 0, DIST]) - Q)
        ndv = np.clip((N * Vv).sum(1), 0, 1)
        Rv = 2 * ndv[:, None] * N - Vv
        fres = 0.65 + 0.35 * (1 - ndv) ** 4
        light = studio(Rv, t) * fres
        col = self.tint[vis] * light[:, None] + np.clip(light - 1.6, 0, None)[:, None] * 0.5
        fresh = np.clip(1 - f[vis] / 0.9, 0, 1)
        col = col * (1 - fresh[:, None]) + np.array([1.4, 1.3, 1.2]) * fresh[:, None]
        lum = np.clip(col.max(1), 0, None)

        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        # mirror reflection on a dark glossy floor
        Rf = P.copy(); Rf[:, 1] = 2 * FLOOR - Rf[:, 1]
        Qf = Rf @ M.T
        sf = FOCAL / (DIST - Qf[:, 2])
        sel, ix, iy = zbuffer(CX + Qf[:, 0] * sf, CY - Qf[:, 1] * sf + 0, Qf[:, 2])
        fade = np.clip(1 - (iy * CH - (CY + 1.0 * FOCAL / DIST * 1.2)) / 260, 0, 1) * 0.2
        lvl = np.clip((lum[sel] / 2.2) ** 0.7 * (len(RAMP) - 1), 2, len(RAMP) - 1).astype(int)
        chars[iy, ix] = RAMP_IDX[lvl]
        cols[iy, ix] = col[sel] * fade[:, None]

        s = FOCAL / (DIST - Q[:, 2])
        sel, ix, iy = zbuffer(CX + Q[:, 0] * s, CY - Q[:, 1] * s, Q[:, 2])
        lvl = np.clip((lum[sel] / 2.2) ** 0.7 * (len(RAMP) - 1), 3, len(RAMP) - 1).astype(int)
        chars[iy, ix] = RAMP_IDX[lvl]
        cols[iy, ix] = col[sel] * 0.95
        # glints on the brightest spots
        hot = sel[lum[sel] > 2.4]
        if len(hot) and t > T_DONE:
            k = self.rng.choice(len(hot), min(len(hot), 4), replace=False)
            hx, hy = cells(CX + Q[hot[k], 0] * s[hot[k]], CY - Q[hot[k], 1] * s[hot[k]])
            for x0, y0 in zip(hx, hy):
                for d in range(1, 5):
                    for dx, dy, ch in ((d * 2, 0, "-"), (-d * 2, 0, "-"), (0, d, "|"), (0, -d, "|")):
                        if 0 <= y0 + dy < ROWS and 0 <= x0 + dx < COLS:
                            chars[y0 + dy, x0 + dx] = IDX[ch]; cols[y0 + dy, x0 + dx] = np.array([1.3, 1.25, 1.1]) * (1 - d / 5)
                chars[y0, x0] = IDX["✦"]; cols[y0, x0] = [1.6, 1.55, 1.4]
        self.letters = int((chars > 0).sum())

        im = Image.fromarray((glow(to_pixels(chars, cols), 0.8, 5) * 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        caption(dr, MESSAGE, t, T_MESSAGE, 880, (255, 205, 120), 38, 2)
        hud(dr, t, self.code, [SIGNATURE,
                               f"rings  gold × platinum   {'linked' if t > T_DONE else 'forging'}",
                               f"points {int(vis.sum()):,}   letters {self.letters:,}"])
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
