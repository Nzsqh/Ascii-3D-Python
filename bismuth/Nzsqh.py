"""
bismuth crystal growing, ray traced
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
DURATION, TITLE = 30.0, "bismuth"
LEVELS = 17
FOV = 1.25

def hopper(levels, base=0.07, step=0.042, rise=0.045, wall=0.032, twist=3.5):
    boxes = []
    for k in range(levels):
        a, y, rot = base + k * step, k * rise, math.radians(twist * k)
        if k == 0:
            boxes.append((k, rot, (-a, y, -a), (a, y + rise, a)))
            continue
        for lo, hi in (((-a, y, -a), (a, y + rise, -a + wall)), ((-a, y, a - wall), (a, y + rise, a)),
                       ((-a, y, -a + wall), (-a + wall, y + rise, a - wall)), ((a - wall, y, -a + wall), (a, y + rise, a - wall))):
            boxes.append((k, rot, lo, hi))
    return boxes

def thin_film(phase):
    c = 0.5 + 0.5 * np.cos(2 * np.pi * (phase[..., None] + np.array([0.0, 0.33, 0.67])))
    return 0.12 + 0.95 * c ** 1.5

def studio(r):
    sky = 0.08 + 0.35 * np.clip(r[:, 1], 0, 1) ** 0.7
    box1 = 2.2 * np.exp(-((r - normalize(np.array([-0.5, 0.8, 0.3]))) ** 2).sum(1) / 0.05)
    box2 = 1.2 * np.exp(-((r - normalize(np.array([0.8, 0.3, -0.5]))) ** 2).sum(1) / 0.08)
    return sky + box1 + box2

def camera(t):
    az = 0.5 + 0.21 * t
    el = (32 + (78 - 32) * smooth(8, 12, t) - (78 - 6) * smooth(14, 18, t)
          - (6 + 32) * smooth(20, 23.5, t) + (32 + 30) * smooth(25.5, 28.5, t))
    dist = 3.0 - 0.5 * smooth(8, 12, t) + 0.5 * smooth(14, 18, t) - 0.7 * smooth(25.5, 29.5, t)
    el = math.radians(el)
    target = np.array([0.0, 0.05, 0.0])
    eye = target + dist * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    f = normalize(target - eye)
    right = normalize(np.cross(f, np.array([0, 1.0, 0])))
    up = np.cross(right, f)
    return eye, f, right, up

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(83)
        A, B, LO, HI, LV, T0, ROT, LEN = [], [], [], [], [], [], [], []
        for (pos, scale, tilt, yaw, levels, t0) in (((0.0, -0.38, 0.0), 1.0, (-6, 0), 15, LEVELS, 0.4),
                                                    ((-0.58, -0.50, -0.30), 0.55, (16, -35), 50, 12, 2.6),
                                                    ((0.55, -0.48, -0.22), 0.62, (-14, 30), -25, 12, 3.6)):
            Mc = rot_y(math.radians(yaw)) @ rot_x(math.radians(tilt[0])) @ rot_z(math.radians(tilt[1]))
            for k, rot, lo, hi in hopper(levels):
                R = Mc @ rot_y(rot)
                A.append(R.T / scale); B.append(np.array(pos)); ROT.append(R)
                LO.append(lo); HI.append(hi); LV.append(k / levels)
                T0.append(t0 + 6.0 * k / levels + rng.uniform(0, 0.2))
        self.A, self.B, self.R = np.array(A), np.array(B), np.array(ROT)
        self.lo, self.hi, self.lv, self.t0 = np.array(LO), np.array(HI), np.array(LV), np.array(T0)
        self.tint = rng.uniform(0, 1, len(self.lo))
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.keep = ((yy + 0.5) * CH < 955)
        self.u = ((OX + (xx + 0.5) * CW) - W / 2) / (W / 2) * (W / H) * FOV * 0.5 / 0.5 * 0.5
        self.v = -(((yy + 0.5) * CH) - 480) / (H / 2) * FOV * 0.5
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.code = source_from("def hopper")

    def trace(self, o, d, hi, shadow=False):
        n = len(o)
        best = np.full(n, np.inf); idx = np.full(n, -1)
        for b in range(len(self.lo)):
            if hi[b, 1] <= self.lo[b, 1] + 1e-6: continue
            qo = (o - self.B[b]) @ self.A[b].T
            qd = d @ self.A[b].T
            inv = 1.0 / np.where(np.abs(qd) < 1e-9, 1e-9, qd)
            t1 = (self.lo[b] - qo) * inv
            t2 = (hi[b] - qo) * inv
            tn = np.minimum(t1, t2).max(1)
            tf = np.maximum(t1, t2).min(1)
            h = (tf >= np.maximum(tn, 1e-4)) & (tn < best)
            if shadow:
                best[h] = 0
            else:
                best[h] = tn[h]; idx[h] = b
        return best, idx

    def image(self, t):
        g = np.clip((t - self.t0) / 0.7, 0, 1)
        g = 1 - (1 - g) ** 3
        hi = self.hi.copy()
        hi[:, 1] = self.lo[:, 1] + (self.hi[:, 1] - self.lo[:, 1]) * g
        eye, f, right, up = camera(t)
        m = self.keep
        d = normalize(f[None] + right[None] * self.u[m][:, None] + up[None] * self.v[m][:, None])
        o = np.tile(eye, (len(d), 1))
        T, idx = self.trace(o, d, hi)
        hit = idx >= 0
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        yy, xx = np.nonzero(m)
        # background: dark studio gradient
        bgv = np.clip(0.5 - self.v * 0.4, 0, 1)
        dots = (self.noise > 0.8) & m
        chars[dots] = IDX["."]; cols[dots] = (np.array([0.10, 0.07, 0.16]) * bgv[..., None])[dots]
        if hit.any():
            hi_i = np.flatnonzero(hit)
            b = idx[hi_i]
            P = o[hi_i] + d[hi_i] * T[hi_i, None]
            q = np.einsum("nij,nj->ni", self.A[b], P - self.B[b])
            size = hi[b] - self.lo[b]
            rel = (q - self.lo[b]) / np.maximum(size, 1e-6)
            dist_face = np.minimum(np.abs(q - self.lo[b]), np.abs(hi[b] - q))
            axis = dist_face.argmin(1)
            sgn = np.where(np.abs(q - self.lo[b])[np.arange(len(b)), axis] < np.abs(hi[b] - q)[np.arange(len(b)), axis], -1.0, 1.0)
            nl = np.zeros((len(b), 3)); nl[np.arange(len(b)), axis] = sgn
            n = np.einsum("nij,nj->ni", self.R[b], nl)
            # bevel: darken near the edges of every face
            other = np.ones((len(b), 3), bool); other[np.arange(len(b)), axis] = False
            edge_d = np.where(other, np.minimum(rel, 1 - rel) * size, 9).min(1)
            bevel = np.clip(edge_d / 0.006, 0, 1)
            V = -d[hi_i]
            ndv = np.clip((n * V).sum(1), 0.02, 1)
            L = normalize(np.array([-0.5, 0.85, 0.35]))
            sh, _ = self.trace(P + n * 1e-3, np.tile(L, (len(P), 1)), hi, shadow=True)
            lit = np.where(np.isfinite(sh), 0.25, 1.0)
            diff = np.clip(n @ L, 0, 1) * lit
            refl = 2 * ndv[:, None] * n - V
            env = studio(refl)
            fres = 0.55 + 0.45 * (1 - ndv) ** 3
            thick = 0.35 + 1.4 * self.lv[b] + 0.25 * self.tint[b] + 0.08 * t
            film = thin_film(thick / (0.55 + 0.45 * ndv))
            fresh = np.clip(1 - (t - self.t0[b]) / 1.0, 0, 1)
            film = film * (1 - fresh[:, None]) + np.array([0.85, 0.85, 0.9]) * fresh[:, None]
            ao = 0.55 + 0.45 * np.clip(rel[:, 1] + (axis == 1), 0, 1)
            col = film * (0.10 + 0.75 * diff[:, None] + 0.55 * env[:, None] * fres[:, None]) * ao[:, None]
            col = col + np.clip(env - 1.3, 0, None)[:, None] * lit[:, None] * 0.35
            col = col * (0.25 + 0.75 * bevel[:, None])
            lum = np.clip(col.max(1), 0, 1.5)
            r_, c_ = yy[hi_i], xx[hi_i]
            lvl = np.clip(((lum / 1.25) ** 0.8 * (len(RAMP) - 1) + (self.noise[r_, c_] - 0.5) * 4).astype(int), 5, len(RAMP) - 1)
            lvl[bevel < 0.5] = np.minimum(lvl[bevel < 0.5], 12)
            chars[r_, c_] = RAMP_IDX[lvl]
            cols[r_, c_] = col * 1.15
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.55, 4) * 255).astype(np.uint8))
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
