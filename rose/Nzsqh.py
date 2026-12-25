
"""
a rose for you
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


# --- signed distance toolkit
def smin(a, b, k=0.06):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)

def ellipsoid(p, c, r):
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1) / (k1 + 1e-9)

def limb(p, a, b, ra, rb):
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba + 1e-12), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=-1) - (ra + (rb - ra) * h)

def hash3(p):
    h = np.sin(p[..., 0] * 127.1 + p[..., 1] * 311.7 + p[..., 2] * 74.7) * 43758.5453
    return h - np.floor(h)

def vnoise(p):
    i = np.floor(p); f = p - i; u = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[..., 0] if dx else 1 - u[..., 0]) * (u[..., 1] if dy else 1 - u[..., 1]) * (u[..., 2] if dz else 1 - u[..., 2])
                out = out + w * hash3(i + np.array([dx, dy, dz]))
    return out

def blend(parts, p, k=0.05, labels=False):
    ds = np.stack([f(p) for _, f in parts])
    d = ds[0]
    for x in ds[1:]:
        d = smin(d, x, k)
    return (d, ds.argmin(0)) if labels else d

class View:
    def __init__(self, ppu, cx, cy, yaw, pitch):
        self.ppu, self.cx, self.cy = ppu, cx, cy
        self.R = rot_x(pitch) @ rot_y(yaw)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.X, self.Y = OX + (xx + 0.5) * CW, (yy + 0.5) * CH

    def to_screen(self, P):
        Q = np.atleast_2d(P) @ self.R.T
        return self.cx + Q[:, 0] * self.ppu, self.cy - Q[:, 1] * self.ppu, Q[:, 2]

    def rays(self, box):
        iy, ix = np.nonzero(box & (self.Y < 955))
        u = (self.X[iy, ix] - self.cx) / self.ppu
        v = (self.cy - self.Y[iy, ix]) / self.ppu
        o = np.stack([u, v, np.full(len(u), 4.0)], 1) @ self.R
        d = np.tile(np.array([0, 0, -1.0]) @ self.R, (len(u), 1))
        return iy, ix, o, d

    def box(self, x0, x1, y0, y1):
        u = (self.X - self.cx) / self.ppu
        v = (self.cy - self.Y) / self.ppu
        return (u > x0) & (u < x1) & (v > y0) & (v < y1)

def march(sdf, o, d, steps=70, eps=0.002, tmax=8.0):
    T = np.zeros(len(o)); hit = np.zeros(len(o), bool); alive = np.ones(len(o), bool)
    for _ in range(steps):
        idx = np.flatnonzero(alive)
        if not len(idx): break
        dist = sdf(o[idx] + d[idx] * T[idx, None])
        T[idx] += dist
        h = dist < eps
        hit[idx[h]] = True
        alive[idx[h | (T[idx] > tmax)]] = False
    return hit, T

def normals(sdf, P, e=0.003):
    return normalize(np.stack([sdf(P + np.eye(3)[a] * e) - sdf(P - np.eye(3)[a] * e) for a in range(3)], 1))

def studio_light(n, D, R, sdf, P, key=(-0.45, 0.65, 0.6), fill=(0.8, 0.1, 0.3),
                 KEY=np.array([1.0, 0.86, 0.70]), FILL=np.array([0.35, 0.45, 0.80]), RIM=np.array([0.65, 0.75, 1.0]),
                 rim=0.75, ambient=0.16):
    L1, L2 = normalize(np.array(key)) @ R, normalize(np.array(fill)) @ R
    ndv = np.clip(-(n * D).sum(1), 0, 1)
    ao = np.clip(sdf(P + n * 0.04) / 0.04, 0.25, 1)
    diffuse = KEY * np.clip(n @ L1, 0, 1)[:, None] ** 1.1 + FILL * 0.5 * np.clip(n @ L2, 0, 1)[:, None] + ambient
    return diffuse * ao[:, None], RIM * ((1 - ndv) ** 3 * rim * ao)[:, None]

def surface_letters(chars, cols, iy, ix, col, noise, gain=1.25, gamma=0.7):
    lum = np.clip(col.max(1), 0, 1.4)
    lvl = np.clip((lum ** gamma * (len(RAMP) - 1) + (noise[iy, ix] - 0.5) * 8).astype(int), 6, len(RAMP) - 1)
    chars[iy, ix] = RAMP_IDX[lvl]
    cols[iy, ix] = col * gain

def put(chars, cols, x, y, ch, col):
    c_, r_ = cells(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)))
    ok = (r_ >= 0) & (r_ < ROWS) & (c_ >= 0) & (c_ < COLS)
    chars[r_[ok], c_[ok]] = np.broadcast_to(ch, ok.shape)[ok]
    cols[r_[ok], c_[ok]] = np.broadcast_to(np.asarray(col, float), ok.shape + (3,))[ok]


# --- the scene
DURATION, TITLE = 18.0, "for you"
VIEW_ = dict(ppu=420.0, cx=W / 2, cy=760.0, yaw=0.0, pitch=0.0)
T_REACH, T_BLOOM, T_PETAL = 0.5, 3.0, 11.0

SKIN, NAIL = np.array([1.0, 0.76, 0.62]), np.array([1.0, 0.82, 0.78])
STEM, LEAF = np.array([0.22, 0.55, 0.25]), np.array([0.25, 0.65, 0.30])
RED = np.array([1.0, 0.10, 0.16])

def rose_surface():
    x, th = np.meshgrid(np.linspace(0, 1, 60), np.linspace(-2 * np.pi, 15 * np.pi, 2400))
    phi = (np.pi / 2) * np.exp(-th / (8 * np.pi))
    Xs = 1 - 0.5 * ((5 / 4) * (1 - np.mod(3.6 * th, 2 * np.pi) / np.pi) ** 2 - 1 / 4) ** 2
    y = 1.95653 * x ** 2 * (1.27689 * x - 1) ** 2 * np.sin(phi)
    r = Xs * (x * np.sin(phi) + y * np.cos(phi))
    h = Xs * (x * np.cos(phi) - y * np.sin(phi))
    P = np.stack([r * np.sin(th), h, r * np.cos(th)], -1)
    N = normalize(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
    return P.reshape(-1, 3), N.reshape(-1, 3), th.ravel(), x.ravel()

def hand_parts(o):
    P = []
    P.append(("palm", lambda p: ellipsoid(p, o + [0.0, -0.10, -0.02], np.array([0.11, 0.13, 0.06]))))
    P.append(("wrist", lambda p: limb(p, o + [0.0, -0.18, -0.03], o + [0.02, -0.60, -0.05], 0.075, 0.085)))
    for i, y in enumerate((-0.005, -0.06, -0.11, -0.16)):
        r = 0.032 - 0.003 * i
        a, b, c = o + [-0.09, y, 0.0], o + [-0.02, y + 0.005, 0.07], o + [0.045, y - 0.01, 0.05]
        P.append(("finger", lambda p, a=a, b=b, r=r: limb(p, a, b, r, r * 0.95)))
        P.append(("finger", lambda p, b=b, c=c, r=r: limb(p, b, c, r * 0.95, r * 0.85)))
    P.append(("thumb", lambda p: limb(p, o + [0.09, -0.12, -0.01], o + [0.05, 0.02, 0.05], 0.036, 0.03)))
    return P

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(5)
        self.v = View(**VIEW_)
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.RP, self.RN, self.Rth, self.Rx = rose_surface()
        self.seed = rng.integers(0, 10_000, len(self.RP))
        self.bokeh = rng.uniform(0, 1, (40, 4))
        self.petal = rng.uniform(0, 1, 3)
        self.code = source_from("def rose_surface")

    def image(self, t):
        v = self.v
        X, Y = v.X, v.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        fade = smooth(0, 1.2, t)
        # soft warm background with blurred lights
        chars[:] = np.where(self.noise > 0.7, IDX["."], 0)
        cols[:] = np.array([0.10, 0.04, 0.06]) * (1.4 - Y[..., None] / 1200)
        for bx, by, br, bh in self.bokeh:
            cx_, cy_ = bx * W + 15 * math.sin(0.3 * t + bh * 9), by * 900
            d = np.hypot(X - cx_, Y - cy_)
            r = 25 + 40 * br
            m = d < r
            chars[m] = np.where(d[m] > r - 6, IDX["o"], IDX[":"])
            cols[m] = (np.array([1.0, 0.6, 0.3]) if bh > 0.4 else np.array([1.0, 0.35, 0.5])) * 0.18 * (1 - 0.5 * d[m, None] / r)

        # the hand comes up from below and offers the rose
        reach = smooth(T_REACH, T_REACH + 2.5, t)
        sway = np.array([0.02 * math.sin(0.8 * t), 0.012 * math.sin(1.1 * t), 0])
        o = np.array([0.0, -1.10 + 0.78 * reach, 0.0]) + sway
        top = o + np.array([0.0, 0.50, 0.03])
        # stem and two leaves (SDF), then the hand
        parts = hand_parts(o)
        parts.append(("stem", lambda p: limb(p, o + [0.0, -0.22, 0.0], top, 0.016, 0.014)))
        for (y, s) in ((0.20, 1), (0.32, -1)):
            base = o + [0.0, y, 0.0]
            parts.append(("leaf", lambda p, b=base, s=s: ellipsoid(p, b + [0.09 * s, 0.03, 0.01], np.array([0.09, 0.022, 0.035]))))
        sdf = lambda p: blend(parts, p, 0.02)
        iy, ix, ro, rd = v.rays(v.box(-0.45, 0.45, -1.5, 1.4))
        hit, T = march(sdf, ro, rd)
        iy, ix, P, D = iy[hit], ix[hit], (ro + rd * T[:, None])[hit], rd[hit]
        zbuf = np.full((ROWS, COLS), -9.0)
        if len(P):
            n = normals(sdf, P)
            _, lab = blend(parts, P, 0.02, labels=True)
            kind = np.array([parts[i][0] for i in lab])
            alb = np.tile(SKIN, (len(P), 1))
            alb[np.isin(kind, ["stem"])] = STEM
            alb[np.isin(kind, ["leaf"])] = LEAF * (0.8 + 0.4 * (np.sin(P[np.isin(kind, ["leaf"]), 0] * 200) > 0)[:, None])
            sss = np.isin(kind, ["palm", "finger", "thumb", "wrist"])
            alb = alb * (0.9 + 0.2 * vnoise(P * 90)[:, None])
            diff, rim = studio_light(n, D, v.R, sdf, P, key=(-0.4, 0.5, 0.75), fill=(0.7, 0.0, 0.4),
                                     KEY=np.array([1.0, 0.85, 0.75]), FILL=np.array([0.7, 0.35, 0.40]), RIM=np.array([1.0, 0.55, 0.5]), rim=0.9, ambient=0.18)
            col = alb * diff + rim * (0.6 + 0.4 * sss[:, None])
            col[sss] += np.array([0.25, 0.04, 0.02]) * 0.6                    # light through the skin
            surface_letters(chars, cols, iy, ix, col, self.noise, gain=1.2)
            zbuf[iy, ix] = (P @ v.R.T)[:, 2]

        # the rose head: petals unfold from the centre
        bloom = smooth(T_BLOOM, T_BLOOM + 5.0, t)
        vis = self.Rth >= 15 * np.pi - (0.25 + 0.75 * bloom) * 15.6 * np.pi
        size = 0.20 + 0.06 * bloom
        M = rot_x(math.radians(42)) @ rot_y(0.25 * t)
        Pr = (self.RP[vis] @ M.T) * size + top + [0, 0.05, 0]
        Nr = self.RN[vis] @ M.T
        L = normalize(np.array([-0.4, 0.7, 0.6]))
        rim_ = self.Rx[vis]
        lum = (0.15 + 0.75 * np.abs(Nr @ L) ** 1.4) * (0.35 + 0.65 * rim_ ** 2) + 0.55 * rim_ ** 8
        sx, sy, sz = v.to_screen(Pr)
        cx_, cy_ = cells(sx, sy)
        ok = (cx_ >= 0) & (cx_ < COLS) & (cy_ >= 0) & (cy_ < ROWS)
        key = cy_[ok] * COLS + cx_[ok]
        order = np.lexsort((-sz[ok], key))
        _, first = np.unique(key[order], return_index=True)
        sel = np.flatnonzero(ok)[order[first]]
        front = sz[sel] > zbuf[cy_[sel], cx_[sel]]
        sel = sel[front]
        lvl = np.clip((lum[sel] ** 0.7 * (len(RAMP) - 1)).astype(int), 6, len(RAMP) - 1)
        chars[cy_[sel], cx_[sel]] = RAMP_IDX[lvl]
        cols[cy_[sel], cx_[sel]] = (RED * lum[sel, None] + np.array([0.6, 0.25, 0.3]) * np.clip(lum[sel] - 0.8, 0, 1)[:, None]) * 1.3

        # one petal comes loose and drifts down
        a = t - T_PETAL
        if a > 0:
            pp = top + [0.12, 0.08, 0.05] + np.array([0.12 * math.sin(1.3 * a) + 0.05 * a, -0.16 * a, 0.03 * math.sin(2 * a)])
            sx, sy, _ = v.to_screen(pp)
            spin = abs(math.cos(2.2 * a))
            for dx in range(-3, 4):
                for dy in range(-2, 3):
                    if (dx / 3.2) ** 2 + (dy / (0.6 + 1.6 * spin)) ** 2 <= 1:
                        put(chars, cols, sx + dx * CW, sy + dy * CH, IDX["@" if abs(dx) < 2 else "%"], RED * (1.1 - 0.15 * abs(dx)))
        cols *= fade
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
