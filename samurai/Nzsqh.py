"""
samurai planting his katana under a cherry tree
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
DURATION, TITLE = 22.0, "samurai"
T_RAISE, T_HIT, T_VORTEX, T_CALM = 5.0, 7.2, 8.0, 17.0
GROUND = 870.0

INDIGO, HAKAMA, SKIN = np.array([0.16, 0.18, 0.36]), np.array([0.13, 0.12, 0.16]), np.array([0.80, 0.62, 0.50])
HAIR, BAND = np.array([0.05, 0.05, 0.07]), np.array([0.95, 0.12, 0.15])
STEEL, HILT, GOLD = np.array([0.85, 0.90, 1.00]), np.array([0.25, 0.10, 0.10]), np.array([0.95, 0.75, 0.30])
MOONC, PETAL, BARK = np.array([1.0, 0.94, 0.86]), np.array([1.0, 0.66, 0.80]), np.array([0.22, 0.14, 0.12])

STAND = dict(pelvis=(0, 0.95, 0), chest=(0, 1.30, 0), neck=(0.0, 1.48, 0), head=(0.02, 1.61, 0),
             sh=(0, 1.42), el=(0.12, 1.14), hand=(0.30, 1.20, 0),
             hip=(0, 0.92), knee=(0.03, 0.50), foot=(0, 0.06), hip2=(0, 0.92), knee2=(-0.02, 0.50), foot2=(0, 0.06))
RAISE = dict(STAND, el=(0.04, 1.72), hand=(0.12, 2.02, 0), chest=(-0.02, 1.31, 0), head=(0.0, 1.62, 0))
KNEEL = dict(pelvis=(-0.10, 0.56, 0), chest=(0.06, 0.90, 0), neck=(0.13, 1.05, 0), head=(0.20, 1.12, 0),
             sh=(0.08, 0.99), el=(0.28, 0.80), hand=(0.46, 0.80, 0),
             hip=(-0.08, 0.55), knee=(0.30, 0.54), foot=(0.30, 0.06), hip2=(-0.10, 0.55), knee2=(0.04, 0.07), foot2=(-0.42, 0.07))

def pose(t):
    r = smooth(T_RAISE, T_RAISE + 1.6, t)
    k = smooth(T_HIT - 0.35, T_HIT, t)
    out = {}
    for n in STAND:
        a, b, c = np.array(STAND[n], float), np.array(RAISE[n], float), np.array(KNEEL[n], float)
        out[n] = (a * (1 - r) + b * r) * (1 - k) + c * k
    breathe = 0.008 * math.sin(1.3 * t)
    out["chest"] = out["chest"] + [0, breathe, 0][:len(out["chest"])]
    return out

def samurai(t, x0):
    p = pose(t)
    X = np.array([x0, 0, 0])
    v3 = lambda q, z=0.0: np.array([q[0], q[1], z]) + X if len(q) == 2 else np.asarray(q, float) + X
    P = []
    pel, ch, nk, hd = v3(p["pelvis"]), v3(p["chest"]), v3(p["neck"]), v3(p["head"])
    P.append(("kimono", lambda q: limb(q, pel, ch, 0.17, 0.21)))
    P.append(("kimono", lambda q: ellipsoid(q, ch + [0, 0.03, 0], np.array([0.16, 0.13, 0.24]))))
    P.append(("skin", lambda q: limb(q, ch, nk, 0.07, 0.06)))
    P.append(("skin", lambda q: ellipsoid(q, hd, np.array([0.10, 0.12, 0.095]))))
    P.append(("hair", lambda q: ellipsoid(q, hd + [-0.025, 0.035, 0], np.array([0.095, 0.10, 0.10]))))
    P.append(("hair", lambda q: limb(q, hd + [-0.04, 0.11, 0], hd + [-0.13, 0.14, 0], 0.025, 0.02)))     # topknot
    P.append(("band", lambda q: limb(q, hd + [-0.10, 0.06, 0], hd + [0.08, 0.06, 0], 0.012, 0.012)))
    wind = math.sin(2.1 * t) * 0.05 + 0.08 + 0.12 * math.exp(-max(0.0, t - T_HIT) * 1.5) * (t > T_HIT)
    for z in (0.02, -0.02):                                                          # the headband ribbons
        a = hd + [-0.11, 0.05, z]
        b = a + [-0.16 - wind, -0.06 + 0.04 * math.sin(3.3 * t + z * 50), z * 3]
        c = b + [-0.14 - wind, -0.03 + 0.05 * math.sin(3.9 * t + 1 + z * 50), z * 4]
        P.append(("band", lambda q, a=a, b=b: limb(q, a, b, 0.012, 0.01)))
        P.append(("band", lambda q, b=b, c=c: limb(q, b, c, 0.01, 0.006)))
    hand = v3(p["hand"])
    for z in (0.20, -0.20):
        sh, el = v3(p["sh"], z), v3(p["el"], z * 1.05)
        P.append(("kimono", lambda q, a=sh, b=el: limb(q, a, b, 0.09, 0.12)))           # wide sleeves
        P.append(("kimono", lambda q, a=el, b=hand + [0, 0, z * 0.12]: limb(q, a, b, 0.10, 0.05)))
        P.append(("skin", lambda q, c=hand + [0, 0, z * 0.12]: ellipsoid(q, c, np.array([0.05, 0.05, 0.04]))))
    for (h, k, f, z) in (("hip", "knee", "foot", 0.11), ("hip2", "knee2", "foot2", -0.11)):
        hp_, kn, ft = v3(p[h], z), v3(p[k], z * 1.1), v3(p[f], z * 1.15)
        P.append(("hakama", lambda q, a=hp_, b=kn: limb(q, a, b, 0.15, 0.16)))
        P.append(("hakama", lambda q, a=kn, b=ft: limb(q, a, b, 0.16, 0.19)))
        P.append(("skin", lambda q, c=ft + [0.06, -0.02, 0]: ellipsoid(q, c, np.array([0.11, 0.04, 0.05]))))
    P.append(("kimono", lambda q: ellipsoid(q, pel + [0, -0.02, 0], np.array([0.2, 0.08, 0.24]))))      # obi
    # the katana, held point down
    down = np.array([0, -1.0, 0])
    P.append(("hilt", lambda q: limb(q, hand + [0, 0.28, 0], hand - [0, 0.05, 0], 0.018, 0.018)))
    P.append(("guard", lambda q: ellipsoid(q, hand - [0, 0.07, 0], np.array([0.05, 0.01, 0.05]))))
    tip = hand + down * 0.95
    P.append(("blade", lambda q: limb(q, hand - [0, 0.08, 0], tip + [0.015, 0, 0], 0.011, 0.002)))
    return P, hand, tip

def branch(x, y, ang, length, depth, rng, out):
    x1, y1 = x + length * math.sin(ang), y - length * math.cos(ang)
    out.append((x, y, x1, y1, max(1.0, 18 * 0.66 ** depth), depth))
    if depth == 7: return
    for s in (-1, 1):
        branch(x1, y1, ang + s * rng.uniform(0.25, 0.6) - 0.18, length * rng.uniform(0.68, 0.8), depth + 1, rng, out)

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(1600)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.X, self.Y = OX + (xx + 0.5) * CW, (yy + 0.5) * CH
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        segs = []
        branch(640, GROUND, -0.35, 170, 0, rng, segs)
        self.segs = segs
        tips = [(s[2], s[3]) for s in segs if s[5] >= 5]
        bl = []
        for (x, y) in tips:
            for _ in range(10):
                bl.append((x + rng.normal(0, 16), y + rng.normal(0, 11)))
        self.bl = np.array(bl)
        self.bl_col = rng.uniform(0.75, 1.15, len(bl))
        self.fall = rng.uniform(0, 1, (420, 4))
        n = 700
        self.burst = dict(a=rng.uniform(0, 2 * np.pi, n), r=rng.uniform(0.3, 1.0, n), h=rng.uniform(0, 1, n),
                          spin=rng.uniform(0.6, 1.4, n), d=rng.uniform(0, 0.25, n))
        self.cracks = [(rng.uniform(0, 2 * np.pi), rng.uniform(0.6, 1.0), rng.integers(0, 10**6)) for _ in range(9)]
        self.code = source_from("def pose")

    def image(self, t):
        X, Y = self.X, self.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        fade = smooth(0, 1.5, t)
        hit = t - T_HIT
        flash = math.exp(-max(0.0, hit) * 2.5) * (hit > 0)
        shake = 6 * math.exp(-max(0.0, hit) * 6) * math.sin(70 * t) * (hit > 0)

        # ---- night sky and a huge moon
        g = np.clip(Y / GROUND, 0, 1)[..., None]
        sky = np.array([0.02, 0.02, 0.07]) * (1 - g) + np.array([0.12, 0.06, 0.16]) * g
        chars[:] = np.where(self.noise > 0.84, IDX["."], 0)
        cols[:] = sky * 1.3
        mx, my, mr = 330.0 + shake, 430.0, 270.0
        dm = np.hypot(X - mx, Y - my)
        moon = dm < mr
        cr = vnoise(np.stack([X / 45, Y / 45, np.zeros_like(X)], -1)) * 0.6 + vnoise(np.stack([X / 15, Y / 15, np.ones_like(X)], -1)) * 0.4
        ml = (0.62 + 0.35 * cr) * (1 - 0.25 * (dm / mr) ** 4) * (1 + 0.35 * flash)
        chars[moon] = RAMP_IDX[np.clip((ml[moon] * 0.7 * (len(RAMP) - 1)).astype(int), 2, len(RAMP) - 1)]
        cols[moon] = MOONC * ml[moon, None] * 0.8
        halo_ = (dm >= mr) * np.exp(-(dm - mr) / (80 + 60 * flash))
        cols += MOONC * (0.22 + 0.4 * flash) * halo_[..., None]
        stars = (self.noise > 0.988) & ~moon & (Y < 700)
        chars[stars] = IDX["·"]; cols[stars] = 0.3 + 0.3 * np.sin(2 * t + self.noise[stars, None] * 90)

        # ---- ground
        ground = Y >= GROUND
        gl = np.exp(-(Y - GROUND) / 70)
        chars[ground] = np.where(self.noise[ground] > 0.55, IDX[","], IDX["."])
        cols[ground] = np.array([0.10, 0.10, 0.16]) * (0.4 + 0.8 * gl[ground, None])

        # ---- the samurai (ray marched, lit by the moon from behind)
        x0 = -0.05
        parts, hand, tip = samurai(t, x0)
        ppu = 260 + 30 * smooth(0, 7, t) + 20 * smooth(9, 21, t)
        v = View(ppu, 300 + shake, GROUND, math.radians(-38 + 14 * smooth(0, 21, t)), math.radians(4))
        sdf = lambda q: np.maximum(blend(parts, q, 0.03), -q[:, 1])
        iy, ix, o, d = v.rays(v.box(-0.9, 1.0, 0.0, 2.35))
        hitm, T = march(sdf, o, d, steps=80)
        iy, ix, P, D = iy[hitm], ix[hitm], (o + d * T[:, None])[hitm], d[hitm]
        if len(P):
            n = normals(sdf, P)
            _, lab = blend(parts, P, 0.03, labels=True)
            kind = np.array([parts[i][0] for i in lab])
            alb = np.tile(INDIGO, (len(P), 1))
            for k_, c_ in (("hakama", HAKAMA), ("skin", SKIN), ("hair", HAIR), ("band", BAND), ("hilt", HILT), ("guard", GOLD), ("blade", STEEL)):
                alb[kind == k_] = c_
            weave = np.sin(P[:, 1] * 160) * np.sin(P[:, 0] * 160 + P[:, 2] * 120)
            alb[kind == "kimono"] *= (0.85 + 0.15 * weave[kind == "kimono"])[:, None]
            folds = 0.75 + 0.25 * np.sin((P[:, 0] + P[:, 2]) * 60 + P[:, 1] * 8)
            alb[kind == "hakama"] *= folds[kind == "hakama"][:, None]
            moon_dir = normalize(np.array([-0.2, 0.35, -1.0])) @ v.R      # behind the samurai
            ndv = np.clip(-(n * D).sum(1), 0, 1)
            rim = (1 - ndv) ** 2.2 * np.clip(n @ moon_dir + 0.4, 0, 1)
            fill = np.clip(n @ (normalize(np.array([0.6, 0.4, 0.7])) @ v.R), 0, 1)
            col = alb * (0.07 + 0.35 * fill[:, None]) + MOONC * rim[:, None] * (1.4 + 0.8 * flash)
            steel = kind == "blade"
            refl = 2 * ndv[steel, None] * n[steel] - (-D[steel])
            col[steel] = STEEL[None] * (0.25 + 1.6 * np.clip(refl @ moon_dir, 0, 1) ** 8)[:, None] + flash * 0.8
            col[kind == "band"] += BAND * 0.25
            surface_letters(chars, cols, iy, ix, col, self.noise, gain=1.3, gamma=0.75)
        hx, hy, _ = v.to_screen(tip * [1, 0, 1])
        impact = np.array([hx[0], max(hy[0], GROUND + 4)])

        # ---- the impact: cracks of light, a shockwave, the ground jumps
        if hit > 0:
            for ang, ln, seed in self.cracks:
                L = 330 * ln * smooth(0, 0.35, hit)
                rr = np.random.default_rng(seed)
                pts = [impact.copy()]
                for k in range(14):
                    a = ang + rr.normal(0, 0.35)
                    pts.append(pts[-1] + np.array([math.cos(a), 0.18 * math.sin(a)]) * L / 14)
                pts = np.array(pts)
                for (p0, p1) in zip(pts[:-1], pts[1:]):
                    s = np.linspace(0, 1, 6)[:, None]
                    q = p0 + (p1 - p0) * s
                    gl_ = (0.6 * math.exp(-hit * 0.9) + 0.25) * smooth(0, 0.2, hit)
                    put(chars, cols, q[:, 0], np.maximum(q[:, 1], GROUND + 2), IDX["~"], np.array([1.0, 0.55, 0.75]) * gl_ * 1.6)
            rad = 520 * (1 - math.exp(-hit * 1.8))
            th = np.linspace(0, 2 * np.pi, 360)
            ring_a = math.exp(-hit * 1.4)
            put(chars, cols, impact[0] + rad * np.cos(th), impact[1] + 0.16 * rad * np.sin(th), IDX["~"], MOONC * ring_a * 1.2)

        # ---- the cherry tree (it shakes at the impact)
        sway = 0.004 * math.sin(0.9 * t) + 0.02 * math.exp(-max(0.0, hit) * 2.0) * math.sin(25 * t) * (hit > 0)
        for (x, y, x1, y1, w, dpt) in self.segs:
            k = (GROUND - y1) / 600
            dx1 = sway * (GROUND - y1) * dpt / 7
            dx0 = sway * (GROUND - y) * dpt / 7
            s = np.linspace(0, 1, max(4, int(math.hypot(x1 - x, y1 - y) / 3)))
            for o_ in np.arange(-w / 2, w / 2 + 0.1, 3.5):
                xs = x + dx0 + (x1 + dx1 - x - dx0) * s + o_
                ys = y + (y1 - y) * s
                put(chars, cols, xs, ys, IDX["|" if abs(x1 - x) < abs(y1 - y) * 0.5 else "/" if x1 > x else "\\"], BARK * (0.5 + 0.3 * (o_ < 0)) + MOONC * 0.1 * (o_ < 0))
        lost = smooth(T_HIT, T_HIT + 1.5, t) * 0.35
        keep = self.bl_col > 0.75 + lost
        bx = self.bl[keep, 0] + sway * (GROUND - self.bl[keep, 1]) * 1.0
        put(chars, cols, bx, self.bl[keep, 1], np.where(self.noise.ravel()[:keep.sum()] > 0.5, IDX["@"], IDX["%"]),
            PETAL[None] * self.bl_col[keep, None] * 0.9)

        # ---- petals drifting in the wind
        f = self.fall
        u = (f[:, 1] + t * (0.05 + 0.05 * f[:, 3])) % 1
        px = (f[:, 0] * 900 - 120 + 60 * np.sin(2 * t * f[:, 3] + f[:, 2] * 9) - u * 250) % 760 - 20
        py = 80 + u * (GROUND - 60)
        put(chars, cols, px, py, np.where(f[:, 3] > 0.5, IDX["'"], IDX["*"]), PETAL[None] * (0.5 + 0.5 * f[:, 3:4]))

        # ---- the petal vortex around the samurai after the strike
        if hit > 0:
            b = self.burst
            a = np.clip(hit - b["d"], 0, None)
            out_ = 1 - np.exp(-a * 2.4)
            calm = smooth(T_CALM, DURATION, t)
            radius = 40 + 260 * b["r"] * out_ * (1 - 0.35 * calm)
            ang = b["a"] + a * 1.3 * b["spin"] * (1 - 0.5 * calm)
            height = (b["h"] * 480 * (1 - np.exp(-a * 0.7))) * (1 - 0.6 * calm)
            vx = impact[0] - 60 + radius * np.cos(ang)
            vy = impact[1] - 10 - height + 0.25 * radius * np.sin(ang)
            front = np.sin(ang) > 0
            alive = a > 0
            br = (0.6 + 0.6 * b["r"]) * (1 + 1.2 * np.exp(-a * 3))
            ch = np.where(front, IDX["@"], IDX["'"])
            put(chars, cols, vx[alive], vy[alive], ch[alive], (PETAL[None] * br[:, None])[alive] * np.where(front[alive], 1.0, 0.55)[:, None])
        cols *= fade
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.75 + 0.6 * flash, 6) * 255).astype(np.uint8))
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
