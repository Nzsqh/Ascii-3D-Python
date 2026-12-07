"""
a cat sitting, a butterfly lands on its nose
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
DURATION, TITLE = 21.0, "cat"
PPU, CX0, GROUND_Y = 430.0, W / 2, 845.0
YAW, PITCH = math.radians(-24), math.radians(7)
T_STOP, T_SIT, T_FLY, T_LAND, T_BLINK, T_LEAVE = 6.0, 6.3, 5.0, 12.4, 15.0, 15.7

FUR, STRIPE, CREAM = np.array([0.98, 0.56, 0.22]), np.array([0.40, 0.17, 0.06]), np.array([1.0, 0.90, 0.76])
PINK, IRIS = np.array([1.0, 0.55, 0.60]), np.array([0.70, 1.00, 0.30])
KEY, FILL, MOON = np.array([1.0, 0.86, 0.70]), np.array([0.35, 0.45, 0.80]), np.array([0.65, 0.75, 1.0])
WING_IN, WING_OUT = np.array([0.30, 0.85, 1.00]), np.array([0.40, 0.22, 1.00])
GRASS = np.array([0.20, 0.55, 0.30])

STAND = dict(hip=(-0.30, 0.56), mid=(0.0, 0.60), chest=(0.27, 0.56), neck=(0.36, 0.66), head=(0.52, 0.84),
             shoulder=(0.26, 0.47), elbow=(0.24, 0.25), fpaw=(0.27, 0.025),
             thigh=(-0.30, 0.50), knee=(-0.19, 0.30), hock=(-0.36, 0.12), bpaw=(-0.31, 0.025),
             t0=(-0.46, 0.60), t1=(-0.62, 0.68), t2=(-0.71, 0.82), t3=(-0.72, 0.97), t4=(-0.65, 1.06))
SIT = dict(hip=(-0.20, 0.21), mid=(-0.04, 0.38), chest=(0.11, 0.50), neck=(0.17, 0.66), head=(0.27, 0.86),
           shoulder=(0.13, 0.42), elbow=(0.17, 0.22), fpaw=(0.22, 0.025),
           thigh=(-0.17, 0.22), knee=(0.01, 0.17), hock=(-0.15, 0.05), bpaw=(0.05, 0.025),
           t0=(-0.38, 0.10), t1=(-0.44, 0.03), t2=(-0.30, 0.025), t3=(-0.06, 0.025), t4=(0.16, 0.025))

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
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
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

def rot_about(p, pivot, a):
    c, s = math.cos(a), math.sin(a)
    d = p - pivot
    return pivot + np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])

class Cat:
    def __init__(self, t):
        self.t = t
        walk = 1 - smooth(T_STOP - 0.8, T_STOP, t)
        sit = smooth(T_SIT, T_SIT + 1.6, t)
        self.x = -1.75 + 1.6 * smooth(0, T_STOP, t)
        phase = self.x * 9.0
        k = {n: np.array(STAND[n]) * (1 - sit) + np.array(SIT[n]) * sit for n in STAND}
        bob = 0.012 * math.sin(2 * phase) * walk
        for n in ("hip", "mid", "chest", "neck", "head", "shoulder", "thigh"):
            k[n] = k[n] + [0, bob]
        self.legs = []
        for side, off in ((1, 0.0), (-1, math.pi)):
            for front, extra in ((True, 0.0), (False, math.pi * 0.5)):
                a = phase + off + extra
                sw, lift = 0.11 * math.sin(a) * walk, 0.05 * max(0.0, math.cos(a)) * walk
                z = 0.085 * side
                if front:
                    pts = [k["shoulder"], k["elbow"] + [sw * 0.5, lift * 0.6], k["fpaw"] + [sw, lift]]
                else:
                    pts = [k["thigh"], k["knee"] + [sw * 0.4, lift * 0.4], k["hock"] + [sw * 0.8, lift * 0.8], k["bpaw"] + [sw, lift]]
                self.legs.append(([np.array([q[0], q[1], z]) for q in pts], front))
        self.look = 0.30 * smooth(T_FLY + 3.0, T_FLY + 5.5, t) * (1 - smooth(T_LAND - 0.8, T_LAND, t)) \
            + 0.55 * smooth(T_LEAVE + 0.3, T_LEAVE + 2.5, t)
        self.neck3 = np.array([*k["neck"], 0.0])
        self.k = k
        sway = math.sin(1.6 * t) * (0.06 + 0.05 * walk) * (1 - 0.6 * sit) + 0.04 * math.sin(2.7 * t) * sit
        self.tail = [np.array([k[n][0] + sway * i * 0.35 * (1 - sit), k[n][1], (0.13 if (i > 2 and sit > 0.5) else 0.0) * sit + 0.03 * math.sin(2.7 * t + i) * sit])
                     for i, n in enumerate(("t0", "t1", "t2", "t3", "t4"))]
        self.walk, self.sit = walk, sit

    def hp(self, local):
        h = np.array([*self.k["head"], 0.0])
        return rot_about(h + np.asarray(local, float), self.neck3, self.look) + [self.x, 0, 0]

    def parts(self):
        X = np.array([self.x, 0, 0])
        k = {n: np.array([*v, 0.0]) + X for n, v in self.k.items()}
        P = []
        P.append(("body", lambda p: limb(p, k["hip"], k["mid"], 0.19 + 0.03 * self.sit, 0.155)))
        P.append(("body", lambda p: limb(p, k["mid"], k["chest"], 0.155, 0.165)))
        P.append(("body", lambda p: ellipsoid(p, k["chest"] + [0.02, -0.03, 0], np.array([0.15, 0.17, 0.14]))))
        P.append(("body", lambda p: limb(p, k["chest"], k["neck"], 0.12, 0.085)))
        h, nk = self.hp([0, 0, 0]), self.neck3 + X
        P.append(("body", lambda p: limb(p, nk, h, 0.085, 0.09)))
        P.append(("head", lambda p: ellipsoid(p, h, np.array([0.135, 0.12, 0.13]))))
        for z in (0.06, -0.06):
            cheek = self.hp([0.05, -0.045, z])
            P.append(("head", lambda p, c=cheek: ellipsoid(p, c, np.array([0.07, 0.06, 0.06]))))
        mz = self.hp([0.115, -0.045, 0])
        P.append(("muzzle", lambda p: ellipsoid(p, mz, np.array([0.065, 0.05, 0.07]))))
        twitch = 0.012 * max(0.0, math.sin(9 * self.t)) * (T_LAND < self.t < T_BLINK)
        for z in (0.075, -0.075):
            base, tip = self.hp([-0.025, 0.085, z]), self.hp([-0.035 - twitch, 0.215, z * 1.35])
            P.append(("ear", lambda p, a=base, b=tip: limb(p, a, b, 0.05, 0.006)))
        for pts, front in self.legs:
            pts = [q + X for q in pts]
            radii = [0.06, 0.042, 0.04] if front else [0.11, 0.06, 0.04, 0.04]
            for a, b, ra, rb in zip(pts[:-1], pts[1:], radii[:-1], radii[1:]):
                P.append(("leg", lambda p, a=a, b=b, ra=ra, rb=rb: limb(p, a, b, ra, rb)))
            paw = pts[-1] + [0.025, 0.0, 0]
            P.append(("paw", lambda p, c=paw: ellipsoid(p, c, np.array([0.055, 0.03, 0.04]))))
        tl = [q + X for q in self.tail]
        for i, (a, b) in enumerate(zip(tl[:-1], tl[1:])):
            P.append(("tail", lambda p, a=a, b=b, i=i: limb(p, a, b, 0.048 - 0.004 * i, 0.044 - 0.004 * i)))
        return P

    def sdf(self, p, parts, labels=False):
        ds = np.stack([f(p) for _, f in parts])
        d = ds[0]
        for x in ds[1:]:
            d = smin(d, x, 0.05)
        return (d, ds.argmin(0)) if labels else d

def camera_matrix():
    return rot_x(PITCH) @ rot_y(YAW)

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(9)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.X, self.Y = OX + (xx + 0.5) * CW, (yy + 0.5) * CH
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.blades = rng.uniform(0, 1, (240, 3))
        self.flies = rng.uniform(0, 1, (22, 3))
        self.R = camera_matrix()
        self.code = source_from("def smin")

    def to_screen(self, P):
        Q = np.atleast_2d(P) @ self.R.T
        return CX0 + Q[:, 0] * PPU, GROUND_Y - Q[:, 1] * PPU, Q[:, 2]

    def march(self, cat, parts):
        cx = cat.x
        u = (self.X - CX0) / PPU
        v = (GROUND_Y - self.Y) / PPU
        box = (u > cx - 0.95) & (u < cx + 0.85) & (v > -0.05) & (v < 1.25) & (self.Y < 955)
        iy, ix = np.nonzero(box)
        cam = np.stack([u[iy, ix], v[iy, ix], np.full(len(iy), 3.0)], 1)
        o = cam @ self.R
        d = np.tile(np.array([0, 0, -1.0]) @ self.R, (len(o), 1))
        T = np.zeros(len(o)); hit = np.zeros(len(o), bool); alive = np.ones(len(o), bool)
        for _ in range(70):
            idx = np.flatnonzero(alive)
            if not len(idx): break
            dist = cat.sdf(o[idx] + d[idx] * T[idx, None], parts)
            T[idx] += dist
            h = dist < 0.002
            hit[idx[h]] = True
            alive[idx[h | (T[idx] > 6)]] = False
        return iy[hit], ix[hit], o[hit] + d[hit] * T[hit, None], d[hit]

    def shade(self, cat, parts, P, D, bpos3):
        e = 0.003
        n = np.stack([cat.sdf(P + np.eye(3)[a] * e, parts) - cat.sdf(P - np.eye(3)[a] * e, parts) for a in range(3)], 1)
        n = normalize(n)
        _, lab = cat.sdf(P, parts, labels=True)
        kind = np.array([parts[i][0] for i in lab])
        rel = P - [cat.x, 0, 0]
        # fur: tabby stripes on the back, cream belly and chest, fine fur noise
        fur_n = vnoise(P * np.array([70, 30, 70])) * 0.6 + vnoise(P * 160) * 0.4
        warp = 0.06 * vnoise(P * 8)
        stripes = np.sin((rel[:, 0] + warp) * 34 + 0.6 * np.sin(rel[:, 1] * 9)) > 0.25
        stripes |= (kind == "head") & (np.sin((rel[:, 1] + warp) * 70) > 0.4) & (n[:, 1] > 0.3)
        stripes |= (kind == "tail") & (np.sin(np.linalg.norm(rel[:, :2] - cat.tail[0][:2], axis=1) * 40) > 0.2)
        stripes |= (kind == "leg") & (np.sin(rel[:, 1] * 45) > 0.55) & (rel[:, 1] > 0.12)
        belly = (n[:, 1] < -0.25) & np.isin(kind, ["body"]) | (kind == "muzzle") | (kind == "paw")
        chest = (kind == "body") & (rel[:, 0] > cat.k["chest"][0] - 0.02) & (rel[:, 1] < cat.k["chest"][1] + 0.05) & (n[:, 0] > 0.3)
        alb = np.where(stripes[:, None], STRIPE, FUR)
        alb = np.where((belly | chest)[:, None], CREAM, alb)
        ear_in = (kind == "ear") & (n @ normalize(np.array([1.0, 0.1, 0.0])) > 0.3)
        alb = np.where(ear_in[:, None], PINK * 0.8, alb)
        alb = alb * (0.82 + 0.36 * fur_n[:, None])
        # light: warm key from the left, cool fill from the right, moon rim from behind
        L1 = normalize(np.array([-0.5, 0.75, 0.45]))
        L2 = normalize(np.array([0.8, 0.2, -0.3]))
        ndv = np.clip(-(n * D).sum(1), 0, 1)
        ao = np.clip(cat.sdf(P + n * 0.04, parts) / 0.04, 0.25, 1)
        light = KEY * np.clip(n @ L1, 0, 1)[:, None] ** 1.1 + FILL * 0.35 * np.clip(n @ L2, 0, 1)[:, None] + 0.10
        col = alb * light * ao[:, None] + MOON * ((1 - ndv) ** 3 * 0.75)[:, None] * ao[:, None]
        # eyes, nose
        blink = self.blink(cat.t)
        for z in (0.064, -0.064):
            ec = cat.hp([0.098, 0.022, z])
            dvec = P - ec
            up = normalize(cat.hp([0.098, 1.0, z]) - ec)
            lid = np.abs(dvec @ up) < 0.03 * blink
            m = (np.linalg.norm(dvec, axis=1) < 0.036)
            target = bpos3 if bpos3 is not None else ec + [1, 0, 0]
            if T_LAND < cat.t < T_LEAVE + 0.4:
                target = cat.hp([0.25, -0.03, 0])
            look = normalize(target - ec)
            pc = ec + look * 0.03
            pupil = (np.abs((P - pc) @ normalize(np.cross(up, np.array([0, 0, 1.0])))) < 0.008 + 0.006 * (1 - blink)) & (np.linalg.norm(P - pc, axis=1) < 0.03)
            iris = m & lid
            col[iris] = IRIS * (0.75 + 0.5 * np.clip(1 - np.linalg.norm(dvec[iris], axis=1) / 0.036, 0, 1))[:, None] * 1.4
            col[iris & pupil] = [0.02, 0.03, 0.02]
            spec = iris & (np.linalg.norm(P - (ec + up * 0.012 + [0, 0, 0.02 * np.sign(z)]), axis=1) < 0.008)
            col[spec] = [1.8, 1.8, 1.7]
            col[m & ~lid] = col[m & ~lid] * 0.45
        nose = cat.hp([0.178, -0.012, 0])
        col[np.linalg.norm(P - nose, axis=1) < 0.022] = PINK * 0.9
        return col, n

    def blink(self, t):
        b = 1.0
        for tb in (9.4, 18.6):
            if abs(t - tb) < 0.18: b = min(b, abs(t - tb) / 0.18)
        slow = smooth(T_BLINK, T_BLINK + 0.5, t) * (1 - smooth(T_BLINK + 1.1, T_BLINK + 1.7, t))
        return min(b, 1 - 0.92 * slow)

    def butterfly(self, t, cat):
        nose = cat.hp([0.215, 0.035, 0.0])
        far_in, far_out = np.array([1.7, 1.55, -0.8]), np.array([-1.1, 1.9, -1.2])
        if t < T_FLY: return None, 0, 0
        if t < T_LAND:
            u = smooth(T_FLY, T_LAND, t)
            loop = np.array([0.16 * math.sin(2.3 * t) + 0.08 * math.sin(0.9 * t), 0.1 * math.cos(1.7 * t), 0.05 * math.sin(1.3 * t)]) * (1 - u) ** 0.7
            pos, scale, flap = far_in + (nose - far_in) * u + loop, 0.1 + 0.9 * u ** 1.6, 9 * t
        elif t < T_LEAVE:
            pos, scale, flap = nose, 1.0, 1.3 * t
        else:
            u = smooth(T_LEAVE, DURATION - 0.5, t) ** 0.8
            loop = np.array([0.1 * math.sin(2.5 * t), 0.07 * math.cos(2.0 * t), 0]) * u
            pos, scale, flap = nose + (far_out - nose) * u + loop, 1.0 - 0.9 * u ** 0.7, 9 * t
        return pos, scale, flap

    def image(self, t):
        X, Y = self.X, self.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        fade = smooth(0, 1.2, t)
        g = np.clip(Y / GROUND_Y, 0, 1)[..., None]
        sky = np.array([0.02, 0.02, 0.08]) * (1 - g) + np.array([0.16, 0.08, 0.24]) * g
        haze = (self.noise > 0.8) & (Y < GROUND_Y)
        chars[haze] = IDX["."]; cols[haze] = sky[haze] * 1.4
        st = (self.noise > 0.988) & (Y < 600)
        chars[st] = IDX["·"]; cols[st] = 0.3 + 0.25 * np.sin(2 * t + self.noise[st, None] * 80)
        ground = (Y >= GROUND_Y - 4) & (Y < 955)
        chars[ground] = np.where(self.noise[ground] > 0.5, IDX[","], IDX["."])
        cols[ground] = GRASS * 0.22 * (1.3 - (Y[ground, None] - GROUND_Y) / 200)

        cat = Cat(t)
        parts = cat.parts()
        sx, sy, _ = self.to_screen(np.array([cat.x + 0.0, 0, 0]))
        sh = np.exp(-(((X - sx[0]) / (180 - 50 * cat.sit)) ** 2 + ((Y - GROUND_Y - 6) / 14) ** 2))
        cols *= (1 - 0.8 * sh)[..., None]
        iy, ix, P, D = self.march(cat, parts)
        bpos, bscale, bflap = self.butterfly(t, cat)
        if len(P):
            col, n = self.shade(cat, parts, P, D, bpos)
            lum = np.clip(col.max(1), 0, 1.4)
            lvl = np.clip((lum ** 0.8 * (len(RAMP) - 1) + (self.noise[iy, ix] - 0.5) * 8).astype(int), 6, len(RAMP) - 1)
            chars[iy, ix] = RAMP_IDX[lvl]
            cols[iy, ix] = col * 1.05
            # whiskers
            for z in (0.07,):
                root = cat.hp([0.15, -0.05, z])
                for k, (dy, dx) in enumerate(((0.012, 0.16), (-0.005, 0.17), (-0.022, 0.15))):
                    tip = root + np.array([dx, dy * 3 - 0.02, 0.04])
                    for s in np.linspace(0.15, 1, 9):
                        q = root + (tip - root) * s
                        qx, qy, _ = self.to_screen(q)
                        c_, r_ = cells(qx, qy)
                        if 0 <= r_[0] < ROWS and 0 <= c_[0] < COLS:
                            chars[r_[0], c_[0]] = IDX["-"]; cols[r_[0], c_[0]] = np.array([0.95, 0.9, 0.85]) * 0.75
        for bx, h, ph in self.blades:
            x0 = bx * W
            for k in range(int(2 + h * 4)):
                x = x0 + k * (1.6 * math.sin(1.1 * t + ph * 6))
                y = GROUND_Y + 10 - k * CH
                c_, r_ = cells(np.array([x]), np.array([y]))
                if 0 <= r_[0] < ROWS and 0 <= c_[0] < COLS:
                    chars[r_[0], c_[0]] = IDX["|" if k < 2 else "/" if math.sin(1.1 * t + ph * 6) > 0 else "\\"]
                    cols[r_[0], c_[0]] = GRASS * (0.3 + 0.12 * k)
        for fx, fy, ph in self.flies:
            x = (fx * W + 40 * math.sin(0.3 * t + ph * 9)) % W
            y = 280 + fy * 520 + 30 * math.sin(0.5 * t + ph * 7)
            a = max(0.0, math.sin(1.3 * t + ph * 20)) ** 3
            c_, r_ = cells(np.array([x]), np.array([y]))
            if 0 <= r_[0] < ROWS and 0 <= c_[0] < COLS and chars[r_[0], c_[0]] in (0, IDX["."], IDX["·"]):
                chars[r_[0], c_[0]] = IDX["*"]; cols[r_[0], c_[0]] = np.array([1.0, 0.9, 0.4]) * a
        if bpos is not None and bscale > 0:
            self.draw_butterfly(chars, cols, bpos, bscale, bflap, t)
        cols *= fade
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.6, 5) * 255).astype(np.uint8))
        hud(ImageDraw.Draw(im), t, self.code, [])
        return np.asarray(im)

    def draw_butterfly(self, chars, cols, pos3, scale, flap, t):
        px, py, _ = self.to_screen(pos3)
        pos = np.array([px[0], py[0]])
        s = scale * 0.55
        open_ = 0.2 + 0.8 * abs(math.cos(flap))
        im = Image.new("L", (COLS * 3, ROWS * 3)); d = ImageDraw.Draw(im)
        to_c = lambda q: [((x - OX) / CW * 3, y / CH * 3) for x, y in q]
        for side in (-1, 1):
            fore = [(0, -4), (side * 62 * open_, -52), (side * 70 * open_, -26), (side * 30 * open_, 2)]
            hind = [(0, 0), (side * 44 * open_, 6), (side * 46 * open_, 34), (side * 16 * open_, 40), (0, 14)]
            for wing in (fore, hind):
                d.polygon(to_c(pos + np.array(wing) * s), fill=255)
        cov = (np.asarray(im, np.float32) / 255).reshape(ROWS, 3, COLS, 3).mean((1, 3))
        m = cov > 0.22
        dist = np.hypot(self.X - pos[0], (self.Y - pos[1]) * 1.1) / (70 * s + 1e-6)
        k = np.clip(dist, 0, 1)[..., None]
        col = WING_IN * (1 - k) + WING_OUT * k
        edge = m & (dist > 0.78)
        chars[m] = np.where(self.noise[m] > 0.4, IDX["@"], IDX["%"])
        cols[m] = (col * (1.25 + 0.5 * cov[..., None]))[m]
        chars[edge] = IDX["o"]; cols[edge] = [0.08, 0.06, 0.12]
        dots = edge & (self.noise > 0.75)
        cols[dots] = [1.5, 1.5, 1.6]
        for dy in range(-3, 4):
            c_, r_ = cells(np.array([pos[0]]), np.array([pos[1] + dy * 7 * s]))
            if 0 <= r_[0] < ROWS and 0 <= c_[0] < COLS: chars[r_[0], c_[0]] = IDX["|"]; cols[r_[0], c_[0]] = [0.15, 0.1, 0.2]
        for side in (-1, 1):
            for j in (1, 2):
                q = pos + np.array([side * 7 * j, -45 - 9 * j]) * s
                c_, r_ = cells(np.array([q[0]]), np.array([q[1]]))
                if 0 <= r_[0] < ROWS and 0 <= c_[0] < COLS: chars[r_[0], c_[0]] = IDX["/" if side > 0 else "\\"]; cols[r_[0], c_[0]] = [0.7, 0.8, 1.0]
        if t < T_LAND or t > T_LEAVE:
            for k in range(12):
                q = pos + np.array([50 * math.sin(k * 2.1 + t * 3), 30 + 14 * k]) * s + [k * 5, -k * 3]
                c_, r_ = cells(np.array([q[0]]), np.array([q[1]]))
                if 0 <= r_[0] < ROWS and 0 <= c_[0] < COLS and chars[r_[0], c_[0]] in (0, IDX["."], IDX["·"]):
                    chars[r_[0], c_[0]] = IDX["·"]; cols[r_[0], c_[0]] = WING_IN * (1 - k / 12)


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
