"""
two cats on a roof under the moon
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
DURATION, TITLE = 18.0, "two cats"
VIEW_ = dict(ppu=520.0, cx=W / 2, cy=760.0, yaw=math.radians(8), pitch=math.radians(6))
T_SCOOT, T_LEAN, T_TAIL, T_STAR = 1.8, 6.0, 8.2, 13.5

GINGER = dict(fur=np.array([0.98, 0.56, 0.22]), stripe=np.array([0.40, 0.17, 0.06]))
SILVER = dict(fur=np.array([0.72, 0.74, 0.82]), stripe=np.array([0.20, 0.21, 0.26]))
CREAM, PINK = np.array([1.0, 0.92, 0.80]), np.array([1.0, 0.55, 0.60])
MOONC = np.array([1.0, 0.95, 0.85])

SIT = dict(hip=(-0.20, 0.21), mid=(-0.04, 0.38), chest=(0.11, 0.50), neck=(0.17, 0.66), head=(0.27, 0.86),
           shoulder=(0.13, 0.42), elbow=(0.17, 0.22), fpaw=(0.22, 0.025),
           thigh=(-0.17, 0.22), knee=(0.01, 0.17), hock=(-0.15, 0.05), bpaw=(0.05, 0.025))

def to_world(pl, origin):
    pl = np.asarray(pl, float)
    return np.array([pl[2], pl[1], -pl[0]]) + origin

def roll(pl, pivot, a):
    d = np.asarray(pl, float) - pivot
    c, s = math.cos(a), math.sin(a)
    return pivot + np.array([d[0], d[1] * c - d[2] * s, d[1] * s + d[2] * c])

def heart_lobe(side, k):
    pts = np.array([(0.30, 0.13), (0.42, 0.34), (0.43, 0.56), (0.33, 0.70), (0.17, 0.70), (0.04, 0.60)])
    rest = np.array([(0.30, 0.13), (0.38, 0.06), (0.46, 0.03), (0.55, 0.03), (0.63, 0.04), (0.70, 0.05)])
    p = rest * (1 - k) + pts * k
    return [np.array([side * x, y, 0.36]) for x, y in p]

def cat_parts(origin, lean, side, tail_k, t):
    k = {n: np.array([*v, 0.0]) for n, v in SIT.items()}
    breathe = 0.006 * math.sin(1.6 * t + side)
    for n in ("mid", "chest", "neck", "head", "shoulder"):
        k[n] = k[n] + [0, breathe, 0]
    pivot = k["neck"]
    hp = lambda q: to_world(roll(k["head"] + np.asarray(q, float), pivot, lean), origin)
    w = {n: to_world(v, origin) for n, v in k.items()}
    P = []
    P.append(("body", lambda p: limb(p, w["hip"], w["mid"], 0.21, 0.155)))
    P.append(("body", lambda p: limb(p, w["mid"], w["chest"], 0.155, 0.165)))
    P.append(("body", lambda p: ellipsoid(p, to_world(k["chest"] + [0.02, -0.03, 0], origin), np.array([0.14, 0.17, 0.15]))))
    P.append(("body", lambda p: limb(p, w["chest"], w["neck"], 0.12, 0.085)))
    h, nk = hp([0, 0, 0]), w["neck"]
    P.append(("body", lambda p: limb(p, nk, h, 0.085, 0.09)))
    P.append(("head", lambda p: ellipsoid(p, h, np.array([0.13, 0.12, 0.135]))))
    for z in (0.06, -0.06):
        P.append(("head", lambda p, c=hp([0.05, -0.045, z]): ellipsoid(p, c, np.array([0.06, 0.06, 0.07]))))
    P.append(("muzzle", lambda p, c=hp([0.115, -0.045, 0]): ellipsoid(p, c, np.array([0.07, 0.05, 0.065]))))
    for z in (0.075, -0.075):
        P.append(("ear", lambda p, a=hp([-0.025, 0.085, z]), b=hp([-0.035, 0.215, z * 1.35]): limb(p, a, b, 0.05, 0.006)))
    for z in (0.085, -0.085):
        f = [to_world([*SIT[n], z], origin) for n in ("shoulder", "elbow", "fpaw")]
        b = [to_world([*SIT[n], z], origin) for n in ("thigh", "knee", "hock", "bpaw")]
        for (a_, b_), (ra, rb) in zip(zip(f[:-1], f[1:]), ((0.06, 0.042), (0.042, 0.04))):
            P.append(("leg", lambda p, a=a_, b=b_, ra=ra, rb=rb: limb(p, a, b, ra, rb)))
        for (a_, b_), (ra, rb) in zip(zip(b[:-1], b[1:]), ((0.12, 0.07), (0.07, 0.045), (0.045, 0.04))):
            P.append(("leg", lambda p, a=a_, b=b_, ra=ra, rb=rb: limb(p, a, b, ra, rb)))
    tail = [q + [origin[0] * 0, 0, 0] for q in heart_lobe(side, tail_k)]
    tail[0] = to_world([-0.33, 0.12, 0], origin)
    wag = 0.02 * math.sin(2.2 * t + side) * (1 - tail_k)
    for i, (a_, b_) in enumerate(zip(tail[:-1], tail[1:])):
        P.append(("tail", lambda p, a=a_ + [wag * i, 0, 0], b=b_ + [wag * (i + 1), 0, 0], i=i: limb(p, a, b, 0.05 - 0.004 * i, 0.046 - 0.004 * i)))
    return P, hp

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(14)
        self.v = View(**VIEW_)
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.city = [(rng.uniform(0, W), rng.uniform(40, 150), rng.uniform(30, 80)) for _ in range(14)]
        self.code = source_from("def to_world")

    def scene(self, t):
        gap = 0.62 - 0.36 * smooth(T_SCOOT, T_SCOOT + 3.5, t)
        hop = 0.02 * abs(math.sin(math.pi * 3 * smooth(T_SCOOT, T_SCOOT + 3.5, t)))
        lean = smooth(T_LEAN, T_LEAN + 1.6, t)
        tail_k = smooth(T_TAIL, T_TAIL + 3.0, t)
        a, ha = cat_parts(np.array([-gap / 2, hop, 0]), 0.42 * lean, -1, tail_k, t)
        b, hb = cat_parts(np.array([gap / 2, hop * 0.5, 0]), -0.12 * lean, 1, tail_k, t)
        return a, b

    def image(self, t):
        v = self.v
        X, Y = v.X, v.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        fade = smooth(0, 1.5, t)
        # night sky, a big moon, a few stars and a shooting star
        g = np.clip(Y / 760, 0, 1)[..., None]
        sky = np.array([0.02, 0.02, 0.09]) * (1 - g) + np.array([0.10, 0.07, 0.22]) * g
        mx, my, mr = W / 2, 330.0, 205.0
        dm = np.hypot(X - mx, (Y - my))
        moon = dm < mr
        crater = vnoise(np.stack([X / 40, Y / 40, np.zeros_like(X)], -1)) * 0.5 + vnoise(np.stack([X / 14, Y / 14, np.ones_like(X)], -1)) * 0.5
        mlum = (0.55 + 0.4 * crater) * np.clip(1.1 - (dm / mr) ** 4 * 0.5, 0, 1)
        halo_ = np.exp(-np.clip(dm - mr, 0, None) / 60) * (dm >= mr)
        chars[:] = np.where(self.noise > 0.82, IDX["."], 0)
        cols[:] = sky * 1.3 + MOONC * 0.18 * halo_[..., None]
        stars = (self.noise > 0.985) & ~moon
        chars[stars] = IDX["·"]; cols[stars] = 0.25 + 0.3 * np.sin(2 * t + self.noise[stars, None] * 90)
        lvl = np.clip((mlum * 0.75 * (len(RAMP) - 1)).astype(int), 2, len(RAMP) - 1)
        chars[moon] = RAMP_IDX[lvl[moon]]
        cols[moon] = MOONC * (mlum[moon, None] * 0.85)
        if T_STAR < t < T_STAR + 1.2:
            a = (t - T_STAR) / 1.2
            for k in range(26):
                put(chars, cols, 80 + a * 520 - k * 7, 120 + a * 160 - k * 2.2, IDX["-"], np.array([1.0, 0.95, 1.0]) * (1 - k / 26) * (1 - a))
        # distant rooftops and the roof the cats sit on
        sky_line = 640 + 40 * np.sin(X / 70) * 0
        for (cx, h, w) in self.city:
            m = (np.abs(X - cx) < w / 2) & (Y > 760 - h) & (Y < 760)
            chars[m] = np.where(self.noise[m] > 0.5, IDX[":"], IDX["."]); cols[m] = np.array([0.06, 0.06, 0.14])
            win = m & (self.noise > 0.94)
            chars[win] = IDX["#"]; cols[win] = np.array([1.0, 0.75, 0.35]) * 0.8
        roof = Y >= 760
        rr = (Y - 760)
        tile = (np.sin((X + (np.floor(rr / 18) % 2) * 14) / 4.5) > 0.2)
        chars[roof] = np.where(tile[roof], IDX["("], IDX[")"])
        cols[roof] = (np.array([0.20, 0.22, 0.40]) * (0.6 + 0.6 * np.exp(-rr / 120)))[roof][:, None] if False else np.array([0.20, 0.22, 0.40]) * (0.5 + 0.7 * np.exp(-rr[roof, None] / 120))
        ridge = (Y >= 760) & (Y < 772)
        chars[ridge] = IDX["="]; cols[ridge] = np.array([0.35, 0.36, 0.55])

        # the cats
        a, b = self.scene(t)
        parts = a + b
        sdf = lambda p: blend(parts, p, 0.04)
        iy, ix, o, d = v.rays(v.box(-0.95, 0.95, -0.02, 1.25))
        hit, T = march(sdf, o, d)
        iy, ix, P, D = iy[hit], ix[hit], (o + d * T[:, None])[hit], d[hit]
        if len(P):
            n = normals(sdf, P)
            _, lab = blend(parts, P, 0.04, labels=True)
            kind = np.array([parts[i][0] for i in lab])
            owner = lab >= len(a)
            fur = np.where(owner[:, None], SILVER["fur"], GINGER["fur"])
            stripe_c = np.where(owner[:, None], SILVER["stripe"], GINGER["stripe"])
            warp = 0.05 * vnoise(P * 8)
            stripes = (np.sin((P[:, 2] + warp) * 32 + 0.5 * np.sin(P[:, 1] * 9)) > 0.3) & np.isin(kind, ["body", "leg"])
            stripes |= (kind == "tail") & (np.sin((P[:, 0] + P[:, 1]) * 40) > 0.3)
            stripes |= (kind == "head") & (np.sin((P[:, 1] + warp) * 70) > 0.45) & (n[:, 1] > 0.2)
            alb = np.where(stripes[:, None], stripe_c, fur)
            alb = np.where((kind == "ear")[:, None] & (n[:, 2] < -0.2)[:, None], PINK * 0.8, alb)
            fn = vnoise(P * np.array([60, 25, 60])) * 0.6 + vnoise(P * 150) * 0.4
            alb = alb * (0.8 + 0.4 * fn[:, None])
            diff, rim = studio_light(n, D, v.R, sdf, P, key=(0.3, 0.6, 0.7), fill=(-0.6, 0.3, -0.4),
                                     KEY=np.array([0.95, 0.75, 0.6]), RIM=MOONC, rim=1.4, ambient=0.12)
            col = alb * diff + rim
            heart = (kind == "tail") * smooth(T_TAIL + 2.5, T_TAIL + 4, t)
            col = col + np.array([1.0, 0.35, 0.55])[None] * 0.35 * heart[:, None] * (0.7 + 0.3 * math.sin(4 * t))
            surface_letters(chars, cols, iy, ix, col, self.noise)
        cols *= fade
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.75, 5) * 255).astype(np.uint8))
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
