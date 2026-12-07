"""
an owl at night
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
DURATION, TITLE = 19.0, "owl"
VIEW_ = dict(ppu=560.0, cx=W / 2, cy=560.0, yaw=math.radians(0), pitch=math.radians(4))
T_FLY, T_EYE, T_BOTH, T_TURN, T_BACK = 2.5, 5.0, 7.5, 9.0, 14.5

FEATHER, DARKF, BELLY = np.array([0.66, 0.50, 0.36]), np.array([0.30, 0.20, 0.13]), np.array([0.92, 0.84, 0.70])
DISC, IRIS = np.array([0.95, 0.88, 0.76]), np.array([1.0, 0.72, 0.10])
BARK = np.array([0.32, 0.22, 0.15])
FIRE = np.array([1.0, 0.95, 0.45])

def head_yaw(t):
    turn = smooth(T_TURN, T_TURN + 2.6, t) * (1 - smooth(T_BACK, T_BACK + 1.6, t))
    peek = 0.25 * smooth(T_BOTH, T_BOTH + 0.8, t) * (1 - smooth(T_TURN, T_TURN + 0.6, t))
    return math.radians(185) * turn + peek + 0.06 * math.sin(3.0 * t) * turn

def firefly_pos(t):
    a = smooth(T_FLY, T_TURN + 2.6, t)
    ang = math.pi * 0.4 + a * math.pi * 1.55
    r = 0.42 + 0.05 * math.sin(3 * t)
    return np.array([r * math.cos(ang), 0.62 + 0.08 * math.sin(2.3 * t), r * math.sin(ang) + 0.05])

def yaw_about(p, pivot, a):
    c, s = math.cos(a), math.sin(a)
    d = np.asarray(p, float) - pivot
    return pivot + np.array([d[0] * c + d[2] * s, d[1], -d[0] * s + d[2] * c])

class Owl:
    def __init__(self, t):
        self.t = t
        self.yaw = head_yaw(t)
        self.neck = np.array([0, 0.48, 0])
        self.head = np.array([0, 0.62, 0.0])
        breathe = 0.008 * math.sin(1.4 * t)
        self.body_r = np.array([0.20, 0.27, 0.18]) * (1 + breathe)

    def hp(self, local):
        return yaw_about(self.head + np.asarray(local, float), self.neck, self.yaw)

    def parts(self):
        P = []
        P.append(("body", lambda p: ellipsoid(p, np.array([0, 0.26, 0]), self.body_r)))
        P.append(("belly", lambda p: ellipsoid(p, np.array([0, 0.22, 0.06]), np.array([0.16, 0.21, 0.14]))))
        for s in (-1, 1):
            P.append(("wing", lambda p, s=s: ellipsoid(p, np.array([0.15 * s, 0.27, -0.02]), np.array([0.075, 0.23, 0.14]))))
        P.append(("head", lambda p: ellipsoid(p, self.hp([0, 0, 0]), np.array([0.165, 0.14, 0.15]))))
        for s in (-1, 1):
            P.append(("disc", lambda p, s=s: ellipsoid(p, self.hp([0.065 * s, -0.005, 0.085]), np.array([0.07, 0.075, 0.05]))))
            P.append(("tuft", lambda p, s=s: limb(p, self.hp([0.10 * s, 0.09, 0.0]), self.hp([0.15 * s, 0.20, -0.02]), 0.035, 0.004)))
        P.append(("beak", lambda p: limb(p, self.hp([0, 0.0, 0.135]), self.hp([0, -0.06, 0.15]), 0.016, 0.004)))
        for s in (-1, 1):
            for k in (-1, 0, 1):
                P.append(("talon", lambda p, s=s, k=k: limb(p, np.array([0.06 * s + 0.02 * k, 0.03, 0.05]), np.array([0.06 * s + 0.03 * k, -0.01, 0.09]), 0.014, 0.006)))
        P.append(("tail", lambda p: ellipsoid(p, np.array([0, 0.02, -0.09]), np.array([0.08, 0.12, 0.04]))))
        return P

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(77)
        self.v = View(**VIEW_)
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.code = source_from("def head_yaw")

    def eyes_open(self, t):
        left = smooth(T_EYE, T_EYE + 0.4, t)
        right = smooth(T_BOTH, T_BOTH + 0.3, t)
        for tb in (12.2, 17.2):
            if abs(t - tb) < 0.15:
                k = abs(t - tb) / 0.15; left, right = min(left, k), min(right, k)
        return left, right

    def image(self, t):
        v = self.v
        X, Y = v.X, v.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        fade = smooth(0, 1.5, t)
        sky = np.array([0.03, 0.04, 0.12]) + np.array([0.05, 0.06, 0.15]) * np.clip(Y / 950, 0, 1)[..., None]
        chars[:] = np.where(self.noise > 0.82, IDX["."], 0)
        cols[:] = sky * 1.3
        stars = self.noise > 0.987
        chars[stars] = IDX["·"]; cols[stars] = 0.3 + 0.3 * np.sin(2 * t + self.noise[stars, None] * 90)
        mx, my, mr = 520.0, 220.0, 120.0
        dm = np.hypot(X - mx, Y - my)
        moon = dm < mr
        cr = vnoise(np.stack([X / 30, Y / 30, np.zeros_like(X)], -1))
        ml = (0.6 + 0.35 * cr) * (1 - 0.3 * (dm / mr) ** 4)
        chars[moon] = RAMP_IDX[np.clip((ml[moon] * 0.75 * (len(RAMP) - 1)).astype(int), 2, len(RAMP) - 1)]
        cols[moon] = np.array([1.0, 0.95, 0.82]) * ml[moon, None] * 0.85
        halo_ = (dm >= mr) * np.exp(-(dm - mr) / 70)
        cols += np.array([1.0, 0.95, 0.82]) * 0.15 * halo_[..., None]

        # branch
        bx, by = v.to_screen(np.array([[-1.2, -0.02, 0.0], [1.2, -0.02, 0.0]]))[:2]
        branch = (np.abs(Y - (v.cy + 0.03 * v.ppu + 0.03 * (X - W / 2))) < 22 - 0.01 * np.abs(X - W / 2))
        chars[branch] = np.where(np.sin(X[branch] / 6 + Y[branch] / 3) > 0.3, IDX["="], IDX["-"])
        cols[branch] = BARK * (0.6 + 0.6 * self.noise[branch, None])
        for (x0, dx, dy) in ((-200, -1, -0.6), (230, 1, -0.9)):
            for s in np.linspace(0, 1, 40):
                put(chars, cols, W / 2 + x0 + dx * 120 * s, v.cy + 25 + dy * 160 * s, IDX["/" if dx * dy < 0 else "\\"], BARK * 0.8)
            for k in range(6):
                lx, ly = W / 2 + x0 + dx * 120 * (0.3 + 0.12 * k), v.cy + 25 + dy * 160 * (0.3 + 0.12 * k)
                put(chars, cols, np.array([lx - 8, lx, lx + 8]), np.array([ly - 6, ly - 10, ly - 6]), IDX["@"], np.array([0.15, 0.32, 0.18]))

        owl = Owl(t)
        parts = owl.parts()
        sdf = lambda p: blend(parts, p, 0.03)
        iy, ix, o, d = v.rays(v.box(-0.45, 0.45, -0.08, 0.95))
        hit, T = march(sdf, o, d)
        iy, ix, P, D = iy[hit], ix[hit], (o + d * T[:, None])[hit], d[hit]
        ff = firefly_pos(t)
        glowc = math.exp(-((t - T_FLY) < 0) * 99) * (0.6 + 0.4 * math.sin(7 * t))
        if len(P):
            n = normals(sdf, P)
            _, lab = blend(parts, P, 0.03, labels=True)
            kind = np.array([parts[i][0] for i in lab])
            lp = np.array([yaw_about(q, owl.neck, -owl.yaw) for q in P]) if False else P
            # head-local coords for the face pattern
            hl = P - owl.neck
            c, s = math.cos(-owl.yaw), math.sin(-owl.yaw)
            hl = np.stack([hl[:, 0] * c + hl[:, 2] * s, hl[:, 1], -hl[:, 0] * s + hl[:, 2] * c], 1) + owl.neck - owl.head
            # feathers: scalloped rows (chevrons) and streaks
            chev = np.sin(P[:, 1] * 90 + np.abs(P[:, 0]) * 40) > 0.35
            streak = np.sin(P[:, 0] * 120 + vnoise(P * 20) * 3) > 0.7
            alb = np.where(chev[:, None], DARKF, FEATHER)
            isbelly = kind == "belly"
            alb[isbelly] = np.where(streak[isbelly, None], DARKF * 1.4, BELLY)
            wing_bar = (kind == "wing") & (np.sin(P[:, 1] * 50) > 0.2)
            alb[wing_bar] = DARKF
            ishead = np.isin(kind, ["head", "disc", "tuft"])
            back_of_head = ishead & (hl[:, 2] < 0.02)
            face = np.isin(kind, ["disc"]) & ~back_of_head
            alb[face] = DISC * (0.85 + 0.15 * np.sin(np.hypot(hl[face, 0] - 0.065 * np.sign(hl[face, 0]), hl[face, 1]) * 120))[:, None]
            alb[back_of_head] = np.where((np.sin(hl[back_of_head, 1] * 80 + hl[back_of_head, 0] * 30) > 0.2)[:, None], DARKF, FEATHER)
            alb[kind == "beak"] = np.array([0.35, 0.30, 0.25])
            alb[kind == "talon"] = np.array([0.15, 0.12, 0.10])
            fn = vnoise(P * 120)
            alb = alb * (0.8 + 0.4 * fn[:, None])
            diff, rim = studio_light(n, D, v.R, sdf, P, key=(0.55, 0.6, 0.6), fill=(-0.7, 0.2, 0.3),
                                     KEY=np.array([0.80, 0.85, 1.0]), FILL=np.array([0.3, 0.35, 0.6]), RIM=np.array([0.8, 0.85, 1.0]), rim=1.1, ambient=0.12)
            col = alb * diff + rim
            # warm light from the firefly
            dl = ff - P
            dist = np.linalg.norm(dl, axis=1)
            col += FIRE * (np.clip((n * dl).sum(1) / (dist + 1e-6), 0, 1) * 0.12 / (dist ** 2 + 0.02) * glowc)[:, None] * alb * 2
            # eyes
            lo, ro = self.eyes_open(t)
            for sgn, op in ((-1, lo), (1, ro)):
                ec = np.array([0.062 * sgn, 0.0, 0.122])
                de = hl - ec
                r = np.hypot(de[:, 0], de[:, 1])
                eye = (r < 0.04) & (hl[:, 2] > 0.09) & ~back_of_head
                lid = np.abs(de[:, 1]) < 0.04 * op
                col[eye & ~lid] = DARKF * 0.7
                open_ = eye & lid
                col[open_] = IRIS * (1.3 - r[open_, None] * 8)
                look = (ff - owl.hp([0, 0, 0]))
                lx = np.clip(look[0] * 0.04, -0.012, 0.012) if T_TURN > t or t > T_BACK + 1 else 0.0
                pupil = open_ & (np.hypot(de[:, 0] - lx, de[:, 1]) < 0.02)
                col[pupil] = [0.02, 0.02, 0.02]
                spec = open_ & (np.hypot(de[:, 0] + 0.012, de[:, 1] - 0.013) < 0.007)
                col[spec] = [1.8, 1.8, 1.7]
            surface_letters(chars, cols, iy, ix, col, self.noise, gain=1.2)
        # the firefly and its trail
        if t > T_FLY:
            for k in range(18):
                q = firefly_pos(t - k * 0.04)
                sx, sy, sz = v.to_screen(q)
                behind = sz[0] < -0.05 and abs(sx[0] - W / 2) < 0.2 * v.ppu and sy[0] < v.cy and sy[0] > v.cy - 0.9 * v.ppu
                if behind: continue
                put(chars, cols, sx, sy, IDX["@" if k == 0 else "·"], FIRE * (1.8 if k == 0 else 0.6 * (1 - k / 18)) * glowc)
        cols *= fade
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.8, 5) * 255).astype(np.uint8))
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
