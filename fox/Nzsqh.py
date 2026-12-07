"""
a fox in the snow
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
DURATION, TITLE = 19.0, "fox"
VIEW_ = dict(ppu=400.0, cx=W / 2, cy=760.0, yaw=math.radians(-22), pitch=math.radians(9))
T_STOP, T_LISTEN, T_CROUCH, T_JUMP, T_DIVE, T_OUT = 4.5, 5.2, 8.2, 9.6, 10.6, 13.8

RED, DARK, WHITE = np.array([1.0, 0.42, 0.12]), np.array([0.10, 0.07, 0.06]), np.array([1.0, 0.97, 0.94])
SNOW = np.array([0.80, 0.86, 1.00])
AMBER = np.array([1.0, 0.75, 0.2])

POSE = dict(hip=(-0.32, 0.50), mid=(-0.02, 0.52), chest=(0.26, 0.50), neck=(0.38, 0.62), head=(0.52, 0.74),
            shoulder=(0.26, 0.44), elbow=(0.25, 0.23), fpaw=(0.28, 0.02),
            thigh=(-0.30, 0.45), knee=(-0.18, 0.28), hock=(-0.36, 0.11), bpaw=(-0.31, 0.02))
CROUCH = dict(hip=(-0.32, 0.38), mid=(-0.02, 0.40), chest=(0.24, 0.38), neck=(0.36, 0.52), head=(0.50, 0.62),
              shoulder=(0.24, 0.33), elbow=(0.29, 0.15), fpaw=(0.27, 0.02),
              thigh=(-0.30, 0.34), knee=(-0.12, 0.18), hock=(-0.34, 0.08), bpaw=(-0.28, 0.02))
FLY = dict(hip=(-0.32, 0.50), mid=(-0.02, 0.52), chest=(0.26, 0.50), neck=(0.38, 0.56), head=(0.52, 0.56),
           shoulder=(0.26, 0.44), elbow=(0.42, 0.36), fpaw=(0.56, 0.30),
           thigh=(-0.30, 0.45), knee=(-0.46, 0.36), hock=(-0.62, 0.36), bpaw=(-0.74, 0.34))

def mix(a, b, k):
    return {n: np.array(a[n]) * (1 - k) + np.array(b[n]) * k for n in a}

def rot_pitch(p, pivot, a):
    c, s = math.cos(a), math.sin(a)
    d = p - pivot
    return pivot + np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])

class Fox:
    def __init__(self, t):
        self.t = t
        walk = 1 - smooth(T_STOP - 0.7, T_STOP, t)
        x = -1.55 + 1.25 * smooth(0, T_STOP, t)
        crouch = smooth(T_CROUCH, T_CROUCH + 1.0, t) * (1 - smooth(T_JUMP - 0.1, T_JUMP + 0.1, t))
        fly = smooth(T_JUMP - 0.1, T_JUMP + 0.3, t) * (1 - smooth(T_DIVE - 0.1, T_DIVE + 0.2, t))
        k = mix(mix(POSE, CROUCH, crouch), FLY, fly)
        # the jump: a high arc, the fox tips over and dives nose first into the snow
        u = np.clip((t - T_JUMP) / (T_DIVE - T_JUMP), 0, 1)
        out = smooth(T_OUT, T_OUT + 1.2, t)
        jump_x = 0.55 * u - 0.12 * out
        jump_y = 0.62 * math.sin(math.pi * min(u, 0.75) / 0.75 * 0.5) * (u < 0.75) + (0.62 - 1.05 * (u - 0.75) / 0.25) * (u >= 0.75)
        jump_y = jump_y if t >= T_JUMP else 0.0
        dive = smooth(T_JUMP + 0.4, T_DIVE, t) * (1 - out)
        self.pitch = -1.15 * dive                                   # nose down
        self.lift = jump_y * (1 - out) if t < T_OUT + 1.2 else 0.0
        if T_DIVE <= t < T_OUT:
            self.lift = -0.43 + 0.02 * math.sin(14 * t) * smooth(T_DIVE, T_DIVE + 0.2, t)
        if t >= T_OUT:
            self.lift = -0.43 * (1 - out)
        self.x = x + jump_x
        self.k = k
        self.walk, self.crouch = walk, crouch
        self.phase = x * 9.5
        self.listen = smooth(T_LISTEN, T_LISTEN + 0.6, t) * (1 - smooth(T_JUMP - 0.3, T_JUMP, t))
        self.tilt = 0.28 * math.sin(2.2 * (t - T_LISTEN)) * self.listen
        self.wiggle = 0.06 * math.sin(30 * t) * smooth(T_DIVE + 0.2, T_DIVE + 0.5, t) * (1 - smooth(T_OUT - 0.6, T_OUT, t))
        self.out = out

    def w(self, p):
        p = np.array([p[0], p[1], p[2] if len(p) > 2 else 0.0], float)
        p = rot_pitch(p, np.array([0.0, 0.5, 0.0]), self.pitch)
        return p + np.array([self.x, self.lift, 0])

    def parts(self):
        k = {n: np.array([*v, 0.0]) for n, v in self.k.items()}
        P = []
        W = self.w
        P.append(("body", lambda p, a=W(k["hip"]), b=W(k["mid"]): limb(p, a, b, 0.15, 0.13)))
        P.append(("body", lambda p, a=W(k["mid"]), b=W(k["chest"]): limb(p, a, b, 0.13, 0.15)))
        P.append(("chest", lambda p, c=W(k["chest"] + [0.04, -0.05, 0]): ellipsoid(p, c, np.array([0.12, 0.15, 0.12]))))
        P.append(("body", lambda p, a=W(k["chest"]), b=W(k["neck"]): limb(p, a, b, 0.11, 0.08)))
        hc = k["head"]
        def hp(q):
            q = np.asarray(q, float)
            c, s = math.cos(self.tilt), math.sin(self.tilt)
            q = np.array([q[0], q[1] * c - q[2] * s, q[1] * s + q[2] * c])
            return W(hc + q)
        self.hp = hp
        P.append(("body", lambda p, a=W(k["neck"]), b=hp([0, 0, 0]): limb(p, a, b, 0.08, 0.085)))
        P.append(("head", lambda p, c=hp([0, 0, 0]): ellipsoid(p, c, np.array([0.12, 0.10, 0.11]))))
        for z in (0.07, -0.07):
            P.append(("cheek", lambda p, c=hp([0.03, -0.045, z]): ellipsoid(p, c, np.array([0.07, 0.05, 0.05]))))
        P.append(("snout", lambda p, a=hp([0.06, -0.02, 0]), b=hp([0.22, -0.045, 0]): limb(p, a, b, 0.055, 0.02)))
        perk = 0.03 * self.listen
        for z in (0.06, -0.06):
            P.append(("ear", lambda p, a=hp([-0.02, 0.07, z]), b=hp([0.01 + perk, 0.25, z * 1.5]): limb(p, a, b, 0.055, 0.005)))
        walk = self.walk
        for side, off in ((1, 0.0), (-1, math.pi)):
            for front, extra in ((True, 0.0), (False, math.pi * 0.5)):
                a = self.phase + off + extra
                sw, lift = 0.10 * math.sin(a) * walk, 0.05 * max(0.0, math.cos(a)) * walk
                z = 0.075 * side
                if front:
                    pts = [k["shoulder"], k["elbow"] + [sw * 0.5, lift * 0.6, 0], k["fpaw"] + [sw, lift, 0]]
                    radii = [0.05, 0.03, 0.028]
                else:
                    pts = [k["thigh"], k["knee"] + [sw * 0.4, lift * 0.4, 0], k["hock"] + [sw * 0.8, lift * 0.8, 0], k["bpaw"] + [sw, lift, 0]]
                    radii = [0.09, 0.045, 0.03, 0.028]
                pts = [W(q + [0, 0, z]) for q in pts]
                for i, (a_, b_) in enumerate(zip(pts[:-1], pts[1:])):
                    kind = "sock" if i == len(pts) - 2 else "leg"
                    P.append((kind, lambda p, a=a_, b=b_, ra=radii[i], rb=radii[i + 1]: limb(p, a, b, ra, rb)))
                P.append(("sock", lambda p, c=pts[-1] + [0.02, 0, 0]: ellipsoid(p, c, np.array([0.045, 0.025, 0.035]))))
        # the big bushy tail
        sway = math.sin(1.4 * self.t) * 0.08 * (1 - self.crouch) + self.wiggle
        base = k["hip"] + [-0.06, 0.02, 0]
        tail = [base, base + [-0.18, -0.06, sway * 0.4], base + [-0.36, -0.12, sway], base + [-0.52, -0.08, sway * 1.3]]
        tail = [W(q) for q in tail]
        radii = [0.06, 0.10, 0.10, 0.04]
        for i in range(3):
            kind = "tip" if i == 2 else "tail"
            P.append((kind, lambda p, a=tail[i], b=tail[i + 1], ra=radii[i], rb=radii[i + 1]: limb(p, a, b, ra, rb)))
        return P

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(31)
        self.v = View(**VIEW_)
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.flakes = rng.uniform(0, 1, (420, 4))
        self.burst = rng.normal(0, 1, (260, 3))
        self.trees = [(rng.uniform(0, W), rng.uniform(140, 300), rng.uniform(0.4, 1.0)) for _ in range(16)]
        self.code = source_from("def mix")

    def image(self, t):
        v = self.v
        X, Y = v.X, v.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        fade = smooth(0, 1.2, t)
        gy = v.cy
        g = np.clip(Y / gy, 0, 1)[..., None]
        sky = np.array([0.02, 0.03, 0.10]) * (1 - g) + np.array([0.10, 0.13, 0.30]) * g
        chars[:] = np.where(self.noise > 0.82, IDX["."], 0)
        cols[:] = sky * 1.3
        stars = (self.noise > 0.987) & (Y < 500)
        chars[stars] = IDX["·"]; cols[stars] = 0.3 + 0.3 * np.sin(2 * t + self.noise[stars, None] * 90)
        # pine trees far behind
        for (tx, h, sh) in self.trees:
            base = gy - 70
            m = (Y < base) & (Y > base - h) & (np.abs(X - tx) < (Y - (base - h)) * 0.32 * (1 + 0.15 * np.sin(Y / 9)))
            chars[m] = np.where(self.noise[m] > 0.5, IDX["^"], IDX["*"])
            cols[m] = np.array([0.08, 0.13, 0.20]) * sh + (np.sin(Y[m] / 9) > 0.6)[:, None] * SNOW * 0.25 * sh
        # snowy ground with soft drifts
        drift = gy - 70 + 18 * np.sin(X / 90 + 1) + 10 * np.sin(X / 37)
        snow = Y >= drift
        sl = 0.55 + 0.25 * np.exp(-(Y - drift) / 60) + 0.1 * self.noise
        lvl = np.clip((sl * 0.55 * (len(RAMP) - 1)).astype(int), 2, len(RAMP) - 1)
        chars[snow] = RAMP_IDX[lvl[snow]]
        cols[snow] = SNOW * (sl[snow, None] * 0.75)

        fox = Fox(t)
        parts = fox.parts()
        ground_cut = lambda p: np.maximum(blend(parts, p, 0.035), -(p[:, 1] - 0.0))
        iy, ix, o, d = v.rays(v.box(fox.x - 1.0, fox.x + 1.0, -0.05, 1.5))
        hit, T = march(ground_cut, o, d)
        iy, ix, P, D = iy[hit], ix[hit], (o + d * T[:, None])[hit], d[hit]
        if len(P):
            sdf = lambda p: blend(parts, p, 0.035)
            n = normals(sdf, P)
            _, lab = blend(parts, P, 0.035, labels=True)
            kind = np.array([parts[i][0] for i in lab])
            alb = np.tile(RED, (len(P), 1))
            belly = (n[:, 1] < -0.3) & np.isin(kind, ["body"])
            white = np.isin(kind, ["chest", "cheek", "tip"]) | belly | ((kind == "snout") & (n[:, 1] < 0.1))
            alb[white] = WHITE
            alb[np.isin(kind, ["sock"])] = DARK
            ear_back = (kind == "ear") & (P[:, 1] > fox.hp([0, 0.17, 0])[1])
            alb[ear_back] = DARK
            fn = vnoise(P * np.array([60, 25, 60])) * 0.6 + vnoise(P * 150) * 0.4
            alb = alb * (0.78 + 0.44 * fn[:, None])
            snowy = smooth(T_OUT, T_OUT + 0.3, t) * (1 - smooth(T_OUT + 3.5, T_OUT + 5, t))
            caked = np.isin(kind, ["head", "snout", "cheek", "ear"]) & (fn > 0.45)
            alb[caked] = alb[caked] * (1 - snowy) + WHITE * snowy
            diff, rim = studio_light(n, D, v.R, sdf, P, KEY=np.array([0.95, 0.85, 0.80]), FILL=np.array([0.40, 0.50, 0.90]),
                                     RIM=np.array([0.7, 0.8, 1.0]), rim=1.0, ambient=0.14)
            col = alb * diff + rim
            # amber eye and black nose
            for z in (0.055, -0.055):
                ec = fox.hp([0.075, 0.02, z])
                m = np.linalg.norm(P - ec, axis=1) < 0.024
                col[m] = AMBER * 1.4
                col[m & (np.linalg.norm(P - fox.hp([0.09, 0.02, z * 1.2]), axis=1) < 0.012)] = [0.02, 0.02, 0.02]
            col[np.linalg.norm(P - fox.hp([0.225, -0.045, 0]), axis=1) < 0.026] = DARK * 0.6
            surface_letters(chars, cols, iy, ix, col, self.noise)
        # the snow explosion when it dives
        a = t - T_DIVE
        if 0 < a < 2.2:
            spot = fox.hp([0.15, -0.1, 0]) * [1, 0, 1]
            Bp = spot + self.burst * [0.18, 0, 0.18] + np.abs(self.burst[:, 1:2]) * [0, 1, 0] * 0 + \
                 np.stack([self.burst[:, 0] * 0.6 * a, np.abs(self.burst[:, 1]) * 1.6 * a - 2.2 * a * a, self.burst[:, 2] * 0.5 * a], 1)
            sx, sy, _ = v.to_screen(Bp)
            f = max(0.0, 1 - a / 2.2)
            put(chars, cols, sx, sy, np.where(np.arange(len(sx)) % 3 == 0, IDX["*"], IDX["o"]), SNOW[None] * 1.4 * f)
        # falling snowflakes
        fx = (self.flakes[:, 0] * W + 30 * np.sin(0.6 * t + self.flakes[:, 2] * 9)) % W
        fy = (self.flakes[:, 1] * 960 + t * (30 + 50 * self.flakes[:, 3])) % 960
        put(chars, cols, fx, fy, np.where(self.flakes[:, 3] > 0.7, IDX["*"], IDX["·"]), SNOW[None] * (0.4 + 0.6 * self.flakes[:, 3:4]))
        cols *= fade
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.6, 5) * 255).astype(np.uint8))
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
