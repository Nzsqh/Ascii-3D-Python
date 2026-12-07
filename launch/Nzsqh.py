"""
rocket launch, earth orbit, then the planets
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
DURATION, TITLE = 28.0, "launch"
T_ORBIT, T_CRUISE = 7.5, 16.5
CY = 478.0
SUNC = np.array([1.0, 0.86, 0.62])

LAND = {
    "north_america": [(-168, 66), (-162, 70), (-140, 70), (-120, 72), (-95, 72), (-80, 70), (-75, 62), (-65, 60), (-55, 52),
                      (-60, 46), (-70, 43), (-76, 35), (-81, 30), (-80, 25), (-82, 27), (-84, 30), (-90, 29), (-97, 26),
                      (-97, 21), (-92, 18), (-87, 21), (-88, 16), (-83, 10), (-78, 8), (-80, 8), (-85, 12), (-92, 15),
                      (-105, 20), (-110, 24), (-112, 30), (-117, 33), (-123, 38), (-124, 46), (-128, 51), (-135, 58),
                      (-145, 60), (-152, 58), (-158, 57), (-165, 60)],
    "south_america": [(-78, 8), (-72, 12), (-62, 10), (-52, 5), (-50, 0), (-35, -5), (-38, -13), (-41, -22), (-48, -26),
                      (-53, -33), (-58, -38), (-65, -41), (-66, -47), (-69, -52), (-73, -53), (-75, -46), (-73, -37),
                      (-71, -28), (-70, -18), (-76, -14), (-81, -5), (-80, 0)],
    "africa": [(-17, 21), (-16, 28), (-10, 33), (-5, 36), (10, 37), (11, 33), (20, 31), (32, 31), (34, 28), (43, 12),
               (51, 12), (51, 10), (41, -2), (40, -11), (35, -20), (33, -26), (27, -34), (20, -35), (18, -32), (12, -18),
               (13, -8), (9, -1), (9, 4), (5, 5), (-8, 4), (-13, 8), (-17, 14)],
    "eurasia": [(-9, 37), (-9, 43), (-1, 46), (-4, 48), (2, 51), (8, 54), (10, 57), (5, 59), (5, 62), (15, 69), (25, 71),
                (40, 67), (45, 68), (60, 69), (70, 73), (80, 73), (100, 77), (115, 74), (130, 71), (140, 72), (160, 70),
                (180, 68), (180, 65), (170, 60), (163, 57), (156, 51), (142, 59), (140, 54), (135, 43), (128, 38),
                (127, 35), (122, 40), (121, 31), (117, 24), (108, 21), (106, 11), (100, 13), (104, 1), (98, 8), (98, 16),
                (92, 22), (87, 21), (80, 15), (77, 8), (73, 18), (68, 23), (57, 25), (56, 27), (50, 30), (48, 29),
                (55, 24), (59, 22), (52, 16), (43, 13), (39, 21), (35, 28), (34, 31), (36, 36), (28, 36), (26, 40),
                (23, 37), (20, 40), (13, 45), (17, 40), (12, 38), (9, 44), (3, 43), (-2, 37)],
    "australia": [(114, -22), (114, -34), (118, -35), (124, -33), (132, -32), (137, -35), (140, -38), (146, -39),
                  (150, -37), (153, -30), (153, -25), (146, -19), (142, -11), (140, -17), (136, -12), (130, -12),
                  (126, -14), (122, -18)],
    "greenland": [(-55, 60), (-44, 60), (-38, 65), (-20, 70), (-20, 78), (-30, 83), (-55, 82), (-70, 78), (-60, 75),
                  (-55, 70), (-52, 65)],
    "britain": [(-5, 50), (1, 51), (2, 53), (-2, 56), (-3, 59), (-6, 58), (-5, 54), (-3, 53)],
    "madagascar": [(44, -25), (47, -25), (50, -15), (49, -12), (44, -17)],
    "borneo": [(109, 1), (117, 7), (119, 1), (116, -4), (110, -3)],
    "sumatra": [(95, 5), (106, -6), (102, -4)],
    "japan": [(130, 31), (135, 34), (141, 38), (142, 44), (140, 41), (133, 34)],
}

def land_mask(res=1.0):
    lon, lat = np.meshgrid(np.arange(-180, 180, res) + res / 2, np.arange(-90, 90, res) + res / 2)
    inside = np.zeros(lon.shape, bool)
    for poly in LAND.values():
        p = np.array(poly, float)
        x0, y0, x1, y1 = p[:, 0], p[:, 1], np.roll(p[:, 0], -1), np.roll(p[:, 1], -1)
        for a, b, c, d in zip(x0, y0, x1, y1):
            cross = ((b > lat) != (d > lat)) & (lon < (c - a) * (lat - b) / (d - b + 1e-9) + a)
            inside ^= cross
    inside |= lat < -70
    return inside

def sphere_hit(o, d, c, r):
    oc = o - c
    b = (oc * d).sum(1)
    disc = b * b - ((oc * oc).sum(1) - r * r)
    t = -b - np.sqrt(np.clip(disc, 0, None))
    return np.where((disc > 0) & (t > 0), t, np.inf)

def stars(d, t, warp=0.0):
    h = hash3(np.floor(d * 230))
    s = (h > 0.985) * (0.25 + 0.75 * hash3(np.floor(d * 230) + 7))
    band = np.exp(-((d @ normalize(np.array([0.3, 0.9, 0.2]))) / 0.18) ** 2) * vnoise(d * 6) * 0.06
    return s[:, None] * np.array([0.9, 0.92, 1.0]) * (1 + warp) + band[:, None] * np.array([0.6, 0.55, 0.8])

def launch(t):
    s = max(t - 1.2, 0)
    return 0.55 * s * s + 0.4 * s

def rocket_sdf(p, y0):
    q = p - [0, y0, 0]
    body = limb(q, np.array([0, 0.25, 0]), np.array([0, 3.0, 0]), 0.24, 0.24)
    nose = ellipsoid(q, np.array([0, 3.0, 0]), np.array([0.24, 0.55, 0.24]))
    bell = limb(q, np.array([0, 0.0, 0]), np.array([0, 0.3, 0]), 0.2, 0.13)
    d = np.minimum(np.minimum(body, nose), bell)
    for a in (0, 2.1, 4.2):
        tip = np.array([0.55 * math.cos(a), 0.15, 0.55 * math.sin(a)])
        d = np.minimum(d, limb(q, np.array([0.2 * math.cos(a), 0.8, 0.2 * math.sin(a)]), tip, 0.05, 0.03))
    for k in (1, -1):
        d = np.minimum(d, limb(q, np.array([0.36 * k, 0.1, 0]), np.array([0.36 * k, 1.9, 0]), 0.12, 0.12))
        d = np.minimum(d, ellipsoid(q, np.array([0.36 * k, 1.95, 0]), np.array([0.12, 0.28, 0.12])))
    return d

def tower_sdf(p):
    x, y, z = p[:, 0] + 1.25, p[:, 1], p[:, 2]
    legs = np.full(len(p), 9.0)
    for sx in (-0.22, 0.22):
        for sz in (-0.22, 0.22):
            legs = np.minimum(legs, np.hypot(x - sx, z - sz) - 0.035)
    legs = np.where(y < 4.4, legs, np.hypot(np.hypot(x, z), y - 4.4))
    yy = np.mod(y, 0.35) - 0.175
    rungs = np.maximum(np.maximum(np.abs(np.abs(x) - 0.22) - 0.02, np.abs(z) - 0.24), np.abs(yy) - 0.015)
    rungs = np.minimum(rungs, np.maximum(np.maximum(np.abs(np.abs(z) - 0.22) - 0.02, np.abs(x) - 0.24), np.abs(yy) - 0.015))
    rungs = np.where(y < 4.4, rungs, 9.0)
    arm = np.maximum(np.maximum(np.abs(y - 2.6) - 0.05, np.abs(z) - 0.06), np.abs(x - 0.55) - 0.4)
    return np.minimum(np.minimum(legs, rungs), arm)

def earth_color(P, n, D, sun, spin, mask):
    lat = np.degrees(np.arcsin(np.clip(n[:, 1], -1, 1)))
    lon = np.degrees(np.arctan2(n[:, 2], n[:, 0])) + spin
    lon = np.mod(lon + 180, 360) - 180
    jit = (vnoise(n * 9) - 0.5) * 3.0
    i = np.clip(((lat + jit) + 90).astype(int), 0, 179)
    j = np.mod((lon + jit + 180).astype(int), 360)
    land = mask[i, j]
    ndl = (n * sun).sum(1)
    day = np.clip(ndl * 1.3 + 0.1, 0, 1)
    tex = vnoise(n * 25)
    ocean = np.array([0.03, 0.12, 0.40]) * (0.8 + 0.4 * tex[:, None])
    green = np.array([0.12, 0.42, 0.12]) * (1 - np.clip(np.abs(lat) - 15, 0, 20)[:, None] / 40)
    desert = np.array([0.62, 0.48, 0.25])
    dry = np.clip(1 - np.abs(np.abs(lat) - 24) / 12, 0, 1) * (tex > 0.4)
    ground = green * (1 - dry[:, None]) + desert * dry[:, None]
    ice = np.abs(lat) > 66
    alb = np.where(land[:, None], ground, ocean)
    alb[ice] = np.array([0.85, 0.9, 0.95])
    cloud = np.clip((vnoise(n * 4 + [spin * 0.002, 0, 0]) * 0.6 + vnoise(n * 11) * 0.4) - 0.52, 0, 1) * 2.4
    col = alb * day[:, None] * 1.5
    col = col * (1 - cloud[:, None] * 0.8) + np.array([1.0, 1.0, 1.0]) * cloud[:, None] * day[:, None] * 1.2
    R = D - 2 * (D * n).sum(1)[:, None] * n
    glint = np.clip((R * sun).sum(1), 0, 1) ** 60 * (~land) * 2.5
    col = col + SUNC * glint[:, None]
    night = np.clip(-ndl * 4, 0, 1)
    city = land & (hash3(np.floor(n * 160)) > 0.86) & (np.abs(lat) < 60)
    col = col + np.array([1.0, 0.72, 0.35]) * (city * night * (0.5 + 0.7 * hash3(np.floor(n * 160) + 3)))[:, None]
    ndv = np.clip(-(n * D).sum(1), 0, 1)
    rim = (1 - ndv) ** 3
    term = np.exp(-(ndl / 0.18) ** 2)
    col = col + (np.array([0.25, 0.55, 1.0]) * np.clip(ndl + 0.3, 0, 1)[:, None] + np.array([1.0, 0.45, 0.2]) * term[:, None] * 0.6) * rim[:, None] * 1.4
    return col

def atmosphere(o, d, c, R, sun):
    oc = o - c
    b = (oc * d).sum(1)
    perp = np.sqrt(np.clip((oc * oc).sum(1) - b * b, 0, None))
    h = (perp - R) / (R * 0.06)
    g = np.exp(-np.clip(h, 0, None) * 1.5) * (h > 0) * (b < 0)
    side = np.clip(((o + d * (-b)[:, None] - c) / R * sun).sum(1) + 0.35, 0, 1)
    return (np.array([0.3, 0.6, 1.0]) * side[:, None] + np.array([1.0, 0.4, 0.15]) * np.exp(-((side - 0.3) / 0.2) ** 2)[:, None] * 0.5) * g[:, None]

def planet_color(name, n, D, sun):
    lat = n[:, 1]
    ndl = np.clip((n * sun).sum(1), 0, 1)
    if name == "moon":
        alb = np.array([0.55, 0.55, 0.56]) * (0.55 + 0.45 * vnoise(n * 7) + 0.25 * (vnoise(n * 22) - 0.5))[:, None]
        mare = vnoise(n * 2.5) > 0.58
        alb[mare] *= 0.55
    elif name == "mars":
        alb = np.array([0.75, 0.32, 0.15]) * (0.6 + 0.5 * vnoise(n * 6))[:, None]
        alb[np.abs(lat) > 0.88] = np.array([0.95, 0.92, 0.9])
    elif name == "jupiter":
        bands = 0.5 + 0.5 * np.sin(lat * 26 + 2 * vnoise(n * 4))
        alb = np.array([0.85, 0.72, 0.55]) * (1 - bands[:, None]) + np.array([0.62, 0.38, 0.22]) * bands[:, None]
        spot = np.exp(-(((np.arctan2(n[:, 2], n[:, 0]) - 0.6) / 0.25) ** 2 + ((lat + 0.36) / 0.08) ** 2))
        alb = alb * (1 - spot[:, None]) + np.array([0.75, 0.25, 0.12]) * spot[:, None]
    else:
        bands = 0.5 + 0.5 * np.sin(lat * 18 + vnoise(n * 3))
        alb = np.array([0.88, 0.78, 0.55]) * (0.85 + 0.15 * bands[:, None])
    return alb * (0.04 + ndl[:, None] * 1.4)

FLYBYS = [("moon", 16.5, 19.4, 0.55, np.array([1.0, 0.55, 0.65])),
          ("mars", 19.4, 22.0, 0.65, np.array([1.0, 0.5, 0.4])),
          ("jupiter", 22.0, 24.8, 1.6, np.array([1.0, 0.6, 0.5])),
          ("saturn", 24.8, 28.0, 1.3, np.array([1.0, 0.5, 0.45]))]

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(42)
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.iy, self.ix = np.nonzero((yy + 0.5) * CH < 955)
        self.u = OX + (self.ix + 0.5) * CW - W / 2
        self.v = CY - (self.iy + 0.5) * CH
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.mask = land_mask()
        self.fire = rng.uniform(0, 1, (900, 4))
        self.smoke = rng.uniform(0, 1, (700, 4))
        self.belt = np.stack([rng.uniform(0, 2 * np.pi, 1500), rng.normal(0, 1, 1500), rng.uniform(0, 1, 1500)], 1)
        self.code = source_from("def land_mask")

    def rays(self, eye, tgt, fov):
        f = normalize(tgt - eye)
        r = normalize(np.cross(f, [0, 1.0, 0]))
        up = np.cross(r, f)
        F = 477 / math.tan(math.radians(fov))
        d = normalize(f[None] + (r[None] * self.u[:, None] + up[None] * self.v[:, None]) / F)
        return d, (eye, f, r, up, F)

    def splat(self, L, Z, cam, P, c, rad_world):
        eye, f, r, up, F = cam
        q = P - eye
        z = q @ f
        ok = z > 0.05
        if not ok.any(): return
        q, z, c = q[ok], z[ok], c[ok]
        px, py = W / 2 + F * (q @ r) / z, CY - F * (q @ up) / z
        rad = np.clip(rad_world[ok] * F / z / CW, 0.6, 4.0)
        dist = np.linalg.norm(q, axis=1)
        cx0, cy0 = (px - OX) / CW, py / CH
        span = int(min(6, np.ceil(rad.max() * 2)))
        for dy in range(-span, span + 1):
            for dx in range(-span, span + 1):
                cx, cy = np.floor(cx0).astype(int) + dx, np.floor(cy0).astype(int) + dy
                okk = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS) & (cy * CH < 955)
                w_ = np.exp(-((cx + 0.5 - cx0) ** 2 + ((cy + 0.5 - cy0) * CH / CW) ** 2) / (2 * rad ** 2))
                okk &= w_ > 0.03
                okk[okk] &= dist[okk] < Z[cy[okk], cx[okk]] + 0.05
                np.add.at(L, (cy[okk], cx[okk]), c[okk] * w_[okk, None])

    def shot_launch(self, t):
        y0 = launch(t)
        follow = smooth(2.5, 6.5, t)
        eye = np.array([3.2 - 1.2 * follow, 0.9 + (y0 - 1.5) * follow * 0.75 + 0.2 * smooth(0, 2.5, t), 7.0 - 1.5 * follow])
        tgt = np.array([0, max(1.9, y0 + 1.2) * (0.4 + 0.6 * smooth(1.5, 4.0, t)) + 1.2 * (1 - smooth(1.5, 4.0, t)), 0])
        shake = 0.04 * smooth(1.0, 1.5, t) * (1 - smooth(4, 6, t))
        eye = eye + shake * np.array([math.sin(t * 61), math.sin(t * 47), 0])
        d, cam = self.rays(eye, tgt, 30)
        o = np.tile(eye, (len(d), 1))
        alt = y0 * 6
        sky_k = np.exp(-alt / 60)
        col = (np.array([0.20, 0.32, 0.55]) * (1 - np.clip(d[:, 1], 0, 1)[:, None]) + np.array([0.05, 0.10, 0.28])) * sky_k * 0.8
        col = col + stars(d, t) * (1 - sky_k)
        depth = np.full(len(d), np.inf)
        sdf = lambda p: np.minimum(rocket_sdf(p, y0), tower_sdf(p))
        hit, T = march(sdf, o, d, steps=90, eps=0.003, tmax=60)
        T[~hit] = np.inf
        tg = np.where(d[:, 1] < -1e-4, eye[1] / np.maximum(-d[:, 1], 1e-4), np.inf)
        flame = np.array([0, y0 - 0.1, 0])
        burn = smooth(1.0, 1.4, t)
        g = np.isfinite(tg) & (tg < T)
        if g.any():
            k = np.flatnonzero(g)
            P = o[k] + d[k] * tg[k, None]
            tile = ((np.mod(P[:, 0], 1.0) < 0.04) | (np.mod(P[:, 2], 1.0) < 0.04))
            base = np.array([0.18, 0.18, 0.2]) * (0.7 + 0.4 * vnoise(P * 2))[:, None] * np.where(tile, 0.6, 1)[:, None]
            dist = np.linalg.norm(P - flame, axis=1)
            col[k] = base * (0.35 * sky_k + 3.0 * burn / (1 + (dist / 1.2) ** 2))[:, None] * np.array([1.0, 0.7, 0.45]) + base * 0.4 * sky_k
            depth[k] = tg[k]
        s = hit & ~g
        if s.any():
            k = np.flatnonzero(s)
            P = o[k] + d[k] * T[k, None]
            n = normals(sdf, P, 0.004)
            isr = rocket_sdf(P, y0) < tower_sdf(P)
            alb = np.where(isr[:, None], np.array([0.85, 0.85, 0.88]), np.array([0.5, 0.18, 0.1]))
            band = isr & (np.abs(np.mod(P[:, 1] - y0, 1.0) - 0.5) < 0.04)
            alb[band] = np.array([0.1, 0.1, 0.12])
            sun = normalize(np.array([0.6, 0.5, 0.6]))
            dist = np.linalg.norm(P - flame, axis=1)
            lit = np.clip(n @ sun, 0, 1)[:, None] * 0.9 + 0.12 + np.array([1.0, 0.6, 0.3]) * (burn * 1.6 / (1 + (dist / 1.0) ** 2))[:, None] * np.clip(-n[:, 1] + 0.5, 0, 1)[:, None]
            ndv = np.clip(-(n * d[k]).sum(1), 0, 1)
            col[k] = alb * lit + 0.3 * (1 - ndv[:, None]) ** 3
            depth[k] = T[k]
        L = np.zeros((ROWS, COLS, 3)); L[self.iy, self.ix] = col
        Z = np.full((ROWS, COLS), np.inf); Z[self.iy, self.ix] = depth
        if burn > 0:
            fr = self.fire
            age = np.mod(fr[:, 0] + t * 2.2, 1.0)
            spread = 0.15 + age * (0.4 + 1.6 * np.exp(-y0 * 0.3))
            ang = fr[:, 1] * 2 * np.pi
            P = np.stack([np.cos(ang) * spread * fr[:, 2], y0 - age * (2.5 + 2.0 * min(y0, 3)), np.sin(ang) * spread * fr[:, 2]], 1)
            ground = P[:, 1] < 0.05
            P[ground, 1] = 0.05 + fr[ground, 3] * 0.3
            P[ground, 0] *= 3 + 4 * fr[ground, 2]
            hot = (1 - age) ** 1.5
            c = (np.array([1.0, 0.95, 0.75]) * hot[:, None] + np.array([1.0, 0.45, 0.1]) * (1 - hot[:, None])) * (0.5 * (1 - age))[:, None] * burn
            self.splat(L, Z, cam, P, c, np.full(len(P), 0.12))
            sm = self.smoke
            age = np.mod(sm[:, 0] + t * 0.35, 1.0) * smooth(1.0, 2.5, t)
            ang = sm[:, 1] * 2 * np.pi
            rr = 0.4 + age * (3.5 + 2 * sm[:, 2])
            P = np.stack([np.cos(ang) * rr, 0.3 + age * (1.2 + 2.5 * sm[:, 3]) * sm[:, 2], np.sin(ang) * rr * 0.6], 1)
            trail = sm[:, 3] > 0.55
            P[trail] = np.stack([0.1 * np.cos(ang[trail]) * (1 + age[trail] * 3), y0 * sm[trail, 0] - 0.5, 0.1 * np.sin(ang[trail]) * (1 + age[trail] * 3)], 1)
            dist = np.linalg.norm(P - flame, axis=1)
            light = 0.08 + 1.4 / (1 + (dist / 1.5) ** 2)
            c = np.array([0.55, 0.5, 0.48]) * (light * 0.11 * (1 - age * 0.6))[:, None] * sky_k + np.array([1.0, 0.5, 0.2]) * (light * 0.05)[:, None]
            self.splat(L, Z, cam, P, c, 0.25 + age * 0.6)
        stage = "liftoff" if t < 3.5 else "max-q"
        return L, Z, [f"stage     {stage}", f"altitude  {alt:6.1f} km", f"velocity  {int((1.1 * max(t - 1.2, 0) + 0.4) * 900):,} m/s"]

    def shot_orbit(self, t):
        s = (t - T_ORBIT) / (T_CRUISE - T_ORBIT)
        spin = 40 + s * 70
        ang = 0.25 + 0.5 * s
        eye = np.array([1.55 * math.sin(ang), 0.35 - 0.2 * s, 1.55 * math.cos(ang)]) * (1.0 + 0.5 * smooth(0.75, 1.0, s))
        tgt = np.array([0.55 - 0.3 * s, 0.25, 0]) * (1 - smooth(0.7, 1.0, s))
        d, cam = self.rays(eye, tgt, 34)
        o = np.tile(eye, (len(d), 1))
        sun = normalize(np.array([math.sin(-0.4 + 1.5 * s), 0.12, -math.cos(-0.4 + 1.5 * s)]))
        col = stars(d, t)
        cs = (d * sun).sum(1)
        col = col + SUNC * (np.exp((cs - 1) * 400) * 3 + np.exp((cs - 1) * 40) * 0.25)[:, None]
        T = sphere_hit(o, d, np.zeros(3), 1.0)
        depth = np.where(np.isfinite(T), T, np.inf)
        k = np.flatnonzero(np.isfinite(T))
        if len(k):
            P = o[k] + d[k] * T[k, None]
            col[k] = earth_color(P, P, d[k], sun, spin, self.mask)
        col = col + atmosphere(o, d, np.zeros(3), 1.0, sun)
        L = np.zeros((ROWS, COLS, 3)); L[self.iy, self.ix] = col
        Z = np.full((ROWS, COLS), np.inf); Z[self.iy, self.ix] = depth
        alt = 408 + 12 * s
        return L, Z, ["stage     orbit", f"altitude  {alt:.0f} km", f"downrange {int(1200 + s * 38000):,} km"]

    def shot_cruise(self, t):
        for name, t0, t1, rad, _ in FLYBYS:
            if t0 <= t < t1 or name == "saturn":
                break
        s = np.clip((t - t0) / (t1 - t0), 0, 1)
        side = -1 if name in ("mars", "saturn") else 1
        dist = rad * (3.2 - 1.2 * math.sin(math.pi * s))
        a = side * (-1.1 + 2.0 * s)
        eye = np.array([dist * math.sin(a), rad * (0.35 if name != "saturn" else 0.55), dist * math.cos(a)])
        d, cam = self.rays(eye, np.array([0, 0, 0.0]), 32)
        o = np.tile(eye, (len(d), 1))
        sun = normalize(np.array([-0.9, 0.15, 0.4]))
        warp = 0.0
        col = stars(d, t, warp)
        T = sphere_hit(o, d, np.zeros(3), rad)
        depth = np.where(np.isfinite(T), T, np.inf)
        k = np.flatnonzero(np.isfinite(T))
        if len(k):
            P = o[k] + d[k] * T[k, None]
            n = P / rad
            rotn = n @ rot_y(t * 0.3).T
            c = planet_color(name, rotn, d[k], sun @ rot_y(t * 0.3).T)
            if name == "saturn":
                tr = -o[k, 1] / np.where(np.abs(d[k, 1]) < 1e-6, 1e-6, d[k, 1])
                Pr = o[k] + d[k] * tr[:, None]
                sh = (np.abs(Pr[:, 1]) < 1e-3) & (tr > 0)
                c *= 1.0
            col[k] = c
        if name == "saturn":
            tr = -o[:, 1] / np.where(np.abs(d[:, 1]) < 1e-6, 1e-6, d[:, 1])
            Pr = o + d * tr[:, None]
            rr = np.hypot(Pr[:, 0], Pr[:, 2]) / rad
            ring = (tr > 0) & (rr > 1.25) & (rr < 2.3) & (tr < depth)
            dens = (0.55 + 0.45 * np.sin(rr * 40)) * (np.abs(rr - 1.95) > 0.04) * np.clip((2.3 - rr) * 4, 0, 1)
            shadow = (sphere_hit(Pr, np.tile(sun, (len(Pr), 1)), np.zeros(3), rad) < np.inf)
            rc = np.array([0.85, 0.75, 0.55]) * (dens * (0.9 - 0.75 * shadow))[:, None]
            col[ring] = col[ring] * 0.3 + rc[ring]
            depth[ring] = tr[ring]
        L = np.zeros((ROWS, COLS, 3)); L[self.iy, self.ix] = col
        Z = np.full((ROWS, COLS), np.inf); Z[self.iy, self.ix] = depth
        if name == "jupiter":
            for m, (mr, sp) in enumerate(((2.4, 0.9), (3.1, 0.6), (3.9, 0.4))):
                a_ = t * sp + m * 2
                P = np.array([[mr * rad * math.cos(a_), 0.05, mr * rad * math.sin(a_)]])
                self.splat(L, Z, cam, P, np.array([[0.7, 0.65, 0.55]]), np.array([0.06]))
        if name == "mars":
            b = self.belt
            P = np.stack([np.cos(b[:, 0] + t * 0.05) * (6 + b[:, 2] * 2), b[:, 1] * 0.25, np.sin(b[:, 0] + t * 0.05) * (6 + b[:, 2] * 2)], 1)
            self.splat(L, Z, cam, P, np.full((len(P), 3), 0.18), np.full(len(P), 0.0))
        fade = min(smooth(t0, t0 + 0.35, t), 1 - smooth(t1 - 0.35, t1, t)) if name != "saturn" else smooth(t0, t0 + 0.35, t)
        L *= fade
        names = {"moon": "the moon", "mars": "mars", "jupiter": "jupiter", "saturn": "saturn"}
        km = {"moon": 384400, "mars": 78340000, "jupiter": 628700000, "saturn": 1275000000}[name]
        return L, Z, [f"stage     cruise", f"flyby     {names[name]}", f"distance  {km:,} km"]

    def image(self, t):
        if t < T_ORBIT:
            L, Z, lines = self.shot_launch(t)
            fade = 1 - smooth(T_ORBIT - 0.5, T_ORBIT, t)
        elif t < T_CRUISE:
            L, Z, lines = self.shot_orbit(t)
            fade = min(smooth(T_ORBIT, T_ORBIT + 0.6, t), 1 - smooth(T_CRUISE - 0.4, T_CRUISE, t))
        else:
            L, Z, lines = self.shot_cruise(t)
            fade = 1 - smooth(DURATION - 0.8, DURATION, t)
        L = L * fade
        lum = L.max(2)
        lvl = np.clip((np.clip(lum, 0, 1.4) ** 0.65 * (len(RAMP) - 1) + (self.noise - 0.5) * 4).astype(int), 0, len(RAMP) - 1)
        solid = np.isfinite(Z)
        lvl = np.where(solid & (lum > 0.02), np.maximum(lvl, 4), lvl)
        chars = RAMP_IDX[lvl]
        faint = lum < 0.05
        chars = np.where(faint & ~solid, np.where(self.noise > 0.985, IDX["."], 0), chars)
        cols = (L * 1.5).astype(np.float32)
        cols[faint & ~solid] = 0.06
        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.75, 5) * 255).astype(np.uint8))
        hud(ImageDraw.Draw(im), t, self.code, lines)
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
