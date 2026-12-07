"""
blocky player (red team) defending his bed
all of it is just text characters, drawn with numpy + pillow

    pip install numpy pillow
    python Nzsqh.py            preview window (renders first, then plays)
    python Nzsqh.py --save     writes Nzsqh.mp4 (pip install imageio-ffmpeg)
"""
import argparse, io, math, re, shutil, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

TITLE = "PROTECT THE BED"
SUBTITLE = "red team · last bed standing"
FINAL = "GG"
SUB_END = "bed still standing."
SIGNATURE = "@you · 2026"

SKIN = (1.0, 0.80, 0.66)
HAIR = (0.22, 0.12, 0.05)
HEADBAND = (0.92, 0.12, 0.15)
EYE_WHITE, IRIS, LIPS = (1.3, 1.3, 1.35), (0.05, 0.12, 0.45), (0.62, 0.28, 0.28)
TUNIC, BELT, GOLD = (0.80, 0.12, 0.14), (0.32, 0.19, 0.08), (1.0, 0.80, 0.25)
PANTS, BOOTS = (0.22, 0.22, 0.30), (0.10, 0.09, 0.11)
WOOD, BLADE, GRIP = (0.62, 0.44, 0.24), (0.65, 0.93, 1.0), (0.42, 0.25, 0.10)
SHEET, PILLOW = (0.86, 0.12, 0.15), (0.96, 0.96, 0.98)

W, H, FPS, DURATION = 720, 1280, 30, 21.0
T_SWORD, T_TITLE, T_OUTRO = 6.0, 7.6, 18.3
T_HITS = (15.6, 16.4, 17.2)
SCALE, DIST, CX, CY, YMID = 12.5, 240.0, W / 2, 505.0, 12.0

def typeface(size, bold=False):
    names = ["DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc"] if bold else []
    names += ["DejaVuSansMono.ttf", "consola.ttf", "Consolas.ttf", "Menlo.ttc", "cour.ttf",
             "LiberationMono-Regular.ttf", "Courier New.ttf"]
    for name in names:
        for folder in ["", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/",
                        "/System/Library/Fonts/", "/Library/Fonts/", "/usr/share/fonts/truetype/liberation/"]:
            try:
                return ImageFont.truetype(folder + name, size)
            except OSError:
                pass
    return ImageFont.load_default()

FONT_HUD, FONT_TITLE, FONT_SUB, FONT_GG = typeface(14), typeface(44, True), typeface(18), typeface(130, True)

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

def noise(x, y, z):
    h = np.sin(np.floor(x) * 12.9898 + np.floor(y) * 78.233 + np.floor(z) * 37.719) * 43758.5453
    return h - np.floor(h)

def halo(img, force=0.8):
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    p = p.filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR)
    img = img + force * np.asarray(p, np.float32) / 255
    return 1 - np.exp(-1.3 * img)

class Grid:
    def __init__(self, cw, ch, size, glyphs):
        self.cw, self.ch = cw, ch
        self.cols, self.rows = W // cw, H // ch
        self.ox = (W - self.cols * cw) // 2
        self.glyphs = " " + "".join(sorted(set(glyphs) - {" "}))
        self.idx = {c: i for i, c in enumerate(self.glyphs)}
        f = typeface(size)
        self.atlas = np.zeros((len(self.glyphs), ch, cw), np.float32)
        for i, c in enumerate(self.glyphs):
            im = Image.new("L", (cw, ch))
            ImageDraw.Draw(im).text((cw / 2, ch / 2), c, font=f, fill=255, anchor="mm")
            self.atlas[i] = np.asarray(im) / 255.0

    def cells(self, px, py):
        return np.floor((px - self.ox) / self.cw).astype(int), np.floor(py / self.ch).astype(int)

    def nearest(self, ix, iy, z):
        ok = (ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows)
        sort_key = iy[ok] * self.cols + ix[ok]
        order = np.lexsort((-z[ok], sort_key))
        _, first = np.unique(sort_key[order], return_index=True)
        return np.flatnonzero(ok)[order[first]]

    def pixels(self, glyph, colour):
        img = self.atlas[glyph][..., None] * colour[:, :, None, None, :]
        img = img.transpose(0, 2, 1, 3, 4).reshape(self.rows * self.ch, self.cols * self.cw, 3)
        canvas = np.zeros((H, W, 3), np.float32)
        canvas[:self.rows * self.ch, self.ox:self.ox + self.cols * self.cw] = img
        return canvas

RAMP = " .'`,:;~-+=<>ivxnuo*cezsaw#%&8@B$"
DENSE = "#%&8@B$"
G = Grid(5, 9, 9, RAMP + "*·+✦")
RAMP_IDX = np.array([G.idx[c] for c in RAMP])
DENSE_IDX = np.array([G.idx[c] for c in DENSE])

def box(o, t, tint, res, section, elem, edge=0.5, dark=0.6, emissive=0.0):
    o, t = np.array(o, float), np.array(t, float)
    P, N, E = [], [], []
    for a in range(3):
        u, v = [k for k in range(3) if k != a]
        bare, nv = max(1, int(round(t[u] * res))), max(1, int(round(t[v] * res)))
        iu, iv = np.meshgrid((np.arange(bare) + 0.5) / bare * t[u], (np.arange(nv) + 0.5) / nv * t[v], indexing="ij")
        iu, iv = iu.ravel(), iv.ravel()
        e = np.minimum(np.minimum(iu, t[u] - iu), np.minimum(iv, t[v] - iv))
        for s in (0, 1):
            p = np.zeros((len(iu), 3)); p[:, u] = o[u] + iu; p[:, v] = o[v] + iv; p[:, a] = o[a] + s * t[a]
            n = np.zeros((len(iu), 3)); n[:, a] = 1 if s else -1
            P.append(p); N.append(n); E.append(e)
    P, N, E = np.concatenate(P), np.concatenate(N), np.concatenate(E)
    q = P - N * 0.01
    C = tint(q[:, 0], q[:, 1], q[:, 2], N) if callable(tint) else np.tile(np.array(tint, float), (len(P), 1))
    C = C * (0.92 + 0.16 * noise(q[:, 0], q[:, 1], q[:, 2]))[:, None]
    return dict(P=P, N=N, C=C, shadow=np.where(E < edge, dark, 1.0), section=np.full(len(P), section),
                elem=np.full(len(P), elem), em=np.full(len(P), emissive))

def flat(n, c):
    return np.tile(np.array(c, float), (n, 1))

def c_head(x, y, z, N):
    c = flat(len(x), SKIN)
    col, row = np.floor(x + 4), 31 - np.floor(y)
    av, ar, side, top = N[:, 2] > 0.5, N[:, 2] < -0.5, np.abs(N[:, 0]) > 0.5, N[:, 1] > 0.5
    c[row <= 0] = HAIR
    c[ar & (row <= 6)] = HAIR
    c[side & ((z < 1) & (row <= 5) | (row <= 2))] = HAIR
    c[av & (row == 2) & ((col <= 1) | (col == 5))] = HAIR
    c[row == 1] = HEADBAND
    c[ar & (row >= 2) & (row <= 3) & (col == 4)] = HEADBAND
    c[top] = HAIR
    c[av & (row == 3) & ((col == 1) | (col == 6))] = EYE_WHITE
    c[av & (row == 3) & ((col == 2) | (col == 5))] = IRIS
    c[av & (row == 5) & ((col == 3) | (col == 4))] = LIPS
    return c

def c_body(x, y, z, N):
    c = flat(len(x), TUNIC)
    av, yy, xx = N[:, 2] > 0.5, np.floor(y), np.floor(x)
    c[yy == 12] = np.array(TUNIC) * 0.7
    c[yy == 15] = BELT
    c[av & (yy == 15) & ((xx == -1) | (xx == 0))] = GOLD
    c[av & (yy >= 22) & ((xx == -1) | (xx == 0))] = SKIN
    c[av & (yy == 23) & ((xx == -2) | (xx == 1))] = SKIN
    return c

def c_arm(x, y, z, N):
    c = flat(len(x), SKIN)
    yy = np.floor(y)
    c[yy >= 19] = TUNIC
    c[yy == 19] = np.array(TUNIC) * 0.7
    c[yy <= 12] = np.array(SKIN) * 0.88
    return c

def c_leg(x, y, z, N):
    c = flat(len(x), PANTS)
    yy = np.floor(y)
    c[yy <= 2] = BOOTS
    c[yy == 3] = BELT
    return c

def c_plank(x, y, z, N):
    c = flat(len(x), WOOD)
    zz, xx = np.floor(z), np.floor(x)
    top = np.abs(N[:, 1]) > 0.5
    tip = np.mod(xx + np.mod(np.floor(zz / 4), 2) * 8, 16) == 0
    c[top & ((np.mod(zz, 4) == 0) | tip)] *= 0.6
    c[~top & (np.mod(np.floor(y), 4) == 0)] *= 0.6
    return c

def c_mattress(x, y, z, N):
    c = flat(len(x), SHEET)
    zz = np.floor(z)
    c[zz < -30] = PILLOW
    c[zz == -30] = np.array(SHEET) * 0.65
    c[(np.abs(N[:, 1]) < 0.5) & (np.floor(y) == 4) & (zz >= -30)] *= 0.8
    return c

def scene():
    pieces, starts = [], []
    def elem(t):
        starts.append(t); return len(starts) - 1
    for k, (i, j) in enumerate([(1, 1), (1, 2), (0, 1), (2, 1), (1, 0), (0, 2), (2, 2), (0, 0), (2, 0)]):
        pieces.append(box((-24 + 16 * i, -16, -40 + 16 * j), (16, 16, 16), c_plank, 2, 0, elem(0.9 + 0.17 * k), 0.6, 0.55))
    e = elem(3.4)
    pieces.append(box((-8, 0, -38), (16, 4, 32), np.array(WOOD) * 0.8, 2, 0, e, 0.5, 0.6))
    pieces.append(box((-8, 4, -38), (16, 5, 32), c_mattress, 2, 0, e, 0.4, 0.75))
    pieces.append(box((-4, 0, -2), (4, 12, 4), c_leg, 3, 1, elem(4.1), 0.3, 0.8))
    pieces.append(box((0, 0, -2), (4, 12, 4), c_leg, 3, 1, elem(4.25), 0.3, 0.8))
    pieces.append(box((-4, 12, -2), (8, 12, 4), c_body, 3, 1, elem(4.5), 0.3, 0.8))
    pieces.append(box((-8, 12, -2), (4, 12, 4), c_arm, 3, 4, elem(4.75), 0.3, 0.8))
    pieces.append(box((4, 12, -2), (4, 12, 4), c_arm, 3, 3, elem(4.9), 0.3, 0.8))
    pieces.append(box((-4, 24, -4), (8, 8, 8), c_head, 3, 2, elem(5.25), 0.3, 0.8))
    e = elem(T_SWORD)
    pieces.append(box((5.5, 12.5, -1.5), (1, 1, 4.5), GRIP, 3, 3, e, 0.2, 0.8))
    pieces.append(box((5.5, 11, 3), (1, 4, 1), GOLD, 3, 3, e, 0.2, 0.8, 0.25))
    pieces.append(box((5.75, 12, 4), (0.5, 2, 12), BLADE, 3, 3, e, 0.3, 0.7, 0.55))
    pieces.append(box((5.75, 12.5, 16), (0.5, 1, 1.5), BLADE, 3, 3, e, 0.3, 0.7, 0.55))
    S = {k: np.concatenate([m[k] for m in pieces]) for k in pieces[0]}
    S["t0"] = np.array(starts)[S["elem"]]
    S["sword"] = S["elem"] == e
    S["t0"][S["sword"]] += 0.7 * (S["P"][S["sword"], 2] + 1.5) / 19.5
    S["blocks"] = len([d for d in starts if d < 3.3])
    return S

PIVOTS = {2: np.array([0, 24, 0.]), 3: np.array([6, 22, 0.]), 4: np.array([-6, 22, 0.])}
BLADE_TIP = np.array([[6, 13, 17.5]])

def arm_curve(t):
    a = -22 + 3 * math.sin(2.1 * t)
    for ts in T_HITS:
        u = t - ts
        if 0 <= u < 0.22:   a = -22 + (-165 + 22) * smooth(0, 0.22, u)
        elif u < 0.32:      a = -165 + 170 * smooth(0.22, 0.32, u)
        elif u < 0.75:      a = 5 - 27 * smooth(0.32, 0.75, u)
    return a

def rotations(t):
    hit = max([smooth(ts - 0.1, ts + 0.2, t) * (1 - smooth(ts + 0.5, ts + 0.8, t)) for ts in T_HITS])
    return {2: rot_x(math.radians(-8 * hit)) @ rot_y(math.radians(10 * math.sin(0.7 * t))),
            3: rot_x(math.radians(arm_curve(t))),
            4: rot_x(math.radians(4 * math.sin(2.1 * t + math.pi) + 18 * hit))}

def place(P, N, section, t):
    P, N = P.copy(), N.copy()
    for p, R in rotations(t).items():
        m = section == p
        P[m] = (P[m] - PIVOTS[p]) @ R.T + PIVOTS[p]; N[m] = N[m] @ R.T
    P[section >= 1, 1] += 0.25 * math.sin(2.4 * t)
    return P, N

def camera(t):
    lace = 35 - 15 * smooth(0, 6, t) + 360 * smooth(6.5, 14.5, t) + 30 * smooth(14.6, 15.4, t)
    return rot_x(math.radians(18)) @ rot_y(math.radians(lace))

def project(Q):
    s = SCALE * DIST / (DIST - Q[:, 2])
    return CX + Q[:, 0] * s, CY - (Q[:, 1] - YMID) * s

PIVOT_SCENE = np.array([0, 0, -6.])

class Video:
    def __init__(self):
        self.S = scene()
        rng = np.random.default_rng(7)
        self.rng = np.random.default_rng(3)
        self.stars = (rng.integers(0, G.rows, 300), rng.integers(0, G.cols, 300),
                        rng.uniform(0, 6.28, 300), rng.choice(list("..·+*"), 300))
        self.sparks = [(rng.normal(0, 1, (28, 3)) * [1, 0.8, 1], rng.uniform(0.5, 1, 28)) for _ in T_HITS]
        src = open(__file__, encoding="utf-8").read().splitlines()
        start = next(i for i, l in enumerate(src) if l.startswith("def box"))
        self.code = [l for l in src[start:] if l.strip()]

    def image(self, t):
        S = self.S
        age = t - S["t0"]
        visible = age >= 0
        P, N = place(S["P"][visible], S["N"][visible], S["section"][visible], t)
        age, C, sword = age[visible], S["C"][visible], S["sword"][visible]
        fall = ~sword
        e = np.clip(age / 0.45, 0, 1)
        P[:, 1] += np.where(fall, 70 * (1 - e) ** 3, 0)
        M = camera(t)
        Q = (P - PIVOT_SCENE) @ M.T
        Nv = N @ M.T
        face = Nv[:, 2] > -0.05
        L = normalize(np.array([-0.45, 0.75, 0.55]))
        lum = (0.32 + 0.78 * np.clip(Nv @ L, 0, 1)) * S["shadow"][visible] + S["em"][visible] * (0.7 + 0.3 * math.sin(5 * t))
        colour = C * lum[:, None] * 1.35
        luma = np.clip(colour @ np.array([0.3, 0.55, 0.15]), 0, 1) ** 0.55
        glyph = RAMP_IDX[np.clip((luma * (len(RAMP) - 1)).astype(int), 5, len(RAMP) - 1)]

        in_air = fall & (age < 0.45)
        glyph[in_air] = DENSE_IDX[self.rng.integers(0, len(DENSE), in_air.sum())]
        f = np.clip(1 - (age - 0.45) / 0.35, 0, 1) * fall * (age >= 0.45)
        colour = colour * (1 - f[:, None]) + np.array([1.4, 0.55, 0.55]) * f[:, None]
        g = np.clip(1 - age / 0.35, 0, 1) * sword
        colour = colour * (1 - g[:, None]) + np.array([1.2, 1.5, 1.6]) * g[:, None]
        glyph[sword & (age < 0.2)] = G.idx["*"]

        px, py = project(Q[face])
        ix, iy = G.cells(px, py)
        sel = G.nearest(ix, iy, Q[face, 2])
        G_car = np.zeros((G.rows, G.cols), int)
        G_coul = np.zeros((G.rows, G.cols, 3), np.float32)
        G_car[iy[sel], ix[sel]] = glyph[face][sel]
        G_coul[iy[sel], ix[sel]] = colour[face][sel]
        self.letters = len(sel)

        self.effects(G_car, G_coul, t, M)
        er, ec, ph, ch = self.stars
        empty = G_car[er, ec] == 0
        G_car[er[empty], ec[empty]] = [G.idx[c] for c in ch[empty]]
        G_coul[er[empty], ec[empty]] = (0.1 + 0.12 * np.sin(1.7 * t + ph[empty]))[:, None] * np.array([0.9, 0.8, 1.0])

        im = Image.fromarray((halo(G.pixels(G_car, G_coul)) * 255).astype(np.uint8))
        self.texts(ImageDraw.Draw(im), t)
        return im

    def place_letters(self, G_car, G_coul, Pw, M, c, tint):
        px, py = project((Pw - PIVOT_SCENE) @ M.T)
        ix, iy = G.cells(px, py)
        ok = (ix >= 0) & (ix < G.cols) & (iy >= 0) & (iy < G.rows)
        G_car[iy[ok], ix[ok]] = np.broadcast_to(c, ok.shape)[ok]
        G_coul[iy[ok], ix[ok]] = np.asarray(tint)[ok] if np.ndim(tint) == 2 else tint

    def effects(self, G_car, G_coul, t, M):
        part = np.array([3])
        for k, ts in enumerate(T_HITS):
            u = t - ts
            if 0.18 <= u < 0.55:
                tt = np.linspace(max(ts + 0.18, t - 0.16), min(t, ts + 0.34), 40)
                pts = np.concatenate([place(BLADE_TIP, BLADE_TIP * 0, part, x)[0] for x in tt])
                fade = np.clip(1 - (t - tt) / 0.2, 0, 1)[:, None] * max(0.0, 1 - (u - 0.34) / 0.2 if u > 0.34 else 1)
                self.place_letters(G_car, G_coul, pts, M, G.idx["*"], np.array([1.3, 1.5, 1.7]) * fade)
            if 0.3 <= u < 1.1:
                impact = place(BLADE_TIP, BLADE_TIP * 0, part, ts + 0.32)[0][0]
                v, vel = self.sparks[k]
                a = u - 0.3
                pts = impact + v * vel[:, None] * a * 28 + np.array([0, -30 * a * a, 0])
                fade = max(0.0, 1 - a / 0.8)
                c = np.where(np.arange(28) % 3 == 0, G.idx["✦"], G.idx["+"])
                self.place_letters(G_car, G_coul, pts, M, c, np.tile([1.6 * fade, 1.2 * fade, 0.5 * fade], (28, 1)))

    def texts(self, dr, t):
        grey = (125, 120, 130)
        dr.text((16, 34), "Nzsqh.py · red team", font=FONT_HUD, fill=(140, 130, 140))
        dr.ellipse([W - 108, 37, W - 100, 45], fill=(235, 90, 95))
        dr.text((W - 16, 34), f"t {t:05.2f}s", font=FONT_HUD, fill=(235, 90, 95), anchor="ra")
        a = smooth(T_TITLE, T_TITLE + 0.1, t) * (1 - smooth(14.2, 14.8, t))
        if a > 0:
            n = int((t - T_TITLE) * 18)
            dr.text((W / 2, 150), TITLE[:n], font=FONT_TITLE, fill=(int(255 * a),) * 3, anchor="mm")
            if n > len(TITLE):
                b = smooth(0, 0.6, t - T_TITLE - len(TITLE) / 18) * a
                dr.text((W / 2, 196), SUBTITLE, font=FONT_SUB, fill=(int(235 * b), int(95 * b), int(100 * b)), anchor="mm")
        if t >= T_OUTRO:
            b = smooth(T_OUTRO, T_OUTRO + 0.35, t)
            size = 1 + 0.4 * (1 - b)
            f = typeface(int(130 * size), True)
            dr.text((W / 2, 170), FINAL, font=f, fill=(int(255 * b), int(70 * b), int(80 * b)), anchor="mm")
            c = smooth(T_OUTRO + 0.5, T_OUTRO + 1.0, t)
            dr.text((W / 2, 262), SUB_END, font=FONT_SUB, fill=(int(220 * c),) * 3, anchor="mm")
        y = 965
        state = "building" if t < 5.5 else "ARMED" if t < T_HITS[0] else "FIGHTING" if t < T_OUTRO else "VICTORY"
        dr.text((16, y), SIGNATURE, font=FONT_HUD, fill=grey)
        dr.text((16, y + 22), f"team RED · bed ALIVE · {state}", font=FONT_HUD, fill=grey)
        dr.text((16, y + 44), f"blocks {self.S['blocks']:>2}   letters {self.letters:,}", font=FONT_HUD, fill=grey)
        dr.text((8, y + 76), "py Nzsqh.py", font=FONT_HUD, fill=(175, 170, 180))
        dr.text((W - 8, y + 76), f"running · {FPS} fps", font=FONT_HUD, fill=(110, 105, 112), anchor="ra")
        dr.line([(0, y + 100), (W, y + 100)], fill=(46, 38, 42))
        remaining, lines = int(t * 45), []
        for l in self.code:
            if remaining <= 0: break
            lines.append(l[:remaining]); remaining -= len(l) + 1
        start = max(0, len(lines) - 7)
        for k, l in enumerate(lines[start:]):
            yy = y + 110 + k * 24
            dr.text((10, yy), f"{start + k + 1:3d}", font=FONT_HUD, fill=(72, 64, 70))
            x = 52
            for word in re.split(r"(\W)", l):
                if not word: continue
                c = (235, 95, 105) if word in KEYWORDS else (120, 160, 220) if word[:1].isdigit() else (168, 162, 170)
                dr.text((x, yy), word, font=FONT_HUD, fill=c); x += FONT_HUD.getlength(word)
            if k == len(lines[start:]) - 1 and int(t * 3) % 2 == 0:
                dr.rectangle([x + 1, yy + 2, x + 8, yy + 17], fill=(235, 95, 105))

KEYWORDS = {"def", "for", "in", "return", "if", "else", "elif", "import", "np", "range", "not", "class", "self"}

_VIDEO, _SIZE = None, None

def _init_worker(size):
    global _VIDEO, _SIZE
    _VIDEO, _SIZE = Video(), size

def _compute(i):
    im = _VIDEO.image(i / FPS)
    if _SIZE is None:
        return im.tobytes()
    buffer = io.BytesIO()
    im.resize(_SIZE, Image.BILINEAR).save(buffer, "JPEG", quality=92)
    return buffer.getvalue()

def render_parallel(size):
    import multiprocessing as mp
    n = int(DURATION * FPS)
    cores = max(1, (mp.cpu_count() or 2) - 1)
    pool = mp.get_context("spawn").Pool(cores, _init_worker, (size,))
    return n, cores, pool.imap(_compute, range(n), chunksize=4)

def window():
    import threading
    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title("bedwars")
    root.configure(bg="black")
    scl = min(1.0, (root.winfo_screenheight() - 120) / H)
    size = (int(W * scl), int(H * scl))
    empty = tk.PhotoImage(width=1, height=1)
    zone = tk.Label(root, bg="black", fg="#eb5f69", bd=0, font=("Consolas", 14),
                    width=size[0], height=size[1], image=empty, compound="center")
    zone.image = empty
    zone.pack()
    n, cores, stream = render_parallel(size)
    frames, origin = [], time.time()
    threading.Thread(target=lambda: [frames.append(b) for b in stream], daemon=True).start()
    state = {"lecture": None}

    def far_enough():
        done = len(frames)
        if done >= n: return True
        if done < 30: return False
        speed = done / (time.time() - origin)
        return done >= n * (1 - speed / FPS) * 1.1 + 30

    def next_frame():
        if state["lecture"] is None:
            if not far_enough():
                zone.configure(text=f"rendering...  {100 * len(frames) // n}%\n\n({cores} cores working)")
                root.after(100, next_frame); return
            state["lecture"] = time.time()
            zone.configure(text="")
        i = int((time.time() - state["lecture"]) * FPS)
        if i >= n + 2 * FPS:
            state["lecture"], i = time.time(), 0
        i = min(i, n - 1)
        if i >= len(frames):
            state["lecture"] += 1 / FPS
            i = len(frames) - 1
        photo = ImageTk.PhotoImage(Image.open(io.BytesIO(frames[i])))
        zone.configure(image=photo); zone.image = photo
        root.after(5, next_frame)

    root.bind("<Escape>", lambda e: root.destroy())
    root.after(50, next_frame)
    root.mainloop()
    import os
    os._exit(0)

def export(name):
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg") or sys.exit("need ffmpeg for the video:  pip install imageio-ffmpeg")
    proc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", name],
                            stdin=subprocess.PIPE)
    n, cores, stream = render_parallel(None)
    for i, b in enumerate(stream):
        proc.stdin.write(b)
        print(f"\rframe {i + 1}/{n}  ({cores} cores)", end="", flush=True)
    proc.stdin.close(); proc.wait()
    print(f"\nsaved -> {name}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", nargs="?", const="bedwars.mp4")
    a = ap.parse_args()
    export(a.save) if a.save else window()
