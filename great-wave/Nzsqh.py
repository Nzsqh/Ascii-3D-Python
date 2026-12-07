"""
the great wave (hokusai) in 3d ascii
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
DURATION, TITLE = 20.0, "great wave"
SS = 3                                     # supersampling per letter cell
PIVOT = np.array([390.0, 360.0])           # centre of the barrel of the wave
BASE = 960.0

PAPER = np.array([0.92, 0.84, 0.66])
CLOUD = np.array([0.55, 0.50, 0.45])
DEEP = np.array([0.03, 0.09, 0.30])
PRUSSIAN = np.array([0.10, 0.26, 0.62])
LIGHT = np.array([0.50, 0.70, 0.95])
FOAM = np.array([1.00, 0.98, 0.92])
BOAT = np.array([0.96, 0.84, 0.52])
FUJI = np.array([0.30, 0.38, 0.55])

# the big wave, drawn as one band: its outer surface, then its inner surface back down
OUTER = [(-60, 960), (0, 790), (55, 610), (115, 460), (185, 345), (265, 268), (360, 235), (440, 250),
         (505, 300), (540, 370), (535, 440), (500, 480), (455, 487)]
INNER = [(438, 456), (470, 420), (472, 370), (442, 320), (382, 300), (312, 315), (252, 365), (212, 440),
         (196, 540), (205, 660), (240, 800), (300, 960)]
SMALL = [(400, 960), (470, 880), (530, 822), (585, 800), (640, 812), (700, 860), (780, 960)]

def chaikin(pts, n=3):
    p = np.asarray(pts, float)
    for _ in range(n):
        q = np.empty((len(p) * 2 - 2, 2))
        q[0::2] = 0.75 * p[:-1] + 0.25 * p[1:]
        q[1::2] = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p

def curl(pts, c):
    p = np.asarray(pts, float)
    d = p - PIVOT
    ang = np.degrees(np.arctan2(-d[:, 1], d[:, 0]))
    r = np.hypot(d[:, 0], d[:, 1])
    top = 104.0
    hook = (ang < top) & (p[:, 1] < 520)
    a = np.where(hook, top + (ang - top) * c, ang)
    rr = np.where(hook, r * (0.75 + 0.25 * c), r)
    q = PIVOT + np.stack([np.cos(np.radians(a)) * rr, -np.sin(np.radians(a)) * rr], 1)
    return np.where(hook[:, None], q, p)

def rise(p, g, shift=130):
    p = p.copy()
    p[:, 1] = BASE - (BASE - p[:, 1]) * g
    p[:, 0] -= shift * (1 - g)
    return p

def claw(base, direction, length, width, depth, rng):
    d = direction / (np.linalg.norm(direction) + 1e-9)
    n = np.array([-d[1], d[0]])
    s = np.linspace(0, 1, 7)[:, None]
    bend = n * (length * 0.35 * s ** 2)                          # the fingers hook over
    spine = base + d * length * s + bend
    half = width * (1 - s) ** 0.8
    poly = np.vstack([spine + n * half, (spine - n * half)[::-1]])
    out = [poly]
    if depth > 0:
        tip = spine[-1]
        tang = spine[-1] - spine[-2]
        for k in (-1, 0, 1):
            ang = math.radians(35 * k) + rng.normal(0, 0.15)
            ca, sa = math.cos(ang), math.sin(ang)
            nd = np.array([tang[0] * ca - tang[1] * sa, tang[0] * sa + tang[1] * ca])
            out += claw(tip - d * length * 0.15, nd, length * 0.42, width * 0.5, depth - 1, rng)
    return out

def resample(line, n):
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, line[:, 0]), np.interp(u, s, line[:, 1])], 1)

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(1831)
        self.rng = np.random.default_rng(7)
        self.claw_len = rng.uniform(26, 44, 60)
        self.claw_seed = rng.integers(0, 10**6, 60)
        self.claw_phase = rng.uniform(0, 6.28, 60)
        self.small_len = rng.uniform(12, 22, 26)
        self.spray = rng.uniform(0, 1, (900, 4))
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        self.X, self.Y = OX + (xx + 0.5) * CW, (yy + 0.5) * CH
        self.noise = rng.uniform(0, 1, (ROWS, COLS))
        self.code = source_from("def chaikin")

    # ---- drawing helpers (shapes are drawn 3x finer than the letters, then averaged)
    def canvas(self):
        return Image.new("L", (COLS * SS, ROWS * SS))

    def to_canvas(self, p):
        z = self.zoom
        q = (np.asarray(p, float) - self.zc) * z + self.zc
        return [((x - OX) / CW * SS, y / CH * SS) for x, y in q]

    def coverage(self, im):
        a = np.asarray(im, np.float32) / 255
        return a.reshape(ROWS, SS, COLS, SS).mean((1, 3))

    def image(self, t):
        self.zoom = 1 + 0.07 * smooth(8, 20, t)
        self.zc = np.array([360.0, 560.0])
        g = smooth(1.2, 5.5, t)                                  # the wave rises
        c = smooth(4.2, 8.0, t)                                  # its lip curls over
        breathe = 4 * math.sin(1.1 * t) * smooth(7, 9, t)
        wave_pts = rise(curl(np.vstack([OUTER, INNER]), c), g) + [0, breathe]
        outer = chaikin(wave_pts[:len(OUTER)])
        inner = chaikin(wave_pts[len(OUTER):])
        g2 = smooth(3.0, 7.0, t)
        small = chaikin(rise(np.asarray(SMALL, float), g2, -80) + [0, -breathe * 0.6])

        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)

        # ---- paper sky with a soft band of cloud
        paper = smooth(0, 1.5, t)
        sky_v = (0.32 + 0.10 * np.sin(self.X / 90 + self.Y / 160)) * paper
        band = np.exp(-((self.Y - 190 - 30 * np.sin(self.X / 150 + 0.1 * t)) / 55) ** 2)
        sky_col = PAPER * sky_v[..., None] * (1 - 0.5 * band[..., None]) + CLOUD * (band * 0.35 * paper)[..., None]
        dots = self.noise > 0.35
        chars[dots] = np.where(self.noise[dots] > 0.8, IDX[":"], IDX["."])
        cols[:] = sky_col

        # ---- Mount Fuji, far away in the trough
        im = self.canvas(); d = ImageDraw.Draw(im)
        d.polygon(self.to_canvas([(270, 905), (372, 822), (396, 822), (500, 905)]), fill=255)
        fuji = self.coverage(im)
        im = self.canvas(); d = ImageDraw.Draw(im)
        d.polygon(self.to_canvas([(345, 845), (372, 822), (396, 822), (424, 845), (410, 840), (398, 850),
                                  (386, 838), (374, 852), (362, 840)]), fill=255)
        snow = self.coverage(im)
        a = smooth(0.5, 2.5, t)
        m = fuji > 0.3
        chars[m] = RAMP_IDX[int(0.55 * len(RAMP))]; cols[m] = FUJI * 0.8 * a
        m = snow > 0.3
        chars[m] = IDX["@"]; cols[m] = FOAM * 1.1 * a

        # ---- the small wave on the right
        im = self.canvas(); d = ImageDraw.Draw(im)
        d.polygon(self.to_canvas(small), fill=255)
        sw = self.coverage(im)
        self.paint_water(chars, cols, sw, t, 0.8)
        self.foam_line(chars, cols, small[4:-6], 10 * g2, t)
        top = small[len(small) // 3: len(small) * 2 // 3]
        claws = []
        crest = resample(top, 26)
        for k, p in enumerate(crest):
            claws += claw(p, np.array([-1.0, -0.6]), self.small_len[k] * g2, 4, 0, np.random.default_rng(k))
        self.draw_foam(chars, cols, claws, 1.0)

        # ---- boats riding the waves
        for i, (cx, cy, ang, L, ph) in enumerate([(285, 860, -22, 240, 0.0), (575, 790, 18, 200, 1.7)]):
            bob = 6 * math.sin(1.4 * t + ph)
            a = smooth(2.5 + i, 4 + i, t)
            if a <= 0: continue
            r = math.radians(ang + 3 * math.sin(1.1 * t + ph))
            u = np.array([math.cos(r), math.sin(r)]); n = np.array([-u[1], u[0]])
            s = np.linspace(-1, 1, 30)[:, None]
            spine = np.array([cx, cy + bob]) + u * s * L / 2
            half = 9 * (1 - np.abs(s) ** 3)
            im = self.canvas(); d = ImageDraw.Draw(im)
            d.polygon(self.to_canvas(np.vstack([spine + n * half, (spine - n * half * 0.6)[::-1]])), fill=255)
            bm = self.coverage(im) > 0.3
            chars[bm] = IDX["="]; cols[bm] = BOAT * a
            for k in range(8):                                  # the rowers, heads down
                q = np.array([cx, cy + bob]) + u * (-L * 0.35 + k * L * 0.1) - n * 11
                ix, iy = cells(np.array([q[0] * self.zoom - self.zc[0] * (self.zoom - 1)]),
                               np.array([q[1] * self.zoom - self.zc[1] * (self.zoom - 1)]))
                if 0 <= iy[0] < ROWS and 0 <= ix[0] < COLS:
                    chars[iy[0], ix[0]] = IDX["o"]; cols[iy[0], ix[0]] = np.array([0.35, 0.4, 0.6]) * a

        # ---- the great wave
        im = self.canvas(); d = ImageDraw.Draw(im)
        d.polygon(self.to_canvas(np.vstack([outer, inner])), fill=255)
        wm = self.coverage(im)
        self.paint_water(chars, cols, wm, t, 1.0)
        crest = outer[int(len(outer) * 0.33):]                  # the upper surface and the lip
        self.foam_line(chars, cols, crest, 16 * g, t)
        pts = resample(crest, 60)
        tang = np.gradient(pts, axis=0)
        normal = np.stack([tang[:, 1], -tang[:, 0]], 1)          # points outwards (away from the barrel)
        claws = []
        grow = c * g
        for k, p in enumerate(pts[6:], 6):
            if grow <= 0: break
            f = k / len(pts)
            L = self.claw_len[k] * grow * (0.6 + 0.6 * f) * (0.9 + 0.1 * math.sin(3 * t + self.claw_phase[k]))
            dirn = normal[k] / (np.linalg.norm(normal[k]) + 1e-9) + tang[k] / (np.linalg.norm(tang[k]) + 1e-9) * 0.9
            claws += claw(p, dirn, L, 7 * grow + 1, 1, np.random.default_rng(self.claw_seed[k]))
        self.draw_foam(chars, cols, claws, 1.0)
        self.tips = pts[6:]

        # ---- spray drifting down from the claws
        if c > 0.3:
            sp = self.spray
            life = (t * 0.45 + sp[:, 0]) % 1
            src = self.tips[(sp[:, 1] * len(self.tips)).astype(int)]
            x = src[:, 0] + (sp[:, 2] - 0.3) * 120 * life
            y = src[:, 1] + 260 * life ** 1.7 * (0.4 + sp[:, 3])
            z = (np.stack([x, y], 1) - self.zc) * self.zoom + self.zc
            ix, iy = cells(z[:, 0], z[:, 1])
            ok = (ix >= 0) & (ix < COLS) & (iy >= 0) & (iy < int(950 / CH))
            f = (1 - life[ok]) * smooth(0.3, 0.7, c)
            chars[iy[ok], ix[ok]] = np.where(sp[ok, 3] > 0.7, IDX["o"], IDX["·"])
            cols[iy[ok], ix[ok]] = FOAM[None] * f[:, None]

        # ---- foreground chop
        fg = self.Y > 905 + 10 * np.sin(self.X / 40 + 1.3 * t)
        fg &= self.Y < 955
        ch = 0.5 + 0.5 * np.sin(self.X / 22 - 1.8 * t + np.sin(self.Y / 9))
        chars[fg] = np.where(ch[fg] > 0.85, IDX["@"], IDX["~"])
        cols[fg] = np.where((ch[fg] > 0.85)[:, None], FOAM * 0.9, PRUSSIAN * (0.5 + 0.6 * ch[fg, None]))

        chars[int(955 / CH):] = 0
        im = Image.fromarray((glow(to_pixels(chars, cols), 0.55, 5) * 255).astype(np.uint8))
        hud(ImageDraw.Draw(im), t, self.code, [])
        return np.asarray(im)

    def paint_water(self, chars, cols, cover, t, k):
        m = cover > 0.35
        depth = np.zeros(cover.shape)
        cur = m.copy()
        for i in range(14):                                       # distance from the surface, in letters
            depth += cur
            cur = cur & np.roll(cur, 1, 0) & np.roll(cur, -1, 0) & np.roll(cur, 1, 1) & np.roll(cur, -1, 1)
        v = np.clip(depth / 14, 0, 1)
        lines = (np.sin(depth * 1.25 - 0.8 * t) > 0.72) & (depth < 9)
        col = LIGHT * (1 - v[..., None]) + DEEP * v[..., None]
        col = np.where(lines[..., None], LIGHT * 0.6 + FOAM * 0.5, col)
        lum = 0.35 + 0.65 * (1 - v)
        chars[m] = np.where(lines[m], IDX["~"], RAMP_IDX[np.clip((lum[m] * 0.8 * (len(RAMP) - 1)).astype(int), 10, len(RAMP) - 1)])
        cols[m] = col[m] * k

    def foam_line(self, chars, cols, line, width, t):
        if width < 1: return
        im = self.canvas(); d = ImageDraw.Draw(im)
        d.line(self.to_canvas(line), fill=255, width=max(1, int(width * SS / CW)), joint="curve")
        m = self.coverage(im) > 0.35
        chars[m] = np.where(self.noise[m] > 0.5, IDX["@"], IDX["O"])
        cols[m] = FOAM * (0.9 + 0.15 * self.noise[m, None])

    def draw_foam(self, chars, cols, polys, k):
        if not polys: return
        im = self.canvas(); d = ImageDraw.Draw(im)
        for p in polys:
            d.polygon(self.to_canvas(p), fill=255)
        cov = self.coverage(im)
        m = cov > 0.3
        chars[m] = np.where(cov[m] > 0.75, IDX["@"], np.where(cov[m] > 0.5, IDX["o"], IDX["*"]))
        cols[m] = FOAM * (0.75 + 0.35 * cov[m, None]) * k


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
