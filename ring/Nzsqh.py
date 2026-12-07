"""
diamond ring that builds itself letter by letter and spins
all of it is just text characters, drawn with numpy + pillow

    pip install numpy pillow pygame
    python Nzsqh.py            preview window (renders first, then plays)
    python Nzsqh.py --save     writes Nzsqh.mp4 (pip install imageio-ffmpeg)
"""
import argparse, math, re, shutil, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS, DURATION = 720, 1280, 30, 14.0
CW, CH = 7, 13
COLS, ROWS = W // CW, H // CH
OX, OY = (W - COLS * CW) // 2, 2
SIGNATURE = "@you · 2026"
MESSAGE = ""

RING_COL = np.array([0.93, 0.91, 0.96])
DIAMOND_COL = np.array([0.86, 0.93, 1.00])
PINK_COL = np.array([1.00, 0.45, 0.70])

LEVELS = [".,:'`", ";-~=+<>", "()[]{}|/\\", "aeonuvxzcsr", "$&8%#@B0QS"]
EXTRA = "+*·x|/\\-_♥●°"

def find_font(size):
    for name in ["DejaVuSansMono.ttf", "consola.ttf", "Consolas.ttf", "Menlo.ttc",
                "LiberationMono-Regular.ttf", "cour.ttf", "Courier New.ttf"]:
        for base in ["", "/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/",
                     "/System/Library/Fonts/", "/Library/Fonts/",
                     "/usr/share/fonts/truetype/liberation/"]:
            try:
                return ImageFont.truetype(base + name, size)
            except OSError:
                pass
    return ImageFont.load_default()

FONT = find_font(12)
FONT_HUD = find_font(14)
FONT_MSG = find_font(26)

CARS = " " + "".join(sorted(set("".join(LEVELS) + EXTRA)))
IDX = {c: i for i, c in enumerate(CARS)}

def build_atlas():
    g = np.zeros((len(CARS), CH, CW), np.float32)
    for i, c in enumerate(CARS):
        im = Image.new("L", (CW, CH))
        ImageDraw.Draw(im).text((CW / 2, CH / 2), c, font=FONT, fill=255, anchor="mm")
        g[i] = np.asarray(im) / 255.0
    return g

ATLAS = build_atlas()
LMAX = max(len(s) for s in LEVELS)
LUT = np.array([[IDX[s[k % len(s)]] for k in range(LMAX)] for s in LEVELS])
LONG = np.array([len(s) for s in LEVELS])

def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

def band():
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 900, endpoint=False),
                       np.linspace(0, 2 * np.pi, 48, endpoint=False))
    u, v = u.ravel(), v.ravel()
    a, b = 0.085, 0.16
    er = np.stack([np.cos(u), np.sin(u), 0 * u], 1)
    ez = np.array([0, 0, 1.0])
    P = er * (1 + a * np.cos(v))[:, None] + ez * (b * np.sin(v))[:, None]
    N = normalize(er * (np.cos(v) / a)[:, None] + ez * (np.sin(v) / b)[:, None])
    from_bottom = np.abs((u + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi) / np.pi
    birth = 0.3 + 2.7 * from_bottom
    return P, N, birth

def tube(a, b, r, n=160, m=12):
    s, w = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 2 * np.pi, m, endpoint=False))
    s, w = s.ravel(), w.ravel()
    d = normalize(b - a)
    e1 = normalize(np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0]))
    e2 = np.cross(d, e1)
    off = np.cos(w)[:, None] * e1 + np.sin(w)[:, None] * e2
    return a + s[:, None] * (b - a) + r * off, off

def crown_y(y0, rc, rt, n=260, m=10):
    w, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False),
                       np.linspace(0, 2 * np.pi, m, endpoint=False))
    w, v = w.ravel(), v.ravel()
    er = np.stack([np.cos(w), 0 * w, np.sin(w)], 1)
    ey = np.array([0, 1.0, 0])
    off = er * np.cos(v)[:, None] + ey * np.sin(v)[:, None]
    return er * rc + ey * y0 + rt * off, off

YC, YG, YT = 1.12, 1.45, 1.60
GR, TR = 0.30, 0.17

def diamond():
    P, N, F = [], [], []
    for (y0, y1, r0, r1, nf, sign) in [(YC, YG, 0, GR, 8, -1), (YG, YT, GR, TR, 16, 1)]:
        s, phi = np.meshgrid(np.linspace(0, 1, 70), np.linspace(0, 2 * np.pi, 260, endpoint=False))
        s, phi = s.ravel(), phi.ravel()
        k = np.round(phi / (2 * np.pi / nf))
        phq = k * 2 * np.pi / nf
        poly = np.cos(np.pi / nf) / np.cos(phi - phq)
        r = (r0 + (r1 - r0) * s) * poly
        y = y0 + (y1 - y0) * s
        P.append(np.stack([r * np.cos(phi), y, r * np.sin(phi)], 1))
        d = np.stack([np.cos(phq), 0 * phq, np.sin(phq)], 1)
        ri0, ri1 = r0 * np.cos(np.pi / nf), r1 * np.cos(np.pi / nf)
        if sign < 0:
            n = d * (y1 - y0) + np.array([0, -1.0, 0]) * (ri1 - ri0)
        else:
            n = d * (y1 - y0) + np.array([0, 1.0, 0]) * (ri0 - ri1)
        N.append(normalize(n)); F.append(k + (0 if sign < 0 else 100))
    rr, phi = np.meshgrid(np.sqrt(np.linspace(0, 1, 25)), np.linspace(0, 2 * np.pi, 160, endpoint=False))
    rr, phi = rr.ravel(), phi.ravel()
    phq = np.round(phi / (np.pi / 4)) * np.pi / 4
    r = TR * rr * np.cos(np.pi / 8) / np.cos(phi - phq)
    P.append(np.stack([r * np.cos(phi), YT + 0 * r, r * np.sin(phi)], 1))
    N.append(np.tile([0, 1.0, 0], (len(r), 1))); F.append(200 + 0 * r)
    P, N, F = np.concatenate(P), np.concatenate(N), np.concatenate(F)
    birth = 3.7 + 2.0 * (P[:, 1] - YC) / (YT - YC)
    return P, N, birth, F

def setting():
    P, N = [], []
    for i in range(4):
        a = 2 * np.pi * (i + 0.5) / 4
        base = np.array([0.07 * np.cos(a), 1.06, 0.09 * np.sin(a)])
        tip = np.array([(GR + 0.02) * np.cos(a), YG + 0.06, (GR + 0.02) * np.sin(a)])
        p, n = tube(base, tip, 0.022); P.append(p); N.append(n)
    for (y0, rc, rt) in [(1.11, 0.09, 0.02), (YG - 0.09, 0.2, 0.018)]:
        p, n = crown_y(y0, rc, rt); P.append(p); N.append(n)
    P, N = np.concatenate(P), np.concatenate(N)
    return P, N, 3.0 + 0.9 * (P[:, 1] - 1.0) / 0.55

def scene():
    rng = np.random.default_rng(7)
    Pa, Na, Ba = band()
    Pm, Nm, Bm = setting()
    Pd, Nd, Bd, Fd = diamond()
    P = np.concatenate([Pa, Pm, Pd]); N = np.concatenate([Na, Nm, Nd])
    B = np.concatenate([Ba, Bm, Bd]) + rng.uniform(0, 0.25, len(P))
    kind = np.concatenate([np.zeros(len(Pa)), np.ones(len(Pm)), 2 * np.ones(len(Pd))]).astype(int)
    facet = np.concatenate([np.zeros(len(Pa) + len(Pm)), Fd])
    seed = rng.integers(0, 10_000, len(P))
    return P, N, B, kind, facet, seed

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

DIST, SCALE, CX, CY, YMID = 7.0, 165.0, W / 2, 560.0, 0.27

def project(P):
    z = P[:, 2]
    s = SCALE * DIST / (DIST - z)
    return CX + P[:, 0] * s, CY - (P[:, 1] - YMID) * s, z

def to_cell(px, py):
    return ((px - OX) / CW).astype(int), ((py - OY) / CH).astype(int)

def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

class Renderer:
    def __init__(self):
        self.P, self.N, self.B, self.kind, self.fct, self.seed = scene()
        self.rng = np.random.default_rng(1)
        self.stars = (self.rng.integers(0, ROWS, 280), self.rng.integers(0, COLS, 280),
                        self.rng.uniform(0, 6.28, 280), self.rng.choice(list(".·+*"), 280))
        self.rotation, self.sparkles = -20.0, 0
        src = open(__file__, encoding="utf-8").read().splitlines()
        start = next(i for i, l in enumerate(src) if l.startswith("def band"))
        self.code = src[start:]

    def image(self, t, dt):
        self.rotation += dt * 30 * float(smooth(0.5, 6.0, t))
        M = rot_x(math.radians(-10)) @ rot_y(math.radians(self.rotation))
        age = t - self.B
        visible = age >= 0
        P, N = self.P[visible] @ M.T, self.N[visible] @ M.T
        age, kind, seed, fct = age[visible], self.kind[visible], self.seed[visible], self.fct[visible]

        L = normalize(np.array([-0.5, 0.6, 0.8])); Hv = normalize(L + np.array([0, 0, 1.0]))
        diff = np.clip(N @ L, 0, 1); spec = np.clip(N @ Hv, 0, 1) ** 40
        lum = 0.12 + 0.7 * diff + 0.9 * spec
        d = kind == 2
        spark = np.clip(np.cos(fct[d] * 2.3 + math.radians(self.rotation) * 6 + t), 0, 1) ** 12
        lum[d] = 0.35 + 0.45 * np.abs(N[d] @ L) + 1.1 * spark + 0.8 * spec[d]
        base = np.where(d[:, None], DIAMOND_COL, RING_COL)
        colour = base * lum[:, None]

        lvl = np.clip((lum / 0.22).astype(int), 0, 4)
        glyph = LUT[lvl, seed % LONG[lvl]]
        fresh = age < 0.35
        glyph[fresh] = LUT[4, self.rng.integers(0, 100, fresh.sum()) % LONG[4]]
        flash = (1 - age[fresh] / 0.35)[:, None]
        colour[fresh] = colour[fresh] * (1 - flash) + PINK_COL * 1.6 * flash

        px, py, z = project(P)
        ix, iy = to_cell(px, py)
        ok = (ix >= 0) & (ix < COLS) & (iy >= 0) & (iy < ROWS)
        sort_key = iy[ok] * COLS + ix[ok]
        order = np.lexsort((-z[ok], sort_key))
        _, first = np.unique(sort_key[order], return_index=True)
        sel = np.flatnonzero(ok)[order[first]]

        G_char = np.zeros((ROWS, COLS), int)
        G_col = np.zeros((ROWS, COLS, 3), np.float32)
        G_char[iy[sel], ix[sel]] = glyph[sel]
        G_col[iy[sel], ix[sel]] = colour[sel]
        ring_model = G_char > 0
        n_letters = int(ring_model.sum())

        if t > 1:
            cand = sel[lum[sel] > 0.7]
            if len(cand):
                k = self.rng.choice(cand, min(len(cand), 3 + int(6 * smooth(4, 7, t))), replace=False)
                G_char[iy[k], ix[k]] = IDX["+"]
                G_col[iy[k], ix[k]] = 1.8
                self.sparkles += len(k)

        empty = ~ring_model
        f = float(smooth(5.6, 7.0, t))
        if f > 0:
            cx, cy, _ = project((np.array([[0, 1.42, 0]]) @ M.T))
            for i in range(30):
                a = 2 * np.pi * i / 30 + 0.05 * math.sin(t + i)
                dx, dy = math.cos(a), math.sin(a)
                top = 0.3 + 0.7 * max(0.0, -dy)
                length = (70 + 130 * top) * (0.6 + 0.4 * math.sin(2 * t + i * 1.7))
                c = "|" if abs(dx) < 0.38 else "-" if abs(dy) < 0.38 else ("\\" if dx * dy > 0 else "/")
                for r in np.arange(48, 48 + length, 6):
                    jx, jy = to_cell(np.array([cx[0] + dx * r]), np.array([cy[0] + dy * r]))
                    jx, jy = jx[0], jy[0]
                    if 0 <= jx < COLS and 0 <= jy < ROWS and empty[jy, jx]:
                        G_char[jy, jx] = IDX[c]
                        G_col[jy, jx] = 0.55 * f * top * (1 - (r - 48) / length) * DIAMOND_COL

        ground = int((CY + (1.25 + YMID) * SCALE - OY) / CH)
        for r in range(ground, min(ROWS, ground + 22)):
            s = 2 * ground - r
            if 0 <= s < ROWS:
                m = ring_model[s] & (G_char[r] == 0)
                G_char[r][m] = G_char[s][m]
                G_col[r][m] = G_col[s][m] * 0.12 * (1 - (r - ground) / 22)

        er, ec, ph, ch = self.stars
        for r, c, p, cc in zip(er, ec, ph, ch):
            if G_char[r, c] == 0:
                G_char[r, c] = IDX[cc]
                G_col[r, c] = 0.12 + 0.12 * math.sin(2 * t + p)

        img = ATLAS[G_char][..., None] * G_col[:, :, None, None, :]
        img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
        canvas = np.zeros((H, W, 3), np.float32)
        canvas[OY:OY + ROWS * CH, OX:OX + COLS * CW] = img
        canvas = halo(canvas)
        return self.hud(canvas, t, n_letters)

    def hud(self, canvas, t, n):
        im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        grey, rose = (120, 120, 128), (230, 120, 160)
        dr.text((W - 16, 34), f"● t {t:05.2f}s", font=FONT_HUD, fill=rose, anchor="ra")
        y = 960
        dr.text((16, y), SIGNATURE, font=FONT_HUD, fill=grey)
        dr.text((16, y + 22), f"rotation {self.rotation % 360:06.2f}°     glints {self.sparkles:4d}", font=FONT_HUD, fill=grey)
        dr.text((16, y + 44), f"letters {n:,}", font=FONT_HUD, fill=grey)
        dr.text((8, y + 80), "py Nzsqh.py", font=FONT_HUD, fill=(170, 170, 170))
        dr.text((W - 8, y + 80), f"running · {FPS} fps", font=FONT_HUD, fill=(110, 110, 110), anchor="ra")
        dr.line([(0, y + 104), (W, y + 104)], fill=(40, 40, 46))
        if MESSAGE and t > 8:
            n_c = int((t - 8) * 12)
            dr.text((W / 2, 880), MESSAGE[:n_c], font=FONT_MSG, fill=(240, 200, 220), anchor="mm")
        typed_code(dr, self.code, t, y + 116)
        return np.asarray(im)

def halo(img):
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    p = p.filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR)
    img = img + 0.9 * np.asarray(p, np.float32) / 255
    return 1 - np.exp(-1.3 * img)

KEYWORDS = {"def", "for", "in", "return", "if", "else", "import", "np", "range"}

def typed_code(dr, code, t, y0):
    remaining, lines = int(t * 40), []
    for l in code:
        if remaining <= 0: break
        lines.append(l[:remaining]); remaining -= len(l) + 1
    start = max(0, len(lines) - 7)
    for k, l in enumerate(lines[start:]):
        y = y0 + k * 24
        dr.text((10, y), f"{start + k + 60:3d}", font=FONT_HUD, fill=(70, 70, 80))
        x = 52
        for word in re.split(r"(\W)", l):
            if not word: continue
            c = (220, 110, 150) if word in KEYWORDS else (110, 160, 210) if word[:1].isdigit() else (165, 165, 175)
            dr.text((x, y), word, font=FONT_HUD, fill=c); x += FONT_HUD.getlength(word)
        if k == len(lines[start:]) - 1 and int(t * 3) % 2 == 0:
            dr.rectangle([x + 1, y + 2, x + 8, y + 17], fill=(230, 120, 160))

def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg") or sys.exit("To export the video, first run:  pip install imageio-ffmpeg")

def export(name):
    r = Renderer()
    proc = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", name],
                            stdin=subprocess.PIPE)
    n = int(DURATION * FPS)
    for i in range(n):
        proc.stdin.write(r.image(i / FPS, 1 / FPS).tobytes())
        print(f"\r{i + 1}/{n}", end="", flush=True)
    proc.stdin.close(); proc.wait(); print(f"\n-> {name}")

def live():
    import pygame
    pygame.init()
    scl = min(1.0, (pygame.display.Info().current_h - 80) / H)
    screen = pygame.display.set_mode((int(W * scl), int(H * scl)))
    pygame.display.set_caption("For You")
    r, clock, i = Renderer(), pygame.time.Clock(), 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
        t = i / FPS
        if t > DURATION + 6: r, i, t = Renderer(), 0, 0
        surf = pygame.image.frombuffer(r.image(t, 1 / FPS).tobytes(), (W, H), "RGB")
        screen.blit(pygame.transform.smoothscale(surf, screen.get_size()), (0, 0))
        pygame.display.flip(); clock.tick(FPS); i += 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", nargs="?", const="Nzsqh.mp4")
    a = ap.parse_args()
    export(a.save) if a.save else live()
