"""
the starry night (van gogh, 1889) painted in ascii
all of it is just text characters, drawn with numpy + pillow

    pip install numpy pillow
    python Nzsqh.py            preview window (renders first, then plays)
    python Nzsqh.py --save     writes Nzsqh.mp4 (pip install imageio-ffmpeg)
"""
import argparse, io, math, re, shutil, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --- settings
W, H, FPS, DURATION = 720, 1280, 30, 20.0
SIGNATURE = "@you · 2026"
MESSAGE = ["you are my", "starry night"]
TITLE = "starry night"

T_PAINT, T_HILLS, T_VILLAGE, T_CYPRESS = 0.2, 3.0, 4.0, 5.6
T_STARS, T_MOON, T_MESSAGE = 7.8, 8.2, 11.8

DEEP, MID, LIGHT = np.array([0.04, 0.10, 0.34]), np.array([0.16, 0.34, 0.86]), np.array([0.55, 0.75, 1.0])
GOLD, WINDOW = np.array([1.0, 0.85, 0.35]), np.array([1.0, 0.78, 0.30])

CW, CH = 5, 9
COLS, ROWS = W // CW, H // CH
OX = (W - COLS * CW) // 2

# --- helpers
def find_font(size, bold=False):
    names = ["DejaVuSansMono-Bold.ttf", "consolab.ttf"] if bold else []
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
CHARS = " " + "".join(sorted(set(".,:;'`~-_=+*o0O@#%&()[]{}|/\\<>^v·✦")))
IDX = {c: i for i, c in enumerate(CHARS)}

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

def to_pixels(chars, cols):
    img = ATLAS[chars][..., None] * cols[:, :, None, None, :]
    img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[:ROWS * CH, OX:OX + COLS * CW] = img
    return canvas

def glow(img, k=0.85):
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    p = p.filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR)
    img = img + k * np.asarray(p, np.float32) / 255
    return 1 - np.exp(-1.3 * img)

# --- the painting
def hill_line(x):
    return 650 + 34 * np.sin(x / 110 + 1) + 16 * np.sin(x / 37)

def cypress_center(y, t):
    return 118 + 10 * np.sin(y / 55) + 3 * np.sin(y / 20 + 2 * t)

def cypress_width(y, t):
    h = np.clip((962 - y) / 710, 0, 1)                      # 0 at the base, 1 at the tip
    return 78 * (1 - h) ** 0.85 * (0.75 + 0.25 * np.sin(y / 17 + 3 * t))

STARS = [(80, 235, 34), (205, 118, 30), (338, 82, 26), (470, 170, 30), (575, 300, 36),
         (250, 360, 28), (120, 470, 26), (420, 470, 30), (660, 470, 24), (330, 560, 22)]
MOON = (612, 128, 42)

def village(rng):
    houses = []
    for row, (yb, hmin, hmax) in enumerate([(820, 22, 34), (880, 26, 40), (945, 30, 46)]):
        x = 205 + rng.uniform(0, 30)
        while x < W - 20:
            w = rng.uniform(34, 62)
            h = rng.uniform(hmin, hmax)
            wins = [(rng.uniform(x + 6, x + w - 8), rng.uniform(yb - h + 6, yb - 6)) for _ in range(rng.integers(1, 3))]
            houses.append((x, x + w, yb, h, rng.uniform(12, 22), wins))
            x += w + rng.uniform(4, 22)
    return houses

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(1889)
        self.rng = np.random.default_rng(7)
        r, c = np.mgrid[0:ROWS, 0:COLS]
        X, Y = OX + (c + 0.5) * CW, (r + 0.5) * CH
        self.X, self.Y = X, Y
        self.noise = rng.uniform(0, 1, X.shape)
        # the swirling sky: a velocity field made of a few vortices + wind
        vx, vy = np.ones_like(X) * 0.6, 0.15 * np.sin(X / 90)
        self.phase = X / 45
        for (a, b, s, k) in [(360, 300, 1.4, 9000), (190, 250, -0.8, 5000), (535, 235, 0.9, 5000), (300, 520, -0.6, 4000)]:
            dx, dy = X - a, Y - b
            d2 = dx * dx + dy * dy + 600
            vx += -s * dy * k / d2 / 40; vy += s * dx * k / d2 / 40
            self.phase += abs(s) * np.sqrt(d2) / 16 * np.exp(-d2 / 60000)
        q = np.round(((np.arctan2(-vy, vx) % np.pi) / np.pi) * 4).astype(int) % 4
        self.sky_char = np.array([IDX[ch] for ch in "-/|\\"])[q]
        self.sky = Y < hill_line(X)
        self.paint_t = T_PAINT + 1.9 * (X / W) + 0.9 * (Y / 700) + 0.3 * self.noise
        self.hills = ~self.sky & (Y < 790)
        self.hill_t = T_HILLS + 0.8 * (X / W) + 0.2 * self.noise
        self.ground = ~self.sky & ~self.hills & (Y < 962)
        self.houses = village(rng)
        self.n_houses = len(self.houses)
        # message: the stars fly to these cells
        self.targets = self.message_cells()
        n = len(self.targets)
        src = np.array([STARS[i % len(STARS)][:2] for i in range(n)], float)
        self.p_from = src + rng.normal(0, 6, (n, 2))
        self.p_start = T_MESSAGE + rng.uniform(0, 1.4, n)
        self.p_arc = rng.normal(0, 60, n)
        self.p_seed = rng.uniform(0, 6.28, n)
        code = open(__file__, encoding="utf-8").read().splitlines()
        self.code = code[next(i for i, l in enumerate(code) if l.startswith("def hill_line")):]

    def message_cells(self):
        m = Image.new("L", (W, H))
        d = ImageDraw.Draw(m)
        f = find_font(58, bold=True)
        for k, line in enumerate(MESSAGE):
            d.text((W / 2, 395 + k * 72), line, font=f, fill=255, anchor="mm")
        a = np.asarray(m, np.float32) / 255
        cells = a[:ROWS * CH, OX:OX + COLS * CW].reshape(ROWS, CH, COLS, CW).mean((1, 3))
        rr, cc = np.nonzero(cells > 0.35)
        return np.stack([OX + (cc + 0.5) * CW, (rr + 0.5) * CH], 1)

    def put_px(self, chars, cols, x, y, ch, col):
        c, r = ((x - OX) / CW).astype(int), (y / CH).astype(int)
        ok = (r >= 0) & (r < ROWS) & (c >= 0) & (c < COLS)
        chars[r[ok], c[ok]] = np.broadcast_to(ch, ok.shape)[ok]
        cols[r[ok], c[ok]] = np.broadcast_to(col, ok.shape + (3,))[ok]

    def image(self, t):
        X, Y = self.X, self.Y
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)

        # ---- the sky, brushed in from the top left
        band = 0.5 + 0.5 * np.sin(self.phase - 1.5 * t)
        painted = self.sky & (t >= self.paint_t)
        fresh = np.clip(1 - (t - self.paint_t) / 0.4, 0, 1)
        sky = DEEP + (MID - DEEP) * np.clip(band * 1.4, 0, 1)[..., None] + (LIGHT - MID) * (band ** 6)[..., None]
        chars[painted] = self.sky_char[painted]
        cols[painted] = (sky * (0.55 + 0.25 * self.noise[..., None]) + fresh[..., None] * 0.8)[painted]

        # ---- hills
        h = self.hills & (t >= self.hill_t)
        chars[h] = IDX["~"]
        hb = 0.5 + 0.5 * np.sin(X / 30 + Y / 14 - 0.8 * t)
        cols[h] = (np.array([0.06, 0.12, 0.30]) + np.array([0.10, 0.16, 0.25]) * hb[..., None])[h]

        # ---- village
        if t >= T_VILLAGE:
            g = self.ground & (self.noise > 0.55)
            chars[g] = IDX["."]
            cols[g] = np.array([0.08, 0.10, 0.22]) * smooth(T_VILLAGE, T_VILLAGE + 1, t)
            for i, (x0, x1, yb, hh, roof, wins) in enumerate(self.houses):
                a = smooth(T_VILLAGE + 0.03 * i, T_VILLAGE + 0.03 * i + 0.5, t)
                if a <= 0: continue
                top = yb - hh * a
                wall = (X >= x0) & (X <= x1) & (Y >= top) & (Y <= yb)
                chars[wall] = IDX["#"]; cols[wall] = np.array([0.20, 0.26, 0.48]) * (0.8 + 0.4 * self.noise[wall, None])
                mid = (x0 + x1) / 2
                rf = (Y < top) & (Y >= top - roof * a) & (np.abs(X - mid) <= (x1 - x0) / 2 * (Y - (top - roof * a)) / (roof * a + 1e-6))
                chars[rf] = IDX["^"]; cols[rf] = np.array([0.14, 0.18, 0.36])
                for (wx, wy) in wins:
                    if t > T_VILLAGE + 1.2 + 0.02 * i and wy > top:
                        f = 0.9 + 0.2 * math.sin(7 * t + wx)
                        self.put_px(chars, cols, np.array([wx, wx + CW]), np.array([wy, wy]), IDX["@"], WINDOW * 1.4 * f)
            # the church spire
            a = smooth(T_VILLAGE + 0.6, T_VILLAGE + 1.4, t)
            sp = (np.abs(X - 470) < 9 * (Y - (800 - 170 * a)) / 170) & (Y > 800 - 170 * a) & (Y < 830)
            chars[sp] = IDX["|"]; cols[sp] = np.array([0.25, 0.30, 0.55])

        # ---- the stars and the moon
        for i, (sx, sy, R) in enumerate(STARS):
            a = smooth(T_STARS + 0.22 * i, T_STARS + 0.22 * i + 0.6, t)
            if a <= 0: continue
            d = np.hypot(X - sx, Y - sy)
            rr = R * a * (1 + 0.12 * math.sin(2.5 * t + i))
            ring = (d < rr) & ((np.sin(d / 3.5 - 3 * t) > 0.1) | (d < 7))
            chars[ring] = np.where(d[ring] < 7, IDX["@"], np.where(d[ring] < rr * 0.55, IDX["o"], IDX["·"]))
            cols[ring] = (GOLD * (1.35 - d[ring, None] / (rr + 1)) + (d[ring, None] < 7) * 0.6)
        mx, my, mr = MOON
        a = smooth(T_MOON, T_MOON + 1.2, t)
        if a > 0:
            d = np.hypot(X - mx, Y - my)
            crescent = (d < mr * a) & (np.hypot(X - mx - 17, Y - my + 9) > mr * 0.82 * a)
            halo_ = (d > mr * a) & (d < mr * 1.9 * a) & (np.sin(d / 4 - 2 * t) > 0.6) & ~painted | (d > mr * a) & (d < mr * 1.9 * a) & (np.sin(d / 4 - 2 * t) > 0.6)
            chars[halo_] = IDX["·"]; cols[halo_] = GOLD * 0.55
            chars[crescent] = IDX["@"]; cols[crescent] = np.array([1.3, 0.8, 0.25])

        # ---- the cypress, flickering like a flame
        grow = smooth(T_CYPRESS, T_CYPRESS + 2.2, t)
        if grow > 0:
            c0, w = cypress_center(Y, t), cypress_width(Y, t)
            cy = (np.abs(X - c0) < w) & (Y < 962) & (Y > 962 - 710 * grow)
            side = X - c0
            chars[cy] = np.where(side[cy] < -w[cy] * 0.3, IDX["("], np.where(side[cy] > w[cy] * 0.3, IDX[")"], IDX["|"]))
            fb = 0.5 + 0.5 * np.sin(Y / 13 + side / 8 + 4 * t)
            cols[cy] = (np.array([0.05, 0.18, 0.10]) + np.array([0.15, 0.35, 0.18]) * fb[..., None])[cy]

        # ---- the message, written by the stars
        u = np.clip((t - self.p_start) / 1.3, 0, 1)
        flying = (u > 0) & (u < 1)
        landed = u >= 1
        e = u * u * (3 - 2 * u)
        pos = self.p_from + (self.targets - self.p_from) * e[:, None]
        pos[:, 0] += self.p_arc * np.sin(np.pi * e)
        tw = 0.75 + 0.35 * np.sin(5 * t + self.p_seed)
        if flying.any():
            self.put_px(chars, cols, pos[flying, 0], pos[flying, 1], IDX["*"], np.array([1.4, 1.3, 1.0]))
        if landed.any():
            ch = np.where(np.sin(self.p_seed[landed] * 3 + 2 * t) > 0.6, IDX["✦"], IDX["*"])
            self.put_px(chars, cols, pos[landed, 0], pos[landed, 1], ch, GOLD[None] * 1.3 * tw[landed, None])
        self.landed = int(landed.sum())
        self.letters = int((chars > 0).sum())

        im = Image.fromarray((glow(to_pixels(chars, cols)) * 255).astype(np.uint8))
        self.hud(ImageDraw.Draw(im), t)
        return np.asarray(im)

    def hud(self, dr, t):
        grey = (120, 125, 145)
        y = 970
        state = "painting" if t < T_STARS else "stars" if t < T_MESSAGE else "writing" if self.landed < len(self.targets) else "done"
        dr.text((16, y), SIGNATURE, font=FONT_HUD, fill=grey)
        dr.text((16, y + 22), f"canvas  {state}   houses {self.n_houses}", font=FONT_HUD, fill=grey)
        dr.text((16, y + 44), f"letters {self.letters:,}   stars moved {self.landed}", font=FONT_HUD, fill=grey)
        dr.text((8, y + 76), "py Nzsqh.py", font=FONT_HUD, fill=(170, 175, 190))
        dr.text((W - 8, y + 76), f"running · {FPS} fps", font=FONT_HUD, fill=(110, 112, 125), anchor="ra")
        dr.line([(0, y + 100), (W, y + 100)], fill=(36, 40, 60))
        type_code(dr, self.code, t, y + 110)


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
