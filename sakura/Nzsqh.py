"""
cherry tree in front of the moon, the petals write a message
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
MESSAGE = ["I'D FALL FOR YOU", "EVERY TIME"]
TITLE = "sakura"

T_MOON, T_TREE, T_WIND, T_FALL = 0.0, 1.0, 8.0, 10.0
DEPTH, BASE = 8, (W / 2, 790.0)

BARK = np.array([0.42, 0.26, 0.18])
PINKS = np.array([[1.0, 0.62, 0.78], [1.0, 0.78, 0.88], [0.96, 0.45, 0.66], [1.0, 0.90, 0.95]])
MOON = np.array([0.36, 0.30, 0.40])

CW, CH = 5, 9
COLS, ROWS = W // CW, H // CH
OX = (W - COLS * CW) // 2

# --- helpers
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
CHARS = " " + "".join(sorted(set(".,:;'`~-_=+*o0O@#%&()[]{}|/\\<>^v·\"" + "".join(map(chr, range(33, 127))))))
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

def cell(x, y):
    return ((np.asarray(x) - OX) / CW).astype(int), (np.asarray(y) / CH).astype(int)

# --- the tree
def grow_tree(rng):
    segs = []
    def branch(x, y, angle, length, depth, t0):
        x1, y1 = x + length * math.sin(angle), y - length * math.cos(angle)
        dur = 0.55 if depth == 0 else 0.42
        segs.append((x, y, x1, y1, max(1.0, 26 * 0.62 ** depth), t0, dur, depth))
        if depth == DEPTH: return
        n = 3 if depth in (1, 3) and rng.uniform() < 0.5 else 2
        for k in range(n):
            spread = rng.uniform(18, 34) * (1 if k % 2 else -1) + (0 if n == 2 or k < 2 else rng.uniform(-6, 6))
            branch(x1, y1, angle + math.radians(spread) + rng.normal(0, 0.06),
                   length * rng.uniform(0.70, 0.80), depth + 1, t0 + dur * 0.85)
    branch(*BASE, rng.normal(0, 0.03), 165, 0, T_TREE)
    return segs

def branch_char(dx, dy):
    a = (math.degrees(math.atan2(-dy, dx)) + 180) % 180
    return "-" if a < 22 or a > 158 else "/" if a < 68 else "|" if a < 112 else "\\"

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(214)
        self.rng = np.random.default_rng(3)
        segs = grow_tree(rng)
        self.n_branches = len(segs)
        # wood: every segment becomes cells with an appearance time
        bx, by, bc, bt, bd = [], [], [], [], []
        blossoms = []
        for (x0, y0, x1, y1, w, t0, dur, d) in segs:
            L = math.hypot(x1 - x0, y1 - y0)
            nx, ny = -(y1 - y0) / L, (x1 - x0) / L
            ch = IDX[branch_char(x1 - x0, y1 - y0)]
            for s in np.arange(0, 1.0001, 2.5 / L):
                for o in np.arange(-w / 2, w / 2 + 0.01, 3.0):
                    bx.append(x0 + (x1 - x0) * s + nx * o); by.append(y0 + (y1 - y0) * s + ny * o)
                    bc.append(ch); bt.append(t0 + dur * s); bd.append(d)
            if d >= DEPTH - 2:                                  # blossom clusters near the tips
                for _ in range(16 if d == DEPTH else 7):
                    r, a = abs(rng.normal(0, 15)), rng.uniform(0, 6.28)
                    blossoms.append((x1 + r * math.cos(a) * 1.3, y1 + r * math.sin(a), t0 + dur + 0.25 + rng.uniform(0, 1.6)))
        self.bx, self.by, self.bc, self.bt, self.bd = map(np.array, (bx, by, bc, bt, bd))
        bl = np.array(blossoms)
        self.fx, self.fy, self.ft = bl[:, 0], bl[:, 1], bl[:, 2]
        self.fcol = PINKS[rng.integers(0, len(PINKS), len(bl))] * rng.uniform(0.75, 1.1, (len(bl), 1))
        self.fch = np.array([IDX[c] for c in rng.choice(list("@o*%&8"), len(bl))])
        self.hide = np.full(len(bl), np.inf)
        # the petals that will write the message
        self.targets = self.message_cells()
        n = len(self.targets)
        self.src = rng.integers(0, len(bl), n)
        self.leave = T_FALL + rng.uniform(0, 2.4, n)
        np.minimum.at(self.hide, self.src, self.leave)
        self.flight = rng.uniform(2.2, 3.0, n)
        self.seed = rng.uniform(0, 6.28, n)
        # a few petals just drifting for atmosphere
        self.drift = rng.integers(0, len(bl), 60), rng.uniform(0, 4, 60), rng.uniform(0, 6.28, 60)
        # night sky and moon
        r, c = np.mgrid[0:ROWS, 0:COLS]
        self.X, self.Y = OX + (c + 0.5) * CW, (r + 0.5) * CH
        self.noise = rng.uniform(0, 1, self.X.shape)
        self.moon_d = np.hypot(self.X - W / 2, self.Y - 450)
        lines = open(__file__, encoding="utf-8").read().splitlines()
        self.code = lines[next(i for i, l in enumerate(lines) if l.startswith("def grow_tree")):]

    def message_cells(self):
        m = Image.new("L", (W, H))
        d = ImageDraw.Draw(m)
        f = find_font(50, bold=True)
        for k, line in enumerate(MESSAGE):
            d.text((W / 2, 852 + k * 66), line, font=f, fill=255, anchor="mm")
        a = np.asarray(m, np.float32) / 255
        cells = a[:ROWS * CH, OX:OX + COLS * CW].reshape(ROWS, CH, COLS, CW).mean((1, 3))
        rr, cc = np.nonzero(cells > 0.22)
        return np.stack([OX + (cc + 0.5) * CW, (rr + 0.5) * CH], 1)

    def put(self, chars, cols, x, y, ch, col):
        c, r = cell(x, y)
        ok = (r >= 0) & (r < ROWS) & (c >= 0) & (c < COLS)
        chars[r[ok], c[ok]] = np.broadcast_to(ch, ok.shape)[ok]
        cols[r[ok], c[ok]] = np.broadcast_to(col, ok.shape + (3,))[ok]

    def image(self, t):
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        X, Y = self.X, self.Y

        # ---- night sky, the full moon and the grass
        sky = (self.noise > 0.985) & (Y < 780)
        chars[sky] = IDX["·"]; cols[sky] = 0.25 + 0.15 * np.sin(2 * t + self.noise[sky, None] * 50)
        a = smooth(T_MOON, T_MOON + 1.5, t)
        moon = self.moon_d < 235 * (0.9 + 0.1 * a)
        chars[moon] = np.where(self.noise[moon] > 0.5, IDX["."], IDX[":"])
        cols[moon] = MOON * (0.7 + 0.5 * self.noise[moon, None]) * a * (1.1 - self.moon_d[moon, None] / 600)
        rim = (np.abs(self.moon_d - 240) < 5) & (np.sin(self.moon_d / 2 - t) > 0)
        chars[rim] = IDX["·"]; cols[rim] = MOON * 1.3 * a
        grass = (Y > 795) & (Y < 960) & (self.noise > 0.7)
        chars[grass] = np.where(self.noise[grass] > 0.85, IDX["'"], IDX[","])
        cols[grass] = np.array([0.10, 0.20, 0.14]) * smooth(0.3, 1.5, t) * (1.2 - (Y[grass, None] - 795) / 300)

        wind = smooth(T_WIND, T_WIND + 2, t)
        sway = lambda y, k: k * wind * (4 * math.sin(1.3 * t) + 2 * np.sin(1.3 * t + y / 70))

        # ---- the branches grow
        v = self.bt <= t
        bx = self.bx[v] + sway(self.by[v], np.clip(self.bd[v] - 3, 0, 5) / 5)
        fresh = np.clip(1 - (t - self.bt[v]) / 0.3, 0, 1)[:, None]
        self.put(chars, cols, bx, self.by[v], self.bc[v], BARK * (0.8 + 0.4 * (self.bd[v] < 2))[:, None] * (1 - fresh) + np.array([1.0, 0.8, 0.85]) * fresh)

        # ---- blossoms pop open, then some leave with the wind
        age = t - self.ft
        v = (age >= 0) & (t < self.hide)
        pop = np.clip(1 - age[v] / 0.35, 0, 1)[:, None]
        fx = self.fx[v] + sway(self.fy[v], 1.0)
        breath = 0.9 + 0.1 * np.sin(2 * t + self.fx[v] / 20)[:, None]
        self.put(chars, cols, fx, self.fy[v], self.fch[v], self.fcol[v] * breath * (1 + 0.8 * pop))
        self.blooming = int(v.sum())

        # ---- drifting petals (atmosphere)
        if t > T_WIND:
            src, off, ph = self.drift
            u = ((t - T_WIND) / 4.5 + off / 4) % 1
            x = self.fx[src] + u * 220 + 30 * np.sin(5 * u + ph)
            y = self.fy[src] + u * (800 - self.fy[src])
            f = np.clip(1 - u, 0, 1)[:, None] * wind
            self.put(chars, cols, x, y, IDX["'"], PINKS[0] * f)

        # ---- falling petals writing the message
        u = np.clip((t - self.leave) / self.flight, 0, 1)
        fly, landed = (u > 0) & (u < 1), u >= 1
        sx, sy = self.fx[self.src], self.fy[self.src]
        e = u * u * (3 - 2 * u)
        x = sx + (self.targets[:, 0] - sx) * e + 90 * np.sin(np.pi * u) + 16 * np.sin(7 * u + self.seed)
        y = sy + (self.targets[:, 1] - sy) * u ** 1.4
        if fly.any():
            spin = np.array([IDX[c] for c in "*'~*"])[((t * 8 + self.seed[fly] * 3).astype(int)) % 4]
            self.put(chars, cols, x[fly], y[fly], spin, PINKS[1] * 1.2)
        if landed.any():
            tw = 0.85 + 0.25 * np.sin(3 * t + self.seed[landed])
            self.put(chars, cols, x[landed], y[landed], IDX["@"], PINKS[2] * 1.45 * tw[:, None])
        self.landed = int(landed.sum())

        im = Image.fromarray((glow(to_pixels(chars, cols)) * 255).astype(np.uint8))
        self.hud(ImageDraw.Draw(im), t)
        return np.asarray(im)

    def hud(self, dr, t):
        grey = (125, 118, 130)
        y = 970
        state = "growing" if t < T_TREE + 4.5 else "blooming" if t < T_WIND else "windy" if t < T_FALL else "falling" if self.landed < len(self.targets) else "for you"
        dr.text((16, y), SIGNATURE, font=FONT_HUD, fill=grey)
        dr.text((16, y + 22), f"tree  {state}   branches {self.n_branches}", font=FONT_HUD, fill=grey)
        dr.text((16, y + 44), f"blossoms {self.blooming:4d}   petals fallen {self.landed}", font=FONT_HUD, fill=grey)
        dr.text((8, y + 76), "py Nzsqh.py", font=FONT_HUD, fill=(178, 170, 180))
        dr.text((W - 8, y + 76), f"running · {FPS} fps", font=FONT_HUD, fill=(112, 105, 115), anchor="ra")
        dr.line([(0, y + 100), (W, y + 100)], fill=(48, 38, 48))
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
