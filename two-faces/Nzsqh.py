"""
two faces made of flowers... or a vase? under a van gogh sky
all of it is just text characters, drawn with numpy + pillow

    pip install numpy pillow
    python Nzsqh.py            preview window (renders first, then plays)
    python Nzsqh.py --save     writes Nzsqh.mp4 (pip install imageio-ffmpeg)
"""
import argparse, io, math, re, shutil, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

QUESTION = "two faces... or a vase?"
ANSWER = "both."
SIGNATURE = "@you · 2026"
SUB_END = "made in python, one flower at a time."

LEFT = dict(skin=[(1.0, 0.55, 0.52), (1.0, 0.70, 0.58), (0.98, 0.48, 0.62)],
              hair=[(0.78, 0.08, 0.16), (0.58, 0.05, 0.12), (0.92, 0.22, 0.20)],
              lips=[(1.0, 0.12, 0.22)], clothes=[(0.25, 0.62, 0.35), (0.18, 0.48, 0.30)])
RIGHT = dict(skin=[(0.78, 0.66, 1.0), (0.62, 0.56, 1.0), (0.88, 0.72, 1.0)],
              hair=[(0.36, 0.20, 0.88), (0.50, 0.14, 0.80), (0.24, 0.26, 0.78)],
              lips=[(1.0, 0.22, 0.75)], clothes=[(0.22, 0.58, 0.50), (0.16, 0.44, 0.42)])
SKY_DARK, SKY_LIGHT = np.array([0.04, 0.08, 0.26]), np.array([0.30, 0.50, 1.0])
YELLOW = np.array([1.0, 0.82, 0.30])

W, H, FPS, DURATION = 720, 1280, 30, 23.0
T_FLOWERS, D_FLOWERS = 2.0, 9.5
T_EYES, T_QUESTION, T_VASE, T_ANSWER = 12.5, 14.0, 17.0, 19.8
CX = W / 2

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

FONT_HUD, FONT_Q, FONT_A, FONT_S = typeface(14), typeface(28), typeface(52, True), typeface(17)

def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return float(x * x * (3 - 2 * x)) if np.ndim(x) == 0 else x * x * (3 - 2 * x)

def halo(img, force=0.85):
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    p = p.filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR)
    img = img + force * np.asarray(p, np.float32) / 255
    return 1 - np.exp(-1.3 * img)

CW, CH = 5, 9
COLS, ROWS = W // CW, H // CH
OX = (W - COLS * CW) // 2
CARS = " .,:;'`~-_=+*o0O@#%&()|/\\<>^v·✿❀✦"
IDX = {c: i for i, c in enumerate(" " + "".join(sorted(set(CARS) - {" "})))}

def build_atlas():
    f = typeface(9)
    a = np.zeros((len(IDX), CH, CW), np.float32)
    for c, i in IDX.items():
        im = Image.new("L", (CW, CH))
        ImageDraw.Draw(im).text((CW / 2, CH / 2), c, font=f, fill=255, anchor="mm")
        a[i] = np.asarray(im) / 255.0
    return a

ATLAS = build_atlas()

def to_pixels(glyph, colour):
    img = ATLAS[glyph][..., None] * colour[:, :, None, None, :]
    img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[:ROWS * CH, OX:OX + COLS * CW] = img
    return canvas

PROFILE_Y = [190, 260, 320, 350, 372, 395, 420, 438, 455, 472, 488, 503, 520, 540, 565, 590, 615, 650, 700, 800, 960]
PROFILE_L = [120, 78, 60, 52, 60, 42, 18, 24, 42, 30, 40, 33, 42, 50, 38, 44, 80, 98, 100, 96, 92]

def gap(y):
    end_t = np.arange(0, H + 1)
    g = np.interp(end_t, PROFILE_Y, PROFILE_L)
    k = np.ones(15) / 15
    g = np.convolve(np.pad(g, 7, mode="edge"), k, mode="valid")
    return np.interp(y, end_t, g)

def back(y):
    return np.interp(y, [560, 700, 860, 960], [110, 150, 120, 0])

def regions():
    r, c = np.mgrid[0:ROWS, 0:COLS]
    x, y = OX + (c + 0.5) * CW, (r + 0.5) * CH
    reg = np.zeros((ROWS, COLS), int)
    for side in (0, 1):
        xx = x if side == 0 else W - x
        edge = CX - gap(y)
        head = ((xx - (CX - 195)) / 180) ** 2 + ((y - 400) / 215) ** 2 <= 1
        neck = (y >= 560) & (xx >= back(y))
        m = (head | neck) & (xx <= edge) & (y <= 950)
        hair = m & ((y < 285) | ((xx < CX - 230) & (y < 640)) | ((xx < back(y) + 55) & (y >= 560) & (y < 900)))
        lips = m & ~hair & (y > 465) & (y < 512) & (xx > edge - 26)
        clothes = m & (y > 870)
        base = 10 * side
        reg[m] = base + 1
        reg[hair] = base + 2
        reg[lips] = base + 3
        reg[clothes & ~hair] = base + 4
    vase = (np.abs(x - CX) < gap(y)) & (y > 205) & (y < 950)
    return reg, vase, x, y

def flower_shape(R, kind, rng):
    cells = {(0, 0): (0, {"rose": "@", "daisy": "o", "iris": "*"}[kind], 1.25)}
    for r in range(1, R + 1):
        n, rot = max(6, int(6.5 * r)), rng.uniform(0, 6.28)
        for k in range(n):
            a = rot + 2 * math.pi * k / n
            dr, dc = int(round(math.sin(a) * r)), int(round(math.cos(a) * r * 1.9))
            if (dr, dc) in cells: continue
            if kind == "rose":
                ch = "(" if dc < -abs(dr) else ")" if dc > abs(dr) else "~" if r == R else "%"
                hue = 1.0 - 0.18 * (r - 1)
            elif kind == "daisy":
                ch = "o" if r == R else "0"
                hue = 0.9 + 0.1 * r
            else:
                q = int(round(((math.atan2(-dr, dc) % math.pi) / math.pi) * 4)) % 4
                ch = "-/|\\"[q] if r < R else "*"
                hue = 0.8 + 0.15 * r
            cells[(dr, dc)] = (r, ch, hue)
    return cells

def plant(reg, rng):
    taken = np.zeros_like(reg, bool)
    flowers = []
    def attempt(r0, c0, R, kind, palette, centre, force=False):
        cells = flower_shape(R, kind, rng)
        pos = [(r0 + dr, c0 + dc) for dr, dc in cells]
        if not force and any(not (0 <= r < ROWS and 0 <= c < COLS) or taken[r, c] or reg[r, c] == 0 for r, c in pos):
            return False
        for (r, c) in pos:
            if 0 <= r < ROWS and 0 <= c < COLS: taken[r, c] = True
        flowers.append(dict(r=r0, c=c0, R=R, cells=cells, tint=np.array(palette), centre=np.array(centre)))
        return True
    for side in (0, 1):
        ex = CX - gap(375) - 52
        ex = ex if side == 0 else W - ex
        attempt(int(375 / CH), int((ex - OX) / CW), 2, "daisy", (1.0, 1.0, 1.0), (0.25, 0.15, 0.08), force=True)
    flowers[0]["eye"] = flowers[1]["eye"] = True
    cand = np.argwhere(reg > 0)
    rng.shuffle(cand)
    for r, c in cand:
        if taken[r, c]: continue
        z = reg[r, c]
        pal = LEFT if z < 10 else RIGHT
        sort_key = {1: "skin", 2: "hair", 3: "lips", 4: "clothes"}[z % 10]
        tint = pal[sort_key][rng.integers(len(pal[sort_key]))]
        if sort_key == "clothes":
            kind, R = "iris", int(rng.integers(1, 3))
        elif z < 10:
            kind, R = ("rose" if rng.uniform() < 0.8 else "daisy"), int(rng.choice([1, 2, 2, 3] if sort_key != "lips" else [1, 2]))
        else:
            kind, R = ("iris" if rng.uniform() < 0.6 else "daisy"), int(rng.choice([1, 2, 2, 3] if sort_key != "lips" else [1, 2]))
        centre = YELLOW if kind != "rose" else np.array(tint) * 0.6 + 0.4
        for RR in range(R, 0, -1):
            if attempt(r, c, RR, kind, tint, centre): break
    return flowers, taken

class Video:
    def __init__(self):
        rng = np.random.default_rng(12)
        self.rng = np.random.default_rng(5)
        self.reg, self.vase, X, Y = regions()
        flowers, taken = plant(self.reg, rng)
        self.n_flowers = len(flowers)
        lips = [(CX - 35, 490), (CX + 35, 490)]
        def instant(x, y):
            d = np.min([np.hypot(x - a, y - b) for a, b in lips], axis=0)
            return T_FLOWERS + D_FLOWERS * np.clip(d / 700, 0, 1) ** 0.9
        F_r, F_c, F_ring, F_char, F_col, F_id = [], [], [], [], [], []
        self.t_f, self.R_f, self.eye = [], [], []
        for i, f in enumerate(flowers):
            x, y = OX + (f["c"] + 0.5) * CW, (f["r"] + 0.5) * CH
            self.t_f.append(instant(x, y) + rng.uniform(0, 0.5) + (0.0 if "eye" not in f else T_EYES - instant(x, y)))
            self.R_f.append(f["R"]); self.eye.append("eye" in f)
            for (dr, dc), (ring, ch, hue) in f["cells"].items():
                F_r.append(f["r"] + dr); F_c.append(f["c"] + dc); F_ring.append(ring); F_char.append(IDX[ch]); F_id.append(i)
                F_col.append(f["centre"] if ring == 0 else f["tint"] * hue)
        self.F_r, self.F_c, self.F_ring = np.array(F_r), np.array(F_c), np.array(F_ring)
        self.F_char, self.F_col, self.F_id = np.array(F_char), np.array(F_col), np.array(F_id)
        ok = (self.F_r >= 0) & (self.F_r < ROWS) & (self.F_c >= 0) & (self.F_c < COLS)
        for k in ("F_r", "F_c", "F_ring", "F_char", "F_col", "F_id"):
            setattr(self, k, getattr(self, k)[ok])
        self.t_f, self.R_f, self.eye = np.array(self.t_f), np.array(self.R_f), np.array(self.eye)
        holes = (self.reg > 0) & ~taken
        self.hole_r, self.hole_c = np.nonzero(holes)
        z = self.reg[holes]
        base = np.array([LEFT if v < 10 else RIGHT for v in z], dtype=object)
        self.hole_col = np.array([np.array(b[{1: "skin", 2: "hair", 3: "lips", 4: "clothes"}[v % 10]][0]) * 0.45
                                  for b, v in zip(base, z)])
        self.hole_char = np.array([IDX[ch] for ch in rng.choice(list(",'`.:;"), len(z))])
        self.hole_t = instant(X[holes], Y[holes]) + 0.3
        swirls = [(0.28 * W, 0.17 * H, 1.0), (0.72 * W, 0.12 * H, -0.8), (0.5 * W, 0.80 * H, 0.7), (0.1 * W, 0.6 * H, -0.6)]
        vx, vy = np.ones_like(X) * 0.3, np.zeros_like(X)
        self.phase = np.zeros_like(X)
        for (a, b, s) in swirls:
            dx, dy = X - a, Y - b
            d2 = dx * dx + dy * dy + 900
            vx += -s * dy * 6000 / d2; vy += s * dx * 6000 / d2
            self.phase += np.sqrt(d2) / 22
        q = np.round(((np.arctan2(-vy, vx) % np.pi) / np.pi) * 4).astype(int) % 4
        self.sky_char = np.array([IDX[c] for c in "-/|\\"])[q]
        self.dist_center = np.hypot(X - CX, Y - 500)
        self.moon = np.hypot((X - 600) / 1.0, Y - 150)
        self.sky_stars = [(110, 240), (250, 150), (480, 230), (60, 90)]
        self.X, self.Y = X, Y
        src = open(__file__, encoding="utf-8").read().splitlines()
        start = next(i for i, l in enumerate(src) if l.startswith("def regions"))
        self.code = [l for l in src[start:] if l.strip()]

    def image(self, t):
        glyph = np.zeros((ROWS, COLS), int)
        colour = np.zeros((ROWS, COLS, 3), np.float32)

        appear = smooth(0, 2.5, t - self.dist_center / 500)
        bands = 0.5 + 0.5 * np.sin(self.phase - 1.4 * t)
        sky = (self.reg == 0) & ~((self.vase) & (t > T_VASE))
        v = (0.25 + 0.55 * bands ** 2) * appear
        glyph[sky] = self.sky_char[sky]
        colour[sky] = (SKY_DARK + (SKY_LIGHT - SKY_DARK) * bands[sky][:, None]) * v[sky][:, None] * 0.75
        for (ex, ey) in self.sky_stars + [(600, 150)]:
            d = np.hypot(self.X - ex, (self.Y - ey))
            big = ex == 600
            ring_idx = sky & (d < (60 if big else 34)) & ((np.sin(d / 5 - 3 * t) > 0.2) | (d < 8))
            glyph[ring_idx] = np.where(d[ring_idx] < 9, IDX["@"], IDX["o"] if big else IDX["·"])
            colour[ring_idx] = YELLOW * (1.25 - d[ring_idx, None] / (70 if big else 40)) * appear[ring_idx, None]

        f = np.clip((t - self.hole_t) / 0.6, 0, 1)
        visible = f > 0
        glyph[self.hole_r[visible], self.hole_c[visible]] = self.hole_char[visible]
        colour[self.hole_r[visible], self.hole_c[visible]] = self.hole_col[visible] * f[visible, None]

        age = t - self.t_f
        b = np.clip(age / 0.7, 0, 1)
        b = 1 + 2.2 * (b - 1) ** 3 + 1.2 * (b - 1) ** 2
        b[age < 0] = 0
        flash = np.clip(1 - age / 0.5, 0, 1) * (age >= 0)
        breath = 0.92 + 0.08 * np.sin(1.8 * t + self.F_id * 0.7)
        visible = (self.F_ring <= b[self.F_id] * self.R_f[self.F_id] + 0.05) & (age[self.F_id] >= 0)
        col = self.F_col[visible] * breath[visible, None] + flash[self.F_id[visible], None] * 0.9
        eye = self.eye[self.F_id[visible]]
        col[eye] *= 1.0 + 0.35 * (0.5 + 0.5 * math.sin(4 * t))
        glyph[self.F_r[visible], self.F_c[visible]] = self.F_char[visible]
        colour[self.F_r[visible], self.F_c[visible]] = col
        self.opened = int((age >= 0).sum())

        if t > T_VASE:
            top = 950 - smooth(T_VASE, T_VASE + 2.6, t) * 760
            m = self.vase & (self.Y > top)
            n = int(m.sum())
            twinkle = self.rng.uniform(0, 1, n)
            glyph[m] = np.where(twinkle > 0.9, IDX["✦"], np.where(twinkle > 0.55, IDX[":"], IDX["·"]))
            front = np.clip(1 - (self.Y[m] - top) / 60, 0, 1)
            colour[m] = YELLOW[None] * (0.45 + 0.6 * twinkle[:, None] + 0.8 * front[:, None])

        im = Image.fromarray((halo(to_pixels(glyph, colour)) * 255).astype(np.uint8))
        self.texts(ImageDraw.Draw(im), t)
        return im

    def texts(self, dr, t):
        grey = (125, 125, 140)
        dr.text((16, 34), "Nzsqh.py · after van gogh", font=FONT_HUD, fill=(140, 140, 160))
        dr.ellipse([W - 108, 37, W - 100, 45], fill=(255, 205, 90))
        dr.text((W - 16, 34), f"t {t:05.2f}s", font=FONT_HUD, fill=(255, 205, 90), anchor="ra")
        if T_QUESTION <= t < T_ANSWER:
            a = 1 - smooth(T_ANSWER - 0.5, T_ANSWER, t)
            n = int((t - T_QUESTION) * 16)
            dr.text((CX, 118), QUESTION[:n], font=FONT_Q, fill=(int(240 * a), int(235 * a), int(255 * a)), anchor="mm")
        if t >= T_ANSWER:
            a = smooth(T_ANSWER, T_ANSWER + 0.6, t)
            dr.text((CX, 112), ANSWER, font=FONT_A, fill=(int(255 * a), int(208 * a), int(90 * a)), anchor="mm")
            c = smooth(T_ANSWER + 0.8, T_ANSWER + 1.4, t)
            dr.text((CX, 160), SUB_END, font=FONT_S, fill=(int(200 * c),) * 3, anchor="mm")
        y = 965
        state = "sky" if t < T_FLOWERS else "blooming" if t < T_EYES else "eyes open" if t < T_VASE else "vase"
        dr.text((16, y), SIGNATURE, font=FONT_HUD, fill=grey)
        dr.text((16, y + 22), f"flowers {self.opened:4d}/{self.n_flowers}   state {state}", font=FONT_HUD, fill=grey)
        dr.text((16, y + 44), "palette  roses × iris × starry night", font=FONT_HUD, fill=grey)
        dr.text((8, y + 76), "py Nzsqh.py", font=FONT_HUD, fill=(175, 175, 190))
        dr.text((W - 8, y + 76), f"running · {FPS} fps", font=FONT_HUD, fill=(110, 110, 125), anchor="ra")
        dr.line([(0, y + 100), (W, y + 100)], fill=(38, 40, 58))
        remaining, lines = int(t * 45), []
        for l in self.code:
            if remaining <= 0: break
            lines.append(l[:remaining]); remaining -= len(l) + 1
        start = max(0, len(lines) - 7)
        for k, l in enumerate(lines[start:]):
            yy = y + 110 + k * 24
            dr.text((10, yy), f"{start + k + 1:3d}", font=FONT_HUD, fill=(64, 66, 88))
            x = 52
            for word in re.split(r"(\W)", l):
                if not word: continue
                c = (255, 205, 90) if word in KEYWORDS else (130, 160, 230) if word[:1].isdigit() else (165, 168, 185)
                dr.text((x, yy), word, font=FONT_HUD, fill=c); x += FONT_HUD.getlength(word)
            if k == len(lines[start:]) - 1 and int(t * 3) % 2 == 0:
                dr.rectangle([x + 1, yy + 2, x + 8, yy + 17], fill=(255, 205, 90))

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
    root.title("Nzsqh")
    root.configure(bg="black")
    scl = min(1.0, (root.winfo_screenheight() - 120) / H)
    size = (int(W * scl), int(H * scl))
    empty = tk.PhotoImage(width=1, height=1)
    zone = tk.Label(root, bg="black", fg="#ffcd5a", bd=0, font=("Consolas", 14),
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
    ap.add_argument("--save", nargs="?", const="Nzsqh.mp4")
    a = ap.parse_args()
    export(a.save) if a.save else window()
