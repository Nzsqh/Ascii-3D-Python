"""
a heart made of "i love you" in 44 languages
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
DURATION, TITLE = 16.0, "i love you"
CY = 470.0
LOVE = ["I love you", "Je t'aime", "Te quiero", "Ti amo", "Eu te amo", "Ich liebe dich", "Ik hou van jou",
        "Kocham cię", "Miluji tě", "Te iubesc", "Jag älskar dig", "Jeg elsker deg", "Minä rakastan sinua",
        "Szeretlek", "Seni seviyorum", "Σ' αγαπώ", "Я тебя люблю", "Я тебе кохаю", "Обичам те",
        "愛してる", "我爱你", "사랑해", "أحبك", "אני אוהב אותך", "Anh yêu em", "Aku cinta kamu",
        "Mahal kita", "Nakupenda", "Volim te", "Te dua", "Mi amas vin", "Aloha au iā ʻoe",
        "Ég elska þig", "Tá grá agam duit", "Rwy'n dy garu di", "Es tevi mīlu", "Aš tave myliu",
        "Ma armastan sind", "Ljubim te", "Te amo", "T'estimo", "Maite zaitut", "Ndiyakuthanda", "Ngiyakuthanda"]
RTL = {"أحبك", "אני אוהב אותך"}
PINK = np.array([1.0, 0.36, 0.58])
RED = np.array([1.0, 0.12, 0.26])
BACK = np.array([0.42, 0.10, 0.34])

def heart_field(x, y, z):
    return (x * x + 2.25 * z * z + y * y - 1) ** 3 - x * x * y ** 3 - 0.1125 * z * z * y ** 3

def heart_radius(h, phi):
    dx, dz = np.cos(phi), np.sin(phi)
    lo, hi = np.zeros_like(phi), np.full_like(phi, 1.6)
    for _ in range(40):
        mid = (lo + hi) / 2
        inside = heart_field(mid * dx, h, mid * dz) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return lo

def build_bands(font_for, n_bands=30):
    tokens = []
    rng = np.random.default_rng(14)
    order = rng.permutation(len(LOVE))
    k = 0
    for b in range(n_bands):
        h = -1.0 + 2.18 * (b + 0.5) / n_bands
        phi = np.linspace(0, 2 * np.pi, 721)[:-1]
        r = heart_radius(np.full_like(phi, h), phi)
        if r.max() < 0.06:
            continue
        pts = np.stack([r * np.cos(phi), np.full_like(phi, h), r * np.sin(phi)], 1)
        seg = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)
        arc = np.concatenate([[0], np.cumsum(seg)])
        total = arc[-1]
        s = rng.uniform(0, 0.3)
        while s < total - 0.05:
            phrase = LOVE[order[k % len(LOVE)]]
            k += 1
            pieces = [phrase] if (phrase in RTL or not phrase.isascii() and any(ord(c) > 0x2E80 for c in phrase)) else list(phrase)
            for piece in pieces:
                w = font_for(piece) * 0.0042
                if s + w > total:
                    break
                tokens.append((piece, b, h, s + w / 2, total))
                s += w
            s += 0.09
            if piece == pieces[-1] and s < total:
                tokens.append(("·", b, h, s, total))
                s += 0.07
    return tokens

def beat(t):
    ph = t % 1.15
    return 1 + 0.055 * math.exp(-((ph - 0.12) / 0.06) ** 2) + 0.035 * math.exp(-((ph - 0.36) / 0.07) ** 2)

class Renderer:
    def __init__(self):
        self.fonts = {}
        self.base = self.font(22)
        self.code = source_from("def heart_field")
        toks = build_bands(lambda s: self.base.getlength(s))
        self.text = [t[0] for t in toks]
        self.band = np.array([t[1] for t in toks])
        self.h = np.array([t[2] for t in toks])
        self.s = np.array([t[3] for t in toks])
        self.total = np.array([t[4] for t in toks])
        nb = self.band.max() + 1
        self.lut = {}
        for b in range(nb):
            phi = np.linspace(0, 2 * np.pi, 1441)
            sel = self.band == b
            if not sel.any():
                continue
            h = self.h[sel][0]
            r = heart_radius(np.full_like(phi, h), phi)
            pts = np.stack([r * np.cos(phi), np.full_like(phi, h), r * np.sin(phi)], 1)
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            self.lut[b] = (arc, pts)
        rng = np.random.default_rng(3)
        n = len(self.text)
        self.start = np.stack([rng.normal(0, 3.5, n), rng.normal(0, 4.5, n), rng.uniform(-6, 3, n)], 1)
        self.delay = rng.uniform(0, 1.6, n) + (self.h + 1) * 0.4
        self.dir = np.where(self.band % 2 == 0, 1.0, -1.0) * (0.05 + 0.04 * (self.band % 3))
        self.dust = np.stack([rng.uniform(-3.5, 3.5, 140), rng.uniform(-4, 4, 140), rng.uniform(-6, -1.5, 140)], 1)
        self.dust_txt = [LOVE[i % len(LOVE)] for i in range(140)]

    def font(self, size):
        size = int(np.clip(size, 7, 60))
        if size not in self.fonts:
            for name in ("NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "msyhbd.ttc",
                         "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/seguisb.ttf", "Arial Unicode.ttf", "DejaVuSans-Bold.ttf"):
                try:
                    self.fonts[size] = ImageFont.truetype(name, size)
                    break
                except OSError:
                    continue
            else:
                self.fonts[size] = find_font(size)
        return self.fonts[size]

    def positions(self, t):
        P = np.zeros((len(self.text), 3))
        for b, (arc, pts) in self.lut.items():
            sel = self.band == b
            s = np.mod(self.s[sel] + self.dir[sel] * t * 2.2, arc[-1])
            P[sel] = np.stack([np.interp(s, arc, pts[:, i]) for i in range(3)], 1)
        return P

    def image(self, t):
        P = self.positions(t) * beat(t)
        n = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-6)
        n[:, 1] = n[:, 1] * 0.6
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        yaw = 0.55 * t + 0.35 * math.sin(t * 0.7)
        tilt = 0.18 * math.sin(t * 0.45)
        M = rot_x(tilt) @ rot_y(yaw)
        Pw, nw = P @ M.T, n @ M.T
        g = np.clip((t - self.delay) / 1.6, 0, 1)
        g = g * g * (3 - 2 * g)
        Pw = self.start * (1 - g[:, None]) + Pw * g[:, None]
        cam = 4.6 - 0.5 * smooth(9, 15, t)
        z = cam - Pw[:, 2]
        F = 430 * 1.0
        px = W / 2 + F * Pw[:, 0] / z
        py = CY - F * Pw[:, 1] / z
        facing = nw[:, 2] * g + (1 - g)
        L = normalize(np.array([-0.4, 0.6, 0.7]))
        lit = np.clip(nw @ L, 0, 1)
        hy = np.clip((P[:, 1] + 1.1) / 2.3, 0, 1)
        base = RED[None] * (1 - hy[:, None]) + PINK[None] * hy[:, None]
        sweep = np.exp(-((np.mod(np.arctan2(nw[:, 0], nw[:, 2]) - t * 1.3, 2 * np.pi) - np.pi) / 0.25) ** 2) * 0
        front = np.clip(facing * 3, 0, 1)
        col = base * (0.35 + 0.9 * lit[:, None]) * front[:, None] + BACK[None] * (1 - front[:, None]) * 0.55
        bt = beat(t)
        col = col * (0.85 + 2.2 * (bt - 1))
        hl = (np.mod(np.arange(len(self.text)) * 7 + int(t * 3), 97) == 0) & (front > 0.5)
        col[hl] = np.array([1.0, 0.92, 0.95])
        size = 22 * F / z / 95 * (0.55 + 0.45 * front)
        im = Image.new("RGB", (W, H), (0, 0, 0))
        dr = ImageDraw.Draw(im)
        for i, (q, txt) in enumerate(zip(self.dust, self.dust_txt)):
            zz = cam - q[2]
            x = W / 2 + F * (q[0] + 0.15 * math.sin(t * 0.3 + i)) / zz
            y = CY - F * (np.mod(q[1] + t * 0.12 + 4, 8) - 4) / zz
            a = 0.10 + 0.08 * math.sin(t + i)
            dr.text((x, y), txt, font=self.font(9 * 6 / zz + 6), fill=tuple(int(255 * c * a) for c in (1.0, 0.4, 0.6)), anchor="mm")
        order = np.argsort(-z)
        for i in order:
            if py[i] > 940 or py[i] < -20:
                continue
            c = tuple(int(255 * min(v, 1.0)) for v in col[i])
            if max(c) < 8:
                continue
            txt = self.text[i]
            f = self.font(size[i])
            if txt in RTL:
                dr.text((px[i], py[i]), txt, font=f, fill=c, anchor="mm", direction="rtl")
            else:
                dr.text((px[i], py[i]), txt, font=f, fill=c, anchor="mm")
        img = np.asarray(im, np.float32) / 255
        pulse = 0.75 + 3.0 * (beat(t) - 1)
        img = glow(img * 0.9, pulse, 6)
        im = Image.fromarray((np.clip(img, 0, 1) * 255 * smooth(0, 0.6, t)).astype(np.uint8))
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
