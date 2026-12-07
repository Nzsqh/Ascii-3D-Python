"""
3d heart made of its own source code, with an ecg
all of it is just text characters, drawn with numpy + pillow

    pip install numpy pillow
    python Nzsqh.py            preview window (renders first, then plays)
    python Nzsqh.py --save     writes Nzsqh.mp4 (pip install imageio-ffmpeg)
"""
import argparse, io, math, re, shutil, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --- settings
W, H, FPS, DURATION = 720, 1280, 30, 17.0
SIGNATURE = "@you · 2026"
MESSAGE = "i miss you"
TITLE = "heart.py"
BPM = 66

T_BUILD, T_DONE, T_COMMAND, T_OUTPUT, T_FLOAT = 0.8, 6.2, 8.6, 10.6, 12.0

RED, PINK, WHITE = np.array([1.0, 0.13, 0.24]), np.array([1.0, 0.45, 0.70]), np.array([1.0, 0.95, 0.97])

CW, CH = 7, 13
COLS, ROWS = W // CW, H // CH
OX = (W - COLS * CW) // 2
SCALE, CX, CY = 14.0, W / 2, 425.0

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

FONT_HUD, FONT_CMD, FONT_OUT = find_font(14), find_font(22), find_font(50, bold=True)
CHARS = " " + "".join(sorted(set(chr(i) for i in range(33, 127)) | set("♥·")))
IDX = {c: i for i, c in enumerate(CHARS)}

def build_atlas():
    f = find_font(12)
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

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def to_pixels(chars, cols):
    img = ATLAS[chars][..., None] * cols[:, :, None, None, :]
    img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[:ROWS * CH, OX:OX + COLS * CW] = img
    return canvas

def glow(img, k=0.9):
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    p = p.filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR)
    img = img + k * np.asarray(p, np.float32) / 255
    return 1 - np.exp(-1.3 * img)

# --- the heart
def heart_surface():
    u, v = np.meshgrid(np.linspace(0.001, np.pi - 0.001, 170), np.linspace(0, 2 * np.pi, 420, endpoint=False))
    x = np.sin(u) * (15 * np.sin(v) - 4 * np.sin(3 * v))
    depth = 8 * np.cos(u)
    z = np.sin(u) * (15 * np.cos(v) - 5 * np.cos(2 * v) - 2 * np.cos(3 * v) - np.cos(4 * v))
    P = np.stack([x, z + 2.5, depth], -1) / 16             # y is up
    N = normalize(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    c = P.reshape(-1, 3).mean(0)
    P, N = P.reshape(-1, 3), N.reshape(-1, 3)
    N *= np.sign(((P - c) * N).sum(1))[:, None]             # normals point outwards
    height = (P[:, 1] - P[:, 1].min()) / np.ptp(P[:, 1])
    return P, N, height

def beat(t):
    b = (t * BPM / 60) % 1
    return math.exp(-((b - 0.05) / 0.045) ** 2) + 0.6 * math.exp(-((b - 0.24) / 0.045) ** 2)

def ecg(t):
    b = (t * BPM / 60) % 1
    return (0.12 * math.exp(-((b - 0.84) / 0.04) ** 2) - 0.15 * math.exp(-((b - 0.97) / 0.012) ** 2)
            + 1.0 * math.exp(-((b - 0.0) / 0.012) ** 2) + 1.0 * math.exp(-((b - 1.0) / 0.012) ** 2)
            - 0.25 * math.exp(-((b - 0.03) / 0.012) ** 2) + 0.22 * math.exp(-((b - 0.25) / 0.05) ** 2))

class Renderer:
    def __init__(self):
        rng = np.random.default_rng(14)
        self.rng = np.random.default_rng(2)
        self.P, self.N, self.h = heart_surface()
        source = open(__file__, encoding="utf-8").read()
        text = np.array([IDX[c] for c in re.sub(r"\s+", "", source) if c in IDX])
        self.text = text[np.arange(len(self.P)) % len(text)]       # the heart is made of its own code
        self.floaters = [(rng.uniform(-1, 1), rng.uniform(0, 4), rng.uniform(0.6, 1.2)) for _ in range(22)]
        lines = source.splitlines()
        self.code = lines[next(i for i, l in enumerate(lines) if l.startswith("def heart_surface")):]

    def image(self, t):
        chars = np.zeros((ROWS, COLS), int)
        cols = np.zeros((ROWS, COLS, 3), np.float32)
        built = smooth(T_BUILD, T_DONE, t) * 1.02
        alive = smooth(T_DONE, T_DONE + 0.4, t)
        pulse = beat(t) * alive
        vis = self.h <= built
        P, N, h, txt = self.P[vis], self.N[vis], self.h[vis], self.text[vis].copy()
        M = rot_x(math.radians(8)) @ rot_y(0.55 * t)
        Q = P @ M.T * (1 + 0.07 * pulse)
        Nv = N @ M.T
        front = Nv[:, 2] > -0.1
        L = normalize(np.array([-0.4, 0.6, 0.8]))
        Hv = normalize(L + np.array([0, 0, 1.0]))
        lum = 0.25 + 0.75 * np.clip(Nv @ L, 0, 1) + 0.8 * np.clip(Nv @ Hv, 0, 1) ** 30
        col = RED[None] * lum[:, None] * (1 + 0.5 * pulse) + PINK * 0.25 * pulse
        edge = np.clip(1 - (built - h) / 0.04, 0, 1) * (built < 1)            # the printing front
        col = col * (1 - edge[:, None]) + WHITE * 1.3 * edge[:, None]
        txt[edge > 0.5] = self.rng.integers(1, len(CHARS) - 2, (edge > 0.5).sum())
        s = SCALE * 16 * 6 / (6 - Q[:, 2])
        px, py = CX + Q[:, 0] * s, CY - Q[:, 1] * s
        ix, iy = ((px - OX) / CW).astype(int), (py / CH).astype(int)
        ok = front & (ix >= 0) & (ix < COLS) & (iy >= 0) & (iy < ROWS)
        key = iy[ok] * COLS + ix[ok]
        order = np.lexsort((-Q[ok, 2], key))
        _, first = np.unique(key[order], return_index=True)
        sel = np.flatnonzero(ok)[order[first]]
        chars[iy[sel], ix[sel]] = txt[sel]
        cols[iy[sel], ix[sel]] = col[sel]
        self.letters = len(sel)

        # ---- the scan line of the printer
        if 0 < built < 1:
            yline = CY - ((built * 1.9 - 1.06) * 16 / 16) * SCALE * 16 * 0 + 0
            r = int((CY - (self.P[:, 1].min() + built * np.ptp(self.P[:, 1])) * SCALE * 16) / CH)
            if 0 <= r < ROWS:
                cc = np.arange(COLS)
                m = np.abs(OX + cc * CW - CX) < 230
                chars[r, cc[m]] = np.where(chars[r, cc[m]] == 0, IDX["-"], chars[r, cc[m]])
                cols[r, cc[m]] = np.maximum(cols[r, cc[m]], PINK * 0.7)

        # ---- little hearts floating up
        if t > T_FLOAT:
            for k, (x0, d0, sp) in enumerate(self.floaters):
                a = (t - T_FLOAT) * sp * 0.35 + d0 * 0.25
                a = a % 1.4
                x = CX + x0 * 200 + 20 * math.sin(3 * a + k)
                y = CY + 120 - a * 420
                r, c = int(y / CH), int((x - OX) / CW)
                if 0 <= r < ROWS and 0 <= c < COLS and chars[r, c] == 0:
                    chars[r, c] = IDX["♥"]
                    cols[r, c] = PINK * max(0.0, 1.2 - a / 1.2) * smooth(T_FLOAT, T_FLOAT + 1, t)

        # ---- ECG line: flat until the heart is complete
        row0, amp = int(880 / CH), 4.2
        for c in range(COLS):
            x = OX + c * CW
            age = (W - x) / 260                                   # seconds ago
            v = ecg(t - age) if t - age > T_DONE else 0.0
            r = int(round(row0 - v * amp))
            f = max(0.0, 1 - age / 2.8)
            prev = int(round(row0 - (ecg(t - age - CW / 260) if t - age - CW / 260 > T_DONE else 0.0) * amp))
            for rr in range(min(r, prev), max(r, prev) + 1):
                ch = "_" if r == prev else ("|" if abs(r - prev) > 1 else ("/" if r < prev else "\\"))
                chars[rr, c] = IDX[ch]
                cols[rr, c] = (RED * 1.3 if t > T_DONE else np.array([0.5, 0.5, 0.55])) * (0.25 + 0.9 * f)

        im = Image.fromarray((glow(to_pixels(chars, cols)) * 255).astype(np.uint8))
        self.console(ImageDraw.Draw(im), t)
        self.hud(ImageDraw.Draw(im), t)
        return np.asarray(im)

    def console(self, dr, t):
        if t < T_COMMAND: return
        cmd = f'>>> print("{MESSAGE}")'
        n = int((t - T_COMMAND) * 14)
        x = 70
        for i, ch in enumerate(cmd[:n]):
            c = (130, 130, 140) if i < 4 else (220, 110, 150) if cmd[i:i + 5] == "print" or 4 <= i < 9 else (240, 200, 120) if i >= 10 and i < len(cmd) - 1 else (190, 190, 200)
            dr.text((x, 690), ch, font=FONT_CMD, fill=c); x += FONT_CMD.getlength(ch)
        if t < T_OUTPUT and int(t * 3) % 2 == 0:
            dr.rectangle([x + 2, 692, x + 13, 716], fill=(230, 120, 160))
        if t >= T_OUTPUT:
            a = smooth(T_OUTPUT, T_OUTPUT + 0.5, t)
            p = 1 + 0.05 * beat(t)
            dr.text((CX, 770), MESSAGE, font=find_font(int(50 * p), bold=True),
                    fill=(int(255 * a), int(90 * a), int(140 * a)), anchor="mm")

    def hud(self, dr, t):
        grey = (125, 120, 128)
        y = 970
        state = "printing" if t < T_DONE else "beating"
        dr.text((16, y), SIGNATURE, font=FONT_HUD, fill=grey)
        dr.text((16, y + 22), f"heart  {state}   bpm {BPM if t > T_DONE else 0}", font=FONT_HUD, fill=grey)
        dr.text((16, y + 44), f"letters {self.letters:,}   (made of its own code)", font=FONT_HUD, fill=grey)
        dr.text((8, y + 76), "py Nzsqh.py", font=FONT_HUD, fill=(175, 170, 178))
        dr.text((W - 8, y + 76), f"running · {FPS} fps", font=FONT_HUD, fill=(110, 105, 112), anchor="ra")
        dr.line([(0, y + 100), (W, y + 100)], fill=(46, 38, 44))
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
