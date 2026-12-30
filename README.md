import math
import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

CHARS = " .:-=+*#%@"
ROMANTIC_TEXT = "For You"


def generate_bouquet():
    pts, cols, nrms = [], [], []

    def add(p, c, n):
        pts.append(p.astype(np.float32))
        cols.append(c.astype(np.float32))
        nrms.append(n.astype(np.float32))

    # 1. ورق تغليف مخملي ناعم
    u = np.linspace(-0.88, 0.72, 75)
    v = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    r = 0.15 + (uu + 0.88) * 0.50 + 0.035 * np.sin(vv * 8)
    wy = uu + 0.09 * np.sin(vv * 3) * np.clip(uu + 0.2, 0, 1)
    wp = np.stack([r * np.cos(vv), wy, r * np.sin(vv)], axis=-1).reshape(-1, 3)
    wn = np.stack([np.cos(vv), np.full_like(vv, -0.35), np.sin(vv)], axis=-1).reshape(-1, 3)
    wn /= np.linalg.norm(wn, axis=1, keepdims=True) + 1e-6
    wc = np.tile(np.array([245, 224, 232], dtype=np.float32), (wp.shape[0], 1))
    add(wp, wc, wn)

    # 2. شريط ساتان
    bv = np.linspace(0, 2 * math.pi, 90, endpoint=False)
    bu = np.linspace(-0.07, 0.07, 10)
    buu, bvv = np.meshgrid(bu, bv, indexing="ij")
    bp = np.stack([0.41 * np.cos(bvv), -0.38 + buu, 0.41 * np.sin(bvv)], axis=-1).reshape(-1, 3)
    bn = np.stack([np.cos(bvv), np.zeros_like(bvv), np.sin(bvv)], axis=-1).reshape(-1, 3)
    bc = np.tile(np.array([255, 210, 224], dtype=np.float32), (bp.shape[0], 1))
    add(bp, bc, bn)

    # 3. ورود 3D بتدرجات وردية وأحمر خفيف
    flowers = [
        (0.0, 0.95, 0.05, 0.36, (255, 130, 175)),
        (-0.37, 0.80, 0.16, 0.30, (245, 92, 145)),
        (0.37, 0.82, 0.14, 0.30, (255, 110, 162)),
        (-0.23, 0.75, -0.26, 0.28, (235, 115, 160)),
        (0.24, 0.76, -0.24, 0.28, (242, 128, 170)),
        (-0.46, 0.63, -0.05, 0.26, (220, 140, 168)),
        (0.46, 0.65, -0.06, 0.26, (226, 136, 165)),
        (0.0, 0.69, 0.37, 0.27, (255, 165, 196)),
    ]
    for cx, cy, cz, scale, base_col in flowers:
        t_stem = np.linspace(0, 1, 20)
        sp = np.stack([
            cx * (0.25 + 0.75 * t_stem),
            -0.68 + (cy + 0.68) * t_stem,
            cz * (0.25 + 0.75 * t_stem),
        ], axis=-1)
        add(
            sp,
            np.tile(np.array([72, 148, 96], dtype=np.float32), (sp.shape[0], 1)),
            np.tile(np.array([0.0, 0.5, 0.86], dtype=np.float32), (sp.shape[0], 1)),
        )

        r_vals = np.linspace(0.04, 1.0, 20)
        th_vals = np.linspace(0, 2 * math.pi, 46, endpoint=False)
        rr, tt = np.meshgrid(r_vals, th_vals, indexing="ij")
        wave = 0.5 + 0.5 * np.cos(tt * 5.0 + rr * 3.5)
        fx = cx + (rr * scale) * np.cos(tt)
        fz = cz + (rr * scale) * np.sin(tt)
        fy = cy + scale * (0.50 * (1.0 - rr) + 0.30 * wave * rr)
        fp = np.stack([fx, fy, fz], axis=-1).reshape(-1, 3)

        fn = np.stack([np.cos(tt) * 0.65, np.full_like(tt, 0.75), np.sin(tt) * 0.65], axis=-1).reshape(-1, 3)
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-6

        r_flat = rr.reshape(-1, 1)
        core = np.array([255, 226, 130], dtype=np.float32)
        petal = np.array(base_col, dtype=np.float32)
        fc = core * (1.0 - np.clip(r_flat * 2.2, 0, 1)) + petal * np.clip(r_flat * 2.2, 0, 1)
        add(fp, fc, fn)

    # 4. جزيئات مضيئة حول الباقة
    rng = np.random.default_rng(14)
    n_sp = 260
    ang = rng.uniform(0, 2 * math.pi, n_sp)
    rad = rng.uniform(0.75, 1.42, n_sp)
    hy = rng.uniform(-0.35, 1.32, n_sp)
    gp = np.stack([rad * np.cos(ang), hy, rad * np.sin(ang)], axis=-1)
    gc = np.tile(np.array([175, 222, 255], dtype=np.float32), (n_sp, 1))
    gn = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n_sp, 1))
    add(gp, gc, gn)

    return np.vstack(pts), np.vstack(cols), np.vstack(nrms)


def generate_butterfly(t):
    u = np.linspace(-1, 1, 20)
    v = np.linspace(0, 1, 14)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    wing = np.sin(vv * math.pi) * (0.35 + 0.65 * np.abs(uu))
    flap = math.sin(t * 10.0) * 0.7

    bx = uu * 0.18 * wing
    by = np.abs(bx) * flap
    bz = (vv - 0.5) * 0.20

    pts = np.stack([bx, by, bz], axis=-1).reshape(-1, 3)
    nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (pts.shape[0], 1))
    col = np.tile(np.array([95, 195, 255], dtype=np.float32), (pts.shape[0], 1))

    orbit = t * 1.4
    offset = np.array([
        0.95 * math.cos(orbit),
        0.86 + 0.16 * math.sin(t * 3.0),
        0.95 * math.sin(orbit),
    ], dtype=np.float32)
    return pts + offset, col, nrm


def render_frame(pts, cols, nrms, width=136, height=60, yaw=0.0, pitch=-0.22):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    R = Rx @ Ry

    p_rot = pts @ R.T
    n_rot = nrms @ R.T

    cam_z = 2.65
    z = cam_z - p_rot[:, 2]
    valid = z > 0.2
    p_rot, n_rot, c_val, z = p_rot[valid], n_rot[valid], cols[valid], z[valid]

    fov = min(width * 0.52, height * 1.05) * 1.15
    sx = (p_rot[:, 0] / z * fov + width * 0.5).astype(np.int32)
    sy_px = (-p_rot[:, 1] / z * (fov * 0.55) + height * 0.56).astype(np.int32)

    inside = (sx >= 0) & (sx < width) & (sy_px >= 0) & (sy_px < height)
    sx, sy_px, z, n_rot, c_val = sx[inside], sy_px[inside], z[inside], n_rot[inside], c_val[inside]

    light = np.array([0.45, 0.72, 0.52], dtype=np.float32)
    light /= np.linalg.norm(light)
    shade = 0.30 + 0.70 * np.clip(n_rot @ light, 0.0, 1.0)
    lit_col = np.clip(c_val * shade[:, None], 0, 255).astype(np.uint8)

    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    lum = np.zeros((height, width), dtype=np.float32)

    for idx in np.argsort(-z):
        x_i, y_i, z_i = sx[idx], sy_px[idx], z[idx]
        if z_i < zbuf[y_i, x_i]:
            zbuf[y_i, x_i] = z_i
            rgb[y_i, x_i] = lit_col[idx]
            lum[y_i, x_i] = shade[idx]

    return rgb, lum


def ascii_to_image(rgb, lum, show_caption=False):
    h, w, _ = rgb.shape
    cell_w, cell_h = 8, 14
    img = Image.new("RGB", (w * cell_w, h * cell_h + (70 if show_caption else 0)), (10, 8, 14))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    for r in range(h):
        for c in range(w):
            v = lum[r, c]
            if v <= 0.03:
                continue
            ch = CHARS[min(len(CHARS) - 1, int(v * (len(CHARS) - 1)))]
            rr, gg, bb = int(rgb[r, c, 0]), int(rgb[r, c, 1]), int(rgb[r, c, 2])
            draw.text((c * cell_w, r * cell_h), ch, fill=(rr, gg, bb), font=font)

    if show_caption:
        draw.text((img.width // 2 - 24, img.height - 45), ROMANTIC_TEXT, fill=(255, 195, 220), font=font)
    return img


def main():
    base_pts, base_cols, base_nrms = generate_bouquet()
    frames = []
    total = 110

    for i in range(total):
        t = i * 0.11
        b_pts, b_cols, b_nrms = generate_butterfly(t)
        pts = np.vstack([base_pts, b_pts])
        cols = np.vstack([base_cols, b_cols])
        nrms = np.vstack([base_nrms, b_nrms])

        rgb, lum = render_frame(pts, cols, nrms, yaw=t * 0.45, pitch=-0.22)
        img = ascii_to_image(rgb, lum, show_caption=(i >= total - 30))
        frames.append(np.array(img))

        if i % 5 == 0:
            lines = []
            for r in range(0, rgb.shape[0], 2):
                row = []
                for c in range(0, rgb.shape[1], 2):
                    v = lum[r, c]
                    if v <= 0.03:
                        row.append(" ")
                    else:
                        ch = CHARS[min(len(CHARS) - 1, int(v * (len(CHARS) - 1)))]
                        rr, gg, bb = int(rgb[r, c, 0]), int(rgb[r, c, 1]), int(rgb[r, c, 2])
                        row.append(f"\x1b[38;2;{rr};{gg};{bb}m{ch}")
                lines.append("".join(row) + "\x1b[0m")
            sys.stdout.write("\x1b[H" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            time.sleep(0.01)

    imageio.mimsave("bouquet_for_her.mp4", frames, fps=20)
    Image.fromarray(frames[-1]).save("bouquet_for_her.png")
    print("\nSaved: bouquet_for_her.mp4 and bouquet_for_her.png")


if __name__ == "__main__":
    main()
# ASCII 3D in Python

3D animations drawn only with text characters. These are the ones from my TikTok.

Every animation is one single file called `Nzsqh.py` (or `Nzsqh.html` for the two browser ones), no project setup, no assets. Pick a folder, run it, watch it. The source code types itself at the bottom of the screen while it plays.

## How to run

Python 3.9+ on Windows, macOS or Linux.

```bash
pip install numpy pillow
cd rose
python Nzsqh.py
```

It renders all the frames first (you'll see a progress %), then plays them back at 30 fps in a window.

To get an mp4 instead:

```bash
pip install imageio-ffmpeg
python Nzsqh.py --save
```

It writes `Nzsqh.mp4` next to the script.

The ones marked *ray marched* below are a lot heavier, give them a minute (or just use `--save` and go get a coffee).

`ring` also needs `pip install pygame`. `dragon`, `abyss` and `gift-box` are plain html, just open them in a browser.

## The animations

### Love stuff

| Folder | |
|---|---|
| [`letter`](letter) | an envelope opens, a rose grows and "For You" gets handwritten under it |
| [`rose`](rose) | a rose for you *(ray marched)* |
| [`ring`](ring) | a diamond ring that builds itself character by character and spins |
| [`heart`](heart) | a 3D heart made of its own source code, with an ECG line |
| [`love-heart`](love-heart) | a heart made of "i love you" in 44 languages |
| [`forever`](forever) | two rings drawn in light |
| [`sakura`](sakura) | a cherry tree in front of the moon, the petals write a message |
| [`gift-box`](gift-box) | a gift box unties itself, roses grow out of it, then a girl and her cat show up (1 min, browser) |

### Space

| Folder | |
|---|---|
| [`launch`](launch) | rocket launch, earth orbit, then a tour of the planets *(ray marched)* |
| [`black-hole`](black-hole) | black hole with a lensed accretion disk |
| [`galaxy`](galaxy) | a spiral galaxy forming |
| [`milky-way`](milky-way) | the milky way |
| [`saturn`](saturn) | saturn and its rings |
| [`earth`](earth) | the earth turning, day side and night side |
| [`wormhole`](wormhole) | flying through a wormhole |

### Math and illusions

| Folder | |
|---|---|
| [`tesseract`](tesseract) | a 4D hypercube rotating |
| [`hopf`](hopf) | the hopf fibration |
| [`mandelbulb`](mandelbulb) | mandelbulb fractal *(ray marched)* |
| [`lorenz`](lorenz) | lorenz attractor, aka the butterfly effect |
| [`dna`](dna) | a DNA double helix building itself, base pair by base pair |
| [`impossible`](impossible) | the impossible triangle |
| [`which-way`](which-way) | a spinning sphere. which way is it turning? |
| [`aftereffect`](aftereffect) | stare at the spiral, then look at your hand |

### Animals

| Folder | |
|---|---|
| [`cat`](cat) | a cat sitting, a butterfly lands on its nose *(ray marched)* |
| [`two-cats`](two-cats) | two cats on a roof under the moon *(ray marched)* |
| [`fox`](fox) | a fox in the snow *(ray marched)* |
| [`owl`](owl) | an owl at night *(ray marched)* |
| [`jellyfish`](jellyfish) | jellyfish in the deep |
| [`firefly`](firefly) | a firefly paints a butterfly of light *(ray marched)* |

### Scenes

| Folder | |
|---|---|
| [`drop`](drop) | a water drop falls into a pond at night, in slow motion *(ray marched)* |
| [`street-lamp`](street-lamp) | a street lamp flickers on in the rain *(ray marched)* |
| [`samurai`](samurai) | a samurai plants his katana under a cherry tree *(ray marched)* |
| [`flyover`](flyover) | flying over mountains at sunset |
| [`bismuth`](bismuth) | a bismuth crystal growing |
| [`bedwars`](bedwars) | a blocky player defending his bed |

### Paintings

| Folder | |
|---|---|
| [`starry-night`](starry-night) | van gogh's starry night, in ascii |
| [`great-wave`](great-wave) | hokusai's great wave, in 3D |
| [`two-faces`](two-faces) | two faces made of flowers... or is it a vase? |

### In the browser (real time)

| Folder | |
|---|---|
| [`dragon`](dragon) | a dragon summoned out of a magic circle |
| [`abyss`](abyss) | something big wakes up at the bottom of the ocean |
| [`gift-box`](gift-box) | the gift box, with replay and a button to export the video |

## Changing stuff

The settings are at the top of each file (size, duration, colors, the messages). For the love ones you can put your own text in there.

## How it works (short version)

Each frame is computed in numpy: either points/meshes projected with a tiny camera + z-buffer, or signed distance functions ray marched per character cell. The brightness of every cell picks a character from a ramp (` .:-=+*#%@` and friends), then Pillow draws the characters with a glow pass on top. That's it, no 3D engine.

## License

MIT, do whatever you want with it. A credit is always nice.
