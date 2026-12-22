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
