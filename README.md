# Zebrafish Mauthner–FF Escape Circuit Tutorial (BIOD07H3 S)

Interactive teaching materials for **BIOD07H3 S (*Advanced Topics and Methods in Neural Circuit Analysis*)**, University of Toronto Scarborough.

Based on the bilateral hindbrain escape-decision circuit model from:
> Koyama, M., Minale, F., Shum, J., Nishimura, N., Schaffer, C. B., & Fetcho, J. R. (2016). *A circuit motif in the zebrafish hindbrain for a two alternative behavioral choice to turn left or right.* **eLife**, 5, e16808. https://doi.org/10.7554/eLife.16808

---

## Contents

| File | Audience | Description |
| :--- | :--- | :--- |
| [`index.html`](index.html) | **Instructor (Live Lecture Demo)** | Self-contained, offline-ready browser app with 9 lecture presets, a **"Predict-First Curtain"** for class voting, live circuit wiring diagram, clickable 2D decision & latency maps, and real-time HH/LIF voltage traces. Also works directly via **GitHub Pages**. |
| [`Mauthner_FF_Tutorial.ipynb`](Mauthner_FF_Tutorial.ipynb) | **Students (Google Colab)** | Zero-install self-paced Python notebook (`numpy` + `matplotlib` + `ipywidgets`) walking from a single leaky Mauthner cell to the full 62-neuron hybrid HH+LIF circuit and virtual ablation experiments. |
| [`mauthner_ff_model.py`](mauthner_ff_model.py) | **Core Simulation Engine** | Clean, validated Python 3 / NumPy implementation of the circuit equations and vectorized 2D parameter sweep. |
| [`build_live_demo.py`](build_live_demo.py) | **Build Script** | Regenerates `index.html` with exact precomputed 25×25 grids from `mauthner_ff_model.py`. |
| [`build_colab_notebook.py`](build_colab_notebook.py) | **Build Script** | Regenerates `Mauthner_FF_Tutorial.ipynb`. |

---

## Quick Start

### 1. Instructor Live Demo (Zero Setup)
Open `index.html` directly in Chrome, Firefox, or Safari—no internet connection or Python server required. Once pushed to GitHub, enabling **Settings → Pages → Branch: `main` (root)** also publishes the demo as a shareable web link.

### 2. Student Google Colab Notebook
Once pushed to a public GitHub repo (`<USER>/<REPO>`), students can launch the notebook with one click:

```markdown
https://colab.research.google.com/github/<USER>/<REPO>/blob/main/Mauthner_FF_Tutorial.ipynb
```

### 3. Local Development (`labenv` / `uv`)
```sh
uv run python mauthner_ff_model.py       # Run validation suite (~18 s)
uv run python build_live_demo.py         # Rebuild index.html (~20 s)
uv run python build_colab_notebook.py    # Rebuild Mauthner_FF_Tutorial.ipynb
```
