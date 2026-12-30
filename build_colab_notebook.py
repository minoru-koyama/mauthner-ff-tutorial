"""
Generate the self-contained Google Colab Student Notebook:
  Mauthner_FF_Tutorial.ipynb

Design principles:
  - Zero pip installs required on Google Colab (uses only numpy, matplotlib,
    and optional ipywidgets).
  - Completely self-contained (model code included transparently in clean,
    readable cells so students can inspect and modify every equation).
  - Progressive 5-part structure for 4th-year undergrads with mixed coding
    and quantitative backgrounds.
"""

import json


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELLS = [
    md_cell("""
# Building & Breaking a Vertebrate Decision Circuit
### Interactive Computational Neuroscience Tutorial (BIOD07H3 S)

Welcome! In this self-paced notebook, you will build, run, and virtually perturb the zebrafish hindbrain escape circuit from **Koyama et al. (2016, *eLife*)**, *"A circuit motif in the zebrafish hindbrain for a two alternative behavioral choice to turn left or right."*

When a larval zebrafish detects a sudden sound or water vibration, it must decide within **~5–15 milliseconds** whether to bend **left** or **right**—never both at once. That binary behavioral decision is driven by a single pair of giant reticulospinal neurons, the **Left and Right Mauthner (M-) cells**, controlled by bilateral **Feedforward Inhibitory (FF) interneurons**.

### What You Will Learn (No Advanced Calculus Required!)
1. **Part 1 — One Leaky Neuron:** How a single Mauthner cell integrates excitatory and inhibitory inputs (the "leaky bucket" RC-circuit model).
2. **Part 2 — Why Mix Two Levels of Detail?** Why this model uses detailed **Hodgkin–Huxley (HH)** equations for the 8th-nerve sensory afferents, but simpler **Leaky Integrate-and-Fire (LIF)** equations for FF and M-cells.
3. **Part 3 — The Full Bilateral Escape Circuit:** Watching 62 neurons execute a fast directional choice and mapping their 2D Left-vs-Right **Decision Map** and **Reaction-Time Map**.
4. **Part 4 — Virtual Circuit Perturbations:** Testing hypotheses *in silico* (removing inhibition, removing mutual FF–FF inhibition, and performing selective **low- vs. high-threshold FF ablations**).
5. **Part 5 — Your Turn (Open Sandbox):** Modifying parameters or equations yourself to invent new experiments!

> **Tip for Google Colab:** Click **Runtime → Run all** (or press `Shift + Enter` through each cell). Everything uses standard `numpy` and `matplotlib`—no installations needed!
"""),

    code_cell("""
import time
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

print("Setup complete! Ready to simulate.")
"""),

    md_cell("""
---
## Part 1: One Leaky Neuron (The Mauthner Cell as an RC Circuit)

Before wiring up 62 neurons, let's build intuition for a **single** conductance-based Leaky Integrate-and-Fire (LIF) neuron.

Think of the neuron's membrane as a **bucket with a leak**:
$$C_m \\frac{dV}{dt} = -g_L(V - E_L) - g_e(V - E_e) - g_i(V - E_i)$$

Read that equation left-to-right as a plain-English biological sentence:
- **$C_m$ (Capacitance = `2,300 pF`)**: How big the bucket is (larger capacitance → voltage changes more slowly).
- **$-g_L(V - E_L)$ (Leak current, $R_{in} = 1/g_L = 10\\,\\text{M}\\Omega$, $E_L = -79\\,\\text{mV}$)**: Always-open leak channels pulling voltage back toward rest. Notice the passive time constant $\\tau_m = C_m / g_L = 23\\,\\text{ms}$.
- **$-g_e(V - E_e)$ (Excitatory glutamate input, $E_e = 0\\,\\text{mV}$)**: Pulls membrane voltage *upward* toward $0\\,\\text{mV}$.
- **$-g_i(V - E_i)$ (Inhibitory glycine input, $E_i = -75\\,\\text{mV}$)**: Clamps/pulls membrane voltage toward $-75\\,\\text{mV}$ (notice that $-75\\,\\text{mV}$ is *close* to rest $-79\\,\\text{mV}$—this is **shunting inhibition**, which makes the membrane leaky and steals excitatory current!).
- **Spike rule:** Whenever $V$ reaches threshold $V_{th} = -61\\,\\text{mV}$, the neuron fires a spike and resets to $E_L$.

> **Unit convenience:** When we use `(mV, ms, nS, pF, pA)`, there are **zero conversion factors** because $1\\,\\text{nS} \\times 1\\,\\text{mV} = 1\\,\\text{pA}$ and $1\\,\\text{pF} \\times 1\\,\\text{mV} / 1\\,\\text{ms} = 1\\,\\text{pA}$!

### Predict Before You Run
In the cell below, an excitatory pulse arrives at `t = 5 ms` (and a second stronger burst at `t = 20 ms`). What happens when we add **shunting glycine inhibition** (`g_inh_jump = 400 nS`, reversal `-75 mV`) at `t = 20.3 ms`?
"""),

    code_cell("""
def simulate_single_mcell(
    exc_times_ms=(5.0, 20.0, 21.0, 22.0),
    inh_times_ms=(),
    g_exc_jump_nS=120.0,
    g_inh_jump_nS=400.0,
    gl_nS=100.0,       # 1 / (10 MOhm)
    cm_pF=2300.0,      # 2.3 nF
    el_mV=-79.0,
    er_mV=-75.0,
    vt_mV=-61.0,
    tau_syn_ms=2.0,
    dt_ms=0.05,
    t_total_ms=40.0,
):
    n_steps = int(round(t_total_ms / dt_ms))
    t = np.arange(n_steps) * dt_ms
    v = np.empty(n_steps)
    ge = np.empty(n_steps)
    gi = np.empty(n_steps)

    v_curr = el_mV
    ge_curr = 0.0
    gi_curr = 0.0
    exc_steps = {int(round(ts / dt_ms)) for ts in exc_times_ms}
    inh_steps = {int(round(ts / dt_ms)) for ts in inh_times_ms}
    decay = np.exp(-dt_ms / tau_syn_ms)
    spikes = []

    for k in range(n_steps):
        if k in exc_steps:
            ge_curr += g_exc_jump_nS
        if k in inh_steps:
            gi_curr += g_inh_jump_nS

        v[k] = v_curr
        ge[k] = ge_curr
        gi[k] = gi_curr

        # Semi-implicit Euler step (unconditionally stable)
        g_tot = gl_nS + ge_curr + gi_curr
        num = gl_nS * el_mV + ge_curr * 0.0 + gi_curr * er_mV
        v_curr = (v_curr + (dt_ms / cm_pF) * num) / (1.0 + (dt_ms / cm_pF) * g_tot)

        if v_curr >= vt_mV:
            spikes.append(t[k])
            v_curr = el_mV

        ge_curr *= decay
        gi_curr *= decay

    return t, v, ge, gi, spikes

# Compare excitation alone vs. excitation + slightly delayed shunting inhibition
t, v_no_inh, ge, _, spk_no_inh = simulate_single_mcell(
    exc_times_ms=(5.0, 20.0, 20.8, 21.6),
    inh_times_ms=(),
)
_, v_with_inh, _, gi, spk_with_inh = simulate_single_mcell(
    exc_times_ms=(5.0, 20.0, 20.8, 21.6),
    inh_times_ms=(20.3, 21.1),
)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax1.plot(t, v_no_inh, color="#ef4444", lw=2, label=f"Excitation only (spikes: {len(spk_no_inh)})")
for ts in spk_no_inh:
    ax1.vlines(ts, -61, 0, color="#ef4444", lw=2)
ax1.plot(t, v_with_inh, color="#3b82f6", lw=2, label=f"Excitation + Shunting Inhibition (spikes: {len(spk_with_inh)})")
ax1.axhline(-61, color="#f59e0b", ls="--", lw=1.2, label="Threshold (-61 mV)")
ax1.set_ylabel("M-cell Vm [mV]")
ax1.set_ylim(-83, 5)
ax1.legend(loc="upper right", fontsize=9)
ax1.set_title("Part 1: Single Mauthner Cell (LIF) — Shunting Inhibition Blocks Spiking")

ax2.plot(t, ge, color="#10b981", lw=1.8, label="Excitatory g_e (glutamate)")
ax2.plot(t, gi, color="#f59e0b", lw=1.8, label="Inhibitory g_i (glycine)")
ax2.set_ylabel("Conductance [nS]")
ax2.set_xlabel("Time [ms]")
ax2.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.show()
"""),

    md_cell("""
---
## Part 2: Why Mix Hodgkin–Huxley (HH) + LIF in the Same Model?

In real zebrafish, auditory 8th-nerve afferents make **mixed electrical (gap junction) + chemical** synapses onto the Mauthner cell, and **electrical gap junctions** onto the FF interneurons.

An electrical gap junction passes current directly proportional to the voltage difference between the two cells:
$$I_{\\text{gap}} = g_{\\text{gap}} \\cdot (V_{\\text{pre}} - V_{\\text{post}})$$

Why couldn't we use an LIF model for the 8th-nerve afferents too?
- An LIF neuron only tracks *subthreshold* voltage and instantaneously resets at threshold—it **has no action potential waveform**!
- Without a realistic action potential peaking near `+20 mV`, $V_{\\text{pre}} - V_{\\text{post}}$ never injects the fast depolarizing current pulse across the gap junction.
- Furthermore, real sensory fibers span a range of **cell sizes** (`2,000` to `20,000 μm²`). Smaller cells have higher input resistance (lower leak conductance) and smaller capacitance, so they fire **earlier and faster** to weak stimuli (**Henneman's size principle**).

Let's simulate 30 size-graded Hodgkin–Huxley 8th-nerve neurons and see this recruitment order directly!
"""),

    code_cell("""
def _safe_x_over_expm1(x):
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-6
    safe_x = np.where(small, 1.0, x)
    return np.where(small, 1.0 - 0.5 * x + (x * x) / 12.0, safe_x / np.expm1(safe_x))


def hh_rates(v, vt=-63.0):
    x = v - vt
    am = 0.32 * 4.0 * _safe_x_over_expm1((13.0 - x) / 4.0)
    bm = 0.28 * 5.0 * _safe_x_over_expm1((x - 40.0) / 5.0)
    ah = 0.128 * np.exp((17.0 - x) / 18.0)
    bh = 4.0 / (1.0 + np.exp((40.0 - x) / 5.0))
    an = 0.032 * 5.0 * _safe_x_over_expm1((15.0 - x) / 5.0)
    bn = 0.5 * np.exp((10.0 - x) / 40.0)
    return am, bm, ah, bh, an, bn


def simulate_cochlea_hh(stim_nA=0.5, nc=30, dt=0.02, t_total=50.0):
    n_steps = int(round(t_total / dt))
    t = np.arange(n_steps) * dt
    areas = np.linspace(2000.0, 20000.0, nc)  # um^2
    cm = 1e-2 * areas     # pF
    gl = 5e-4 * areas     # nS
    gna = 1.0 * areas     # nS
    gkd = 2.0 * areas     # nS
    El, EK, ENa, VT = -79.0, -90.0, 50.0, -63.0

    v = np.full(nc, El)
    am, bm, ah, bh, an, bn = hh_rates(v, VT)
    m, h, n = am / (am + bm), ah / (ah + bh), an / (an + bn)
    v_rec = np.empty((nc, n_steps))

    for k in range(n_steps):
        v_rec[:, k] = v
        I = stim_nA * 1000.0 if (10.0 <= t[k] < 40.0) else 0.0
        am, bm, ah, bh, an, bn = hh_rates(v, VT)
        m_inf, h_inf, n_inf = am / (am + bm), ah / (ah + bh), an / (an + bn)
        m = m_inf + (m - m_inf) * np.exp(-dt * (am + bm))
        h = h_inf + (h - h_inf) * np.exp(-dt * (ah + bh))
        n = n_inf + (n - n_inf) * np.exp(-dt * (an + bn))
        gna_e = gna * (m ** 3) * h
        gkd_e = gkd * (n ** 4)
        v = (v + (dt / cm) * (gl * El + gna_e * ENa + gkd_e * EK + I)) / (1.0 + (dt / cm) * (gl + gna_e + gkd_e))
    return t, v_rec, areas


t_c, v_c, areas = simulate_cochlea_hh(stim_nA=0.5)
fig, axes = plt.subplots(4, 1, figsize=(8, 5.2), sharex=True, sharey=True)
for ax, idx in zip(axes, [0, 10, 20, 29]):
    ax.plot(t_c, v_c[idx], color="#0284c7", lw=1.6)
    ax.axvspan(10, 40, color="#38bdf8", alpha=0.1)
    ax.set_ylabel(f"Cell #{idx}\\n({areas[idx]:.0f} um²)", fontsize=8.5)
axes[0].set_title("Part 2: Size-Graded Hodgkin–Huxley 8th-Nerve Afferents (I = 0.5 nA)")
axes[-1].set_xlabel("Time [ms]")
plt.tight_layout()
plt.show()
"""),

    md_cell("""
Notice how **Cell #0** (smallest, `2,000 μm²`) fires rapidly right after stimulus onset, whereas **Cell #29** (largest, `20,000 μm²`) stays silent at `0.5 nA`! Keep that recruitment order in mind—it will become the key to the selective ablation puzzle in Part 4.

---
## Part 3: The Full Bilateral Mauthner–FF Escape Circuit

Now let's put the whole **62-neuron** circuit together:
- **Left & Right 8th nerve** (`30` HH cells per side)
- **Left & Right FF interneurons** (`30` LIF cells per side, coupled 1-to-1 via gap junctions to 8th nerve)
- **Left & Right Mauthner cells** (`1` LIF cell per side, receiving 8th-nerve excitation + FF inhibition)

The three key inhibitory circuit parameters discovered in Koyama et al. (2016):
1. **Ipsilateral FF → M** (`g_ipsiFF_M = 25 nS`)
2. **Contralateral FF → M** (`g_contraFF_M = 2.5 × g_ipsiFF_M = 62.5 nS` — **2.5× stronger across the midline!**)
3. **Mutual FF ↔ FF inhibition** (`g_contraFF_FF = 12 nS` — Left and Right FF populations inhibit each other!)
"""),

    code_cell("""
@dataclass
class CircuitParams:
    n_cochlea: int = 30
    n_ff: int = 30
    dt: float = 0.02
    t_baseline: float = 10.0
    t_stim: float = 40.0
    t_post: float = 10.0

    # M-cell LIF
    gl_M: float = 100.0        # 1 / 10 MOhm
    el_M: float = -79.0
    er_M: float = -75.0
    vt_M: float = -61.0
    memc_M: float = 2300.0     # 2.3 nF

    # FF LIF
    gl_FF: float = 2.5         # 1 / 400 MOhm
    el_FF: float = -77.0
    er_FF: float = -75.0
    vt_FF: float = -61.0
    memc_FF: float = 25.0      # 10 ms * gl_FF
    refrac_FF: float = 1.0

    # Synapses
    tau_glut: float = 2.0
    tau_gly: float = 2.0
    delay_C_to_M: float = 0.7
    delay_FF: float = 0.3
    g_gap_8th_M: float = 15.0
    gap_to_chem_ratio: float = 0.8
    g_gap_8th_FF: float = 10.0
    g_ipsiFF_M: float = 25.0
    contra_ipsi_ratio: float = 2.5
    g_contraFF_FF: float = 12.0

    # Virtual ablation on Right FF: 'none', 'unilateral', 'lower_half', 'higher_half', 'balanced_half'
    ablation: str = "none"

    # 8th-nerve HH
    El_C: float = -79.0
    EK_C: float = -90.0
    ENa_C: float = 50.0
    VT_C: float = -63.0
    area_min_um2: float = 2000.0
    area_max_um2: float = 20000.0
    v_thresh_C: float = -20.0
    refrac_C: float = 1.0

    @property
    def g_8th_M(self):
        return self.gap_to_chem_ratio * self.g_gap_8th_M

    @property
    def g_contraFF_M(self):
        return self.contra_ipsi_ratio * self.g_ipsiFF_M


def ff_active_mask(n_ff, ablation):
    mask = np.ones(2 * n_ff, dtype=np.float64)
    if ablation == "none":
        return mask
    elif ablation == "unilateral":
        mask[n_ff:] = 0.0
    elif ablation == "lower_half":
        mask[n_ff : n_ff + n_ff // 2] = 0.0
    elif ablation == "higher_half":
        mask[n_ff + n_ff // 2 :] = 0.0
    elif ablation == "balanced_half":
        mask[n_ff + 1 : 2 * n_ff : 2] = 0.0
    else:
        raise ValueError(f"Unknown ablation: {ablation}")
    return mask


def simulate_trial(left_nA, right_nA, params=None):
    if params is None:
        params = CircuitParams()
    dt = params.dt
    n_steps = int(round((params.t_baseline + params.t_stim + params.t_post) / dt))
    t = np.arange(n_steps) * dt
    nc, nff = params.n_cochlea, params.n_ff
    n_c_tot, n_ff_tot = 2 * nc, 2 * nff

    areas = np.tile(np.linspace(params.area_min_um2, params.area_max_um2, nc), 2)
    cm_C, gl_C, gna_C, gkd_C = 1e-2 * areas, 5e-4 * areas, 1.0 * areas, 2.0 * areas

    v_C = np.full(n_c_tot, params.El_C)
    am, bm, ah, bh, an, bn = hh_rates(v_C, params.VT_C)
    m_C, h_C, n_C = am / (am + bm), ah / (ah + bh), an / (an + bn)
    ref_steps_C = int(round(params.refrac_C / dt))
    ref_C = np.zeros(n_c_tot, dtype=np.int32)
    prev_abv_C = np.zeros(n_c_tot, dtype=bool)

    v_FF = np.full(n_ff_tot, params.el_FF)
    gi_FF = np.zeros(n_ff_tot)
    ref_steps_FF = int(round(params.refrac_FF / dt))
    ref_FF = np.zeros(n_ff_tot, dtype=np.int32)
    mask = ff_active_mask(nff, params.ablation)
    ggap_FF = params.g_gap_8th_FF * mask

    v_M = np.full(2, params.el_M)
    ge_M, gi_M = np.zeros(2), np.zeros(2)

    d_c2m = max(1, int(round(params.delay_C_to_M / dt)))
    d_ff = max(1, int(round(params.delay_FF / dt)))
    rCL, rCR = np.zeros(d_c2m + 1, dtype=np.int32), np.zeros(d_c2m + 1, dtype=np.int32)
    rFL, rFR = np.zeros(d_ff + 1, dtype=np.int32), np.zeros(d_ff + 1, dtype=np.int32)

    decay_e = np.exp(-dt / params.tau_glut)
    decay_i = np.exp(-dt / params.tau_gly)

    v_C_rec = np.empty((n_c_tot, n_steps))
    v_M_rec = np.empty((2, n_steps))
    spk_FF, spk_M = [], []

    i_start = int(round(params.t_baseline / dt))
    i_end = int(round((params.t_baseline + params.t_stim) / dt))
    I_stim = np.zeros(n_c_tot)
    I_stim[:nc] = left_nA * 1000.0
    I_stim[nc:] = right_nA * 1000.0

    for k in range(n_steps):
        v_C_rec[:, k] = v_C
        v_M_rec[:, k] = v_M

        ic = k % (d_c2m + 1)
        if rCL[ic]: ge_M[0] += int(rCL[ic]) * params.g_8th_M; rCL[ic] = 0
        if rCR[ic]: ge_M[1] += int(rCR[ic]) * params.g_8th_M; rCR[ic] = 0

        ifx = k % (d_ff + 1)
        aFL, aFR = int(rFL[ifx]), int(rFR[ifx])
        rFL[ifx] = 0; rFR[ifx] = 0
        if aFL:
            gi_M[0] += aFL * params.g_ipsiFF_M
            gi_M[1] += aFL * params.g_contraFF_M
            gi_FF[nff:] += aFL * params.g_contraFF_FF
        if aFR:
            gi_M[0] += aFR * params.g_contraFF_M
            gi_M[1] += aFR * params.g_ipsiFF_M
            gi_FF[:nff] += aFR * params.g_contraFF_FF

        # 1. 8th-nerve HH
        I_c = I_stim if (i_start <= k < i_end) else 0.0
        am, bm, ah, bh, an, bn = hh_rates(v_C, params.VT_C)
        m_C = (am/(am+bm)) + (m_C - am/(am+bm)) * np.exp(-dt * (am + bm))
        h_C = (ah/(ah+bh)) + (h_C - ah/(ah+bh)) * np.exp(-dt * (ah + bh))
        n_C = (an/(an+bn)) + (n_C - an/(an+bn)) * np.exp(-dt * (an + bn))
        gna_e, gkd_e = gna_C * (m_C**3) * h_C, gkd_C * (n_C**4)
        v_C_new = (v_C + (dt/cm_C)*(gl_C*params.El_C + gna_e*params.ENa_C + gkd_e*params.EK_C + I_c)) / (1.0 + (dt/cm_C)*(gl_C + gna_e + gkd_e))

        abv = v_C_new >= params.v_thresh_C
        fC = abv & (~prev_abv_C) & (ref_C <= 0)
        prev_abv_C = abv
        ref_C = np.maximum(0, ref_C - 1)
        if np.any(fC):
            ref_C[fC] = ref_steps_C
            dc = (k + d_c2m) % (d_c2m + 1)
            rCL[dc] += int(np.sum(fC[:nc]))
            rCR[dc] += int(np.sum(fC[nc:]))

        # 2. FF LIF
        igap_FF = ggap_FF * (v_C - v_FF)
        v_FF_new = (v_FF + (dt/params.memc_FF)*(params.gl_FF*params.el_FF + gi_FF*params.er_FF + igap_FF)) / (1.0 + (dt/params.memc_FF)*(params.gl_FF + gi_FF))
        in_ref = ref_FF > 0
        v_FF_new = np.where(in_ref, params.el_FF, v_FF_new)
        ref_FF = np.maximum(0, ref_FF - 1)
        fFF = (v_FF_new >= params.vt_FF) & (~in_ref) & (mask > 0.5)
        if np.any(fFF):
            v_FF_new[fFF] = params.el_FF
            ref_FF[fFF] = ref_steps_FF
            df = (k + d_ff) % (d_ff + 1)
            rFL[df] += int(np.sum(fFF[:nff]))
            rFR[df] += int(np.sum(fFF[nff:]))
            for idx in np.flatnonzero(fFF):
                spk_FF.append((int(idx), k * dt))
        gi_FF *= decay_i

        # 3. Mauthner LIF
        igap_M = np.array([
            params.g_gap_8th_M * np.sum(v_C[:nc] - v_M[0]),
            params.g_gap_8th_M * np.sum(v_C[nc:] - v_M[1]),
        ])
        v_M_new = (v_M + (dt/params.memc_M)*(params.gl_M*params.el_M + gi_M*params.er_M + igap_M)) / (1.0 + (dt/params.memc_M)*(params.gl_M + ge_M + gi_M))
        fM = v_M_new >= params.vt_M
        if np.any(fM):
            for mi in np.flatnonzero(fM):
                spk_M.append((int(mi), k * dt))
            v_M_new[fM] = params.el_M
        ge_M *= decay_e; gi_M *= decay_i

        v_C, v_FF, v_M = v_C_new, v_FF_new, v_M_new

    lat_L = next((ts - params.t_baseline for c, ts in spk_M if c == 0), np.nan)
    lat_R = next((ts - params.t_baseline for c, ts in spk_M if c == 1), np.nan)
    return {"t": t, "v_C": v_C_rec, "v_M": v_M_rec, "spk_FF": spk_FF, "spk_M": spk_M, "lat_L": lat_L, "lat_R": lat_R}


def simulate_grid(stim_values=None, params=None):
    \"\"\"Fast vectorized 2D sweep over all (Left, Right) stimulus pairs (~2s for 25x25).\"\"\"
    if params is None:
        params = CircuitParams()
    if stim_values is None:
        stim_values = np.linspace(0.0, 1.2, 25)
    stim_values = np.asarray(stim_values, dtype=np.float64)
    ng = len(stim_values)
    B = ng * ng
    dt = params.dt
    n_steps = int(round((params.t_baseline + params.t_stim + params.t_post) / dt))
    i_start = int(round(params.t_baseline / dt))
    i_end = int(round((params.t_baseline + params.t_stim) / dt))
    nc, nff = params.n_cochlea, params.n_ff

    # Pre-solve 1D Cochlea HH responses for the ng unique stimulus levels
    areas = np.linspace(params.area_min_um2, params.area_max_um2, nc)
    cm_s, gl_s, gna_s, gkd_s = (1e-2*areas)[None,:], (5e-4*areas)[None,:], (1.0*areas)[None,:], (2.0*areas)[None,:]
    vC = np.full((ng, nc), params.El_C)
    am, bm, ah, bh, an, bn = hh_rates(vC, params.VT_C)
    mC, hC, nC = am/(am+bm), ah/(ah+bh), an/(an+bn)
    refC = np.zeros((ng, nc), dtype=np.int32)
    prevC = np.zeros((ng, nc), dtype=bool)
    ref_steps_C = int(round(params.refrac_C / dt))
    I1d = (stim_values * 1000.0)[:, None]
    vC_hist = np.empty((n_steps, ng, nc))
    c_spks = np.zeros((n_steps, ng), dtype=np.int16)

    for k in range(n_steps):
        vC_hist[k] = vC
        Ic = I1d if (i_start <= k < i_end) else 0.0
        am, bm, ah, bh, an, bn = hh_rates(vC, params.VT_C)
        mC = (am/(am+bm)) + (mC - am/(am+bm)) * np.exp(-dt*(am+bm))
        hC = (ah/(ah+bh)) + (hC - ah/(ah+bh)) * np.exp(-dt*(ah+bh))
        nC = (an/(an+bn)) + (nC - an/(an+bn)) * np.exp(-dt*(an+bn))
        gna_e, gkd_e = gna_s*(mC**3)*hC, gkd_s*(nC**4)
        vC_new = (vC + (dt/cm_s)*(gl_s*params.El_C + gna_e*params.ENa_C + gkd_e*params.EK_C + Ic)) / (1.0 + (dt/cm_s)*(gl_s + gna_e + gkd_e))
        abv = vC_new >= params.v_thresh_C
        fired = abv & (~prevC) & (refC <= 0)
        prevC = abv
        refC = np.maximum(0, refC - 1)
        if np.any(fired):
            refC[fired] = ref_steps_C
            c_spks[k] = np.sum(fired, axis=1)
        vC = vC_new

    li = np.repeat(np.arange(ng), ng)
    ri = np.tile(np.arange(ng), ng)
    vC_sum = np.sum(vC_hist, axis=2)

    vFF = np.full((B, 2*nff), params.el_FF)
    giFF = np.zeros((B, 2*nff))
    refFF = np.zeros((B, 2*nff), dtype=np.int32)
    ref_steps_FF = int(round(params.refrac_FF / dt))
    mask = ff_active_mask(nff, params.ablation)[None, :]
    ggap_FF = params.g_gap_8th_FF * mask

    vM = np.full((B, 2), params.el_M)
    geM, giM = np.zeros((B, 2)), np.zeros((B, 2))
    d_c2m = max(1, int(round(params.delay_C_to_M / dt)))
    d_ff = max(1, int(round(params.delay_FF / dt)))
    rFL = np.zeros((d_ff + 1, B), dtype=np.int16)
    rFR = np.zeros((d_ff + 1, B), dtype=np.int16)
    decay_e, decay_i = np.exp(-dt/params.tau_glut), np.exp(-dt/params.tau_gly)
    first_L, first_R = np.full(B, np.nan), np.full(B, np.nan)

    for k in range(n_steps):
        if k >= d_c2m:
            src = c_spks[k - d_c2m]
            geM[:, 0] += src[li] * params.g_8th_M
            geM[:, 1] += src[ri] * params.g_8th_M

        ifx = k % (d_ff + 1)
        aFL, aFR = rFL[ifx].copy(), rFR[ifx].copy()
        rFL[ifx] = 0; rFR[ifx] = 0
        if np.any(aFL):
            giM[:, 0] += aFL * params.g_ipsiFF_M
            giM[:, 1] += aFL * params.g_contraFF_M
            giFF[:, nff:] += (aFL * params.g_contraFF_FF)[:, None]
        if np.any(aFR):
            giM[:, 0] += aFR * params.g_contraFF_M
            giM[:, 1] += aFR * params.g_ipsiFF_M
            giFF[:, :nff] += (aFR * params.g_contraFF_FF)[:, None]

        vC_both = np.concatenate((vC_hist[k, li], vC_hist[k, ri]), axis=1)
        igap_FF = ggap_FF * (vC_both - vFF)
        vFF_new = (vFF + (dt/params.memc_FF)*(params.gl_FF*params.el_FF + giFF*params.er_FF + igap_FF)) / (1.0 + (dt/params.memc_FF)*(params.gl_FF + giFF))
        in_ref = refFF > 0
        vFF_new = np.where(in_ref, params.el_FF, vFF_new)
        refFF = np.maximum(0, refFF - 1)
        fFF = (vFF_new >= params.vt_FF) & (~in_ref) & (mask > 0.5)
        if np.any(fFF):
            vFF_new[fFF] = params.el_FF
            refFF[fFF] = ref_steps_FF
            df = (k + d_ff) % (d_ff + 1)
            rFL[df] += np.sum(fFF[:, :nff], axis=1)
            rFR[df] += np.sum(fFF[:, nff:], axis=1)
        giFF *= decay_i
        vFF = vFF_new

        igM = np.stack((params.g_gap_8th_M*(vC_sum[k, li] - nc*vM[:, 0]),
                        params.g_gap_8th_M*(vC_sum[k, ri] - nc*vM[:, 1])), axis=1)
        vM_new = (vM + (dt/params.memc_M)*(params.gl_M*params.el_M + giM*params.er_M + igM)) / (1.0 + (dt/params.memc_M)*(params.gl_M + geM + giM))
        fL, fR = vM_new[:, 0] >= params.vt_M, vM_new[:, 1] >= params.vt_M
        if np.any(fL):
            first_L[fL & np.isnan(first_L)] = k * dt - params.t_baseline
            vM_new[fL, 0] = params.el_M
        if np.any(fR):
            first_R[fR & np.isnan(first_R)] = k * dt - params.t_baseline
            vM_new[fR, 1] = params.el_M
        geM *= decay_e; giM *= decay_i
        vM = vM_new

    lat_L = first_L.reshape(ng, ng)
    lat_R = first_R.reshape(ng, ng)
    has_L, has_R = ~np.isnan(lat_L), ~np.isnan(lat_R)
    dec = np.zeros((ng, ng), dtype=np.int8)
    dec[has_L & (~has_R)] = 1
    dec[(~has_L) & has_R] = 2
    dec[has_L & has_R] = 3
    return {"stim": stim_values, "decision": dec, "min_lat": np.fmin(lat_L, lat_R), "lat_L": lat_L, "lat_R": lat_R}


def plot_trial(res, title=""):
    t = res["t"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    # 1. Sampled 8th-nerve HH traces
    for off, idx in enumerate([0, 10, 20, 29]):
        axes[0].plot(t, res["v_C"][idx] - off * 140, color="#ef4444", lw=1.2, label="Left C" if off == 0 else None)
        axes[0].plot(t, res["v_C"][30 + idx] - off * 140, color="#3b82f6", lw=1.2, alpha=0.8, label="Right C" if off == 0 else None)
    axes[0].axvspan(10, 50, color="#38bdf8", alpha=0.08)
    axes[0].set_title("8th-Nerve Afferents (HH)")
    axes[0].set_xlabel("Time [ms]")
    axes[0].set_yticks([-off * 140 - 70 for off in range(4)])
    axes[0].set_yticklabels(["#0 (small)", "#10", "#20", "#29 (large)"])
    axes[0].legend(fontsize=8, loc="upper right")

    # 2. FF Raster
    l_spks = [(ts, i) for i, ts in res["spk_FF"] if i < 30]
    r_spks = [(ts, i) for i, ts in res["spk_FF"] if i >= 30]
    if l_spks:
        axes[1].scatter(*zip(*l_spks), s=8, c="#ef4444", label="Left FF")
    if r_spks:
        axes[1].scatter(*zip(*r_spks), s=8, c="#3b82f6", label="Right FF")
    axes[1].axhline(29.5, color="gray", ls="--", lw=1)
    axes[1].axvspan(10, 50, color="#38bdf8", alpha=0.08)
    axes[1].set_ylim(-1, 60)
    axes[1].set_title("FF Interneurons (LIF Raster)")
    axes[1].set_xlabel("Time [ms]")
    axes[1].set_ylabel("FF cell index (0-29 L, 30-59 R)")
    axes[1].legend(fontsize=8, loc="upper right")

    # 3. M-cells
    axes[2].plot(t, res["v_M"][0], color="#ef4444", lw=2, label=f"Left M (RT={res['lat_L']:.1f} ms)" if not np.isnan(res['lat_L']) else "Left M (silent)")
    axes[2].plot(t, res["v_M"][1], color="#3b82f6", lw=2, label=f"Right M (RT={res['lat_R']:.1f} ms)" if not np.isnan(res['lat_R']) else "Right M (silent)")
    for cell, ts in res["spk_M"]:
        axes[2].vlines(ts, -61, 0, color="#ef4444" if cell == 0 else "#3b82f6", lw=2)
    axes[2].axhline(-61, color="#f59e0b", ls="--", lw=1.2)
    axes[2].axvspan(10, 50, color="#38bdf8", alpha=0.08)
    axes[2].set_ylim(-83, 5)
    axes[2].set_title("Mauthner Cells (LIF Output)")
    axes[2].set_xlabel("Time [ms]")
    axes[2].set_ylabel("Vm [mV]")
    axes[2].legend(fontsize=8, loc="upper right")

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_decision_and_latency(grid, title=""):
    stim = grid["stim"]
    dec = grid["decision"]
    lat = grid["min_lat"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    cmap_dec = ListedColormap(["#1e293b", "#ef4444", "#3b82f6", "#ffffff"])
    ax1.imshow(dec.T, origin="lower", extent=[stim[0], stim[-1], stim[0], stim[-1]], cmap=cmap_dec, vmin=0, vmax=3)
    ax1.plot([0, 1.2], [0, 1.2], "w--", alpha=0.4, lw=1)
    ax1.set_xlabel("Left Stimulus [nA]")
    ax1.set_ylabel("Right Stimulus [nA]")
    ax1.set_title(f"Decision Map (L={np.sum(dec==1)}, R={np.sum(dec==2)}, Both={np.sum(dec==3)}, None={np.sum(dec==0)})")

    im = ax2.imshow(lat.T, origin="lower", extent=[stim[0], stim[-1], stim[0], stim[-1]], cmap="turbo", vmin=5, vmax=22)
    ax2.plot([0, 1.2], [0, 1.2], "w--", alpha=0.4, lw=1)
    ax2.set_xlabel("Left Stimulus [nA]")
    ax2.set_ylabel("Right Stimulus [nA]")
    ax2.set_title(f"First-Spike Latency (median = {np.nanmedian(lat):.2f} ms)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Latency [ms]")

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.show()
"""),

    code_cell("""
# Inspect a single ambiguous trial (Left slightly stronger than Right: 0.65 vs 0.50 nA)
res_intact = simulate_trial(left_nA=0.65, right_nA=0.50, params=CircuitParams())
plot_trial(res_intact, title="Intact Circuit — Ambiguous Bilateral Stimulus (L=0.65 nA, R=0.50 nA)")

# Now map ALL 25 x 25 = 625 stimulus pairs (~2 seconds!)
t0 = time.perf_counter()
grid_intact = simulate_grid(params=CircuitParams())
print(f"Simulated 625 trials in {time.perf_counter() - t0:.2f} s")
plot_decision_and_latency(grid_intact, title="Intact Circuit (Contra = 2.5x Ipsi, Mutual FF–FF = 12 nS)")
"""),

    md_cell("""
Look closely at the two plots above:
- Even when **both ears** are strongly stimulated (`L = 0.65 nA`, `R = 0.50 nA`), the Left FF population fires slightly earlier, suppresses Right FF via mutual inhibition, and shuts down the Right M-cell via strong `2.5×` contralateral inhibition → **only Left M fires!**
- In the 2D Decision Map, **Red = Left M only**, **Blue = Right M only**, **White = Both M fired (failed escape)**, **Dark = Neither fired**. The intact circuit achieves a razor-sharp decision boundary along the `L = R` diagonal!

---
## Part 4: Virtual Circuit Perturbations (Testing Hypotheses *In Silico*)

Why do experimentalists build models like this? Because we can perform **clean circuit perturbations in seconds** that would take months in vivo—and generate non-obvious predictions!

### Experiment 4A: What Does Each Inhibitory Pathway Actually Do?
**Predict before running:**
1. What happens if we remove **all FF inhibition** (`g_ipsiFF_M = 0`, `g_contraFF_FF = 0`)?
2. What happens if we keep strong contralateral inhibition (`2.5×`), but remove **only mutual FF–FF inhibition** (`g_contraFF_FF = 0`)? *(Hint: think about what both FF populations will do when both ears are stimulated!)*
"""),

    code_cell("""
conditions_4a = [
    ("Intact (2.5x contra, 12 nS mutual)", CircuitParams()),
    ("No FF Inhibition at all", CircuitParams(g_ipsiFF_M=0.0, contra_ipsi_ratio=0.0, g_contraFF_FF=0.0)),
    ("No Mutual FF–FF (mutual = 0)", CircuitParams(g_contraFF_FF=0.0)),
    ("Symmetric FF→M (1.0x, mutual = 0)", CircuitParams(contra_ipsi_ratio=1.0, g_contraFF_FF=0.0)),
]

cmap_dec = ListedColormap(["#1e293b", "#ef4444", "#3b82f6", "#ffffff"])
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True, sharey=True)
for ax, (label, prm) in zip(axes, conditions_4a):
    g = simulate_grid(params=prm)
    dec = g["decision"]
    ax.imshow(dec.T, origin="lower", extent=[0, 1.2, 0, 1.2], cmap=cmap_dec, vmin=0, vmax=3)
    ax.plot([0, 1.2], [0, 1.2], "w--", alpha=0.4, lw=1)
    ax.set_title(f"{label}\\nBoth={np.sum(dec==3)}, None={np.sum(dec==0)}", fontsize=9.5)
    ax.set_xlabel("Left Stim [nA]")
axes[0].set_ylabel("Right Stim [nA]")
fig.suptitle("Experiment 4A: Role of Contralateral & Mutual Feedforward Inhibition", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()
"""),

    md_cell("""
**Takeaway from 4A:**
- Without FF inhibition, **both M-cells fire simultaneously** over half of the stimulus space (huge white failure zone!).
- With strong contralateral inhibition (`2.5×`) **but no mutual FF–FF inhibition**, the two sides inhibit *each other's* M-cells so strongly that **neither M-cell fires** (the fish freezes across most of the map!).
- **Mutual inhibition between Left and Right FF** breaks the tie: the winning FF side silences the losing FF side, rescuing fast, decisive escapes!

---
### Experiment 4B: The Selective Ablation Puzzle (Low- vs. High-Threshold FF Neurons)

Suppose you laser-ablate **half (15 of 30)** of the Right FF interneurons:
- **Lower-Half Ablation:** Remove the 15 *smallest / lowest-threshold* Right FF cells.
- **Higher-Half Ablation:** Remove the 15 *largest / highest-threshold* Right FF cells.
- **Balanced-Half Ablation:** Remove 15 alternating Right FF cells across all thresholds.

**Predict before running:** All three remove the *exact same number of neurons (15 cells)*. Will they produce the same behavioral bias?
"""),

    code_cell("""
conditions_4b = [
    ("Unilateral (All 30 R-FF)", CircuitParams(ablation="unilateral")),
    ("Lower-Half (15 low-thresh)", CircuitParams(ablation="lower_half")),
    ("Higher-Half (15 high-thresh)", CircuitParams(ablation="higher_half")),
    ("Balanced-Half (15 alternating)", CircuitParams(ablation="balanced_half")),
]

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True, sharey=True)
for ax, (label, prm) in zip(axes, conditions_4b):
    g = simulate_grid(params=prm)
    dec = g["decision"]
    ax.imshow(dec.T, origin="lower", extent=[0, 1.2, 0, 1.2], cmap=cmap_dec, vmin=0, vmax=3)
    ax.plot([0, 1.2], [0, 1.2], "w--", alpha=0.4, lw=1)
    ax.set_title(f"{label}\\nL={np.sum(dec==1)}, R={np.sum(dec==2)}", fontsize=9.5)
    ax.set_xlabel("Left Stim [nA]")
axes[0].set_ylabel("Right Stim [nA]")
fig.suptitle("Experiment 4B: Ablating 15 Low-Threshold vs. 15 High-Threshold Right FF Neurons", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()
"""),

    md_cell("""
**Look at that result:**
- Removing **only the 15 low-threshold Right FF cells** produces virtually the **same massive bias** (`L >> R`) as removing **all 30** Right FF cells!
- Removing **the 15 high-threshold Right FF cells** has **almost no effect** (`L ≈ R`)!
- **Why?** Because the Mauthner escape is a race decided in the first few milliseconds—the low-threshold (earliest-firing) FF neurons win the race and shut down the opposite side before the high-threshold FF neurons even fire!

---
## Part 5: Your Turn — Open-Ended Sandbox!

Try modifying the parameters below (or editing `simulate_trial` above!) to test your own hypotheses:
1. **Timing matters:** What happens if you slow down the FF chemical synapse delay from `delay_FF = 0.3 ms` to `delay_FF = 2.0 ms` or `4.0 ms`? Does inhibition arrive too late to prevent bilateral firing?
2. **Shunting vs. hyperpolarizing inhibition:** Change `er_M` from `-75 mV` (shunting) to `-90 mV` (strongly hyperpolarizing) or `-65 mV` (depolarizing glycine, like early development!). What changes?
3. **Interactive explorer (Google Colab / Jupyter):** Run the final cell below to get interactive sliders!
"""),

    code_cell("""
# --- Edit any parameter below and re-run this cell! ---
my_params = CircuitParams(
    g_ipsiFF_M=25.0,          # Try 0, 10, 25, 40 nS
    contra_ipsi_ratio=2.5,    # Try 1.0, 2.5, 4.0
    g_contraFF_FF=12.0,       # Try 0, 6, 12, 25 nS
    delay_FF=0.3,             # Try 0.3, 1.5, 3.0 ms!
    er_M=-75.0,               # Try -90 (hyperpolarizing), -75 (shunting), -63 (immature!)
    ablation="none",          # 'none', 'unilateral', 'lower_half', 'higher_half', 'balanced_half'
)

my_trial = simulate_trial(left_nA=0.65, right_nA=0.50, params=my_params)
plot_trial(my_trial, title="Custom Sandbox — Single Trial")

my_grid = simulate_grid(params=my_params)
plot_decision_and_latency(my_grid, title="Custom Sandbox — 2D Decision & Latency Map")
"""),

    code_cell("""
# Optional interactive sliders (works automatically in Google Colab / Jupyter with ipywidgets)
try:
    import ipywidgets as widgets
    from IPython.display import display

    @widgets.interact(
        left_nA=widgets.FloatSlider(value=0.65, min=0.0, max=1.2, step=0.05, description="Left [nA]"),
        right_nA=widgets.FloatSlider(value=0.50, min=0.0, max=1.2, step=0.05, description="Right [nA]"),
        g_ipsi=widgets.FloatSlider(value=25.0, min=0.0, max=50.0, step=5.0, description="g_ipsi [nS]"),
        ratio=widgets.FloatSlider(value=2.5, min=0.0, max=4.0, step=0.5, description="Contra/Ipsi"),
        g_mut=widgets.FloatSlider(value=12.0, min=0.0, max=30.0, step=2.0, description="Mutual [nS]"),
        ablation=widgets.Dropdown(options=["none", "unilateral", "lower_half", "higher_half", "balanced_half"], value="none", description="R-FF Abl"),
    )
    def explore_trial(left_nA, right_nA, g_ipsi, ratio, g_mut, ablation):
        prm = CircuitParams(g_ipsiFF_M=g_ipsi, contra_ipsi_ratio=ratio, g_contraFF_FF=g_mut, ablation=ablation)
        res = simulate_trial(left_nA, right_nA, prm)
        plot_trial(res, title=f"L={left_nA:.2f} nA, R={right_nA:.2f} nA | contra={ratio:.1f}x, mut={g_mut:.0f} nS, abl={ablation}")
except ImportError:
    print("ipywidgets not installed locally; interactive sliders work automatically on Google Colab!")
"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
        },
        "colab": {
            "provenance": [],
            "toc_visible": True,
        },
    },
    "cells": CELLS,
}

with open("Mauthner_FF_Tutorial.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Wrote Mauthner_FF_Tutorial.ipynb ({len(CELLS)} cells)")
