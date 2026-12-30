"""
Bilateral Zebrafish Mauthner–Feedforward Inhibition (FF) Escape Circuit Model
=============================================================================
Modernized Python 3 / NumPy implementation based on:
  Koyama et al. (2016) eLife, "A circuit motif in the zebrafish hindbrain for
  a two alternative behavioral choice to turn left or right"
  (https://doi.org/10.7554/eLife.16808)

Unit system (zero conversion factors):
  - Voltage:      mV
  - Time:         ms
  - Conductance:  nS
  - Capacitance:  pF    (1 pF * 1 mV / 1 ms = 1 pA)
  - Current:      pA    (1 nS * 1 mV = 1 pA; 1 nA = 1000 pA)

Hybrid modeling architecture (matching level of abstraction to biology):
  1. 8th-nerve auditory afferents (C, 30/side):
     Conductance-based Hodgkin–Huxley (HH) neurons with linearly graded surface
     areas (2,000 to 20,000 um^2). Graded area produces size-dependent
     recruitment, and explicit HH action potential waveforms are required to
     drive electrical gap junctions (I_gap = g_gap * (V_pre - V_post)).
  2. Feedforward inhibitory interneurons (FF, 30/side) & Mauthner cells (M, 1/side):
     Conductance-based Leaky Integrate-and-Fire (LIF) neurons with experimentally
     grounded leak conductances, capacitances, reversal potentials, and chemical
     (glutamatergic/glycinergic) + electrical synapses.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class CircuitParams:
    """Biophysical and circuit parameters (all in mV, ms, nS, pF, pA)."""

    # Population sizes per side
    n_cochlea: int = 30
    n_ff: int = 30

    # Simulation timing (ms)
    dt: float = 0.02           # 0.01 ms matches 2016 Brian; 0.02 ms is ~2x faster & validated
    t_baseline: float = 10.0
    t_stim: float = 40.0
    t_post: float = 10.0

    # Mauthner cell (LIF) parameters
    gl_M: float = 100.0        # 1 / (10 MOhm) = 100 nS
    el_M: float = -79.0        # Resting potential (mV)
    er_M: float = -75.0        # Glycinergic inhibitory reversal potential (mV)
    ee_M: float = 0.0          # Glutamatergic excitatory reversal potential (mV)
    vt_M: float = -61.0        # Spiking threshold (mV)
    memc_M: float = 2300.0     # 2.3 nF = 2300 pF  (tau_M = 23 ms)

    # FF interneuron (LIF) parameters
    gl_FF: float = 2.5         # 1 / (400 MOhm) = 2.5 nS
    el_FF: float = -77.0       # Resting potential (mV)
    er_FF: float = -75.0       # Inhibitory reversal potential (mV)
    ee_FF: float = 0.0         # Excitatory reversal potential (mV)
    vt_FF: float = -61.0       # Spiking threshold (mV)
    memc_FF: float = 25.0      # 10 ms * 2.5 nS = 25 pF (tau_FF = 10 ms)
    refrac_FF: float = 1.0     # Refractory period (ms)

    # Synaptic time constants & delays (ms)
    tau_glut: float = 2.0
    tau_gly: float = 2.0
    delay_C_to_M: float = 0.7
    delay_FF: float = 0.3

    # Synaptic weights (nS)
    g_gap_8th_M: float = 15.0
    gap_to_chem_ratio: float = 0.8   # g_8th_M = 0.8 * 15 = 12 nS
    g_gap_8th_FF: float = 10.0
    g_8th_FF: float = 0.0
    g_ipsiFF_M: float = 25.0
    contra_ipsi_ratio: float = 2.5   # g_contraFF_M = 2.5 * 25 = 62.5 nS
    g_contraFF_FF: float = 12.0      # Mutual inhibition between L and R FF

    # Virtual ablation mode applied to the RIGHT FF population:
    # 'none' | 'unilateral' | 'lower_half' | 'higher_half' | 'balanced_half'
    ablation: str = "none"

    # 8th-nerve HH parameters (Traub-Miles style from 2016 Brian 1 script)
    El_C: float = -79.0
    EK_C: float = -90.0
    ENa_C: float = 50.0
    VT_C: float = -63.0
    area_min_um2: float = 2000.0
    area_max_um2: float = 20000.0
    v_thresh_C: float = -20.0
    refrac_C: float = 1.0

    @property
    def g_8th_M(self) -> float:
        return self.gap_to_chem_ratio * self.g_gap_8th_M

    @property
    def g_contraFF_M(self) -> float:
        return self.contra_ipsi_ratio * self.g_ipsiFF_M


def _safe_x_over_expm1(x: np.ndarray) -> np.ndarray:
    """Compute x / (exp(x) - 1) smoothly without 0/0 division near x = 0."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-6
    safe_x = np.where(small, 1.0, x)
    return np.where(small, 1.0 - 0.5 * x + (x * x) / 12.0, safe_x / np.expm1(safe_x))


def _hh_rates(v: np.ndarray, vt: float) -> Tuple[np.ndarray, ...]:
    """Hodgkin-Huxley opening/closing rates (1/ms) for v in mV."""
    x = v - vt
    am = 0.32 * 4.0 * _safe_x_over_expm1((13.0 - x) / 4.0)
    bm = 0.28 * 5.0 * _safe_x_over_expm1((x - 40.0) / 5.0)
    ah = 0.128 * np.exp((17.0 - x) / 18.0)
    bh = 4.0 / (1.0 + np.exp((40.0 - x) / 5.0))
    an = 0.032 * 5.0 * _safe_x_over_expm1((15.0 - x) / 5.0)
    bn = 0.5 * np.exp((10.0 - x) / 40.0)
    return am, bm, ah, bh, an, bn


def _ff_active_mask(n_ff: int, ablation: str) -> np.ndarray:
    """Mask (length 2*n_ff) of intact FF neurons (1.0 = intact, 0.0 = ablated)."""
    mask = np.ones(2 * n_ff, dtype=np.float64)
    if ablation == "none":
        return mask
    elif ablation == "unilateral":
        mask[n_ff:] = 0.0
    elif ablation == "lower_half":
        # Lower-threshold (smaller area) half of Right FF
        mask[n_ff : n_ff + n_ff // 2] = 0.0
    elif ablation == "higher_half":
        # Higher-threshold (larger area) half of Right FF
        mask[n_ff + n_ff // 2 :] = 0.0
    elif ablation == "balanced_half":
        # Alternating half across the full threshold range of Right FF
        mask[n_ff + 1 : 2 * n_ff : 2] = 0.0
    else:
        raise ValueError(f"Unknown ablation mode: {ablation!r}")
    return mask


def simulate_single_trial(
    left_nA: float,
    right_nA: float,
    params: Optional[CircuitParams] = None,
) -> Dict[str, np.ndarray]:
    """
    Run one bilateral escape-circuit trial and return full voltage traces
    and spike times for plotting and teaching inspection.
    """
    if params is None:
        params = CircuitParams()

    dt = params.dt
    t_total = params.t_baseline + params.t_stim + params.t_post
    n_steps = int(round(t_total / dt))
    t = np.arange(n_steps) * dt

    nc = params.n_cochlea
    nff = params.n_ff
    n_c_tot = 2 * nc
    n_ff_tot = 2 * nff

    # 8th-nerve cell geometry & conductances in biological units (pF, nS)
    areas_side = np.linspace(params.area_min_um2, params.area_max_um2, nc)
    areas = np.tile(areas_side, 2)
    cm_C = 1e-2 * areas         # pF (20 to 200 pF)
    gl_C = 5e-4 * areas         # nS (1 to 10 nS)
    gna_C = 1.0 * areas         # nS (2000 to 20000 nS)
    gkd_C = 2.0 * areas         # nS (4000 to 40000 nS)

    v_C = np.full(n_c_tot, params.El_C, dtype=np.float64)
    am, bm, ah, bh, an, bn = _hh_rates(v_C, params.VT_C)
    m_C = am / (am + bm)
    h_C = ah / (ah + bh)
    n_C = an / (an + bn)
    refrac_steps_C = int(round(params.refrac_C / dt))
    refrac_C_rem = np.zeros(n_c_tot, dtype=np.int32)
    prev_above_C = np.zeros(n_c_tot, dtype=bool)

    v_FF = np.full(n_ff_tot, params.el_FF, dtype=np.float64)
    ge_FF = np.zeros(n_ff_tot, dtype=np.float64)
    gi_FF = np.zeros(n_ff_tot, dtype=np.float64)
    refrac_steps_FF = int(round(params.refrac_FF / dt))
    refrac_FF_rem = np.zeros(n_ff_tot, dtype=np.int32)
    ff_mask = _ff_active_mask(nff, params.ablation)
    ggap_C_FF = params.g_gap_8th_FF * ff_mask

    v_M = np.full(2, params.el_M, dtype=np.float64)
    ge_M = np.zeros(2, dtype=np.float64)
    gi_M = np.zeros(2, dtype=np.float64)

    d_c2m = max(1, int(round(params.delay_C_to_M / dt)))
    d_ff = max(1, int(round(params.delay_FF / dt)))
    ring_C_L = np.zeros(d_c2m + 1, dtype=np.int32)
    ring_C_R = np.zeros(d_c2m + 1, dtype=np.int32)
    ring_FF_L = np.zeros(d_ff + 1, dtype=np.int32)
    ring_FF_R = np.zeros(d_ff + 1, dtype=np.int32)

    decay_e = np.exp(-dt / params.tau_glut)
    decay_i = np.exp(-dt / params.tau_gly)

    v_C_rec = np.empty((n_c_tot, n_steps), dtype=np.float64)
    v_FF_rec = np.empty((n_ff_tot, n_steps), dtype=np.float64)
    v_M_rec = np.empty((2, n_steps), dtype=np.float64)
    spikes_C: List[Tuple[int, float]] = []
    spikes_FF: List[Tuple[int, float]] = []
    spikes_M: List[Tuple[int, float]] = []

    i_stim_start = int(round(params.t_baseline / dt))
    i_stim_end = int(round((params.t_baseline + params.t_stim) / dt))
    I_stim = np.zeros(n_c_tot, dtype=np.float64)
    I_stim[:nc] = left_nA * 1000.0   # nA -> pA
    I_stim[nc:] = right_nA * 1000.0  # nA -> pA

    g_8th_M = params.g_8th_M
    g_ipsi = params.g_ipsiFF_M
    g_contra = params.g_contraFF_M
    g_mut = params.g_contraFF_FF

    for k in range(n_steps):
        v_C_rec[:, k] = v_C
        v_FF_rec[:, k] = v_FF
        v_M_rec[:, k] = v_M

        # Deliver delayed chemical synaptic inputs
        idx_c = k % (d_c2m + 1)
        n_c_L_arr = int(ring_C_L[idx_c])
        n_c_R_arr = int(ring_C_R[idx_c])
        ring_C_L[idx_c] = 0
        ring_C_R[idx_c] = 0

        if n_c_L_arr:
            ge_M[0] += n_c_L_arr * g_8th_M
        if n_c_R_arr:
            ge_M[1] += n_c_R_arr * g_8th_M

        idx_f = k % (d_ff + 1)
        n_ff_L_arr = int(ring_FF_L[idx_f])
        n_ff_R_arr = int(ring_FF_R[idx_f])
        ring_FF_L[idx_f] = 0
        ring_FF_R[idx_f] = 0

        if n_ff_L_arr:
            gi_M[0] += n_ff_L_arr * g_ipsi
            gi_M[1] += n_ff_L_arr * g_contra
            gi_FF[nff:] += n_ff_L_arr * g_mut
        if n_ff_R_arr:
            gi_M[0] += n_ff_R_arr * g_contra
            gi_M[1] += n_ff_R_arr * g_ipsi
            gi_FF[:nff] += n_ff_R_arr * g_mut

        # 1. Update 8th-nerve HH neurons
        I_c = I_stim if (i_stim_start <= k < i_stim_end) else 0.0
        am, bm, ah, bh, an, bn = _hh_rates(v_C, params.VT_C)
        m_inf = am / (am + bm)
        h_inf = ah / (ah + bh)
        n_inf = an / (an + bn)
        m_C = m_inf + (m_C - m_inf) * np.exp(-dt * (am + bm))
        h_C = h_inf + (h_C - h_inf) * np.exp(-dt * (ah + bh))
        n_C = n_inf + (n_C - n_inf) * np.exp(-dt * (an + bn))

        gna_eff = gna_C * (m_C ** 3) * h_C
        gkd_eff = gkd_C * (n_C ** 4)
        g_tot_C = gl_C + gna_eff + gkd_eff
        num_C = gl_C * params.El_C + gna_eff * params.ENa_C + gkd_eff * params.EK_C + I_c
        v_C_new = (v_C + (dt / cm_C) * num_C) / (1.0 + (dt / cm_C) * g_tot_C)

        above_C = v_C_new >= params.v_thresh_C
        fired_C = above_C & (~prev_above_C) & (refrac_C_rem <= 0)
        prev_above_C = above_C
        refrac_C_rem = np.maximum(0, refrac_C_rem - 1)
        if np.any(fired_C):
            refrac_C_rem[fired_C] = refrac_steps_C
            deliver_c = (k + d_c2m) % (d_c2m + 1)
            ring_C_L[deliver_c] += int(np.sum(fired_C[:nc]))
            ring_C_R[deliver_c] += int(np.sum(fired_C[nc:]))
            for idx in np.flatnonzero(fired_C):
                spikes_C.append((int(idx), k * dt))

        # 2. Update FF LIF neurons
        igap_FF = ggap_C_FF * (v_C - v_FF)
        g_tot_FF = params.gl_FF + ge_FF + gi_FF
        num_FF = (
            params.gl_FF * params.el_FF
            + ge_FF * params.ee_FF
            + gi_FF * params.er_FF
            + igap_FF
        )
        v_FF_new = (v_FF + (dt / params.memc_FF) * num_FF) / (
            1.0 + (dt / params.memc_FF) * g_tot_FF
        )
        in_refrac_FF = refrac_FF_rem > 0
        v_FF_new = np.where(in_refrac_FF, params.el_FF, v_FF_new)
        refrac_FF_rem = np.maximum(0, refrac_FF_rem - 1)

        fired_FF = (v_FF_new >= params.vt_FF) & (~in_refrac_FF) & (ff_mask > 0.5)
        if np.any(fired_FF):
            v_FF_new[fired_FF] = params.el_FF
            refrac_FF_rem[fired_FF] = refrac_steps_FF
            deliver_f = (k + d_ff) % (d_ff + 1)
            ring_FF_L[deliver_f] += int(np.sum(fired_FF[:nff]))
            ring_FF_R[deliver_f] += int(np.sum(fired_FF[nff:]))
            for idx in np.flatnonzero(fired_FF):
                spikes_FF.append((int(idx), k * dt))

        ge_FF *= decay_e
        gi_FF *= decay_i

        # 3. Update Mauthner LIF neurons
        igap_M = np.array(
            [
                params.g_gap_8th_M * np.sum(v_C[:nc] - v_M[0]),
                params.g_gap_8th_M * np.sum(v_C[nc:] - v_M[1]),
            ],
            dtype=np.float64,
        )
        g_tot_M = params.gl_M + ge_M + gi_M
        num_M = (
            params.gl_M * params.el_M
            + ge_M * params.ee_M
            + gi_M * params.er_M
            + igap_M
        )
        v_M_new = (v_M + (dt / params.memc_M) * num_M) / (
            1.0 + (dt / params.memc_M) * g_tot_M
        )

        fired_M = v_M_new >= params.vt_M
        if np.any(fired_M):
            for m_idx in np.flatnonzero(fired_M):
                spikes_M.append((int(m_idx), k * dt))
            v_M_new[fired_M] = params.el_M

        ge_M *= decay_e
        gi_M *= decay_i

        v_C = v_C_new
        v_FF = v_FF_new
        v_M = v_M_new

    lat_L = np.nan
    lat_R = np.nan
    for cell, tsp in spikes_M:
        if cell == 0 and np.isnan(lat_L):
            lat_L = tsp - params.t_baseline
        elif cell == 1 and np.isnan(lat_R):
            lat_R = tsp - params.t_baseline

    return {
        "t": t,
        "v_C": v_C_rec,
        "v_FF": v_FF_rec,
        "v_M": v_M_rec,
        "spikes_C": spikes_C,
        "spikes_FF": spikes_FF,
        "spikes_M": spikes_M,
        "latency_L": lat_L,
        "latency_R": lat_R,
    }


def simulate_decision_grid(
    stim_values: np.ndarray,
    params: Optional[CircuitParams] = None,
) -> Dict[str, np.ndarray]:
    """
    Vectorized batch solver over all (left, right) stimulus pairs simultaneously.
    Returns 2D grids of Left/Right M-cell first-spike latencies (ms relative to
    stimulus onset) and categorical decision outcomes:
      0 = Neither fired
      1 = Left M only  (clean right turn)
      2 = Right M only (clean left turn)
      3 = Both M fired (ambiguous / failed escape)
    """
    if params is None:
        params = CircuitParams()

    stim_values = np.asarray(stim_values, dtype=np.float64)
    n_grid = len(stim_values)
    B = n_grid * n_grid

    dt = params.dt
    t_total = params.t_baseline + params.t_stim + params.t_post
    n_steps = int(round(t_total / dt))
    i_stim_start = int(round(params.t_baseline / dt))
    i_stim_end = int(round((params.t_baseline + params.t_stim) / dt))

    nc = params.n_cochlea
    nff = params.n_ff
    n_ff_tot = 2 * nff

    # Pre-solve 1D Cochlea HH responses for the n_grid unique stimulus levels
    areas_side = np.linspace(params.area_min_um2, params.area_max_um2, nc)
    cm_side = (1e-2 * areas_side)[None, :]
    gl_side = (5e-4 * areas_side)[None, :]
    gna_side = (1.0 * areas_side)[None, :]
    gkd_side = (2.0 * areas_side)[None, :]

    v_C_1d = np.full((n_grid, nc), params.El_C, dtype=np.float64)
    am, bm, ah, bh, an, bn = _hh_rates(v_C_1d, params.VT_C)
    m_1d = am / (am + bm)
    h_1d = ah / (ah + bh)
    n_1d = an / (an + bn)
    refrac_steps_C = int(round(params.refrac_C / dt))
    refrac_1d = np.zeros((n_grid, nc), dtype=np.int32)
    prev_above_1d = np.zeros((n_grid, nc), dtype=bool)
    I_1d = (stim_values * 1000.0)[:, None]

    v_C_hist = np.empty((n_steps, n_grid, nc), dtype=np.float64)
    c_spks_hist = np.zeros((n_steps, n_grid), dtype=np.int16)

    for k in range(n_steps):
        v_C_hist[k] = v_C_1d
        I_c = I_1d if (i_stim_start <= k < i_stim_end) else 0.0
        am, bm, ah, bh, an, bn = _hh_rates(v_C_1d, params.VT_C)
        m_inf = am / (am + bm)
        h_inf = ah / (ah + bh)
        n_inf = an / (an + bn)
        m_1d = m_inf + (m_1d - m_inf) * np.exp(-dt * (am + bm))
        h_1d = h_inf + (h_1d - h_inf) * np.exp(-dt * (ah + bh))
        n_1d = n_inf + (n_1d - n_inf) * np.exp(-dt * (an + bn))

        gna_eff = gna_side * (m_1d ** 3) * h_1d
        gkd_eff = gkd_side * (n_1d ** 4)
        g_tot = gl_side + gna_eff + gkd_eff
        num = gl_side * params.El_C + gna_eff * params.ENa_C + gkd_eff * params.EK_C + I_c
        v_C_new = (v_C_1d + (dt / cm_side) * num) / (1.0 + (dt / cm_side) * g_tot)

        above = v_C_new >= params.v_thresh_C
        fired = above & (~prev_above_1d) & (refrac_1d <= 0)
        prev_above_1d = above
        refrac_1d = np.maximum(0, refrac_1d - 1)
        if np.any(fired):
            refrac_1d[fired] = refrac_steps_C
            c_spks_hist[k] = np.sum(fired, axis=1)
        v_C_1d = v_C_new

    li_idx = np.repeat(np.arange(n_grid), n_grid)
    ri_idx = np.tile(np.arange(n_grid), n_grid)

    v_FF = np.full((B, n_ff_tot), params.el_FF, dtype=np.float64)
    ge_FF = np.zeros((B, n_ff_tot), dtype=np.float64)
    gi_FF = np.zeros((B, n_ff_tot), dtype=np.float64)
    refrac_steps_FF = int(round(params.refrac_FF / dt))
    refrac_FF_rem = np.zeros((B, n_ff_tot), dtype=np.int32)
    ff_mask = _ff_active_mask(nff, params.ablation)[None, :]
    ggap_C_FF = params.g_gap_8th_FF * ff_mask

    v_M = np.full((B, 2), params.el_M, dtype=np.float64)
    ge_M = np.zeros((B, 2), dtype=np.float64)
    gi_M = np.zeros((B, 2), dtype=np.float64)

    d_c2m = max(1, int(round(params.delay_C_to_M / dt)))
    d_ff = max(1, int(round(params.delay_FF / dt)))
    ring_FF_L = np.zeros((d_ff + 1, B), dtype=np.int16)
    ring_FF_R = np.zeros((d_ff + 1, B), dtype=np.int16)

    decay_e = np.exp(-dt / params.tau_glut)
    decay_i = np.exp(-dt / params.tau_gly)

    g_8th_M = params.g_8th_M
    g_ipsi = params.g_ipsiFF_M
    g_contra = params.g_contraFF_M
    g_mut = params.g_contraFF_FF

    first_L = np.full(B, np.nan, dtype=np.float64)
    first_R = np.full(B, np.nan, dtype=np.float64)

    v_C_sum_hist = np.sum(v_C_hist, axis=2)

    for k in range(n_steps):
        if k >= d_c2m:
            spk_c_src = c_spks_hist[k - d_c2m]
            ge_M[:, 0] += spk_c_src[li_idx] * g_8th_M
            ge_M[:, 1] += spk_c_src[ri_idx] * g_8th_M

        idx_f = k % (d_ff + 1)
        # Copy before clearing ring buffer (row slice is a view!)
        n_ff_L = ring_FF_L[idx_f].copy()
        n_ff_R = ring_FF_R[idx_f].copy()
        ring_FF_L[idx_f] = 0
        ring_FF_R[idx_f] = 0

        if np.any(n_ff_L):
            gi_M[:, 0] += n_ff_L * g_ipsi
            gi_M[:, 1] += n_ff_L * g_contra
            gi_FF[:, nff:] += (n_ff_L * g_mut)[:, None]
        if np.any(n_ff_R):
            gi_M[:, 0] += n_ff_R * g_contra
            gi_M[:, 1] += n_ff_R * g_ipsi
            gi_FF[:, :nff] += (n_ff_R * g_mut)[:, None]

        v_C_both = np.concatenate((v_C_hist[k, li_idx], v_C_hist[k, ri_idx]), axis=1)
        igap_FF = ggap_C_FF * (v_C_both - v_FF)
        g_tot_FF = params.gl_FF + ge_FF + gi_FF
        num_FF = (
            params.gl_FF * params.el_FF
            + ge_FF * params.ee_FF
            + gi_FF * params.er_FF
            + igap_FF
        )
        v_FF_new = (v_FF + (dt / params.memc_FF) * num_FF) / (
            1.0 + (dt / params.memc_FF) * g_tot_FF
        )
        in_refrac = refrac_FF_rem > 0
        v_FF_new = np.where(in_refrac, params.el_FF, v_FF_new)
        refrac_FF_rem = np.maximum(0, refrac_FF_rem - 1)

        fired_FF = (v_FF_new >= params.vt_FF) & (~in_refrac) & (ff_mask > 0.5)
        if np.any(fired_FF):
            v_FF_new[fired_FF] = params.el_FF
            refrac_FF_rem[fired_FF] = refrac_steps_FF
            deliver_f = (k + d_ff) % (d_ff + 1)
            ring_FF_L[deliver_f] += np.sum(fired_FF[:, :nff], axis=1)
            ring_FF_R[deliver_f] += np.sum(fired_FF[:, nff:], axis=1)

        ge_FF *= decay_e
        gi_FF *= decay_i
        v_FF = v_FF_new

        igap_M_L = params.g_gap_8th_M * (v_C_sum_hist[k, li_idx] - nc * v_M[:, 0])
        igap_M_R = params.g_gap_8th_M * (v_C_sum_hist[k, ri_idx] - nc * v_M[:, 1])
        igap_M = np.stack((igap_M_L, igap_M_R), axis=1)

        g_tot_M = params.gl_M + ge_M + gi_M
        num_M = (
            params.gl_M * params.el_M
            + ge_M * params.ee_M
            + gi_M * params.er_M
            + igap_M
        )
        v_M_new = (v_M + (dt / params.memc_M) * num_M) / (
            1.0 + (dt / params.memc_M) * g_tot_M
        )

        fired_L = v_M_new[:, 0] >= params.vt_M
        fired_R = v_M_new[:, 1] >= params.vt_M
        if np.any(fired_L):
            new_first = fired_L & np.isnan(first_L)
            first_L[new_first] = k * dt - params.t_baseline
            v_M_new[fired_L, 0] = params.el_M
        if np.any(fired_R):
            new_first = fired_R & np.isnan(first_R)
            first_R[new_first] = k * dt - params.t_baseline
            v_M_new[fired_R, 1] = params.el_M

        ge_M *= decay_e
        gi_M *= decay_i
        v_M = v_M_new

    lat_L = first_L.reshape(n_grid, n_grid)
    lat_R = first_R.reshape(n_grid, n_grid)
    has_L = ~np.isnan(lat_L)
    has_R = ~np.isnan(lat_R)
    decision = np.zeros((n_grid, n_grid), dtype=np.int8)
    decision[has_L & (~has_R)] = 1
    decision[(~has_L) & has_R] = 2
    decision[has_L & has_R] = 3

    min_lat = np.fmin(lat_L, lat_R)
    return {
        "stim_values": stim_values,
        "latency_L": lat_L,
        "latency_R": lat_R,
        "min_latency": min_lat,
        "decision": decision,
    }


def run_validation_suite() -> None:
    """
    Validate numerical accuracy, convergence, single-trial vs batch equivalence,
    and qualitative agreement with Koyama et al. (2016) eLife results.
    """
    import time

    print("=== 1. Resting Stability Check ===")
    p_rc = CircuitParams(dt=0.01, t_baseline=5.0, t_stim=0.0, t_post=0.0)
    res0 = simulate_single_trial(0.0, 0.0, p_rc)
    assert len(res0["spikes_C"]) == 0 and len(res0["spikes_FF"]) == 0 and len(res0["spikes_M"]) == 0
    assert np.max(np.abs(res0["v_M"] - p_rc.el_M)) < 0.1
    print("  Resting stability PASS (0 spontaneous spikes, |dV_M| < 0.1 mV)")

    print("=== 2. Time-Step Convergence Check (LC=0.6 nA, RC=0.2 nA) ===")
    r_fine = simulate_single_trial(0.6, 0.2, CircuitParams(dt=0.005))
    r_orig = simulate_single_trial(0.6, 0.2, CircuitParams(dt=0.01))
    r_fast = simulate_single_trial(0.6, 0.2, CircuitParams(dt=0.02))
    print(f"  dt=0.005 ms -> LM={r_fine['latency_L']:.3f} ms, RM={r_fine['latency_R']}")
    print(f"  dt=0.010 ms -> LM={r_orig['latency_L']:.3f} ms, RM={r_orig['latency_R']}")
    print(f"  dt=0.020 ms -> LM={r_fast['latency_L']:.3f} ms, RM={r_fast['latency_R']}")
    assert abs(r_fast["latency_L"] - r_fine["latency_L"]) < 0.15
    assert np.isnan(r_fast["latency_R"])
    print("  Convergence PASS (|dt=0.02 - dt=0.005| < 0.15 ms)")

    print("=== 3. Single-Trial vs. Vectorized Grid Equivalence ===")
    p_fast = CircuitParams(dt=0.02)
    stim_small = np.array([0.0, 0.4, 0.6, 0.8, 1.0])
    g = simulate_decision_grid(stim_small, p_fast)
    for i, lv in enumerate(stim_small):
        for j, rv in enumerate(stim_small):
            st = simulate_single_trial(float(lv), float(rv), p_fast)
            if np.isnan(st["latency_L"]):
                assert np.isnan(g["latency_L"][i, j])
            else:
                assert abs(st["latency_L"] - g["latency_L"][i, j]) < 1e-10
            if np.isnan(st["latency_R"]):
                assert np.isnan(g["latency_R"][i, j])
            else:
                assert abs(st["latency_R"] - g["latency_R"][i, j]) < 1e-10
    print("  Exact single-vs-batch equivalence PASS (< 1e-10 ms)")

    print("=== 4. Key Circuit Perturbations (25x25 = 625 trials each) ===")
    stim_25 = np.linspace(0.0, 1.2, 25)
    presets = [
        ("Intact (contra=2.5x, mutual=12 nS)", CircuitParams()),
        ("No Mutual FF-FF (contra=2.5x, mutual=0)", CircuitParams(g_contraFF_FF=0.0)),
        ("Symmetric FF->M (contra=1.0x, mutual=0)", CircuitParams(contra_ipsi_ratio=1.0, g_contraFF_FF=0.0)),
        ("No FF Inhibition (ipsi=0, contra=0)", CircuitParams(g_ipsiFF_M=0.0, contra_ipsi_ratio=0.0, g_contraFF_FF=0.0)),
        ("Unilateral R-FF Ablation", CircuitParams(ablation="unilateral")),
        ("Lower-Half R-FF Ablation", CircuitParams(ablation="lower_half")),
        ("Higher-Half R-FF Ablation", CircuitParams(ablation="higher_half")),
        ("Balanced-Half R-FF Ablation", CircuitParams(ablation="balanced_half")),
    ]
    for name, prm in presets:
        t0 = time.perf_counter()
        out = simulate_decision_grid(stim_25, prm)
        el = time.perf_counter() - t0
        dec = out["decision"]
        print(
            f"  {name:42s} ({el:.2f}s) | "
            f"L={np.sum(dec==1):3d}, R={np.sum(dec==2):3d}, "
            f"Both={np.sum(dec==3):3d}, None={np.sum(dec==0):3d}, "
            f"medRT={np.nanmedian(out['min_latency']):.2f} ms"
        )


if __name__ == "__main__":
    run_validation_suite()
