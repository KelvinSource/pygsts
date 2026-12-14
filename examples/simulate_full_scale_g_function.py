"""Simulate a bore field with a full-time-scale g-function: a pygsts STS branch stitched
onto a pygfunction LTS branch, used by pygfunction's Claesson & Javed load aggregation.

As a simulator would, on one Claesson & Javed load-aggregation grid from one minute to 50
years:

- the short-time (STS) g-function of one borehole from pygsts (Xu & Spitler), for the
  current mass flow rate, solved exactly on the grid up to the end of the STS range (the
  later of 200 h and ``Fo = 200``).  The grid is passed in so that both branches share it;
  this is also the grid pygsts' Laplace solver defaults to;
- the long-time (LTS) g-function of a 2 x 2 field, 6 m apart, from pygfunction, once, on
  the grid past one hour (pygfunction is not stable at shorter times);
- :func:`pygsts.stitch` switches from the STS to the unmodified LTS where they cross, which
  gives g on the whole grid, ready for the load aggregation;
- the load aggregation then simulates a week of heat-pump cycling at 1-minute steps.

The STS is one borehole's, which holds until the boreholes start to interact, on the time
scale ``B^2/alpha`` (here ~1.4 years), long after the crossover.  When the flow changes,
only the STS is recomputed and re-stitched.  For comparison, the plot
also marks the fixed 200 h handoff of Yavuzturk & Spitler (1999).

Run with pygsts + pygfunction + matplotlib on the path.
"""

import matplotlib.pyplot as plt
import numpy as np
import pygfunction as gt
from bhtypes import Borehole, BoreholeHeatExchanger, Grout, SingleUTube, Soil, Tube
from scp.water import Water

from pygsts import effective_borehole_resistance, stitch, sts_end_time, sts_g_function, xu_spitler

# --- borehole and ground -----------------------------------------------------
H, D, r_b = 100.0, 2.0, 0.075  # length, buried depth, radius [m]
soil = Soil(2.0, 2.5e6)
# legs 30 mm from the axis: shank spacing = 2 x (30 mm - outer radius)
pipe = SingleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 2 * (0.03 - 0.0167))
bhe = BoreholeHeatExchanger(Borehole(H, 2 * r_b), pipe, Grout(1.5, 3.9e6), soil)
fluid, T_fluid, m_flow = Water(), 10.0, 0.5  # degC (for the fluid properties), kg/s per borehole
alpha = soil.thermal_diffusivity_m2_per_s
t_s = H**2 / (9.0 * alpha)  # Eskilson's time scale, shared by both branches

# --- the load-aggregation grid: Claesson & Javed, 1-minute steps, 50 years ----
dt, t_max = 60.0, 50 * 8760 * 3600.0
load_agg = gt.load_aggregation.ClaessonJaved(dt, t_max)
t = load_agg.get_times_for_simulation()
lntts = np.log(t / t_s)

# --- STS: pygsts Xu & Spitler, per mass flow rate -----------------------------
# on the shared grid, up to the end of the STS range (Laplace refuses times past it);
# the Laplace solver's default, xu_spitler.Laplace(), is this same grid
sts_end = sts_end_time(bhe)  # the end of the STS range [s]
sts_solver = xu_spitler.Laplace(lntts[t <= sts_end])
lntts_sts, g_sts = sts_g_function(bhe, fluid, m_flow, fluid_temperature_c=T_fluid, method=sts_solver)

# --- LTS: pygfunction, once (flow-independent), on the grid past one hour ------
B = 6.0  # borehole spacing [m]
lts_i = t > 3600.0
field = gt.borefield.Borefield.rectangle_field(2, 2, B, B, H, D, r_b)
g_lts = gt.gfunction.gFunction(field, alpha, time=t[lts_i], options={"disp": False})

# --- stitch where they cross, then hand g on the whole grid to the aggregation --
full = stitch((lntts_sts, g_sts), (np.log(g_lts.time / t_s), g_lts.gFunc))
assert np.array_equal(full.lntts, lntts)  # the stitched g is on the load-aggregation grid
two_pi_k = 2 * np.pi * soil.thermal_conductivity_w_per_m_k
load_agg.initialize(full.g / two_pi_k)
hours = t_s * np.exp(full.transition) / 3600.0
print(f"grid: {t.size} points; STS: {lntts_sts.size}, LTS: {np.count_nonzero(lts_i)}")
print(f"crossover at ln(t/t_s) = {full.transition:.2f} ({hours:.0f} h), seam gap = {full.mismatch:.1e}")

# --- plot: the stitched curve (light band) with the two branches on top ------
fig, ax = plt.subplots(figsize=(9.0, 5.4))
ax.plot(full.lntts, full.g, "-", color="0.82", lw=7.0, solid_capstyle="butt", zorder=2, label="stitched")
ax.plot(lntts_sts, g_sts, "-", color="#08306b", lw=1.8, zorder=3, label="STS: pygsts, Xu & Spitler")
ax.plot(
    np.log(g_lts.time / t_s),
    g_lts.gFunc,
    "--",
    color="C1",
    lw=1.6,
    zorder=3,
    label=f"LTS: pygfunction, 2 x 2 field, B = {B:g} m",
)
ax.axvline(full.transition, color="black", ls=":", lw=1.4, label=f"crossover ({hours:.0f} h)")
ax.axvline(
    np.log(200.0 * 3600.0 / t_s), color="tab:purple", ls="-.", lw=1.2, label="Yavuzturk & Spitler fixed handoff (200 h)"
)

secax = ax.secondary_xaxis("top", functions=(lambda L: t_s * np.exp(L), lambda T: np.log(T / t_s)))
secax.set_xscale("log")
secax.set_xlabel("t (s)")
ax.set_xlabel(r"$\ln(t/t_s)$")
ax.set_ylabel("g-function")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("full_scale_g_function.png", dpi=200)
print("wrote full_scale_g_function.png")

# --- simulate: a week of heat-pump cycling, 1-minute steps ---------------------
# Each borehole extracts 30 W/m while the heat pump runs: 20 minutes on, 40 off, from 06:00
# to 22:00; off overnight.  Positive q' is heat extracted from the ground.
T_g = 12.0  # undisturbed ground temperature [degC]
n_steps = 7 * 24 * 60
minute = np.arange(n_steps)
running = ((minute // 60) % 24 >= 6) & ((minute // 60) % 24 < 22) & (minute % 60 < 20)
q = np.where(running, 30.0, 0.0)  # [W/m] per borehole
R_b = effective_borehole_resistance(bhe, fluid, m_flow, T_fluid)

T_f = np.empty(n_steps)
for i in range(n_steps):
    load_agg.next_time_step((i + 1) * dt)
    load_agg.set_current_load(q[i])
    # the stitched g includes the borehole interior: the fluid temperature is the ground
    # temperature less the superposed response and the steady R_b* drop (Xu & Spitler 2006)
    T_f[i] = T_g - float(np.squeeze(load_agg.temporal_superposition())) - q[i] * R_b
print(f"week simulated: mean fluid temperature {T_f.min():.2f} to {T_f.max():.2f} degC")

days = (minute + 1) / 1440.0
fig, (ax_q, ax_t) = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=True, height_ratios=(1, 2.5))
ax_q.fill_between(days, q, step="pre", color="#08306b", alpha=0.6, lw=0)
ax_q.set_ylabel("q' (W/m)")
ax_q.set_title("Heat extraction per borehole: 20 min on / 40 min off, 06:00-22:00", fontsize=10)
ax_t.plot(days, T_f, color="#08306b", lw=0.8)
ax_t.axhline(T_g, color="0.5", ls="--", lw=1.0, label=f"undisturbed ground, {T_g:g} degC")
ax_t.set_xlabel("time (days)")
ax_t.set_ylabel("mean fluid temperature (degC)")
ax_t.legend(loc="lower left", fontsize=9)
for a in (ax_q, ax_t):
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("full_scale_simulation.png", dpi=200)
print("wrote full_scale_simulation.png")
