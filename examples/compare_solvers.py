"""Xu & Spitler's two solvers: exact (Laplace) and the paper's 1-minute finite volumes.

Both solve the same layered radial model -- fluid, convection layer, tube, grout, soil -- for
single U-tubes, double U-tubes and coaxial exchangers.  The finite volumes converge to the
Laplace solution as their time step shrinks; at the paper's 1-minute step they differ by about
0.01-0.02 in g in the first minutes, and the Laplace solver takes a few milliseconds.

Run with pygsts on the path (matplotlib required).
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from bhtypes import Borehole, BoreholeHeatExchanger, Coaxial, DoubleUTube, Grout, SingleUTube, Soil, Tube
from scp.water import Water

from pygsts import sts_g_function, xu_spitler

bore, grout, soil = Borehole(100.0, 0.15), Grout(1.5, 3.9e6), Soil(2.0, 2.5e6)
fluid, T_fluid, m_flow = Water(), 20.0, 0.5  # degC, kg/s
tube = Tube(0.0274, 0.0334, 0.42, 1.5e6)
shank = 2 * (0.03 - 0.0167)  # legs 30 mm from the axis: gap between the leg walls
pipes = {
    "single U-tube": SingleUTube(tube, shank),
    "double U-tube (parallel)": DoubleUTube(tube, shank, flow="parallel"),
    "coaxial": Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6)),
}

# one call first, so the timings below exclude one-time setup (imports, caches)
sts_g_function(BoreholeHeatExchanger(bore, pipes["coaxial"], grout, soil), fluid, m_flow, fluid_temperature_c=T_fluid)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
for (label, pipe), color in zip(pipes.items(), ("#0072B2", "#E69F00", "#009E73"), strict=True):
    bhe = BoreholeHeatExchanger(bore, pipe, grout, soil)
    result, ms = {}, {}
    for name, solver in (("laplace", xu_spitler.Laplace()), ("finite_volume", xu_spitler.FiniteVolume())):
        t0 = time.perf_counter()
        result[name] = sts_g_function(bhe, fluid, m_flow, fluid_temperature_c=T_fluid, method=solver)
        ms[name] = 1e3 * (time.perf_counter() - t0)
    (lntts, g_l), (fv_lntts, g_fv) = result["laplace"], result["finite_volume"]
    # the exact solution at the end of every finite-volume step, to compare them point by point
    _, g_l_at_steps = sts_g_function(
        bhe, fluid, m_flow, fluid_temperature_c=T_fluid, method=xu_spitler.Laplace(fv_lntts)
    )
    print(
        f"{label:26s} Laplace {ms['laplace']:6.1f} ms, finite volume {ms['finite_volume']:6.1f} ms, "
        f"max |difference| {np.max(np.abs(g_fv - g_l_at_steps)):.4f} in g"
    )
    axes[0].plot(lntts, g_l, "o", color=color, ms=3, mfc="none", label=f"{label}: Laplace")
    axes[0].plot(fv_lntts, g_fv, "-", color=color, lw=1.2, label=f"{label}: finite volume")
    axes[1].plot(fv_lntts, g_fv - g_l_at_steps, "-", color=color, lw=1.6, label=label)

axes[0].set_xlabel(r"$\ln(t/t_s)$")
axes[0].set_ylabel("STS g-function")
axes[0].legend(fontsize=7)
axes[1].axhline(0, color="0.6", lw=0.8)
axes[1].set_xlabel(r"$\ln(t/t_s)$")
axes[1].set_ylabel("finite volume - Laplace")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.3)
fig.suptitle("Xu & Spitler: exact (Laplace) and 1-minute finite-volume solutions", y=1.0)
fig.tight_layout()
fig.savefig("compare_solvers.png", dpi=150, bbox_inches="tight")
print("wrote compare_solvers.png")
