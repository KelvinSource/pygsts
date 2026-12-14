# pygsts

**Short-time-step (STS) g-functions for geothermal boreholes.**

pygsts does two things:

1. **Compute an STS g-function** for a borehole heat exchanger: `sts_g_function`.
2. **Stitch it onto a long-time (LTS) g-function**, such as pygfunction's for a bore field:
   `stitch`.

## Installation

```bash
pip install pygsts              # numpy, scipy, BHTypes, SecondaryCoolantProps
pip install "pygsts[bhresist]"  # optional: bhresist borehole resistances
```

Python 3.11 or newer.

## Usage

The heat exchanger is a [BHTypes](https://pypi.org/project/bhtypes/)
`BoreholeHeatExchanger` and the fluid a
[SecondaryCoolantProps](https://pypi.org/project/SecondaryCoolantProps/) fluid.

```python
from bhtypes import Borehole, BoreholeHeatExchanger, Grout, SingleUTube, Soil, Tube
from scp.propylene_glycol import PropyleneGlycol
from pygsts import sts_g_function

tube = Tube(inner_diameter_m=0.0274, outer_diameter_m=0.0334, thermal_conductivity_w_per_m_k=0.42,
            volumetric_heat_capacity_j_per_m3_k=1.5e6)
bhe = BoreholeHeatExchanger(
    Borehole(length_m=100.0, diameter_m=0.15),
    SingleUTube(tube, shank_spacing_m=0.0266),
    Grout(thermal_conductivity_w_per_m_k=1.5, volumetric_heat_capacity_j_per_m3_k=3.9e6),
    Soil(thermal_conductivity_w_per_m_k=2.0, volumetric_heat_capacity_j_per_m3_k=2.5e6),
)
fluid = PropyleneGlycol(0.20)

lntts, g = sts_g_function(bhe, fluid, 0.5, fluid_temperature_c=20.0)  # ln(t/t_s), t_s = H^2/(9 alpha)
```

### 1. Compute the STS g-function

`sts_g_function` returns `(lntts, g)`, up to the end of the short-time range, the later of
200 h and `Fo = αt/r_b² = 200`.

The model is Xu & Spitler's (2006): a 1-D radial model of the borehole on an equivalent
pipe -- fluid, convection layer, tube, grout, soil -- with the real thermal mass of the fluid,
pipe and grout and the borehole resistance `R_b*`. `method` selects the STS method -- for now
Xu & Spitler's model, solved one of two ways, each with its own settings, including its times:

- **`xu_spitler.Laplace(lntts=None)`** (default): exactly, in the Laplace domain -- each layer a
  cylindrical shell (Carslaw & Jaeger 1959), chained as a thermal network as Javed & Claesson
  (2011) do for their composite cylinder, and inverted by AAA rational approximation
  (Nakatsukasa et al. 2018). No time step, no radial grid: it evaluates `g` at the log-times
  `lntts` it is given, by default Claesson & Javed's (2012) load-aggregation grid from 1 minute.
- **`xu_spitler.FiniteVolume(time_step_s=60.0, final_time_s=None)`**: the paper's fully
  implicit finite volumes, returning `g` at the end of every step, up to the last not past
  `final_time_s` (default: the end of the range). The default step is the paper's 1 minute;
  GHEDesigner uses 2 minutes. It converges to the Laplace solution as the step shrinks, and
  differs from it by about 0.01-0.02 in `g` in the first minutes at 1 minute.

```python
from pygsts import xu_spitler

lntts, g = sts_g_function(bhe, fluid, 0.5, fluid_temperature_c=20.0, method=xu_spitler.Laplace(my_lntts))
lntts, g = sts_g_function(bhe, fluid, 0.5, fluid_temperature_c=20.0,
                          method=xu_spitler.FiniteVolume(time_step_s=120.0))
```

Single U-tubes, double U-tubes (parallel or series) and coaxial exchangers are supported.
One STS g-function with each solver's defaults (Apple M5 Max) takes:

| Solver | Single U-tube | Double U-tube | Coaxial |
|---|---|---|---|
| `xu_spitler.Laplace()` (default, 60 points) | ~2.5 ms | ~3.5 ms | ~2 ms |
| `xu_spitler.FiniteVolume()` (every 1-minute step) | ~110 ms | ~110 ms | ~110 ms |

with pygsts' multipole resistances; see `examples/compare_solvers.py`.

The other options: `resistance` (`"multipole"`, the default; `"bhresist"`; or a
`ResistanceModel` a simulation already holds), `fluid_factor` (default 1), a multiplier on
the fluid's heat capacity for fluid outside the borehole (Xu & Spitler 2006), and `response`.

**`response`: fluid or borehole wall.** By default (`"fluid"`) the g-function follows the mean
fluid temperature less the steady drop across `R_b*`, `g = 2π k_s [(T_f − T_0)/q − R_b*]`
(Yavuzturk & Spitler 1999), so a simulation recovers `T_f = T_0 + q g/(2π k_s) + q R_b*` at
every time. At short times that g is negative, tending to `−2π k_s R_b*` (Brussieux & Bernier
2018), because it treats the heat entering the fluid as reaching the wall at once.
`response="borehole_wall"` returns the borehole-wall temperature's own response from the same
model, `g = 2π k_s (T_b − T_0)/q`, as Mitchell (2019, Sec. 3.3.5) uses it: it starts at 0, rises
once heat has crossed the grout, and meets the fluid response by the end of the range, so it
stitches onto the same LTS g-function.

```python
lntts, g_wall = sts_g_function(bhe, fluid, 0.5, fluid_temperature_c=20.0, response="borehole_wall")
```

To get both, pass a tuple: they come from one solve (one finite-volume march, or one pass over
the Laplace solution's shells), in the tuple's order.

```python
lntts, g_fluid, g_wall = sts_g_function(bhe, fluid, 0.5, fluid_temperature_c=20.0,
                                        response=("fluid", "borehole_wall"))
```

### 2. Stitch onto an LTS g-function

A simulator builds one load-aggregation grid from 1 minute and computes both branches on it:
the STS up to the end of the short-time range, the LTS past 1 hour (pygfunction is not stable
at shorter times). `stitch` then gives `g` on the whole grid. Share the grid between the two
branches and pass it to the STS explicitly; it is also the grid `xu_spitler.Laplace()` defaults
to, so the default gives the same result:

```python
import numpy as np
import pygfunction as gt
from pygsts import stitch, sts_end_time, sts_g_function, xu_spitler

load_agg = gt.load_aggregation.ClaessonJaved(60.0, t_max)
t = load_agg.get_times_for_simulation()
lntts = np.log(t / t_s)
lts_i = t > 3600.0
g_lts = gt.gfunction.gFunction(field, alpha, time=t[lts_i])                         # once
sts_end = sts_end_time(bhe)                                                         # the STS range [s]
method = xu_spitler.Laplace(lntts[t <= sts_end])
sts = sts_g_function(bhe, fluid, m_flow, fluid_temperature_c=T, method=method)      # per flow rate
full = stitch(sts, (np.log(g_lts.time / t_s), g_lts.gFunc))                         # full.g is on t
```

`stitch` switches from STS to LTS where the two cross, leaving the LTS unchanged. If they
do not cross, it switches where they come closest and issues a `StitchWarning`; pass
`max_mismatch` to raise instead. `handoff="lts_start"` switches at the first LTS time.
Both branches must share the same `t_s`. See `examples/simulate_full_scale_g_function.py`.

### Borehole resistances

```python
from pygsts import resistance_model

model = resistance_model(bhe, fluid)  # source="multipole" (default) or "bhresist"
R_b = model.effective(m_flow, T)      # effective borehole resistance R_b* [m.K/W]
```

`"multipole"` is pygsts' own: the multipole method (Claesson & Hellström 2011), the
effective resistance `R_b*` (Hellström 1991), and Gnielinski (2013) convection.
`"bhresist"` uses the optional bhresist package; for series double U-tubes, which it does
not model, pygsts falls back to multipole with a `ResistanceWarning`. Either can be passed
to Xu & Spitler as `resistance=`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests examples
```

## References

- Abate, J. and Valkó, P. P. (2004). Multi-precision Laplace transform inversion.
  International Journal for Numerical Methods in Engineering 60(5): 979–993.
- Brussieux, Y. and Bernier, M. (2018). A hybrid model for generating short-time
  g-functions. IGSHPA Research Conference Proceedings, Stockholm, Sweden: 48–57.
- Carslaw, H. S. and Jaeger, J. C. (1959). Conduction of Heat in Solids, 2nd ed. Oxford
  University Press.
- Claesson, J. and Javed, S. (2019). Explicit multipole formulas and thermal network models
  for calculating thermal resistances of double U-pipe borehole heat exchangers. Science
  and Technology for the Built Environment 25(8): 980–992.
- Claesson, J. and Hellström, G. (2011). Multipole method to calculate borehole thermal
  resistances in a borehole heat exchanger. HVAC&R Research 17(6): 895–911.
- Eskilson, P. (1987). Thermal analysis of heat extraction boreholes. PhD thesis,
  University of Lund.
- Gnielinski, V. (2013). On heat transfer in tubes. International Journal of Heat and
  Mass Transfer 63: 134–140.
- Hellström, G. (1991). Ground heat storage: thermal analyses of duct storage systems.
  I. Theory. PhD thesis, University of Lund.
- Javed, S. and Claesson, J. (2011). New analytical and numerical solutions for the
  short-term analysis of vertical ground heat exchangers. ASHRAE Transactions 117(1).
- Lamarche, L. and Beauchamp, B. (2007). New solutions for the short-time analysis of
  geothermal vertical boreholes. International Journal of Heat and Mass Transfer 50:
  1408–1419.
- Mitchell, M. S. (2019). An enhanced vertical ground heat exchanger model for whole
  building energy simulation. PhD thesis, Oklahoma State University.
- Nakatsukasa, Y., Sete, O. and Trefethen, L. N. (2018). The AAA algorithm for rational
  approximation. SIAM Journal on Scientific Computing 40(3): A1494–A1522.
- Xu, X. (2007). Simulation and optimal control of hybrid ground source heat pump
  systems. PhD thesis, Oklahoma State University.
- Xu, X. and Spitler, J. D. (2006). Modeling of vertical ground loop heat exchangers
  with variable convective resistance and thermal mass of the fluid. Proc. 10th
  International Conference on Thermal Energy Storage (EcoStock), Pomona, NJ.
- Yavuzturk, C. (1999). Modeling of vertical ground loop heat exchangers for ground
  source heat pump systems. PhD thesis, Oklahoma State University.
- Yavuzturk, C. and Spitler, J. D. (1999). A short time step response factor model for
  vertical ground loop heat exchangers. ASHRAE Transactions 105(2): 475–485.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
