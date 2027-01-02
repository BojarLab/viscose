title: Dose-response curve
group: From the lab
order: 4
lead: Measured means with their error bars, a fitted curve through them, and the dose where it is halfway.
api: ax.errorbar, ax.plot, ax.set_xscale
instead: `plt.errorbar` and `plt.semilogx`
---
The fit comes from scipy. Everything else is a scatter, its error bars, and a line on a log axis.

```python figure
import numpy as np
from scipy.optimize import curve_fit
import viscose as vc

hill = lambda dose, top, half, slope: top / (1 + (dose / half) ** slope)
rng = np.random.default_rng(2)
dose = np.geomspace(0.01, 100, 9)
fine = np.geomspace(0.006, 160, 200)
fig, ax = vc.subplots(figsize = (7.5, 5), palette = 'lumen')
fig.suptitle('Two inhibitors of a sialyltransferase',
             'Simulated, mean and standard deviation of four wells')
ax.set_xscale('log')
for (name, half), color in zip({'Compound 7': 0.35, 'Compound 2': 6.0}.items(), ('b1', 'a1')):
    wells = hill(dose, 100, half, 1.1) + rng.normal(0, 5, (4, dose.size))
    fit, _ = curve_fit(hill, dose, wells.mean(axis = 0), p0 = (100, 1, 1))
    ax.plot(fine, hill(fine, *fit), color = color, label = name)
    ax.errorbar(dose, wells.mean(axis = 0), yerr = wells.std(axis = 0, ddof = 1), color = color)
    ax.scatter(dose, wells.mean(axis = 0), s = 60, color = color, z = 6)
    ax.annotate(f'IC_{{50}} {fit[1]:.2g} µM', (fit[1], 50), offset = (10, 6), color = color)
ax.axhline(50)
ax.legend('above')
ax.set(xlabel = 'Inhibitor (µM)', ylabel = 'Activity (%)')
```
