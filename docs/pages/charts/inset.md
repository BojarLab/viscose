title: Inset
group: Arrangements
order: 2
lead: A part of the plot, enlarged in place.
api: ax.inset
instead: `inset_axes` and `mark_inset`
---
Give the limits, and the inset redraws the same marks there, goes where the plot is emptiest, and shows which part it enlarges.

```python figure
import numpy as np
import viscose as vc

time = np.linspace(0, 40, 2400)
peak = lambda at, height, width: height * np.exp(-0.5 * ((time - at) / width) ** 2)
signal = (peak(9.5, 100, 0.22) + peak(12.1, 46, 0.24) + peak(22.3, 3.1, 0.2) +
          peak(22.95, 4.4, 0.2) + peak(23.7, 1.7, 0.22) +
          np.random.default_rng(1).normal(0.4, 0.06, time.size))
fig, ax = vc.subplots(figsize = (8.5, 5), palette = 'lumen')
fig.suptitle('Isomers in the shallows', 'Simulated chromatogram')
ax.plot(time, signal, color = 'a1', lw = 1.8)
ax.inset(xlim = (21, 25))
ax.set(xlabel = 'Retention time (min)', ylabel = 'Intensity (%)')
```
