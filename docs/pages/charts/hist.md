title: Histogram
group: Distributions
order: 1
lead: How often each value occurs, for one group or several stacked on top of each other.
api: ax.hist, ax.axvline
instead: `plt.hist` and `sns.histplot`
---
With `hue`, the groups stack in each bin, so the outline stays that of all values.

```python figure
import pandas as pd
import viscose as vc

torsions = pd.read_csv('https://bojarlab.github.io/viscose/data/torsions.csv')
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
fig.suptitle('Glycosidic torsion angles', 'Galactose and sialic acid in 3D structures')
ax.hist(torsions[torsions.linkage.isin(['Gal(b1-3)', 'Gal(b1-4)', 'Neu5Ac(a2-3)'])], x = 'psi',
        hue = 'linkage', bins = 36)
ax.set_xticks([-180, -90, 0, 90, 180])
ax.set(xlabel = 'ψ (°)', ylabel = 'Linkages')
```

## Two samples, one scale

One call per sample lays histograms over each other. `density = True` gives each an area of one, so that a large and a small sample compare.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(2)
fig, ax = vc.subplots(figsize = (7, 4.5), palette = 'lumen')
ax.hist(rng.normal(52, 9, 4000), bins = 40, density = True, color = 'a2', alpha = 0.8,
        label = 'Library')
ax.hist(rng.normal(74, 6, 260), bins = 24, density = True, color = 'b1', alpha = 0.8,
        label = 'Hits')
ax.axvline(70)
ax.legend()
ax.set(xlabel = 'Melting temperature (°C)', ylabel = 'Density')
```

## Across the page

With `y` in place of `x`, the bars run sideways.

```python figure
import numpy as np
import viscose as vc

depth = np.random.default_rng(4).gamma(6, 18, 1200)
fig, ax = vc.subplots(figsize = (5, 5), palette = 'lumen')
ax.hist(y = depth, bins = 24, color = 'b1')
ax.invert_yaxis()
ax.set(xlabel = 'Samples', ylabel = 'Depth (m)')
```
