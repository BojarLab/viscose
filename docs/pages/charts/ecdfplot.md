title: Cumulative distribution
group: Distributions
order: 6
lead: Every value, no bins, and no bandwidth: the share of values at or below each one.
api: ax.ecdfplot
instead: `sns.ecdfplot` and `plt.ecdf`
---
Read a median where a curve crosses one half, and the spread from how steeply it climbs.

```python figure
import pandas as pd
import viscose as vc

torsions = pd.read_csv('https://bojarlab.github.io/viscose/data/torsions.csv')
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
ax.ecdfplot(torsions[torsions.linkage != 'Gal(b1-3)'], x = 'flexibility', hue = 'linkage')
ax.axhline(0.5)
ax.set_xlim(0, 8)
ax.set_yticks(fmt = '{:.0%}')
ax.set(xlabel = 'Flexibility', ylabel = 'Linkages at or below')
```

## What is left

`complementary = True` counts down instead, which is how lifetimes and degree distributions are read, often on log axes.

```python figure
import numpy as np
import viscose as vc

partners = np.random.default_rng(6).pareto(1.4, 3000) * 2 + 1
fig, ax = vc.subplots(figsize = (6.5, 4.8), palette = 'lumen')
ax.set_xscale('log')
ax.set_yscale('log')
ax.ecdfplot(x = partners, complementary = True, color = 'b1')
ax.set(xlabel = 'Binding partners', ylabel = 'Proteins with more')
```
