title: Density
group: Distributions
order: 5
lead: Smooth curves for one variable, and maps with contours for two.
api: ax.kdeplot, vc.jointplot
instead: `sns.kdeplot`
---
`common_norm = False` gives each curve an area of its own, so that groups of different sizes compare by shape.

```python figure
import pandas as pd
import viscose as vc

torsions = pd.read_csv('https://bojarlab.github.io/viscose/data/torsions.csv')
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
ax.kdeplot(torsions[torsions.linkage.isin(['Gal(b1-4)', 'Neu5Ac(a2-6)', 'Fuc(a1-6)'])],
           x = 'flexibility', hue = 'linkage', common_norm = False, clip = (0, 7),
           bw_adjust = 0.7)
ax.set_xlim(0, 7)
ax.set(xlabel = 'Flexibility', ylabel = 'Density')
```

## Two variables

With both `x` and `y`, bands from pale to strong show where the points crowd, stacked in the palette's own manner, and the ones outside stay points.

```python figure
import pandas as pd
import viscose as vc

torsions = pd.read_csv('https://bojarlab.github.io/viscose/data/torsions.csv')
fig, ax = vc.subplots(figsize = (6.5, 5.5), palette = 'lumen')
ax.kdeplot(torsions[torsions.linkage.isin(['Gal(b1-3)', 'Gal(b1-4)'])], x = 'phi', y = 'psi',
           hue = 'linkage')
ax.set(xlabel = 'φ (°)', ylabel = 'ψ (°)')
```

## Lines and a rug

`fill = False` leaves the curves alone, and `rug = True` marks every value at the base.

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, ax = vc.subplots(figsize = (7, 4.5), palette = 'lumen')
ax.kdeplot(samples, x = 'Core 2', hue = 'tissue', fill = False, rug = True, clip = (0, None))
ax.set(xlabel = 'Core 2 O-glycans (%)', ylabel = 'Density')
```
