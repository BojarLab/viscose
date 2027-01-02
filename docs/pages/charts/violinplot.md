title: Violin plot
group: Distributions
order: 3
lead: The whole shape of each group, with its quartiles inside.
api: ax.violinplot, ax.bracket
instead: `plt.violinplot` and `sns.violinplot`
---
A violin shows what a box hides: two peaks, a long tail, a hard floor.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(31)
branches = {'Wild type': rng.normal(4.2, 0.6, 120), 'MGAT4 KO': rng.normal(3.1, 0.5, 120),
            'MGAT5 KO': np.concatenate([rng.normal(2.2, 0.35, 70), rng.normal(3.7, 0.3, 50)])}
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
ax.violinplot(branches)
ax.bracket('Wild type', 'MGAT5 KO', '***')
ax.set_ylabel(r'Branches per $N$-glycan')
```

## Two groups per category

`density_norm = 'width'` makes every violin as wide as the widest, so that a flat one stays readable beside a narrow one. `inner = 'points'` spreads the samples themselves as wide as the density.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (8, 5), palette = 'lumen')
ax.violinplot(traits, x = 'trait', y = 'share', hue = 'tissue', density_norm = 'width', cut = 0,
              names = 'sample')
ax.set_ylabel('Share of all O-glycans (%)')
```
