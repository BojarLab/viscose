title: Every value as a point
group: Distributions
order: 4
lead: For small samples the points are the plot, with a line at the mean if you want one.
api: ax.stripplot, ax.pointplot, ax.bracket
instead: `sns.stripplot`, `sns.swarmplot`, and `sns.pointplot`
---
`stripplot` gives the points alone. `swarm = True` packs them side by side so that none overlap, which suits 20 to 100 samples a group.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(17)
binding = {'Mock': rng.gamma(4, 0.5, 45), 'Sialidase': rng.gamma(9, 0.55, 45),
           'PNGase F': rng.gamma(3, 0.3, 45)}
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
ax.stripplot(binding, swarm = True)
ax.set_ylabel('Galectin binding (a.u.)')
```

## With the mean

`pointplot` adds a line across each group at its mean, with the confidence interval around it. It suits scales without a zero, such as fold changes, where a bar has nothing to stand on.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (8, 5), palette = 'lumen')
ax.pointplot(traits, x = 'trait', y = 'share', hue = 'tissue', names = 'sample')
ax.bracket(('Core 2', 'Healthy'), ('Core 2', 'Tumor'), '***')
ax.set_ylabel('Share of all O-glycans (%)')
```
