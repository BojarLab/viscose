title: Box plot
group: Distributions
order: 2
lead: Medians, quartiles, and every sample as a point, with brackets for the comparisons you tested.
api: ax.boxplot, ax.bracket
instead: `plt.boxplot` and `sns.boxplot`, with `sns.stripplot` or `sns.swarmplot` on top
---
Name the columns of a tidy table. Every value shows as a point over its box, so a reader sees how many samples there are and where they lie.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (8, 5), palette = 'lumen')
ax.boxplot(traits, x = 'trait', y = 'share', hue = 'tissue', names = 'sample')
ax.set_ylabel('Share of all O-glycans (%)')
```

## Brackets

`bracket` marks a difference between two groups, with stars or a p-value. Several stack by themselves, the narrow ones lower, and the axis grows to hold them.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(31)
sialylation = {'Healthy': rng.normal(2.1, 0.5, 28), 'Adenoma': rng.normal(2.7, 0.7, 21),
               'Carcinoma': rng.normal(3.6, 0.8, 34), 'Metastasis': rng.normal(4.4, 0.9, 14)}
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
ax.boxplot(sialylation)
ax.bracket('Healthy', 'Adenoma', 0.003)
ax.bracket('Healthy', 'Carcinoma', '***')
ax.bracket('Carcinoma', 'Metastasis', 0.004)
ax.set_ylabel('Sialyl Lewis x (%)')
```

## Long names, and no overlaps

Names that are long read best across the page, where the plot turns by itself once `x` holds the numbers. `swarm = True` packs the points side by side so that none overlap.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (8, 5.5), palette = 'lumen')
ax.boxplot(traits, x = 'share', y = 'trait', hue = 'tissue', swarm = True, names = 'sample')
ax.set_xlabel('Share of all O-glycans (%)')
```

## Before and after, patient by patient

`paired = True` joins what belongs together: each patient's two values, or a cell line with and without a treatment.

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, ax = vc.subplots(figsize = (5, 5), palette = 'lumen')
ax.boxplot(samples, x = 'tissue', y = 'Fucosylated', names = 'patient', paired = True)
ax.set_ylabel('Fucosylated O-glycans (%)')
```
