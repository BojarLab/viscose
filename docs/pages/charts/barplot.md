title: Bars from replicates
group: Bars
order: 3
lead: Hand over the replicates. The bar stands at their mean, the error bar says how sure it is, and every value shows.
api: ax.barplot, ax.pointplot, ax.bracket
instead: `sns.barplot` and `sns.pointplot`, with `sns.stripplot` on top
---
The error bar is the 95% confidence interval unless `errorbar` asks for `'sem'` or `'sd'`. `number` writes each mean over everything its group draws, and `bracket` clears those numbers too.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (8.5, 5.5), palette = 'lumen')
fig.suptitle('O-glycans of 12 colorectal tumors',
             'Mean, 95% confidence interval, and every patient')
ax.barplot(traits, x = 'trait', y = 'share', hue = 'tissue', names = 'patient',
           number = '{:.0f}')
ax.bracket(('Core 2', 'Healthy'), ('Core 2', 'Tumor'), '***')
ax.set_ylabel('Share of all O-glycans (%)')
```

## One bar per group

With `hue` on the same column as the names, each bar takes a color of its own.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(4)
signal = {'cells': np.repeat(['Wild type', 'Rescue', 'Knockout'], 8),
          'signal': np.concatenate([rng.normal(m, 0.1, 8) for m in (1.0, 0.92, 0.3)])}
fig, ax = vc.subplots(figsize = (5, 5), palette = 'lumen')
ax.barplot(signal, x = 'cells', y = 'signal', hue = 'cells', errorbar = 'sd')
ax.bracket('Wild type', 'Knockout', '***')
ax.bracket('Rescue', 'Knockout', '***')
ax.set_ylabel('Lectin signal per cell')
```

## Scales without a zero

`pointplot` is the same without bars, for logs, ratios, and temperatures, where a bar's foot would mean nothing.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
ax.pointplot(traits, x = 'trait', y = 'share', hue = 'tissue', estimator = 'median')
ax.set_ylabel('Share of all O-glycans (%)')
```
