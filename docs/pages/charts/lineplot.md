title: Lines through replicates
group: Points and lines
order: 3
lead: Hand over every replicate. The line runs through the means, and the band shows how sure they are.
api: ax.lineplot, vc.facet
instead: `sns.lineplot` and `sns.pointplot`
---
One row per measurement is all it takes. `errorbar` is the 95% confidence interval unless you ask for the standard error, `'sem'`, the standard deviation, `'sd'`, or `None`. Every replicate stays visible as a point.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
early = milk[(milk.day < 15) & milk.name.isin(['LNT', 'LNFP I', "3'-SL"])]
fig, ax = vc.subplots(figsize = (7.5, 5), palette = 'lumen')
fig.suptitle('Milk in its first two weeks', 'Six mothers, mean and standard error')
ax.lineplot(early, x = 'day', y = 'share', hue = 'name', errorbar = 'sem', names = 'mother')
ax.set(xlabel = 'Day of lactation', ylabel = 'Share of milk oligosaccharides (%)')
```

## Bars instead of a band, medians instead of means

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
ax.lineplot(milk[milk.name.isin(["3'-SL", 'LST c'])], x = 'day', y = 'share', hue = 'name',
            estimator = 'median', errorbar = 'iqr', band = False, points = False, marker = True)
ax.set_xscale('log')
ax.set_xticks([1, 2, 4, 7, 14, 28, 42], fmt = '{:.0f}')
ax.set(xlabel = 'Day of lactation', ylabel = 'Share of milk oligosaccharides (%)')
```

## Follow every subject

`paired = True` joins what belongs together, so each mother's own course shows behind the mean.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
ax.lineplot(milk[milk.name == "2'-FL"], x = 'day', y = 'share', names = 'mother', paired = True,
            errorbar = None)
ax.set(xlabel = 'Day of lactation', ylabel = "2'-Fucosyllactose (%)")
```
