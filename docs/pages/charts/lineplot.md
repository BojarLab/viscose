title: Lines through replicates
group: Points and lines
order: 3
lead: Hand over every replicate. The line runs through the means, and the band shows how sure they are.
api: ax.lineplot, vc.facet
instead: `sns.lineplot` and `sns.pointplot`
---
One row per measurement is all it takes. The band steps through the 50, 80, and 95% confidence intervals of the mean, so it is deepest where the mean most likely lies. Every replicate stays visible as a point.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
early = milk[(milk.day < 15) & milk.name.isin(['LNT', "3'-SL"])]
fig, ax = vc.subplots(figsize = (7.5, 5), palette = 'lumen')
fig.suptitle("LNT takes over as 3'-SL fades", 'Milk of six mothers in its first two weeks')
ax.lineplot(early, x = 'day', y = 'share', hue = 'name', names = 'mother')
ax.legend('title')
ax.set(xlabel = 'Day of lactation', ylabel = 'Share of milk oligosaccharides (%)')
```

`errorbar = ('ci', 95)` shows one interval alone, and `('ci', (68, 95))` steps of your own. `'sem'` is the standard error, `'sd'` the standard deviation, and `None` leaves the band out.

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
