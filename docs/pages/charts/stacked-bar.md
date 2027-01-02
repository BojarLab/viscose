title: Stacked bars
group: Bars
order: 2
lead: Shares of a whole, each part named at the right of the last bar.
api: ax.stacked_bar, ax.bar
instead: `df.plot.bar(stacked = True)` and loops over `plt.bar(bottom = ...)`
---
One row of values per bar. `fig.pal.groups(3, 1)` gives three shades of one hue and one of the other, so parts that belong together look it. `number` writes each part's value where it has the room.

```python figure
import viscose as vc

fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
fig.suptitle('N-glycans along the way to carcinoma')
ax.stacked_bar(['Healthy', 'Adenoma', 'Carcinoma'],
               [[38, 30, 22, 10], [30, 31, 25, 14], [21, 30, 31, 18]],
               labels = ['High-mannose', 'Complex', 'Hybrid', 'Paucimannose'],
               colors = fig.pal.groups(3, 1), number = '{:.0f}%')
ax.legend()
ax.set_ylabel('Share of all N-glycans (%)')
```

## From a table in long form

`bar` stacks the groups of `hue` with `stacked = True`.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
means = milk.groupby(['day', 'name'], sort = False)['share'].mean().reset_index()
means['day'] = means['day'].astype(str)
fig, ax = vc.subplots(figsize = (8.5, 5), palette = 'lumen')
ax.bar(means[means.name.isin(["2'-FL", 'LNT', 'LNFP I', "3'-SL"])], x = 'day', y = 'share',
       hue = 'name', stacked = True)
ax.set(xlabel = 'Day of lactation', ylabel = 'Share of milk oligosaccharides (%)')
```
