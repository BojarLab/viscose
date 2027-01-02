title: Bar chart
group: Bars
order: 1
lead: Bars by name, up or across, with groups side by side, values on top, and the ones that matter in full shade.
api: ax.bar, ax.barh, ax.tick_params
instead: `plt.bar`, `plt.barh`, and `sns.barplot` for values that are already means
---
Hand over names and heights. `hue` sets groups side by side, `yerr` draws the error bars, and `number` writes each value over its bar.

```python figure
import viscose as vc

yields = {'enzyme': ['PNGase F', 'PNGase A', 'Endo H'] * 2,
          'substrate': ['Native'] * 3 + ['Denatured'] * 3, 'released': [71, 64, 38, 96, 88, 41],
          'sd': [5, 6, 4, 2, 3, 4]}
fig, ax = vc.subplots(figsize = (7, 4.8), palette = 'lumen')
fig.suptitle('Glycans released', 'After one hour, mean and standard deviation')
ax.bar(yields, x = 'enzyme', y = 'released', hue = 'substrate', yerr = 'sd', number = '{:.0f}')
ax.set_ylabel('Released (%)')
```

Where you have the replicates themselves, [barplot](barplot.html) works out the means and the error bars, and shows every value.

## Glycans as names

`barh` runs across, where long names have room. `glyphs = 'glycan'` turns each name into its SNFG drawing, with [glycowork](https://github.com/BojarLab/glycowork) installed.

```python figure
import pandas as pd
import viscose as vc

table = pd.read_csv('https://bojarlab.github.io/viscose/data/n_glycans.csv',
                    index_col = 'glycan')
top = table.mean(axis = 1).nlargest(6)[::-1]
fig, ax = vc.subplots(figsize = (7, 6), palette = 'lumen')
fig.suptitle('The most abundant N-glycans', 'Colorectal tissue, mean of ten samples')
ax.barh(list(top.index), top.values)
ax.tick_params('y', glyphs = 'glycan')
ax.set_xlabel('Share of all N-glycans (%)')
```

## Both sides of zero

`highlight` keeps the bars it names in full shade, and the others recede in their own hue.

```python figure
import pandas as pd
import viscose as vc

lectins = pd.read_csv('https://bojarlab.github.io/viscose/data/lectins.csv')
shown = pd.concat([lectins.nsmallest(7, 'influenza'), lectins.nlargest(7, 'influenza')[::-1]])
fig, ax = vc.subplots(figsize = (6.5, 5.5), palette = 'lumen')
fig.suptitle('Lectins on infected lung cells')
ax.barh(list(shown.lectin), shown.influenza,
        color = ['b1' if v < 0 else 'a1' for v in shown.influenza],
        highlight = ['SNA', 'SNA-S', 'SNA-V', 'TJA-I'])
ax.axvline(0)
ax.set_xlabel('Influenza against uninfected (log_{2} fold change)')
```
