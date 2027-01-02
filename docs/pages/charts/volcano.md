title: Volcano plot
group: From the lab
order: 1
lead: What changed and how surely, with the top hits named, or drawn, right beside their points.
api: ax.scatter, ax.annotate, ax.axhline
instead: scatter plots with adjustText
---
`annotate` writes the names it lists beside their points, on the first side with room, clear of every other mark.

```python figure
import numpy as np
import pandas as pd
import viscose as vc

lectins = pd.read_csv('https://bojarlab.github.io/viscose/data/lectins.csv')
lectins['significance'] = -np.log10(lectins.p)
strong = (lectins.p < 0.05) & (lectins.influenza.abs() > 1)
lectins['change'] = np.where(~strong, 'Unchanged',
                             np.where(lectins.influenza > 0, 'Up', 'Down'))
fig, ax = vc.subplots(figsize = (7.5, 6), palette = 'lumen')
fig.suptitle('Influenza strips sialic acid', '104 lectins and antibodies on lung cells')
ax.scatter(lectins, x = 'influenza', y = 'significance', hue = 'change', names = 'lectin',
           s = 45, legend = False, colors = {'Up': 'a1', 'Down': 'b1', 'Unchanged': 'faint'},
           annotate = list(lectins.lectin[strong]))
ax.axvline(-1)
ax.axvline(1)
ax.axhline(-np.log10(0.05))
ax.set(xlabel = 'log_{2} fold change', ylabel = '-log_{10} p')
```

## Glycans at their points

`glyph = 'glycan'` draws the label instead, and `spread = True` finds each drawing open room, at the largest size that room allows.

```python figure
import pandas as pd
import viscose as vc

glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/changes.csv')
fig, ax = vc.subplots(figsize = (8, 6.5), palette = 'lumen')
fig.suptitle('O-glycans of colorectal tumors',
             'Against the healthy tissue of the same 12 patients')
ax.scatter(glycans, x = 'change', y = 'significance', hue = 'direction', names = 'glycan',
           s = 70, legend = False,
           colors = {'Up in tumors': 'a1', 'Down in tumors': 'b1', 'Unchanged': 'a3'})
for _, row in glycans.head(6).iterrows():
    ax.annotate(row.glycan, (row.change, row.significance), glyph = 'glycan', spread = True)
ax.axhline(1.3)
ax.set(xlabel = 'log_{2} fold change', ylabel = '-log_{10} adjusted p')
```
