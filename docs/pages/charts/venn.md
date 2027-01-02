title: Venn diagram
group: Sets and networks
order: 1
lead: Two or three sets, with areas in proportion to what they hold.
api: ax.venn
instead: matplotlib-venn
---
Hand over a dict of sets, or a table with a yes or no per set. Circles and overlaps take the areas their numbers ask for, as closely as circles can.

```python figure
import pandas as pd
import viscose as vc

known = pd.read_csv('https://bojarlab.github.io/viscose/data/species.csv')
fig, ax = vc.subplots(figsize = (6.5, 5.5), palette = 'lumen')
fig.suptitle('Glycans known from three species')
ax.venn(known[['Human', 'Mouse', 'Cow']])
```

## One overlap in focus

```python figure
import viscose as vc

fig, ax = vc.subplots(figsize = (6, 4.5), palette = 'lumen')
ax.venn({'Tumor': set(range(0, 84)), 'Serum': set(range(52, 120))},
        highlight = 'Tumor and Serum')
```

Four sets or more read better as an [UpSet plot](upset.html).
