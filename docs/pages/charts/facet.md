title: Small multiples
group: Arrangements
order: 1
lead: One panel per group, on shared scales, in one set of colors.
api: vc.facet
instead: `sns.FacetGrid`, `sns.relplot`, and `sns.catplot`
---
`col` and `row` split the table, `wrap` starts a new row, and the second argument names the plot: any method of an axes, or a function of yours.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
milk = milk.rename(columns = {'day': 'Day', 'share': 'Share (%)'})
fig, axes = vc.facet(milk, 'lineplot', col = 'name', wrap = 4, x = 'Day', y = 'Share (%)',
                     errorbar = 'sem', sharey = False, figsize = (11, 5.5), palette = 'lumen',
                     title = 'Milk oligosaccharides, one by one')
```

## Glycans as titles

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
milk = milk.rename(columns = {'day': 'Day', 'share': 'Share (%)'})
four = milk[milk.name.isin(["2'-FL", 'LNT', 'LNFP I', "3'-SL"])]
fig, axes = vc.facet(four, 'lineplot', col = 'glycan', x = 'Day', y = 'Share (%)',
                     names = 'mother', paired = True, errorbar = None, glyphs = 'glycan',
                     figsize = (11, 3.8), palette = 'lumen')
```
