title: Clustermap
group: Matrices
order: 2
lead: A heatmap whose rows and columns are sorted by likeness, with the trees to show it.
api: vc.clustermap, ax.dendrogram, vc.linkage
instead: `sns.clustermap`
---
One call takes a table and returns the figure and the heatmap's axes. viscose clusters by itself, with every linkage method scipy has, and orders the leaves so that neighbors are as alike as the tree allows.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
table = milk.pivot_table(index = 'name', columns = ['mother', 'day'], values = 'share')
table.columns = [f'{mother[-1]}, day {day}' for mother, day in table.columns]
z = table.sub(table.mean(axis = 1), axis = 0).div(table.std(axis = 1), axis = 0)
fig, ax = vc.clustermap(z, figsize = (9, 5.5), palette = 'lumen', title = 'Two kinds of milk',
                        subtitle = "Mothers 2 and 3 make no 2'-FL, from the first day to the last",
                        colorbar_label = 'z-score')
```

## Glycans along the rows

`glyphs = 'glycan'` draws each row's glycan. The page grows until every drawing has its room.

```python figure
import pandas as pd
import viscose as vc

table = pd.read_csv('https://bojarlab.github.io/viscose/data/n_glycans.csv',
                    index_col = 'glycan').head(12)
z = table.sub(table.mean(axis = 1), axis = 0).div(table.std(axis = 1), axis = 0)
fig, ax = vc.clustermap(z, figsize = (8, 9), palette = 'lumen', glyphs = 'glycan',
                        colorbar_label = 'z-score')
```

## Methods and metrics

`method` is the linkage: `'average'`, `'ward'`, `'complete'`, `'single'`, and the others. `metric` is the distance: `'euclidean'`, `'correlation'`, `'cosine'`, `'cityblock'`, or a function of yours. `row_cluster = False` keeps the rows as they come, and `row_linkage` takes a tree you already have, in scipy's format.
