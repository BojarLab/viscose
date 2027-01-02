title: UpSet plot
group: Sets and networks
order: 2
lead: Any number of sets, each combination a column with its bar.
api: vc.upset
instead: upsetplot and UpSetR
---
The largest combinations come first. `top` says how many, `min_size` leaves out the small ones, and `order = 'degree'` sorts by how many sets meet.

```python figure
import pandas as pd
import viscose as vc

known = pd.read_csv('https://bojarlab.github.io/viscose/data/species.csv')
fig, ax = vc.upset(known, top = 14, figsize = (9, 5.5), palette = 'lumen',
                   title = 'Who makes which glycans',
                   subtitle = 'Combinations of six species in glycowork')
```

## A combination in focus

```python figure
import pandas as pd
import viscose as vc

known = pd.read_csv('https://bojarlab.github.io/viscose/data/species.csv')
fig, ax = vc.upset(known[['Human', 'Mouse', 'Pig', 'Cow']], top = 10,
                   highlight = 'Human and Mouse', figsize = (8, 5), palette = 'lumen')
```
