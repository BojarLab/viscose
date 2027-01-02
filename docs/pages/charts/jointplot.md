title: Joint plot
group: Distributions
order: 8
lead: Two variables against each other, with the distribution of each along its side.
api: vc.jointplot
instead: `sns.jointplot`
---
`kind` is `'scatter'`, `'kde'`, or `'reg'`, and `marginal` is `'kde'` or `'hist'`.

```python figure
import pandas as pd
import viscose as vc

torsions = pd.read_csv('https://bojarlab.github.io/viscose/data/torsions.csv')
torsions = torsions.rename(columns = {'phi': 'φ (°)', 'psi': 'ψ (°)'})
fig, axes = vc.jointplot(torsions[torsions.linkage.isin(['Gal(b1-3)', 'Gal(b1-4)'])],
                         x = 'φ (°)', y = 'ψ (°)', hue = 'linkage', kind = 'kde',
                         palette = 'lumen', title = 'Galactose, by both angles')
```

## With a fit

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, axes = vc.jointplot(samples, x = 'Fucosylated', y = 'Sulfated', kind = 'reg',
                         marginal = 'hist', names = 'sample', palette = 'lumen')
```
