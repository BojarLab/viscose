title: Around a circle
group: Arrangements
order: 3
lead: Angles, hours, and months, which end where they begin, and radar charts.
api: ax.set_polar
instead: `subplot_kw = {'projection': 'polar'}`
---
`set_polar(360)` bends `x` around a circle, and points, lines, bars, histograms, and densities all follow.

```python figure
import pandas as pd
import viscose as vc

torsions = pd.read_csv('https://bojarlab.github.io/viscose/data/torsions.csv')
flexible = torsions[torsions.flexibility > 0.05]
moving = flexible[flexible.linkage.isin(['Neu5Ac(a2-3)', 'Neu5Ac(a2-6)', 'Fuc(a1-6)'])]
fig, ax = vc.subplots(figsize = (6.5, 7), palette = 'lumen')
fig.suptitle('Around the bond', 'ψ along the circle, flexibility outward')
ax.set_polar(360)
ax.scatter(moving, x = 'psi', y = 'flexibility', hue = 'linkage', s = 30, legend = 'below')
```

## Radar

Around names instead of numbers, lines and areas run straight from one to the next. Name the first again at the end, and the shape closes.

```python figure
import viscose as vc

traits = ['Sialylation', 'Fucosylation', 'Branching', 'Bisection', 'Galactosylation',
          'Sulfation']
fig, ax = vc.subplots(figsize = (6, 6), palette = 'lumen')
ax.set_polar(6)
for name, values, color in (('Healthy', [62, 48, 30, 41, 70, 12], 'a1'),
                            ('Tumor', [88, 71, 64, 18, 52, 22], 'b1')):
    around, closed = traits + traits[:1], values + values[:1]
    ax.fill_between(around, closed, color = color)
    ax.plot(around, closed, color = color, label = name, marker = True)
ax.legend('below')
```
