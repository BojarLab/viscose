title: Forest plot
group: From the lab
order: 5
lead: Effects with their intervals, one row each, against the line of no effect.
api: ax.errorbar, ax.scatter, ax.axvline
instead: `plt.errorbar(xerr = ...)`, and forestplot
---
Names work as `y` positions. An interval that is uneven around its estimate goes in as two rows, what lies below and what lies above.

```python figure
import numpy as np
import viscose as vc

names = ['Core fucose', 'Bisecting GlcNAc', 'Triantennary', 'α2-3 sialylation',
         'α2-6 sialylation', 'High-mannose']
ratio = np.array([1.02, 0.88, 1.46, 1.71, 0.74, 1.24])
low = np.array([0.84, 0.71, 1.18, 1.35, 0.60, 1.01])
high = np.array([1.24, 1.09, 1.81, 2.17, 0.91, 1.52])
weight = np.array([60, 52, 110, 140, 120, 70])
sure = (low > 1) | (high < 1)
fig, ax = vc.subplots(figsize = (7.5, 4.6), palette = 'lumen')
fig.suptitle('Glycans and the odds of relapse',
             'Odds ratio per standard deviation, 95% interval')
ax.set_xscale('log')
ax.errorbar(ratio, names, xerr = [ratio - low, high - ratio], lw = 1.8)
for rows, color in ((sure, 'b1'), (~sure, 'a2')):
    ax.scatter(ratio[rows], np.array(names)[rows], s = weight[rows], marker = 's',
               color = color, z = 6)
ax.axvline(1)
ax.set_xticks([0.5, 0.7, 1, 1.4, 2], fmt = '{:g}')
ax.set_xlabel('Odds ratio')
```
