title: Ridgeline plot
group: Distributions
order: 7
lead: Many distributions in one view, each ridge overlapping the one behind it.
api: ax.ridgeline
instead: `sns.FacetGrid` with overlapping `kdeplot` panels
---
Give the grid, a curve per row, and the names, from the back to the front.

```python figure
import numpy as np
import viscose as vc

x = np.linspace(0, 100, 500)
# Two populations of glycans per tissue: where each peaks, its width, and the share of the first
tissues = {'Serum': (18, 7, 44, 12, 0.7), 'Liver': (24, 8, 52, 9, 0.55),
           'Kidney': (30, 9, 58, 8, 0.6), 'Lung': (35, 8, 66, 10, 0.55),
           'Colon': (42, 10, 72, 7, 0.6), 'Spleen': (48, 8, 68, 11, 0.5),
           'Skin': (55, 9, 80, 6, 0.6), 'Brain': (64, 7, 88, 5, 0.55)}
curves = [w * np.exp(-0.5 * ((x - a) / s) ** 2) / s +
          (1 - w) * np.exp(-0.5 * ((x - b) / t) ** 2) / t
          for a, s, b, t, w in tissues.values()]
fig, ax = vc.subplots(figsize = (7, 6), palette = 'lumen')
fig.suptitle('Sialylation across tissues', 'Distribution over glycans')
ax.ridgeline(x, curves, list(tissues))
ax.set_xlabel('Sialylated glycans (%)')
```

## From raw values

A kernel density turns measurements into curves. `overlap` sets how far each ridge reaches into the one behind it.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(21)
weeks = {f'Week {w}': rng.normal(20 + 6 * w, 7 - 0.6 * w, 300) for w in range(1, 7)}
x = np.linspace(0, 80, 400)
curves = [np.exp(-0.5 * ((x[:, None] - v) / 2.5) ** 2).sum(axis = 1) for v in weeks.values()]
fig, ax = vc.subplots(figsize = (7, 4.8), palette = 'lumen')
ax.ridgeline(x, curves, list(weeks), overlap = 1.4)
ax.set_xlabel('Antibody titer (AU/mL)')
```
