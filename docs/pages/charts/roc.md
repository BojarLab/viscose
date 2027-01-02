title: ROC curve
group: From the lab
order: 6
lead: How well a score tells two groups apart, at every cutoff.
api: ax.plot, ax.axline, ax.set_aspect
instead: `RocCurveDisplay` of scikit-learn
---
`set_aspect('equal')` makes the plot square, and `axline` draws the diagonal that a coin would follow.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(5)
ill = np.repeat([True, False], 200)
fig, ax = vc.subplots(figsize = (6, 6), palette = 'lumen')
fig.suptitle('Telling tumors apart')
for name, gap in {'20 glycans': 2.4, '5 glycans': 1.5, 'CEA': 0.7}.items():
    score = rng.normal(ill * gap, 1)
    ranked = ill[np.argsort(-score)]
    hit, false = np.r_[0, np.cumsum(ranked) / 200], np.r_[0, np.cumsum(~ranked) / 200]
    ax.plot(false, hit, label = f'{name}, AUC {np.trapezoid(hit, false):.2f}')
ax.axline((0, 0), slope = 1)
ax.legend('lower right')
ax.set_aspect('equal')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
ax.set(xlabel = 'False positive rate', ylabel = 'True positive rate')
```
