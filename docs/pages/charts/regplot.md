title: Regression
group: Points and lines
order: 4
lead: A fitted line with its exact confidence band, or a polynomial, or a power law.
api: ax.regplot, ax.scatter, vc.jointplot
instead: `sns.regplot` and `sns.lmplot`
---
The band steps through the 50, 80, and 95% confidence intervals of the line, by Student's t, and `errorbar = ('ci', 95)` shows one alone. Each level of `hue` has a fit of its own.

```python figure
import pandas as pd
import viscose as vc

samples = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
ax.regplot(samples, x = 'Fucosylated', y = 'Sulfated', hue = 'tissue', names = 'sample', s = 50)
ax.set(xlabel = 'Fucosylated O-glycans (%)', ylabel = 'Sulfated O-glycans (%)')
```

## A curve

`degree` sets the polynomial.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(12)
temperature = rng.uniform(20, 60, 70)
activity = 100 - 0.16 * (temperature - 41) ** 2 + rng.normal(0, 6, 70)
fig, ax = vc.subplots(figsize = (7, 4.8), palette = 'lumen')
ax.regplot(x = temperature, y = activity, degree = 2, color = 'b1')
ax.set(xlabel = 'Temperature (°C)', ylabel = 'Activity (%)')
```

## A power law

On axes made logarithmic before the call, the fit is of the logarithms, so a power law runs straight.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(5)
mass = 10 ** rng.uniform(-1, 4, 60)
fig, ax = vc.subplots(figsize = (7, 4.8), palette = 'lumen')
ax.set_xscale('log')
ax.set_yscale('log')
ax.regplot(x = mass, y = 3.5 * mass ** 0.75 * 10 ** rng.normal(0, 0.12, 60))
ax.set(xlabel = 'Body mass (kg)', ylabel = 'Metabolic rate (W)')
```
