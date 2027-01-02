title: Line plot
group: Points and lines
order: 2
lead: Curves that carry their own names, with bands behind them and any scale beneath them.
api: ax.plot, ax.fill_between, ax.step, ax.colorbar, ax.legend, ax.highlight
instead: `plt.plot`, `plt.step`, `plt.fill_between`, and a `LineCollection` for a line in many colors
---
`legend()` writes each line's name at its end, in the line's color. Names that would collide move apart as little as it takes. `fill_between` behind a line takes the line's color.

```python figure
import numpy as np
import viscose as vc

t = np.linspace(0, 48, 160)
doses = {'Control': 0.08 + 0.05 * t / 48, 'Low dose': 0.1 + 0.42 * (1 - np.exp(-t / 22)),
         'High dose': 0.1 + 0.82 * (1 - np.exp(-t / 11))}
fig, ax = vc.subplots(figsize = (7.5, 4.8), palette = 'lumen')
fig.suptitle('Response over two days', 'Mean and standard deviation of six wells')
for (name, y), color in zip(doses.items(), ['b1', 'a2', 'a0']):
    ax.fill_between(t, y * 0.93 - 0.02, y * 1.07 + 0.02, color = color)
    ax.plot(t, y, color = color, label = name)
ax.legend()
ax.set(xlabel = 'Time (h)', ylabel = 'Response')
```

## A column for the lines

A table in long form draws a line per level of `hue`. `marker = True` shows where the values are, and a log scale spreads the early days.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
means = milk.groupby(['name', 'day'], sort = False)['share'].mean().reset_index()
fig, ax = vc.subplots(figsize = (7.5, 5), palette = 'lumen')
ax.plot(means[means.name.isin(["2'-FL", 'LNT', 'LNFP I', "3'-SL"])], x = 'day', y = 'share',
        hue = 'name', marker = True)
ax.set_xscale('log')
ax.set_xticks([1, 2, 4, 7, 14, 28, 42], fmt = '{:.0f}')
ax.set(xlabel = 'Day of lactation', ylabel = 'Share of milk oligosaccharides (%)')
```

## A line that carries a value

`c` colors a line along its way, here by the day, so that the path of milk through two of its sugars tells which way it runs. `colorbar` shows the scale.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
means = milk.pivot_table(index = 'day', columns = 'name', values = 'share').reset_index()
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
fig.suptitle('Milk changes course', 'Mean of six mothers, from day 1 to day 42')
ax.plot(means, x = 'LNT', y = "2'-FL", c = 'day', marker = True, lw = 5)
ax.colorbar('Day of lactation')
ax.set(xlabel = 'LNT (%)', ylabel = "2'-FL (%)")
```

## Bands in steps

Lists of curves, the widest first, draw a band in steps, for the quantiles of a forecast or of many runs.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(2)
day = np.arange(31)
runs = np.cumsum(rng.normal(0.12, 0.5, (2000, 31)), axis = 1)
low, high = (np.percentile(runs, at, axis = 0) for at in ([5, 15, 30], [95, 85, 70]))
fig, ax = vc.subplots(figsize = (7.5, 4.5), palette = 'lumen')
ax.fill_between(day, list(low), list(high), color = 'a1')
ax.plot(day, np.median(runs, axis = 0), color = 'a1', label = 'Median of 2,000 runs')
ax.legend()
ax.set(xlabel = 'Day', ylabel = 'Growth (log_{2})')
```

## One line in focus

`highlight` keeps a line in full shade and lets the others recede, each in its own hue.

```python figure
import numpy as np
import viscose as vc

rng = np.random.default_rng(8)
days = np.arange(60)
fig, ax = vc.subplots(figsize = (7.5, 4.5), palette = 'lumen')
for clone in 'ABCDEFGH':
    ax.plot(days, np.cumsum(rng.normal(0.15 if clone == 'C' else 0.02, 0.35, 60)),
            label = f'Clone {clone}', lw = 2)
ax.highlight(['Clone C'])
ax.legend()
ax.set(xlabel = 'Day', ylabel = 'Growth (log_{2})')
```

## Steps

`step` holds each value until the next one, for counts, doses, and cumulative shares.

```python figure
import numpy as np
import viscose as vc

hours = np.array([0, 2, 6, 12, 24, 30, 48, 72])
fig, ax = vc.subplots(figsize = (7.5, 4), palette = 'lumen')
ax.step(hours, [0, 5, 20, 20, 50, 80, 80, 0], where = 'post', label = 'Inhibitor (µM)')
ax.legend()
ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
ax.set(xlabel = 'Time (h)', ylabel = 'Dose')
```
