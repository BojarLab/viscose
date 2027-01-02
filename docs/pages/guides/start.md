title: Get started
group: Start here
order: 1
lead: Install viscose, draw a figure, and save it for a paper, a talk, or a web page.
---
```shell
pip install viscose
```

viscose needs numpy and glycorender, and nothing else. It runs on Python 3.11 and later, on Windows, macOS, and Linux, and in a browser.

## Your first figure

A figure is an object, and so are its axes. Charts are methods of the axes, as in matplotlib, and their words are seaborn's where seaborn has one.

```python figure
import numpy as np
import viscose as vc

t = np.linspace(0, 48, 100)
fig, ax = vc.subplots(figsize = (7, 4.5), palette = 'lumen')
for name, rate in {'Wild type': 0.11, 'ΔFUT8': 0.07, 'MGAT5 KO': 0.035}.items():
    ax.plot(t, 1 - np.exp(-rate * t), label = name)
ax.axhline(0.5, label = 'Half-maximal')
ax.legend()
ax.set(title = 'Sialylation recovers', xlabel = 'Time (h)', ylabel = 'Share of wild type')
```

`legend()` names each line at its end, in its own color. In Jupyter the figure shows when a cell ends with `fig`; in a script, `fig.show()` opens it.

## Save it

The path's suffix picks the format, and every format comes from the same drawing.

```python run
fig.save('recovery.pdf')
fig.save('recovery.png', dpi = 300)
fig.save('recovery.svg', themes = True, interactive = True)
fig.save('recovery.pptx')
```

Each of these files carries the figure itself, so `vc.open('recovery.pdf')` brings it back a year later, in any palette and at any size.

## Hand it a table

Every plot of values takes a table, first, and the names of its columns. A pandas DataFrame works, and so does a plain dict of lists.

```python figure
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
fig, ax = vc.subplots(figsize = (8, 5), palette = 'lumen')
ax.lineplot(milk[milk.day < 15], x = 'day', y = 'share', hue = 'name', errorbar = 'sem')
ax.set(xlabel = 'Day of lactation', ylabel = 'Share of oligosaccharides (%)')
```

## Choose a palette for good

`palette` sets one figure's look. `set_palette` sets it for every figure that follows.

```python
vc.set_palette('aura')
```

## Where to go next

* [Every chart](../charts/index.html), with code to copy or to edit right on the page
* [Palettes](palettes.html), and how to make your own
* [Coming from matplotlib and seaborn](matplotlib.html), call by call
* [Figures for a journal](journals.html), at the column's width and with its type
