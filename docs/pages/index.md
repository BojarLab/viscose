title: viscose
---
<h1>Scientific plots that are pieces of art</h1>
<p class="lead">Pick a palette. It brings its own colors, type, axes, and special effects.</p>

<div class="words" role="radiogroup" aria-label="Palette of every figure and of this site"><!--words--></div>

<div class="trio">

```python figure hidden
import numpy as np
import viscose as vc

x = np.linspace(0, 100, 500)
tissues = {'Serum': (18, 7, 44, 12, 0.7), 'Liver': (24, 8, 52, 9, 0.55),
           'Kidney': (30, 9, 58, 8, 0.6), 'Lung': (35, 8, 66, 10, 0.55),
           'Colon': (42, 10, 72, 7, 0.6), 'Spleen': (48, 8, 68, 11, 0.5),
           'Skin': (55, 9, 80, 6, 0.6), 'Brain': (64, 7, 88, 5, 0.55)}
fig, ax = vc.subplots(figsize = (6, 6), palette = 'lumen')
curves = [w * np.exp(-0.5 * ((x - a) / s) ** 2) / s +
          (1 - w) * np.exp(-0.5 * ((x - b) / t) ** 2) / t
          for a, s, b, t, w in tissues.values()]
ax.ridgeline(x, curves, list(tissues))
ax.set_xlabel('Sialylated glycans (%)')
```

```python figure hidden
import pandas as pd
import viscose as vc

n_glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/n_glycans.csv',
                        index_col = 'glycan')
z = n_glycans.sub(n_glycans.mean(axis = 1), axis = 0).div(n_glycans.std(axis = 1), axis = 0)
z.index = [f'N-glycan {i + 1}' for i in range(len(z))]
fig, heat = vc.clustermap(z, figsize = (6, 6), palette = 'lumen', colorbar_label = 'z-score')
```

```python figure hidden
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (6, 6), palette = 'lumen')
ax.boxplot(traits, x = 'trait', y = 'share', hue = 'tissue', names = 'sample',
           legend = 'above')
ax.set_ylabel('Share of all O-glycans (%)')
```

</div>

<div class="go">

```shell
pip install viscose
```

<a class="act" href="guides/start.html">Get started</a>
<a class="act quiet" href="charts/index.html">Every chart</a>

</div>

<div class="pair">
<div>

## One word changes everything

Same data, same code, and only `palette` changes. Spheres become rings, gradients become solid shapes, hairline axes become heavy rounded ones. Pick another one above, and watch the word.

```python
fig, ax = vc.subplots(palette = 'lumen')
ax.scatter(glycans, x = 'change', y = 'significance',
           hue = 'direction', names = 'glycan')
ax.axhline(1.3)
fig.save('volcano.pdf')
```

</div>

```python figure hidden
import pandas as pd
import viscose as vc

glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/changes.csv')
fig, ax = vc.subplots(figsize = (7, 6), palette = 'lumen')
fig.suptitle('O-glycans of colorectal tumors',
             'Against the healthy tissue of the same 12 patients')
ax.scatter(glycans, x = 'change', y = 'significance', hue = 'direction', names = 'glycan',
           s = 70, legend = False,
           colors = {'Up in tumors': 'a1', 'Down in tumors': 'b1', 'Unchanged': 'a3'})
for _, row in glycans.head(5).iterrows():
    ax.annotate(row.glycan, (row.change, row.significance), glyph = 'glycan', spread = True)
ax.axhline(1.3)
ax.set(xlabel = 'log_{2} fold change', ylabel = '-log_{10} adjusted p')
```

</div>

<div class="pair">

```python figure hidden matplotlib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import viscose as vc

matplotlib.use('Agg')
milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
plot, (a, b) = plt.subplots(2, 1, figsize = (7, 7.5), layout = 'constrained')
for name, rows in milk[milk.name.isin(["2'-FL", 'LNT', 'LNFP I', "3'-SL"])].groupby('name'):
    a.plot(rows.groupby('day')['share'].mean(), marker = 'o', label = name)
a.set(xlabel = 'Day of lactation', ylabel = 'Share of oligosaccharides (%)',
      title = 'Human milk')
a.legend()
sns.boxplot(traits, x = 'trait', y = 'share', hue = 'tissue', ax = b)
b.set(xlabel = '', ylabel = 'Share of O-glycans (%)', title = 'Colorectal tumors')
fig = vc.from_matplotlib(plot, palette = 'lumen')
```

<div>

## Bring the figures you have

One line turns a finished matplotlib figure into a viscose one, whatever drew it: your own scripts, seaborn, pandas, or a package that hands you its axes. Drag the handle.

```python
ax = sns.boxplot(df, x = 'trait', y = 'share', hue = 'tissue')
fig = vc.from_matplotlib(ax, palette = 'lumen')
fig.save('traits.pptx')
```

[Coming from matplotlib and seaborn](guides/matplotlib.html)

</div>
</div>

## Every chart you reach for

<div class="wall"><!--wall--></div>

[All charts, each with its code](charts/index.html)

<div class="three">
<div>

## For the paper

`fig.for_medium('nature-1')` lays a figure out for the journal's column, `fig.check()` says what its production would object to, and `vc.compose` letters finished panels into one page. Source data and a drafted legend come along.

[Figures for a journal](guides/journals.html)

</div>
<div>

## For the talk

`fig.save('talk.pptx')` writes native PowerPoint shapes with text you can edit, and a deck whose slides Morph into each other: bars grow, points travel, cells fly to their clusters.

[Talks that move](guides/talks.html)

</div>
<div>

## For the web

One SVG holds the light and the dark page, answers the mouse, and links its panels. Every figure on this site is one.

[Figures on a web page](guides/web.html)

</div>
</div>
