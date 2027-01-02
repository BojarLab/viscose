title: Change a finished figure
group: Figures
order: 4
lead: Every saved file holds its figure, which you can open, edit, feed new data, and turn into code.
api: vc.open, fig.with_data, fig.edit, fig.to_code, vc.compare
---
## Open it

Each PDF, SVG, PNG, EPS, TIFF, and PowerPoint file that viscose saves carries the calls and the data that drew it, in a few kilobytes. `vc.open` brings the figure back, in any palette and at any size.

```python
fig = vc.open('figure_2.pdf')
fig = vc.open('figure_2.pdf', 'couture')
fig = vc.open('figure_2.pdf', medium = 'nature-1')
fig = vc.open('talk.pptx', slide = 3)     # the figure on a deck's third slide
```

A slide keeps its figure when you save the deck in PowerPoint or reuse the slide in another deck. The figure comes back as viscose drew it, without what you changed in PowerPoint.

The numbers are there for anyone who reads the file. `fig.save('figure.pdf', source = False)` leaves them out.

## Point and click

```shell
pip install "viscose[qt]"
```

```python
vc.qt.edit(fig)         # click, type, and drag
vc.qt.build([a, b, c])  # tick panels, pick a journal, and get one lettered figure
```

Every edit becomes part of the figure, so it survives saving, another palette, and new data. The same edits work in code:

```python
label = fig.find(x, y)                      # what lies there, down to the call that drew it
fig = fig.edit(label, text = 'Sialyl-T')
fig = fig.drag(label, 30, -12)
```

## New data

`with_data` draws a figure again from a new table and keeps what made it yours: the palette, the page, the edits, and every label at its own point.

```python run
import pandas as pd
import viscose as vc

tissue = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, ax = vc.subplots(figsize = (6, 5), palette = 'lumen')
ax.boxplot(tissue.groupby('tissue').head(7), x = 'tissue', y = 'Core 2', hue = 'tissue')
ax.set_ylabel('Core 2 (%)')
fig.save('figure_2b.pdf')

new = vc.open('figure_2b.pdf').with_data(tissue)
```

A bracket's p-value was true of the old data, so it leaves, unless `brackets = {('Healthy', 'Tumor'): 0.003}` gives the new one. Panels of a composed figure go by their letters, as in `fig.with_data(a = new)`.

`vc.compare` says what changed between two versions, for your coauthors and for the reviewers.

```python run
print(vc.compare('figure_2b.pdf', new))
```

## The code behind it

`to_code` writes the Python that draws a figure: its data, then its calls. Running it gives the same figure, byte for byte.

```python
vc.open('figure_2.pdf').to_code('figure_2.py')
```
