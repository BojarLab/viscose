title: For a journal
group: Where they go
order: 1
lead: The column's width, its type size, its format, the source data, and a drafted legend.
api: fig.for_medium, fig.check, fig.source_data, fig.legend_text, vc.source_data
---
## At the column's width

A `medium` lays the figure out anew for where it is printed. Type stays within the journal's range, lines are as thick as it asks for, and the page is no taller than it allows.

```python figure
import pandas as pd
import viscose as vc

traits = pd.read_csv('https://bojarlab.github.io/viscose/data/traits.csv')
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
ax.boxplot(traits, x = 'trait', y = 'share', hue = 'tissue', names = 'sample')
ax.bracket(('Core 2', 'Healthy'), ('Core 2', 'Tumor'), '***')
ax.set_ylabel('Share of all O-glycans (%)')
fig = fig.for_medium('nature-1')
```

```python
fig.save('figure_1.pdf', medium = 'nature-2')
vc.open('figure_1.pdf', medium = 'cell-1').save('figure_1_cell.pdf')
```

Nature, Nature Communications, Cell Press, Science, PLOS, eLife, ACS, and Elsevier are there, [each with its columns](../api/palettes.html#media), and `vc.register_medium` adds another.

## The preflight

`fig.check()` names whatever falls short of the medium: type too small, lines too thin, a page too tall, or a picture with too few pixels. An empty list means that the figure meets it.

```python run
problems = fig.check()
```

## The format

PDF, SVG, and EPS hold text as text and marks as vectors, and TIFF comes in LZW. For print, `press = True` gives a PDF/X-4 in CMYK, and a PNG saved so shows how it will print.

```python
fig.save('figure_1.pdf')
fig.save('figure_1.eps')
fig.save('figure_1.tiff', dpi = 600)
fig.save('figure_1_print.pdf', press = True)
fig.save('proof.png', press = True)
```

## Source data

The workbook has a sheet per panel, with every value, its group and sample, and what the plot makes of them.

```python run
fig.source_data('source_data.xlsx', name = 'Fig. 1')
```

`vc.source_data({'Fig. 1': 'figure_1.pdf', 'Fig. 2': fig}, 'source_data.xlsx')` gathers a whole paper, from figures and saved files alike. Gene names stay gene names: SEPT2 arrives in Excel as text.

## The legend

`legend_text` drafts what a legend has to define, in the journal's own terms: the boxes, the whiskers, the points, the sample sizes, and the stars.

```python run
words = fig.legend_text(name = 'Fig. 1', test = 'Two-sided paired t-test', n = 'patients')
```

With a path, as in `fig.legend_text('legend.docx', ...)`, it comes as a Word file.

## Words for those who cannot see it

Every file carries alt text, as publishers now ask, which says what each panel shows. `fig.alt_text` reads it, and setting it puts your own words there.

```python run
fig.alt_text = 'Core 2 O-glycans rise in colorectal tumors, while fucosylated ones fall.'
```
