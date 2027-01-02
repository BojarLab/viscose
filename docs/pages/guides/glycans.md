title: Glycans as labels
group: Figures
order: 2
lead: SNFG drawings wherever a label goes, as sharp as the rest of the figure.
api: ax.tick_params, ax.annotate, ax.legend, vc.register_glyphs
---
viscose shares its renderer with [glycowork](https://github.com/BojarLab/glycowork)'s GlycoDraw. With glycowork installed, any label in IUPAC-condensed becomes its drawing.

```python figure
import pandas as pd
import viscose as vc

glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/changes.csv').sort_values('change')
glycans = glycans[glycans.direction != 'Unchanged']
fig, ax = vc.subplots(figsize = (7.5, 6.5), palette = 'lumen')
fig.suptitle('O-glycans in colorectal tumors')
ax.barh(glycans.glycan, glycans.change,
        color = ['b1' if v < 0 else 'a1' for v in glycans.change])
ax.tick_params('y', glyphs = 'glycan')
ax.axvline(0)
ax.set_xlabel('log_{2} fold change')
```

Each drawing stands with its reducing end at its tick. Crowded rows stagger into two columns, and the page grows before a label is left out. Labels that name no glycan stay text.

## Everywhere a label goes

```python
ax.tick_params('x', glyphs = 'glycan')                                # ticks
ax.legend('right', glyphs = 'glycan')                                 # legends
ax.annotate('Neu5Ac(a2-6)Gal(b1-4)GlcNAc', (x, y), glyph = 'glycan')  # a point
vc.clustermap(table, glyphs = 'glycan')                               # rows and columns
vc.network(net, glyphs = 'glycan')                                    # nodes
vc.facet(df, 'lineplot', col = 'glycan', glyphs = 'glycan')           # titles of panels
ax.protein(sequence, sites = {297: glycan}, glyphs = 'glycan')        # sites
```

## In a line of text

`\snfg` sets a glycan within any text, such as a title or an axis name.

```python figure
import viscose as vc

fig, ax = vc.subplots(figsize = (7.5, 3), palette = 'lumen')
ax.barh([r'$\snfg{Neu5Ac(a2-3)Gal(b1-4)GlcNAc}$', r'$\snfg{Neu5Ac(a2-6)Gal(b1-4)GlcNAc}$'],
        [38, 62], number = True)
ax.set_xlabel(r'Share of $\snfg{Neu5Ac}$ on N-glycans (%)')
```

## Drawings of your own

A glyph is any function that gives SVG for a label, such as a structure, a protein domain, or an icon. `vertical` asks for a drawing that runs up the page, as under a crowded axis. Shapes with a fill and an outline are its symbols, which are as large in every drawing.

```python figure
import viscose as vc

def pills(label, vertical):
    count = ['Low', 'Medium', 'High'].index(label) + 1
    paint = 'fill="#0A7A8C" stroke="#0A7A8C"'
    drawn = ''.join(f'<circle cx="{10 + 20 * i}" cy="10" r="8" {paint}/>'
                    for i in range(count))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{20 * count}" height="20">'
            f'{drawn}</svg>')

vc.register_glyphs('dose', pills)
fig, ax = vc.subplots(figsize = (5, 4), palette = 'lumen')
ax.bar(['Low', 'Medium', 'High'], [21, 48, 80])
ax.tick_params('x', glyphs = 'dose')
ax.set_ylabel('Response (%)')
```
