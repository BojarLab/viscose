title: Workflow
group: Sets and networks
order: 5
lead: The first figure of a paper, from a list of its steps.
api: vc.schematic, ax.schematic, ax.inset
instead: drawing boxes and arrows by hand
---
A list among the steps branches, and a dict gives a group its own ground. Places, sizes, and arrows follow by themselves, and the workflow fits the page it is given: across a slide, or down a journal's column.

```python figure
import viscose as vc

fig, ax = vc.schematic([['Tumor', 'Healthy'],
                        {'Wet lab': ['Lysis', 'Beta-elimination', 'PGC-LC-MS/MS']},
                        {'Analysis': ['CandyCrunch', 'glycowork']}],
                       figsize = (11, None), palette = 'lumen', title = 'From tissue to glycome',
                       notes = {'Tumor': '12 patients', 'Healthy': 'the same 12'},
                       colors = {'Analysis': 'b1'},
                       links = [('Analysis', 'Wet lab', 'Next cohort')])
```

## Glycans and plots inside the steps

`glyphs` puts drawings into a step. `plots` makes room for a plot, which `ax.inset(at = ...)` then draws, with everything an axes takes.

```python figure
import pandas as pd
import viscose as vc

glycans = pd.read_csv('https://bojarlab.github.io/viscose/data/changes.csv')
fig, ax = vc.schematic(['Spectra', 'Structures', 'Changes'], figsize = (9, None),
                       palette = 'lumen',
                       notes = {'Spectra': '24 samples', 'Structures': 'by CandyCrunch',
                                'Changes': 'by glycowork'},
                       glyphs = {'Structures': ['Neu5Ac(a2-3)Gal(b1-3)GalNAc',
                                                'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc']},
                       plots = {'Changes': (11, 8)})
dots = ax.inset(at = 'Changes')
dots.scatter(glycans, x = 'change', y = 'significance', color = 'b1', s = 40)
dots.axhline(1.3)
dots.set(xlabel = 'log_{2} fold change', ylabel = '-log_{10} p')
```

## Down a column

```python figure
import viscose as vc

fig, ax = vc.schematic(['Serum', 'Denature', 'PNGase F', 'Label', 'LC-MS/MS'],
                       figsize = (3.6, None), palette = 'lumen',
                       notes = {'PNGase F': 'overnight, 37 °C', 'Label': 'procainamide'},
                       number = True, highlight = 'PNGase F')
```
