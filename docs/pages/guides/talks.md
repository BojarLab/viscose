title: For a talk
group: Where they go
order: 2
lead: Slides made of PowerPoint's own shapes, which morph from one figure into the next.
api: vc.deck, vc.animate, fig.build
---
## A slide you can edit

`fig.save('figure.pptx')` writes native shapes and text, in the palette's font, shades, and shadows. The palette becomes the deck's theme, so PowerPoint's Design tab recolors the figure.

```python
fig = fig.for_medium('slide')
fig.save('figure.pptx')
```

## Figures that morph

`vc.deck` puts figures on slides with Morph between them. Every shape is named after what it draws, so bars grow to their new heights and points travel to their new places. This is that motion, as `vc.animate` plays it:

```python file=days.svg alt=Bars_of_milk_oligosaccharides_grow_and_shrink_from_day_1_to_day_28
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
figs = []
for day in (1, 4, 28):
    share = milk[milk.day == day].groupby('name', sort = False).share.mean()
    fig, ax = vc.subplots(figsize = (8, 4.5), palette = 'lumen')
    fig.suptitle(f'Milk on day {day}')
    ax.barh(list(share.index), share.values)
    ax.set_xlim(0, 32)
    ax.set_xlabel('Share of oligosaccharides (%)')
    figs.append(fig)
vc.animate(figs, 'days.svg', hold = 1.4)
```

```python
vc.deck(figs, 'talk.pptx')
```

`vc.animate` writes an animated SVG or PNG, or an MP4, for a website, a post, or a slide without PowerPoint.

## Marks that enter

With `how = 'rise'`, one figure is enough: bars grow from their baseline, lines draw themselves, points erupt from the axis, and names come last. `how = 'pour'` lets the points fall in from above.

```python file=rise.svg alt=Lines_draw_themselves_and_bars_grow_on_bare_axes
import numpy as np
import viscose as vc

rng = np.random.default_rng(8)
day = np.arange(1, 13)
fig, (left, right) = vc.subplots(1, 2, figsize = (10, 4.6), palette = 'lumen',
                                 width_ratios = [3, 2])
fig.suptitle('Rescue catches up with wild type')
for name, rate in {'Wild type': 0.42, 'Rescue': 0.3, 'Knockout': 0.12}.items():
    left.plot(day, 100 / (1 + 30 * np.exp(-rate * day * 1.6)) + rng.normal(0, 1.2, day.size),
              label = name, marker = True)
left.legend('title')
left.set(xlabel = 'Day', ylabel = 'Confluence (%)')
right.bar(['Wild type', 'Rescue', 'Knockout'], [92, 81, 23], yerr = [5, 7, 4])
right.set_ylabel('Lectin signal')
vc.animate(fig, 'rise.svg', how = 'rise', hold = 2)
```

## One step at a time

`build` reveals a figure in steps on one page, so the axes hold still while the data come in: `'series'` by series, `'calls'` by plot, or a list of highlights. With `how = 'rise'`, each line draws itself as its turn comes.

```python file=build.svg alt=Three_lines_of_milk_oligosaccharides_over_time_come_in_one_by_one
import pandas as pd
import viscose as vc

milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
fig, ax = vc.subplots(figsize = (8, 4.5), palette = 'lumen')
fig.suptitle('Milk in its first weeks')
for name in ("2'-FL", 'LNT', 'LST c'):
    means = milk[milk.name == name].groupby('day').share.mean()
    ax.plot(means.index, means.values, label = name, marker = True)
ax.legend()
ax.set(xlabel = 'Day of lactation', ylabel = 'Share (%)')
vc.animate(fig.build('series'), 'build.svg', how = 'rise', hold = 1.2)
```

```python
vc.deck(fig, 'talk.pptx', build = 'series')     # a slide for each step
fig.save('talk.svg', build = 'series')          # steps at a click, in any browser
```

## Bring a slide's figure back

Each slide carries the calls and the data of its figure, also after you saved the deck in PowerPoint or took the slide into another talk.

```python
fig = vc.open('talk.pptx', slide = 2)
vc.deck(figs, 'handout.pptx', source = False)     # without the data, to hand out
```
