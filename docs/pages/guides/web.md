title: On the web
group: Where they go
order: 3
lead: One SVG that answers the mouse, turns dark with its page, and fits a phone.
api: fig.save, fig.widget, ax.highlight
---
## It answers the mouse

`interactive = True` writes an SVG with a few lines of script and no library. Point at a mark to see what it is. Everything of the same name lights up in every panel, and a drag selects.

```python figure
import pandas as pd
import viscose as vc

tissue = pd.read_csv('https://bojarlab.github.io/viscose/data/colorectal.csv')
fig, (left, right) = vc.subplots(1, 2, figsize = (10, 4.8), palette = 'lumen',
                                 width_ratios = [3, 2])
left.scatter(tissue, x = 'PC1', y = 'PC2', hue = 'tissue', names = 'sample', s = 55)
left.set(xlabel = 'PC1', ylabel = 'PC2')
right.boxplot(tissue, x = 'tissue', y = 'Core 2', hue = 'tissue', names = 'sample',
              legend = False)
right.set_ylabel('Core 2 (%)')
```

```python run
fig.save('figure.svg', interactive = True)
```

Every figure of these docs is such a file. Put it into the page itself, not into an `<img>`, for the mouse to reach it.

## It turns dark

`themes = True` writes both versions as one drawing, whose colors follow the reader's system. On a page with a switch of its own, `dark_when` names the selector that means dark.

```python run
fig.save('figure.svg', themes = True)
fig.save('figure.svg', themes = True, dark_when = 'html.dark', interactive = True)
fig.save('figure.svg', themes = '#0D1117')
```

The last one sets the dark page to your site's own background.

## It fits the screen

`responsive` holds a layout per medium, and the width at which the figure is shown picks one.

```python run
fig.save('figure.svg', responsive = 'phone')
```

## A page to match

`stylesheet` gives a palette as CSS variables, light and dark, so the page around a figure wears its colors. This site is made that way.

```python run
css = vc.get_palette('aura').stylesheet()
```

```css
h1 { color: var(--vc-a1) }
body { color: var(--vc-ink); background: var(--vc-paper) }
```

## In Jupyter

A figure shows at the end of a cell. `fig.widget()` shows it live: the wheel zooms, and what you select comes back to Python.

```shell
pip install "viscose[widget]"
```

```python
w = fig.widget()
w.observe(lambda change: print(change['new']), 'selected')
```
