title: Blots and micrographs
group: From the lab
order: 7
lead: Pictures with their pixels untouched, and the lanes, ladders, and scale bars a journal asks for.
api: vc.picture, ax.picture, ax.lanes, ax.ladder, ax.bands, ax.scale_bar
instead: `plt.imshow` and a drawing program
---
`vc.picture` takes a TIFF, PNG, JPEG, or an array. `lanes` names what was loaded, `ladder` what ran where, and `bands` what is what. Positions are the picture's own pixels, as ImageJ shows them. The blot is simulated: [blot.png](../data/blot.png).

```python figure
import viscose as vc

fig, ax = vc.picture('blot.png', width = 5.5, palette = 'lumen',
                     title = 'N-glycans hold the protein back')
ax.lanes({'PNGase F': '-+-+-+', 'Cells': ['WT', 'WT', 'Rescue', 'Rescue', 'KO', 'KO']})
ax.ladder({100: 45, 75: 108, 50: 196, 37: 262})
ax.bands({'Glycosylated': 96, 'Free': 190})
```

## Micrographs

`pixel_size` is how many micrometers a pixel measures, unless an OME or ImageJ TIFF says so itself. The bar keeps its length on the sample through every crop, and `inset` enlarges a part, with a bar of its own. These cells are simulated too: [cells.png](../data/cells.png).

```python figure
import viscose as vc

fig, ax = vc.picture('cells.png', width = 7, pixel_size = 0.25, palette = 'lumen',
                     title = 'A lectin on the membrane')
ax.scale_bar(20, loc = 'lower left')
ax.inset((300, 420), (300, 220), (0.6, 0.53, 0.38, 0.44)).scale_bar(5)
```

The crop, the gray levels, and the original's checksum travel in the saved file, so `fig.pictures` answers a reviewer who asks.
