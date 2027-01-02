title: Contours
group: Matrices
order: 3
lead: Lines of equal height over a grid.
api: ax.contour, ax.image
instead: `plt.contour`
---
`values` has a row per y and a column per x. `levels` is how many lines to draw, or which.

```python figure
import numpy as np
import viscose as vc

x, y = np.linspace(-3, 3, 120), np.linspace(-2.5, 2.5, 100)
X, Y = np.meshgrid(x, y)
energy = (1.6 * np.exp(-(X + 1) ** 2 - Y ** 2) +
          2.2 * np.exp(-0.8 * (X - 1.2) ** 2 - 1.4 * (Y - 0.6) ** 2))
fig, ax = vc.subplots(figsize = (7, 5), palette = 'lumen')
fig.suptitle('Two ways to fold')
ax.contour(x, y, energy, levels = 9, color = 'a1', lw = 1.4)
ax.scatter([-1, 1.2], [0, 0.6], s = 110, color = 'b1', names = ['Open', 'Closed'],
           annotate = True)
ax.set(xlabel = 'φ', ylabel = 'ψ')
```

For the density of points, [kdeplot](kdeplot.html) works out the surface and fills its bands.
