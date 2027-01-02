title: Mass spectrum
group: From the lab
order: 2
lead: Peaks as needles, each fragment named over its own.
api: ax.stem, ax.annotate, ax.vlines
instead: `plt.stem`, `plt.vlines`, and labels placed by hand
---
`stem` draws the peaks. Labels with `spread = True` move apart as little as it takes, each joined to its peak where it had to move. A square-root scale lifts the small peaks beside the tall one. This is a spectrum from [CandyCrunch](https://github.com/BojarLab/CandyCrunch), its fragments named by CandyCrumbs.

```python figure
import pandas as pd
import viscose as vc

peaks = pd.read_csv('https://bojarlab.github.io/viscose/data/spectrum.csv')
named = peaks.dropna(subset = 'fragment')
fig, ax = vc.subplots(figsize = (9, 5), palette = 'lumen')
fig.suptitle('An O-glycan, broken up', 'MS/MS of m/z 895.35')
ax.stem(peaks.mz, peaks.intensity, color = 'a2', lw = 1.4)
ax.stem(named.mz, named.intensity, color = 'b1', lw = 2.4, names = list(named.fragment))
for _, peak in named.iterrows():
    ax.annotate(peak.fragment, (peak.mz, peak.intensity), offset = (0, 5), ha = 'center',
                va = 'bottom', spread = True)
ax.set_yscale('sqrt')
ax.set_yticks([0, 5, 20, 50, 100])
ax.set_xlim(340, 880)
ax.set_ylim(0, 115)
ax.set(xlabel = '$m/z$', ylabel = 'Relative intensity (%)')
```

## Two spectra, face to face

Negative heights point down, so a measured spectrum stands on its reference.

```python figure
import numpy as np
import viscose as vc

mz = np.array([204.09, 274.09, 292.1, 366.14, 454.16, 528.19, 657.24, 690.25, 819.29])
measured = np.array([62, 28, 41, 100, 9, 22, 74, 12, 35])
library = np.array([55, 35, 48, 100, 0, 18, 66, 8, 41])
fig, ax = vc.subplots(figsize = (8.5, 5), palette = 'lumen')
ax.stem(mz, measured, color = 'a1', lw = 2.4, label = 'Measured')
ax.stem(mz, -library, color = 'b1', lw = 2.4, label = 'Library')
ax.axhline(0, color = 'ink', dash = None)
ax.legend('above')
ax.set_yticks([-100, -50, 0, 50, 100], ['100', '50', '0', '50', '100'])
ax.set(xlabel = '$m/z$', ylabel = 'Relative intensity (%)')
```
