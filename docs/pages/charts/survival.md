title: Survival curves
group: From the lab
order: 3
lead: Kaplan-Meier curves with their intervals, a tick per censored patient, and how many are left.
api: ax.step, ax.fill_between, ax.scatter
instead: lifelines and scikit-survival plots
---
A few lines of numpy make the estimate. `step` draws it, and a second axes that shares `x` counts who is still at risk.

```python figure
import numpy as np
import viscose as vc

def kaplan_meier(time, died):
    at, lost = np.unique(time[died], return_counts = True)
    left = np.array([(time >= t).sum() for t in at])
    share = np.cumprod(1 - lost / left)
    error = 1.96 * share * np.sqrt(np.cumsum(lost / (left * np.maximum(left - lost, 1))))
    return np.r_[0, at], np.r_[1, share], np.r_[0, error]

rng = np.random.default_rng(15)
fig, (ax, risk) = vc.subplots(2, 1, figsize = (7.5, 6), palette = 'lumen',
                              height_ratios = [5, 1], sharex = True)
fig.suptitle('Sialylation and survival', 'Simulated cohort, two groups of 90')
months = [0, 12, 24, 36, 48, 60]
for (name, scale), color in zip({'Low': 75, 'High': 32}.items(), ('a1', 'b1')):
    until, seen = rng.exponential(scale, 90), rng.uniform(20, 75, 90)
    time, died = np.minimum(until, seen), until <= seen
    t, share, error = kaplan_meier(time, died)
    t, share, error = np.r_[t, time.max()], np.r_[share, share[-1]], np.r_[error, error[-1]]
    wide = np.repeat(t, 2)[1:]
    low, high = np.repeat(share - error, 2)[:-1], np.repeat(share + error, 2)[:-1]
    ax.fill_between(wide, np.clip(low, 0, 1), np.clip(high, 0, 1), color = color, alpha = 0.16)
    ax.step(t, share, where = 'post', color = color, label = name)
    censored = time[~died]
    ax.scatter(censored, share[np.searchsorted(t, censored, side = 'right') - 1], marker = 'P',
               s = 26, color = color)
    for m in months:
        risk.text(m, name == 'Low', str((time >= m).sum()), ha = 'center')
ax.legend()
ax.set_xlim(-3, 62)
ax.set_ylim(0, 1.02)
ax.set_yticks(fmt = '{:.0%}')
ax.set_ylabel('Alive')
risk.set_xticks(months)
risk.set_yticks([1, 0], ['Low', 'High'])
risk.set_ylim(-0.5, 1.5)
risk.set(xlabel = 'Months', ylabel = 'At risk')
risk.set_spines(left = False)
risk.grid(False)
```
