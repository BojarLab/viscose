title: Dates
group: Arrangements
order: 4
lead: Time axes that read as a calendar does.
api: ax.plot, ax.axvline, ax.axvspan
instead: `mdates` locators and formatters
---
Hand over dates, as strings that pandas read, `datetime64`, or Python's own. Ticks fall on the calendar's own steps, each named by its finest unit, with the year where it changes. Lines, spans, and notes take dates too, and so do the colors of `plot` and `scatter` (`c`), whose color bar then ticks at dates.

```python figure
import pandas as pd
import viscose as vc

commits = pd.read_csv('https://bojarlab.github.io/viscose/data/commits.csv',
                      parse_dates = ['week'])
month = commits.set_index('week').commits.resample('MS').sum()[:-1]
fig, ax = vc.subplots(figsize = (9, 4.5), palette = 'lumen')
fig.suptitle('Six years of glycowork', 'Commits per month')
ax.fill_between(month.index, month.values, color = 'a1')
ax.plot(month.index, month.values, color = 'a1')
ax.set_ylim(0, None)
ax.set_ylabel('Commits')
```
