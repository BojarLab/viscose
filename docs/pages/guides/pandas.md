title: Straight from pandas
group: Start here
order: 4
lead: One line, and every `df.plot` draws in viscose.
---
```python figure
import pandas as pd
import viscose as vc

pd.options.plotting.backend = 'viscose'
milk = pd.read_csv('https://bojarlab.github.io/viscose/data/milk.csv')
days = milk.pivot_table(index = 'day', columns = 'name',
                        values = 'share')[["2'-FL", 'LNT', 'LNFP II', "3'-SL"]]
ax = days.plot(figsize = (8, 5), palette = 'lumen', title = 'Milk from day to day',
               ylabel = 'Share (%)', xlabel = 'Day')
fig = ax.figure
```

Lines, areas, bars, histograms, boxes, densities, and scatters take pandas' own arguments, and `palette` beside them. The table brings its meaning: the index and the columns name the axes, the series, and every point, which then say who they are under the mouse.

```python
df.plot.bar(stacked = True, palette = 'poster')
df.plot.scatter(x = 'tumor', y = 'control', c = 'group')
df.hist()
df.boxplot(column = 'share', by = 'tissue')
```

A plot answers with viscose's axes. `ax.figure.save('plot.pdf')` writes any format, `ax.figure.to_code()` the script, and in Jupyter the figure shows at the cell's end.

`pd.options.plotting.backend = 'matplotlib'` goes back.
