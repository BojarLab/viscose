<h1 align="center">viscose</h1>

<p align="center"><strong>Scientific plots that are pieces of art.</strong><br>
Pick a palette. It brings its own colors, type, axes, and special effects.</p>

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/hero.png" alt="Ridgeline plots in Lumen, Couture, Poster, and Aura, above an embedding, a clustermap, a volcano plot, and a line and bar figure" width="100%"></p>

```bash
pip install viscose   # numpy and glycorender are all it needs, clustermaps included
```

**[Documentation](https://bojarlab.github.io/viscose/)**: [every chart with its code](https://bojarlab.github.io/viscose/charts/index.html),
[guides](https://bojarlab.github.io/viscose/guides/start.html), the
[API](https://bojarlab.github.io/viscose/api/axes.html), and a [playground](https://bojarlab.github.io/viscose/playground.html) in your browser.

## One word changes everything

```python
import viscose as vc

fig, ax = vc.subplots(palette = 'aura')
fig.suptitle('Differential abundance', 'Tumor vs. healthy tissue, 412 glycans')
ax.scatter(x, y, hue = direction)
ax.axhline(2)
ax.set_xlabel('log_{2} fold change')
ax.set_ylabel('-log_{10} adjusted p')
fig.save('volcano.pdf')
```

Same data, same code, and only `palette` changes. Spheres become rings, gradients become solid shapes, hairline axes become
heavy rounded ones, and titles go from light and wide to bold and tight. No styling code, no `rcParams`, and no theme files.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/one_word.png" alt="The same volcano plot in Lumen, Couture, Poster, Aura, Relief, and Ember" width="100%"></p>

## Six palettes, six personalities

Each palette has two hues in four shades, and effects to match. Few colors, in shades of those few colors, on white: figures
that look composed in a paper and striking on a slide.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/palettes.png" alt="A sample scene and eight shades for each palette" width="100%"></p>

### `lumen`: peacock and marigold

Gradients run through the marks, points are glossy spheres, lines glow, and everything rests on soft shadows.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/lumen.png" alt="An embedding, a line and bar figure, and a ridgeline plot in Lumen" width="100%"></p>

### `couture`: plum and gold

Hairline axes held away from the data, slender needle bars, large light titles, and spaced capitals.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/couture.png" alt="A mass spectrum, stacked bars, and a volcano plot in Couture" width="100%"></p>

### `poster`: forest and vermilion

Heavy rounded axes, big bold type, and thick solid marks cut apart by crisp white gaps.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/poster.png" alt="A volcano plot, stacked bars, and a ridgeline plot in Poster" width="100%"></p>

### `aura`: burgundy and teal

Marks float on soft shadows in their own color, above rounded heatmap cells, with no axis lines at all.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/aura.png" alt="A clustermap, a line and bar figure, and an embedding in Aura" width="100%"></p>

### `relief`: slate and sunflower

Every mark is cut out and lifted off the page: points, bars, lines, ridges, and heatmap cells each stand on a slab of
their own darker shade.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/relief.png" alt="A clustermap, stacked bars, and a volcano plot in Relief" width="100%"></p>

### `ember`: fire and ice

Marks heat from yellow through orange to crimson the higher they reach, bars end in soft corners, lines glow, and large
light titles stand over small capitals.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/ember.png" alt="A ridgeline plot, a line and bar figure, and a mass spectrum in Ember" width="100%"></p>

## Out of the box

The same data and the same labels, with no styling on either side: matplotlib and seaborn on the left, viscose on the right.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/versus.png" alt="A volcano plot from matplotlib and seaborn defaults beside the same plot from viscose in Aura" width="100%"></p>

## Bring the figures you have

One line turns a finished matplotlib figure into a viscose one. It takes whatever draws with matplotlib: your own scripts,
seaborn, pandas, or a package that hands you its axes.

```python
ax = sns.boxplot(df, x = 'trait', y = 'share', hue = 'tissue')
fig = vc.from_matplotlib(ax, 'couture')
fig.save('traits.pptx')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/matplotlib.png" alt="A page of lines, points, box plots, and a heatmap from matplotlib and seaborn beside the same page from vc.from_matplotlib in Couture" width="100%"></p>

Lines, points, bars, histograms, error bars, bands, box and violin plots, heatmaps, clustermaps, contours, images, text, arrows,
brackets, legends, and color bars come over as viscose's own, on any grid of panels, with their scales, limits, ticks, and dates.
Each color becomes one shade of the palette throughout the page, so a group stays the same group in every panel, a color map
becomes a ramp from light to dark, and a diverging one runs from one hue to the other. `colors = {'tab:red': 'b1'}` chooses
a shade yourself, and `colors = 'keep'` keeps the originals.

From there it is a figure like any other: it changes palette, opens in the editor, goes to PowerPoint with text you can
edit, hands you its source data, and `fig.to_code()` writes the viscose script that draws it. A warning names anything that
stayed behind, and the matplotlib figure is left as it was.

## Glycans in your plots

viscose shares its renderer with [glycowork](https://github.com/BojarLab/glycowork)'s GlycoDraw, so glycans are glyphs: real
SNFG drawings that stand wherever a label does, laid out by the same engine as the rest of the figure and as sharp in PNG, PDF,
and SVG. Tick labels, annotations, legend entries, and clustermap rows all take them. Each drawing's reducing end sits on its
tick or beside its point. Tick drawings scale together to fit between their neighbors, crowded rows stagger into two
columns, and the page grows before any label is left out. Annotations with `spread = True` find open room around their
points, clear of the data and of each other, at the largest size that room allows, with a hairline where they stand apart.
On a dark page they become die-cut stickers, and a glycan at heatmap size, linkages included, adds a quarter of a
kilobyte to a PDF.

```python
ax.barh(glycans, abundance)
ax.tick_params('y', glyphs = 'glycan')
ax.annotate('Neu5Ac(a2-6)Gal(b1-4)GlcNAc', (x, y), glyph = 'glycan', spread = True)
ax.legend('right', glyphs = 'glycan')
vc.clustermap(table, glyphs = 'glycan')
```

Labels that name no glycan, such as a sample, stay text. Any drawing can be a glyph: `vc.register_glyphs(name, maker)` takes
a function that returns SVG for a label, for chemical structures, protein domains, or icons of your own.

Glycans also set inline, as SNFG symbols within any text, such as a title, an axis name, or a tick label:
`r'Sialylated $\snfg{Neu5Ac(a2-3)Gal(b1-4)Glc}$'` in IUPAC-condensed, or the characters of the bundled Pyranova SNFG font.
Symbols keep SNFG's colors, bonds and outlines take the text's, and alt text and hover text read the sequence.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/glycans.png" alt="A volcano plot with SNFG glycan drawings beside its points, and a bar chart of colorectal N-glycans with their drawings as tick labels" width="100%"></p>

## Everything you reach for

`hue`, `style`, and `size` take one value per point, as in seaborn, `hue_order` sets the order of the groups, and
`color` takes a color per point. Each color's points are named right where they
lie, and shapes and sizes get a legend.

```python
ax.scatter(x, y, hue = stage, style = source, size = abundance,
           hue_label = 'Stage', style_label = 'Source', size_label = 'Abundance')
ax.text(0.02, 0.98, 'F = 4.2\np = 0.003', axes_fraction = True, va = 'top')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/hue_style_size.png" alt="A scatter plot with color, shape, and size mapped to data, each stage named beside its points, and a legend of shapes and sizes" width="80%"></p>

### Labels where the data are

Legends make the reader look away and match colors. viscose names each series beside it instead, in its own color: at
the end of a line, moving labels apart exactly as little as it takes, with a hairline to each one that moved; on the
free spot nearest a group of points, clear of the other groups; at the right of stacked bars; over a histogram's peak;
and along reference lines. The plot makes room for the labels, the axis limits stay with the data, and every label
stands out from the page as far as text has to, even for the palest line. Groups of points that mingle have no place of their own,
so they keep a legend, as does anything else without one, such as plain bars. `ax.legend('right')` or any other place
puts everything into one legend.

```python
for name, curve in curves.items():
    ax.plot(t, curve, label = name)
ax.axhline(0.5, label = 'Half-maximal')
ax.legend()
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/labels.png" alt="Four response curves named at their ends, four tissues named beside their clusters, and stacked bars of glycan classes named at their right, in Lumen" width="100%"></p>

Or let the title be the legend. With `ax.legend('title')`, each series that the title names takes its color there, so
"High dose outlasts low dose" says what the figure shows and which line is which. `c` colors a line along its way, by
time, voltage, or any other value, with a color bar to read it by.

```python
fig.suptitle("LNT takes over as 3'-SL fades", 'Milk of six mothers over its first weeks')
a.lineplot(df, x = 'day', y = 'share', hue = 'sugar')
a.legend('title')
b.plot(means, x = 'LNT', y = "2'-FL", c = 'day', marker = True)
b.colorbar('Day of lactation')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/told.png" alt="Milk of six mothers in Ember, titled LNT takes over as 3'-SL fades, with both names in the colors of their lines, whose bands step through the 50, 80, and 95% confidence intervals, beside the path of the milk through two sugars as one line colored by the day" width="100%"></p>

Group comparisons show every sample. `boxplot` spreads each value as a point over a paler box, `violinplot` draws each group's density with its quartiles inside, or its points spread as wide as the density, and `stripplot` gives the points alone. `bracket` marks a difference between two groups with a p-value or stars, above the data between them; several stack by themselves, narrower ones lower, and the axis grows to hold them. `sharex` and `sharey` put panels on one scale, with tick labels on the outer ones and the plot areas lined up.

```python
fig, (a, b) = vc.subplots(1, 2, palette = 'lumen', sharey = True)
a.boxplot({'Healthy': healthy, 'Adenoma': adenoma, 'Carcinoma': carcinoma, 'Metastasis': metastasis})
a.bracket('Healthy', 'Adenoma', 0.003)
a.bracket('Healthy', 'Carcinoma', '***')
b.violinplot(core_fucose)
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/groups.png" alt="Box plots with every sample as a point and significance brackets beside violin plots, on one shared scale, in Lumen" width="80%"></p>

Groups within groups come straight from a tidy table, as seaborn takes them: name the columns, and `hue` sets each category's boxes, violins, or strips side by side under one legend. Long names read across the page, where the plot turns by itself when x holds the numbers, or with `orient = 'h'`. `swarm = True` packs the points side by side so that none overlap, which suits 20 to 100 samples a group, and `names` tells slate's console which sample sits under the mouse. `bracket(('Core fucose', 'Healthy'), ('Core fucose', 'Tumor'), 0.01)` compares two groups of a hue, `density_norm = 'width'` keeps every violin readable beside a narrow one, and panels with `sharex` or `sharey` share their categories, so each group holds one place in all of them, whatever order each panel lists it in.

```python
fig, ax = vc.subplots(palette = 'couture')
ax.boxplot(df, x = 'abundance', y = 'motif', hue = 'tissue', swarm = True, names = 'sample')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/subgroups.png" alt="Horizontal box plots of five glycan motifs, healthy and tumor side by side, with every sample as a swarm of points, in Couture" width="80%"></p>

Bars, points, and lines take the replicates themselves and work out the rest. `barplot` draws a bar at each mean with every value as a point over it and the 95% confidence interval around it, or the standard deviation, the standard error, or, with `estimator = 'median'`, the median with its quartiles. `paired = True` joins each sample's points, in box plots too, `number = True` writes each mean on top of everything its group draws, and brackets clear those numbers. `pointplot` does the same without bars, for scales that have no zero, and `lineplot` runs a line through the means at each x, with a band that steps through the 50, 80, and 95% confidence intervals, deepest where the mean most likely lies. Data comes as for `boxplot`, and `lineplot` also takes a table with a row per x and a column per replicate.

```python
ax.barplot(df, x = 'trait', y = 'share', hue = 'tissue', names = 'patient', paired = True, number = '{:.0f}')
ax.bracket(('Core 2', 'Healthy'), ('Core 2', 'Tumor'), 8.9e-5)
ax.lineplot(df, x = 'day', y = 'share', hue = 'glycan', errorbar = 'sem')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/estimates.png" alt="Bars of four O-glycan traits in healthy tissue and tumors of twelve patients, each patient's two points joined and each mean written on top, beside three glycans over seven days of macrophage differentiation, each a line through three donors with its band, in Lumen" width="100%"></p>

`vc.facet` splits a table into small multiples: one panel per level of a column, in one set of colors, on shared scales, under one legend. It takes any plot method by name, or a function of your own. Titles are all of one size, and with `glyphs = 'glycan'` each is the drawing of its glycan.

```python
vc.facet(df, 'lineplot', col = 'glycan', wrap = 4, x = 'day', y = 'amount', errorbar = 'sem', sharey = False, glyphs = 'glycan')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/panels.png" alt="Eight milk oligosaccharides over six weeks of lactation, a panel each, titled by their SNFG drawings, with every mother as a point and the mean as a line with its band, in Aura" width="100%"></p>

Every one of these takes a table by its columns or plain arrays, from pandas or a dict. `regplot` fits a line, or a polynomial with `degree`, and draws its exact confidence band in the same steps, `kdeplot` draws densities along one axis or in the plane, and `ecdfplot` shows every value without a bin or a bandwidth. `vc.jointplot` sets the distribution of each variable along its side. `ax.set_polar(360)` bends x around a circle for what repeats, such as angles, hours, or months, and points, lines, bars, histograms, and densities all follow. Around names instead of numbers, lines and areas run straight from one to the next, which makes a radar chart.

```python
vc.jointplot(angles, x = 'φ (°)', y = 'ψ (°)', hue = 'linkage', kind = 'kde')
ax.set_polar(360)
ax.scatter(angles, x = 'ψ (°)', y = 'flexibility', hue = 'linkage')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/torsions.png" alt="The torsion angles of two galactose linkages as densities with the distribution of each angle along its side, and those of three other linkages around a circle by how flexible the sugar is, in Ember" width="100%"></p>

### Sets, networks, and proteins

`ax.venn` draws two or three sets with areas in proportion to their members, and `vc.upset` any number of them, each combination a column with its bar. Hand over a dict of sets, or a table with a yes or no per set. `highlight = 'Human and Mouse'` puts one overlap in focus.

```python
ax.venn({'Human': human, 'Mouse': mouse, 'Cow': cow})
vc.upset(sets, top = 14)
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/overlaps.png" alt="A Venn diagram of the glycans known from human, mouse, and cow, with areas in proportion, beside an UpSet plot of six species, in Poster" width="100%"></p>

`vc.network` lays out a networkx graph, a list of edges, or a table of them. A directed one, such as a biosynthesis, runs layer by layer, with edges that go around the nodes and name their reactions. Others settle by how far apart their nodes are. Size and color map to data on nodes and edges alike, and glycans come as drawings, on a page that grows until each can be read.

```python
vc.network(net, glyphs = 'glycan', size = abundance, hue = origin, edge_labels = 'diffs')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/pathway.png" alt="The biosynthesis of eleven milk oligosaccharides from lactose, each an SNFG drawing under a dot sized by its abundance, with each step named on its arrow, in Relief" width="70%"></p>

`ax.protein` draws a sequence, or just its length, as a track with its domains, its sites, and what sits on them: glycans as drawings, or any label. `motifs` finds the sequons by a pattern, and `size` and `hue` map to data. Several proteins stand in rows, and with `sharex` a track lies under a plot of the same residues.

```python
ax.protein(sequence, [(8, 26, 'Helix A'), (55, 83, 'Helix B')], {24: glycan, 38: other}, glyphs = 'glycan', motifs = {'Sequon': 'N[^P][ST]'})
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/track.png" alt="Erythropoietin as a track with its four helices, its sequons marked, and the SNFG drawings of three N-glycans and an O-glycan standing on their residues, in Couture" width="100%"></p>

`ax.inset(xlim)` enlarges a part of a plot in place. It redraws the same marks at those limits, whatever you add later, goes where the plot is emptiest, and a tint leads there from the part it shows. Without limits it is an axes of its own.

Clustermaps come with both dendrograms and a color bar. Hand over a DataFrame and it brings its own labels. viscose clusters by itself, with scipy's seven linkage methods, its common metrics, or a function of your own, and orders the leaves so that neighbors are as alike as the tree allows. That order is the exact optimum, which scipy's `optimal_leaf_ordering` reached in 158 of 300 small trees checked by brute force, and it comes faster: 0.6 s against scipy's 2.8 s for 1,000 rows, and 3.2 s against 20 s for 2,000. `vc.linkage` gives the same trees in scipy's format.

```python
fig, heat = vc.clustermap(df, palette = 'aura', title = 'Glycan abundance by tissue', colorbar_label = 'z-score')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/clustermap.png" alt="A clustermap of glycan abundance across tissues in Aura" width="80%"></p>

### Straight from pandas

viscose is a plotting backend for pandas. One line, and every `df.plot`, `df.hist`, and `df.boxplot` in your code draws
in viscose, with its palettes, direct labels, and everything below:

```python
pd.options.plotting.backend = 'viscose'
df.plot(title = 'Commits per week')         # a line per column, each named at its end
df.plot.bar(stacked = True, palette = 'poster')
df.plot.scatter(x = 'tumor', y = 'control', c = 'group')
```

Lines, areas, bars, histograms, boxes, densities, and scatters take pandas' own arguments. The table brings its
meaning: the index name and columns name the axes and series, and the index names every point and bar, so they say
who they are under the mouse and `highlight` finds them. A plot answers with viscose's axes, so `ax.figure.save` writes
any format, `ax.figure.to_code()` the script, and in Jupyter the figure shows at the cell's end.

Dates are at home on any axis: datetime64, pandas timestamps with or without a time zone, and Python dates. Ticks fall
on the calendar's own steps (years, quarters, months, the 1st and 15th, days, hours from midnight), each labeled by
its finest unit, with the year or the day below where it changes, so an axis reads `Jul 2023 · Oct · Jan 2024`. Limits,
lines, spans, and annotations take dates too, and every file brings them back.

## Every point, every reader, every press

Where points pile up past telling them apart, viscose maps their density instead: smooth terraces in their color's own
shades, from the palest at the edge to the strongest at the core, and every point kept where the data are sparse. Each
palette stacks them in its own manner: cut paper in Poster, sheets over soft shadows in Aura, lit rims in Lumen, slabs
in Relief, ink in Couture, and glowing embers in Ember. The outer bands are translucent veils over a fine grain of the
points they hold, so the points dissolve into the field instead of stopping at a wall. 100,000 points read as a map of
where the data lie, outliers stay in view, and the bands are true vector shapes, crisp at any zoom: 100,000 points take
about 100 kB of PDF, and a real LC-MS map of 985,000 peaks draws as PNG in 0.8 s where every point takes 16 s.
`density = False` keeps every point.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/crowd.png" alt="100,000 points in Poster as a solid blob of points beside the same points as bands of density in Poster's greens, whose translucent outer bands let the sparse points around them dissolve into the field" width="100%"></p>

Type is set as a typesetter would. Numbers on axes and color bars take tabular figures and line up on their decimal
points, and every other line of text lines up by its ink rather than its letters' boxes, so a title stands flush with
its axis by eye. At layout, every text and mark is checked against the page with APCA, the contrast measure of WCAG 3,
and the colors that tell groups apart are checked as readers with protanopia, deuteranopia, and tritanopia see them. A
shade that falls short takes the nearest shade of its own hue that passes, and `fig.adjusted` lists each change.

Labels take math between dollar signs, as ported matplotlib code writes it: Greek, sub- and superscripts, fractions,
roots, accents, upright function names and units, and TeX's spacing around relations and operators, with variables in
italic in the italic face of the palette's own font, in every format, PowerPoint included, where italic stays italic and text stays
editable. `\$` is a dollar sign.

```python
ax.set(xlabel = r'$\log_2$ FC', ylabel = r'$-\log_{10}$ adjusted $p$', title = r'$\Delta G$ ($\mathrm{kJ\,mol^{-1}}$)')
ax.plot(s, v, label = r'$v = \frac{V_{max}[S]}{K_m + [S]}$')
```

Every figure describes itself for readers who cannot see it, as publishers now ask. `fig.alt_text` says what each panel
shows, from what it draws: the kinds of marks and how many, each axis's name and range or categories, a heatmap's rows
and columns, the series, reference lines, labels, and highlights. Every file carries it: a PDF is a tagged PDF whose
figure has it as its alt text, an SVG names itself with it for screen readers, a PNG and a TIFF hold it as their
description, and a slide gives it to the figure, whose shapes are marked decorative, so PowerPoint's accessibility check
passes. `fig.alt_text = '...'` puts words of your own in its place.

```text
Colorectal O-glycome, 12 tumor and 12 control tissues. A scatter plot of 24 points. x: PC1 (34%), from -8 to 8.
y: PC2 (11%), from -10 to 4. Series: Control and Tumor. A heatmap of 12 rows by 24 columns. ...
```

For print, `fig.save('figure.pdf', press = True)` writes a PDF/X-4 in CMYK for web offset on coated paper (CGATS TR 001,
SWOP), with its ICC profile as the output intent, and `press = 'FOGRA39.icc'` takes a printer's or a journal's own
profile. Colors the press cannot reach keep their lightness and hue and give up only the chroma they must, so Aura's
hues print as Aura's hues. `fig.save('proof.png', press = True)` shows on screen how the page prints, and
`vc.Press().gamut('aura')` gives each shade's CIEDE2000 from screen to press.

```python
ax.scatter(umap[:, 0], umap[:, 1])
fig.save('figure.pdf', press = True)
fig.save('proof.png', press = True)
```

| | |
|---|---|
| **Plots** | `plot`, `step`, `scatter`, `bar`, `barh`, `stacked_bar`, `hist`, `fill_between`, `errorbar`, `boxplot`, `violinplot`, `stripplot`, `barplot`, `pointplot`, `lineplot`, `regplot`, `kdeplot`, `ecdfplot`, `venn`, `network`, `protein`, `contour`, `stem`, `hlines`, `vlines`, `arrow`, `rectangle`, `fill`, `heatmap`, `ridgeline`, `dendrogram`, `schematic`, `axhline`, `axvline`, `axline`, `axhspan`, `axvspan`, `image`, and `picture`; `boxplot(stats = ...)` and `violinplot(shapes = ...)` draw boxes and outlines worked out elsewhere |
| **Figures** | `vc.clustermap`, `vc.facet`, `vc.jointplot`, `vc.upset`, `vc.network`, `vc.schematic`, and `vc.picture` make a figure in one call, and `vc.from_matplotlib` makes one of a finished matplotlib or seaborn figure |
| **Pictures** | `picture` shows a TIFF, PNG, JPEG, SVG, or array with its pixels as they are, with `crop`, `levels`, `pixel_size`, and a stack's `page`; `scale_bar`, `lanes`, `ladder`, and `bands` label it, and `annotate`, `arrow`, `rectangle`, and `inset` name places on it by its pixels |
| **Tables** | Every plot of values takes a DataFrame or a dict of columns, first or as `data`, with its columns by name: `x`, `y`, `hue`, `size`, `names`, and the rest; a file keeps only the columns its figure uses |
| **Markers** | `o`, `s`, `D`, `^`, `v`, `>`, `<`, `X`, `P`, `*`, `h`, and `p`, all with the palette's effects |
| **Annotation** | `text`, `annotate`, `bracket`, `legend`, and `colorbar`, with `_{sub}` and `^{super}` in any text; `legend()` names every line, group of points, stacked bar, histogram, and reference line where it is, and `legend('right', entries = {'Tissue': 'heading', 'Healthy': None, 'Tumor': None})` lists them under headings; `annotate(spread = True)` does the same for any text, moving labels apart exactly as little as it takes, with a hairline to each one that moved; `scatter(annotate = names)` names chosen points, such as a volcano's top hits, each right beside its point and clear of every other mark; `width` breaks a text into lines; `number` writes values on bars, or texts of your own, and `vc.stars` turns p-values into stars, which `heatmap(annot = ...)` and `vc.clustermap(annot = ...)` write into their cells; `arrow(both = True)` measures a distance; `annotate(y_fraction = True)` holds a label or a drawing in a band of the axes through every zoom, such as a fragment over its peak |
| **Pages** | `vc.Figure(183, 120, unit = 'mm')` is a journal page, `fig.add_axes((x, y, w, h), unit = 'mm')` places a panel from its top left, and `fig.letter(x, y, 'a', 'Heading')` and `fig.text` write panel letters and any other text on the page; on a grid, `fig.panel(axes[0], 'Heading', 'Subtitle')` letters and heads a panel, and `fig.legend('above', of = axes[0])` gives it, or the whole page, one key; `vc.subplot_mosaic('abc;ddd')` lets axes span cells of a grid, `vc.compose` makes finished figures or their files the lettered panels of one page, `fig.for_medium('nature-1')` lays a figure out for a journal's column, a slide, a poster, or a phone, and `fig.add_subplot(2, 1, 1)` lays out a grid cell on any figure, or several as one with `fig.add_subplot(2, 3, (1, 2))`, such as one held to a window, where titles, labels, legends, and notes wrap to fit, with `sharex = ax` for panels on one axis, lined up |
| **Axes** | `set_xscale` takes `linear`, `log`, `sqrt`, `asinh` for values on both sides of zero that span powers of ten, or any pair of functions; `set_polar` bends x around a circle; `set_aspect('equal')` makes a unit as long on both axes, as in an ROC curve or a map; `set_ylim(0, None)` fixes one end and leaves the other to the data and to any brackets; a category or a date stands for its place wherever a position goes, such as `ax.annotate('peak', ('Colon', 4))`; `fmt` on `set_xticks` and `set_yticks` writes the ticks, as `'{:.0%}'` or a function; `tick_params` sets each axis's tick length, pad, label size, and labels, puts x labels on top, or keeps labels exactly as set; `emphasis` sets chosen tick labels bold in a color; `set_spines` shows or hides each axis line |
| **Layout** | Numbers and dates that crowd an axis take a coarser step and names turn, thin, or wrap, labels move to the side with room, legends wrap, long names shrink, and the page grows for anything that needs it; `vc.subplots(sharex = True, sharey = 'row')` shares limits, scales, and ticks across all panels, rows, or columns, as in matplotlib |
| **Output** | `fig.save` writes PNG, PDF, SVG, EPS, TIFF, or PowerPoint from the same geometry, EPS with its text as text and TIFF in LZW for every journal's upload, with marks, gradients, and text as real vectors in PDF and SVG, native shapes and editable text in PowerPoint, and with `press` a CMYK PDF/X-4 for print or a soft proof; `interactive = True` gives an SVG hover text and highlighting linked across panels; `vc.deck` makes a talk whose slides Morph into each other; `scatter(rasterized = True)` makes tens of thousands of points one image there, as 100,000 points take 1.7 MB of SVG in place of 17.6 MB, with axes and text still vector; `fig.to_rgba` gives the pixels and `fig.display_list` the drawing operations, for showing a figure in a window; `viscose.qt`, with `pip install "viscose[qt]"`, is that window: PySide6 widgets that paint a figure about ten times as fast as the rasterizer, with pan, zoom, and mouse targets, a right-click Save and Edit in every format, a figure editor that any app can open on its plots, and a figure builder that makes an app's plots the panels of one figure |
| **Positions** | `fig.layout` settles the page, and `ax.page` and `ax.data` turn data positions into page points and back, and `ax.boxes()` gives the page boxes of everything drawn, for placing things yourself clear of it or answering a mouse, and `ax.hidden(artist)` which points a density field holds |
| **Display** | `fig.show()` works inline in Jupyter and slate, and in the system's image viewer from a terminal, with CI and coding agents kept silent |
| **SVG hooks** | `gid` on `arrow` and `scatter` names elements for hover text and scripting |
| **Names** | `names` on `scatter`, `boxplot`, `stripplot`, `violinplot`, `barplot`, `pointplot`, and `lineplot` labels each point, on `stem` and `vlines` each peak (None for one without a name), and on `heatmap` each row and column, which draws nothing but lets slate show what is under the mouse, `highlight` find them, and an interactive SVG light up the same sample in every panel; `name` on `annotate` and `plot` ties a label or its leader line to the mark it belongs to, so that they light up together |
| **Palettes** | `fig.in_palette('aura')` gives the same figure in another palette, exactly as if it had been drawn in that one, shades taken from `fig.pal` included |
| **Source** | Every PDF, SVG, PNG, EPS, TIFF, and PowerPoint file `fig.save` writes carries the figure's own calls and data, a few kB of JSON, and `vc.open('fig3.pdf')` brings the figure back from that file alone: `vc.open('fig3.pdf', 'couture')` in another palette, `vc.open('fig3.pdf', 'aura-dark')` dark, `vc.open('fig3.pdf', size = (89, 70), unit = 'mm')` at a journal's column width, exactly as if drawn that way, and the numbers are there for anyone to read, as the PDF's attachment `figure-source.json`; each slide of a deck carries its own figure, which `vc.open('talk.pptx', slide = 2)` brings back, and `fig.to_code()` turns it into a script; `source = False` leaves it out |
| **For the journal** | `fig.source_data('data.xlsx')` writes the numbers behind every panel and returns them as `{sheet: {table: {column: values}}}`, which `pandas.DataFrame` takes table by table, `vc.source_data` does so for a whole paper, and `fig.legend_text()` drafts what the legend has to define, from `test`, `n`, `errorbar`, and the cutoffs in `stars` where the figure does not hold them |
| **State** | None hidden: a figure is an object, with no current figure and nothing to close |

## Panels for the paper

`vc.compose` makes one figure of finished ones, such as those glycowork's plotting functions return or save. Each
panel is drawn anew from the calls that made it, so it keeps everything it was given, glyphs, highlights, and a
clustermap's trees included, in one palette and on one page laid out as a whole: every plot's labels take exactly
their room, a figure's own grid, a clustermap's too, fits into its cell, plots line up across panels at their left
edges, tops, and bottoms, and a legend that several panels repeat shows once. Every PDF, SVG, PNG, EPS, TIFF, and slide
that viscose saves carries its source, so the files themselves compose. Panels take their letters, a, b, c, in reading
order, with each figure's title as its heading, and a composed figure can be a panel of another.

```python
get_volcano(results, filepath = 'volcano.pdf')
get_heatmap(table, motifs = True, filepath = 'motifs.pdf')
get_pca(table, transform = 'CLR', filepath = 'pca.pdf')
fig = vc.compose([['volcano.pdf', 'motifs.pdf'], ['pca.pdf', 'motifs.pdf']], figsize = (183, 247), unit = 'mm')
fig.save('figure2.pdf')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/composed.png" alt="glycowork's volcano plot, clustered heatmap of glycan motifs, and PCA of colorectal O-glycomes, each saved by glycowork, composed into one two-column journal figure with panels a, b, and c" width="70%"></p>

### Headings, one key, and names clear of the marks

A page drawn in one go gets what a composed one has. `fig.panel` makes any plots of the grid one panel, with its letter,
its heading, and a subtitle that breaks where the panel ends, and `fig.legend` names every series once, for the page or
for a panel:

```python
fig, axes = vc.subplots(2, 3, palette = 'poster')
...
fig.panel(axes[0], 'Influenza strips sialic acid and raises mannose', 'Lectins on A549 lung cells')
fig.panel(axes[1], 'All 104 lectins and antibodies')
fig.legend('above', of = axes[0], entries = ['Uninfected', 'Influenza'])
axes[1, 0].scatter(change, p, names = lectins, annotate = top)
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/headed.png" alt="A figure of three lettered panels on lectins bound to lung cells with influenza: three plots of sialic acid, mannose, and LacNAc under one heading and one key, a volcano plot, and the changes with an inhibitor against those without, where each of the largest changes is named right beside its point, clear of the other points and of the diagonal, in Poster" width="85%"></p>

* **One key, where you want it**: above, below, or right of the plots it stands for, or at any place on the page, such as
  `fig.legend((120, 8))` in millimeters. `entries` picks and orders the series or names what you colored by hand, as in
  `{'Exact': 'b3', 'Missed': ('muted', 'o')}`, `columns` and `width` set its rows, and `emphasis` the names in bold.
* **Names sit right beside their points**, on the first side with room, off every other point, line, and name, and
  nearer their own point than any other. Where a crowd leaves no such place, a name steps out with a hairline.
* **Text keeps to a width.** `ax.text`, `ax.annotate`, and `fig.text` take `width` and break into lines of about one
  length, anew for every palette and medium.
* **Brackets clear what is written** over their groups, such as the means on the bars.
* Headings and keys go wherever the figure goes: into the file, the editor, another palette, a journal's width, new data,
  and the drafted legend.

### The workflow in Figure 1a

`vc.schematic` draws a workflow from its steps and finds the places, sizes, and arrows itself. A list among the steps
branches, a dict gives a group its own ground, and a step can hold glycans, an icon, or a plot of your data:

```python
fig, ax = vc.schematic(
    [['Tumor', 'Healthy'], {'Wet lab': ['Lysis', 'Beta-elimination', 'PGC-LC-MS/MS']},
     {'CandyCrunch and glycowork': ['Structures', 'Abundances', 'Changes']}], figsize = (183, 92), unit = 'mm',
    links = [('CandyCrunch and glycowork', 'Wet lab', 'Next cohort')], notes = {'Tumor': '12 patients'},
    glyphs = {'Structures': top_glycans}, plots = ['Abundances', 'Changes'],
    colors = {'CandyCrunch and glycowork': 'b1'})
ax.inset(at = 'Abundances').bar(range(1, 9), shares, color = 'b1')
ax.inset(at = 'Changes').scatter(fold_change, log_p, color = shades)
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/workflow.png" alt="A workflow for colorectal O-glycomics: tumor and healthy tissue of 12 patients lead into a group of three laboratory steps and on into a group of three analysis steps, which hold the SNFG drawings of three O-glycans, a bar chart of abundances, and a volcano plot, with a dashed arrow back to the laboratory for the next cohort, in Lumen" width="100%"></p>

* **It fits the page you have.** A workflow runs across a wide page and down a narrow column, breaks into rows, and grows
  as tall as its type needs, at any journal's smallest size. Leave the height out, as in `figsize = (183, None)`, and it
  takes the height that suits it. `direction` decides where you want to.
* **Arrows find their way** around every step. `links` adds the ones out of order and labels any of them, as in
  `{('Lysate', 'Digest'): 'overnight'}`, and an arrow that leads back is dashed.
* **Glycans keep their linkages**, in SNFG from their IUPAC names, and any SVG works as an icon.
* **Plots are real plots**, in smaller type, with everything an axes takes.
* **One step in focus**: `highlight = 'Changes'` fades the others, plots included, and a list of them makes a build-up
  for a talk.
* It is a figure like every other: a panel for `vc.compose`, native shapes on a slide, code, all six palettes, light and
  dark, and the editor, where a click renames or recolors a step and its arrows and plots come along.

### Blots, micrographs, and schematics

`vc.compose` takes the files viscose did not draw too: a TIFF from the microscope or the imager, a PNG, a JPEG, or an
SVG from any program stands beside the plots as a lettered panel. `vc.picture` adds what a journal asks for:

```python
blot, ax = vc.picture('blot.tif', crop = (480, 400, 560, 320))
ax.lanes({'PNGase F': '-+-+-+', 'Cells': ['WT', 'WT', 'Rescue', 'Rescue', 'KO', 'KO']})
ax.ladder({100: 445, 75: 508, 50: 596}).bands({'Glycosylated': 496, 'Free': 590})
cells, ax = vc.picture('cells.tif')
ax.scale_bar(20).annotate('mitotic', (310, 260))
ax.inset(xlim = (300, 420), ylim = (300, 220)).scale_bar(5)
fig = vc.compose([[blot, cells], ['scheme.svg', plot]], medium = 'nature-2')
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/photographs.png" alt="A simulated western blot with its loading control, lanes, ladder, and named bands, a simulated fluorescence micrograph with a part of it enlarged and two scale bars, and a bar chart, composed into one figure with panels a, b, and c" width="100%"></p>

* **Pixels stay the original's.** A PDF, an SVG, or a slide holds every pixel of the crop as the file had it, in every
  palette and in dark mode, and a 16-bit camera's shades go through one even ramp from black to white. The crop, that
  ramp, and the original's name and checksum travel in the saved file, so `fig.pictures` answers a reviewer who asks.
* **Scale bars measure the sample.** What a pixel measures comes from ImageJ's or OME's TIFF, or from
  `pixel_size = 0.108`, and the bar keeps its length on the sample through every crop, inset, and column width.
* **Positions are the picture's own pixels**, as ImageJ shows them, so a label stays on its cell however you crop, and
  text takes the shade that reads there, light on a dark field and dark on a bright cell.
* **Schematics from other programs stay vectors**, with text in the palette's font, and turn into die-cut stickers on a dark page.
* `fig.check('nature-1')` names each picture with fewer pixels than the journal asks for, and the width they suffice for.
* TIFFs, PNGs, and SVGs need nothing installed, and Pillow, where you have it, reads JPEGs and every other format.

### Source data and the legend

The figure is finished, and the journal wants two more things: the numbers behind every panel, and a legend that says
what every box, whisker, and star means. The figure knows both:

```python
fig = vc.open('figure_2.pdf')
fig.source_data('source_data.xlsx', name = 'Fig. 2')
fig.legend_text('legend.docx', name = 'Fig. 2', test = "Two-sided Welch's t-test", n = 'mice')
```

The workbook has a sheet per panel, `Fig. 2a`, `Fig. 2b`, and so on, headed by what the panel shows and what its marks
mean. Below stand every value with its group and sample, what the plot makes of them (the quartiles, or the mean with
its interval), and who each bracket compares, in columns called as your table and your axes call them. The legend comes
as text and as a Word file, for a page laid out for Nature in Nature's own terms:

> **Fig. 2.** **a,** Sialylation by group. Box plots: center line, median; box, first and third quartiles; whiskers,
> farthest values within 1.5 times the interquartile range; points, every value; *n* = 12 mice per group. Two-sided
> Welch's t-test. **b,** Size by group. Bars: mean; error bars, s.e.m.; points, every value; *n* = 12 mice per group.
> P-values as in a.

* **Every chart has its numbers**: a fit gives its points and its line, a heatmap its matrix in the order drawn, a Venn
  diagram its members, a network its nodes and edges, and a blot the file, crop, and gray levels it shows.
* **Gene names stay gene names.** SEPT2 and MARCH1 arrive in Excel as text, and days as dates.
* **The whole paper in one file**: `vc.source_data({'Fig. 1': 'figure_1.pdf', 'Fig. 2': fig}, 'source_data.xlsx')` takes
  figures and saved files alike, and a path ending in `.zip` gives CSV files in place of a workbook.
* **Exact *n*, group by group**, each term defined once, in the panel where it first appears. What only you know, such as
  the test, comes in by name, for all panels or as `test = {'c': 'log-rank test'}`, and a warning lists what is missing.
* Bars and error bars that a script drew by hand are recognized from the points over them, as the mean or the median
  with its SD or SEM.

## Made for where it is seen

One figure serves a journal's column, a slide, a poster, and a phone. `fig.for_medium('nature-1')` lays the figure out
anew at the width where its tick labels, printed at Nature's 89 mm, take the column's 6 pt, and prints it at that
width in every format: everything keeps the palette's proportions, and every label fits as the layout decides. Type
stays within the journal's range, lines no thinner than it takes, and the page no taller. `save`, `vc.open`, and
`vc.compose` take a `medium` too, so a figure saved months ago comes back laid out for the journal that accepted it.
`fig.check()` is the preflight a journal's production runs: it names whatever falls short of the medium, and an empty
list means the figure meets it. Every file goes out in the format the journal takes: PDF, EPS with its text as text, or TIFF in LZW, in RGB or
in a press's CMYK.

```python
fig.save('figure2.pdf', medium = 'nature-2')
vc.compose([['volcano.pdf', 'motifs.pdf'], ['pca.pdf', 'motifs.pdf']], medium = 'cell-2').check()
vc.open('figure2.pdf', medium = 'slide').save('talk.png')
fig.save('figure.svg', responsive = 'phone')
```

`vc.media` holds Nature's, Nature Communications', Cell Press's, Science's, PLOS's, eLife's, ACS's, and Elsevier's
columns as their own artwork guides give them, beside `slide`, `poster`, and `phone`, and `vc.register_medium` adds a
house style. An SVG saved with `responsive` holds a layout per medium, and the width it is shown at picks the right one,
on a website, in docs, or on GitHub, so a figure reads on a phone as well as on a monitor.

## Focus in shades, figures that answer the mouse

`highlight` keeps what matters in full shade and lets everything else recede toward the page, each in its own hue, so
the emphasis comes from shade, never from a new color. It names samples, groups, categories, or a heatmap's rows and
columns; the focus draws over the context, which casts no shadow, and legends and labels follow.
`ax.highlight(['Day 4'])` does the same for every line on an axes.

```python
pca.scatter(pc1, pc2, hue = condition, names = samples, highlight = ['C3', 'T3'])
heat.heatmap(z, xticklabels = samples, yticklabels = glycans, highlight = ['C3', 'T3'])
bars.barh(glycans, change, highlight = largest)
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/focus.png" alt="Colorectal O-glycomes of 12 tumor and 12 control tissues in Aura: two samples in full shade across a PCA, a heatmap with glycan drawings as row labels, and box plots of sialylation, and the three largest changes in full shade among bars, with everything else receded toward the page in its own hue" width="100%"></p>

`fig.save('figure.svg', interactive = True)` writes an SVG that answers the mouse, with a few lines of script and no
library. Over a point, bar, box, cell, line, or tick label, a box in the palette's colors says what it is and gives its
values, and everything of the same name lights up in every panel while the rest of each fades: a sample's point in the
PCA, its column in the heatmap, and its point over the boxes; a glycan's row and its bar, from its drawing on either
axis; a group from its label. Interactive figures on one page light up together. Printed, as an `<img>`, or in an
editor, the file is the figure as drawn, pixel for pixel. [The figure above](https://github.com/BojarLab/viscose/raw/main/examples/readme/linked.svg),
in Poster, is one: save it and open it in a browser.

A drag selects: a box of points, cells, bars, or boxes, or with Shift held a lasso, which lights what it holds in every
panel and every linked figure, as a hover does, and tells the page their names. In Jupyter, `fig.widget()` hands the
selection back to Python (`pip install 'viscose[widget]'`), so a lasso around a volcano's hits gives their glycans
straight to motif enrichment. The wheel zooms the axes under the pointer, and Python draws each step anew, as fast as a
window does.

```python
w = fig.widget()
w.observe(lambda change: print(change['new']), 'selected')
```

## Talks that move

`fig.save('figure.pptx')` writes a slide of PowerPoint's own shapes. Bars, points, lines, and cells are shapes you can
click, text stays text in the palette's font, ready to edit in place, and Aura's soft shadows and Lumen's gradients are
PowerPoint's own effects: PowerPoint renders every gallery figure in all eight palettes, light and dark, within 1 to 5.5
levels of 255 of viscose's own pixels, on average. `vc.deck([fig1, fig2, fig3], 'talk.pptx')` puts figures on
consecutive slides with Morph between them. Every shape is named after what it draws, by its axes, its series, and its
own category, point name, or row and column, and Morph carries each shape to the shape of the same name on the next
slide: bars grow to their new heights, points travel to their new places, ticks slide along their axes, and a heatmap's
cells fly to where clustering puts them. Draw the next figure with the same calls on new data, and the talk animates
itself, with no video files.

The palette becomes the deck's theme. Its two hues are the theme's first two accents, and every shade, gradient, cell,
and shadow is its hue's accent at the shade's own lightness; its ink, muted text, page, and guides are the theme's text
and background colors, and its font the theme's. A deck's own theme, or PowerPoint's Design tab, recolors the figure in
the new hues while every shade keeps its lightness, so contrast and order hold, and glycan drawings keep SNFG's colors.

```python
figs = []
for day in (1, 4, 14):
    fig, ax = vc.subplots(figsize = (13.333, 7.5))
    ax.barh(glycans, shares.loc[day])
    ax.tick_params('y', glyphs = 'glycan')
    figs.append(fig)
vc.deck(figs, 'talk.pptx')
```

Below is [such a deck](https://github.com/BojarLab/viscose/raw/main/examples/readme/talk.pptx) as PowerPoint plays it:
human milk oligosaccharides on days 1, 4, and 14 of lactation, then the most abundant colorectal N-glycans in sample
order and clustered. Five widescreen slides take 0.3 s and 64 kB, their data included, so `vc.open('talk.pptx', slide = 4)`
brings the heatmap back.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/talk.webp" alt="PowerPoint playing a viscose deck: bars of milk oligosaccharides with glycan drawings as ticks grow and shrink from day to day of lactation, and the cells of a heatmap of colorectal N-glycans fly to their places in a clustermap" width="100%"></p>

One figure builds itself up, too. `fig.build('series')` reveals it a series at a time, each with its legend entry and
its label, `'calls'` a plot call at a time, and a list of highlights steps through them, ['Tumor', 'C3', None], always
on one page, so axes and ticks hold still while the data come in. `vc.deck(fig, 'talk.pptx', build = 'series')` makes
a slide of each step, and `fig.save('talk.svg', build = 'series')` an SVG that steps through them at a click or an
arrow key, as slides do, in any browser and with no PowerPoint.

`vc.animate` plays figures one after another, morphing each into the next the way Morph does, by the same shape
names: as an animated PNG, an MP4, or an animated SVG, which browsers play even as an `<img>`, on GitHub included.
The SVG moves the shapes themselves, so it stays sharp at any size and small: the build-up below, five milk
oligosaccharides over lactation with their glycans in the legend, is one 300 kB file.

Marks make an entrance, too. With `how = 'rise'`, bars grow from their baseline, lines draw themselves, points erupt
from the axis, density terraces stack up, and names come last; with `how = 'pour'`, points fall in from above.

```python
vc.animate([heatmap, clustermap], 'clustered.svg')
vc.animate(fig, 'volcano.mp4', how = 'rise')
vc.animate(fig.build('series'), 'build.svg', how = 'rise', hold = 1.2)
```

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/build.svg" alt="An animated SVG made by viscose: the five most abundant human milk oligosaccharides over days of lactation, each line drawing itself in turn and arriving with its glycan drawing in the legend" width="100%"></p>

## Light and quick

No compiled plotting stack, no backends, and no font cache. For vector output, viscose is often many times faster than
matplotlib and seaborn, and its files can be far smaller. At 300 dpi, in Poster:

| | matplotlib and seaborn | viscose |
|---|---|---|
| Dependencies | Nine extra packages, 42.5 MB | numpy and glycorender, with 1.5 MB of its own code |
| Clustermap, 300 x 100, PDF | 1.57 s, 587 kB | **0.02 s, 79 kB** |
| Clustermap, 300 x 100, SVG | 1.40 s, 5,943 kB | **0.02 s, 178 kB** |
| Clustermap, 26 x 16, PDF | 0.11 s, 22 kB | **0.02 s**, 26 kB |
| Three lines with a legend, PDF | 0.03 s, 12 kB | **under 0.01 s**, 13 kB |
| Scatter, 100,000 points, PDF | 1.64 s, 1,523 kB | **0.14 s, 105 kB** |
| Bars, PNG | 0.17 s, 43 kB | **0.12 s, 38 kB** |
| Clustermap, 300 x 100, PNG | 0.34 s, 306 kB | **0.32 s, 291 kB** |
| Clustermap, 26 x 16, PNG | 0.27 s, 86 kB | 0.27 s, 89 kB |
| Three lines with a legend, PNG | 0.26 s, 393 kB | 0.29 s, **370 kB** |

PNGs keep pace with matplotlib's compiled rasterizer: in Poster, bars and large clustermaps draw faster than
matplotlib's, small clustermaps as fast, and lines within 1.1 times its time, and they pack smaller wherever a plot has
fills and lines. The soft shadows of Lumen and Aura are computed while the page draws. To rerun the full comparison, wins and losses alike, use
[benchmarks/compare_matplotlib.py](https://github.com/BojarLab/viscose/blob/main/benchmarks/compare_matplotlib.py).

## Any figure as code

`fig.to_code()` writes the Python that draws a figure again: its data first, then the calls that made it, and running
the script gives the same figure, byte for byte. It works on any figure, also one brought back from a file, so a
volcano that glycowork drew, or any figure viscose saved months ago, becomes a script of your own to change. Colors
stay the palette's shade names, so the script draws in any palette; a clustermap comes back as `vc.clustermap` of its
table, and a composed figure as `vc.compose` of its panels, each drawn by a function of its own.

```python
vc.open('volcano.pdf').to_code('volcano.py')
```

```python
fig, ax = vc.subplots(figsize = (6.4, 4.8), palette = 'aura')
ax.scatter(x, y, color = 'a3', names = names, s = 25, alpha = 0.85)
ax.set(xlabel = 'Log2FC', ylabel = '-log10(corr p-val)', title = 'human_colorectal_O_PMC9254241')
ax.axhline(1.2867173873943525)
ax.annotate('Gal(b1-3)GalNAc', (0.5585060743511457, 1.4651358009232232), glyph = 'glycan', spread = True)
```

With a path, the script is written there, and arrays of more than 10,000 numbers go into an `.npz` of the same name
beside it; a function a call took, such as a tick format, comes along from its module or as its own source.

## Edit by pointing

`vc.qt.edit(fig)` opens a figure in an editor window: click a label, a series, an axis name, or the legend to change
its text, shade, size, or place, type over any text where it stands, drag annotations, glycan drawings, labels, and the
legend to where they read best, rename, set in a shade, or take out any single tick label, show or hide the axis lines,
bring a point, a bar, a box, a series, a category, or a heatmap's row into focus with a click, switch the palette, the
page's size, or the journal it is for, and undo any of it.
Every edit is a change to the calls that drew the figure, so the figure as edited saves, reopens, changes palette, and
comes out of `to_code` exactly as if it had been written that way; Copy as Python puts that script on the clipboard.
The same edits work without a window, for scripts and for apps with editors of their own:

```python
fig = vc.open('volcano.pdf')
label = fig.find(x, y)                       # what lies under a point of the page, down to the call that drew it
fig = fig.edit(label, text = 'Sialyl-T')     # a new figure; properties(label) lists what can change
fig = fig.drag(label, 30, -12)               # moved 30 points right and 12 down, pinned there
```

`vc.qt.build(figures)` turns the plots a session made into one figure for the paper: tick the panels in the order they
read, give one a whole row, pick the journal's column, a slide, or a poster and a palette, and the page shows as it
saves, lettered and lined up, ready to edit or save in every format. `ChartView.show_figure` puts any finished figure,
even one opened from its file, live in an app's window, where it zooms and names the point under the mouse.

## When the data change

`fig.with_data(new)` draws a finished figure again from a new table, such as the one with the patients a reviewer asked
for, and keeps all that made it yours: the palette, the page, the edits you made by hand, and every label at its own
point. It works on a figure from a script and on a file saved months ago:

```python
fig = vc.open('figure_2b.pdf').with_data(new, brackets = {('WT', 'KO'): 0.003})
```

Groups keep their order and their colors, and new ones come after them. A label follows its point by name and leaves
with it. A bracket's p-value was true of the old data, so it leaves too, unless you give the new one. A warning lists
whatever was written by hand and may no longer hold, such as 'n = 20' in a title, or limits that now cut points off.

A figure drawn from arrays, as most functions of a library draw theirs, takes the same figure drawn again instead, and
your edits move over to it, if they were made with viscose 0.5 or later, which notes them in the file. The panels of a
composed figure go by their letters:

```python
get_volcano(new_results, filepath = 'volcano_new.pdf')
vc.open('volcano_edited.pdf').with_data('volcano_new.pdf')
vc.open('figure_2.pdf').with_data(a = 'volcano_new.pdf', b = new)
```

A new blot or micrograph goes in the same way, `with_data(c = 'blot_repeat.tif')`, and takes the crop, the gray levels,
and the scale of the one it replaces.

`vc.compare(old, new)` says what changed between two versions of a figure, or of its file, for your coauthors and for
the response to the reviewers. These are four of its sentences on the composed figure above, drawn from seven patients
and then from all twelve:

```
Panel a: axhline, y: 1.287, was 1.216
Panel b: the x axis's name: 'PC1: 32.0% variance', was 'PC1: 38.0% variance'
Panel b: 10 points are new: 'C8', 'C9', 'C10', 'C11', 'C12', 'T8', 'T9', 'T10', 'T11', and 'T12'
Panel c: heatmap, 10 columns are new: 'T10', 'T12', 'T9', 'T8', 'T11', 'C10', 'C9', 'C8', 'C11', and 'C12'
```

## Make it yours

`vc.set_palette('aura')` changes the default for every figure, and `vc.set_palette(None)` hands the choice back. A library that builds on viscose calls `vc.default_palette('aura')`
instead, which gives way to the choice of whoever uses it. In any palette, refer to its shades as `a0` to `a3` and `b0` to `b3`, dark
to pale, with `a1.5` and the like for shades between two, as `ink`, `muted`, `faint`, and `paper`, or as a place on a color scale from 0 to 1, such as `sequential:0.7` or `diverging:0.2`; hex and CSS color names work too. `fig.pal.groups(3, 2)` gives categories grouped by hue,
here three shades of one and two of the other, and `fig.pal.contrast(n)` alternates between the hues for categories that have to stand
apart, as `scatter(hue = ...)` does.

A palette of your own is two hues, three text colors, and whichever effects you like:

```python
vc.register_palette(vc.Palette('midnight', ['#14213D', '#27477E', '#5C85C5', '#C4D5EE'], ['#8F5B00', '#D08C00', '#F2B83B', '#FBE5B0'],
                               '#14213D', '#5A6478', '#E6EAF1', point = 'sphere', bar = 'deep', shadow = 0.4))
fig, ax = vc.subplots(palette = 'midnight')
```

A palette can also bring a house or journal font (`font = ('Arial', 'arial.ttf', 'arialbd.ttf')`, with its italic and bold italic files after them where the family has them), a true minus sign (`minus = '−'`), `spacing` that tightens every gap, pad, and legend row for six-point type, and color scales of its own (`sequential_stops`, `diverging_stops`), so a journal's figure style is one palette. Effects are settings too: `lip = 2.2` lifts every mark off the page as Relief does, and `bar_round = 5` gives bars Ember's soft corners at their value, in any palette.

Century Gothic is used where it is installed, and elsewhere glycorender's bundled Pyranova, which has Century Gothic's metrics, so a figure lays out alike on every machine.

### Dark pages

Every palette has a dark version, for an app's or a notebook's dark theme. `vc.dark_mode()` turns every palette dark for
new figures, whether chosen by name, passed in, or a library's default, and `vc.dark_mode(paper = '#1E1E1E')` sets them
on the theme's own surface. `palette = 'lumen-dark'` names one directly, and `pal.dark()` makes one from any palette,
your own included. Each color keeps its hue and mirrors its lightness, so the shade that stood out most on white stands
out most on the dark page, and oranges and golds stay warm. Spheres keep their light from above, and in Lumen, Couture,
Aura, and Ember, points and lines give off light in their own color, brighter where they crowd.
`fig.save('plot.png', background = None)` leaves the page transparent, so a figure sits on any dark surface.

One SVG carries both: `fig.save('plot.svg', themes = True)` writes the figure and its dark version as one drawing whose
colors follow the reader's light or dark mode, on a website, on GitHub, or in docs, with no second export. Only the
colors that differ are written twice, as CSS custom properties under a `prefers-color-scheme` rule: over the gallery,
the file is 1 to 10% larger than one theme alone in Couture and Poster, and 5 to 70% in Lumen and Aura, whose
gradients and shadows turn too. Rendered in Chromium, each theme is pixel for pixel the SVG of that theme alone, and an
editor that reads no CSS sees the light page. `themes = '#0D1117'` sets the dark page to a site's own background, and on
a page with a theme switch of its own, `dark_when = 'body.quarto-dark'` (any CSS selector) makes a figure inline in it
turn with that switch instead of the system: glycowork's docs and notebooks show their figures this way. The figure
below is one such file: turn your system's dark mode on, and it turns with it.

A page around such figures takes their colors from `vc.get_palette('lumen').stylesheet()`, the palette as CSS variables
(`var(--vc-a1)`, `var(--vc-ink)`, `var(--vc-paper)`), light and dark, so page and figures turn together.

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/themes.svg" alt="Response curves, tissue clusters, and stacked bars in Poster, as one SVG that turns dark with the reader's dark mode" width="100%"></p>

<p align="center"><img src="https://raw.githubusercontent.com/BojarLab/viscose/main/examples/readme/dark.png" alt="A line and bar figure, a volcano plot, stacked bars, and an embedding in the dark versions of Lumen, Couture, Poster, and Aura" width="100%"></p>

A palette's `paper` is the color of its page, white unless you say otherwise, and every format draws on it. A palette made for a dark
page takes a light `ink` and orders its shades from the strongest against the page to the faintest, so that rings, halos, and scales
follow; `dark_settings` sets a palette's dark shades by hand, such as `dark_settings = {'b': [...]}`.

## More

[examples/gallery.py](https://github.com/BojarLab/viscose/blob/main/examples/gallery.py) draws eight standard figures in every palette, [examples/features.py](https://github.com/BojarLab/viscose/blob/main/examples/features.py)
draws one sheet of features per palette, and [examples/readme_figures.py](https://github.com/BojarLab/viscose/blob/main/examples/readme_figures.py) draws every image on this page.
