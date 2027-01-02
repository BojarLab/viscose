title: Network
group: Sets and networks
order: 3
lead: Nodes and edges, laid out by themselves, in layers where the edges have a direction.
api: vc.network, ax.network
instead: `nx.draw` and its relatives
---
Hand over a networkx graph, a list of edges, or a table of them. `size` and `hue` map data to the nodes, `edge_width` and `edge_hue` to the edges.

```python figure
import viscose as vc

edges = [('Galectin-3', 'LAMP1'), ('Galectin-3', 'MUC1'), ('Galectin-3', 'EGFR'),
         ('Galectin-3', 'LGALS3BP'), ('Galectin-1', 'CD45'), ('Galectin-1', 'CD7'),
         ('Galectin-1', 'CD43'), ('Galectin-1', 'CD44'), ('Galectin-3', 'CD44'),
         ('Siglec-9', 'MUC1'), ('Siglec-9', 'LGALS3BP'), ('Siglec-7', 'CD43'),
         ('Siglec-7', 'PSGL-1'), ('E-selectin', 'PSGL-1'), ('E-selectin', 'CD44'),
         ('E-selectin', 'CD43'), ('P-selectin', 'PSGL-1')]
family = {name: kind for edge in edges for name, kind in zip(edge, ('Lectin', 'Glycoprotein'))}
partners = {name: sum(name in edge for edge in edges) for name in family}
fig, ax = vc.network(edges, figsize = (8, 6), palette = 'lumen',
                     title = 'Who reads whose glycans', hue = family, size = partners)
```

## Layer by layer

A directed graph, such as a biosynthesis, runs from its sources to its ends. Edges go around the nodes and name their reactions, and glycans come as drawings. This network is glycowork's own.

```python figure
from glycowork.network.biosynthesis import construct_network
import viscose as vc

measured = {'Gal(b1-4)Glc': 3, 'Fuc(a1-2)Gal(b1-4)Glc': 27,
            'Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc': 21,
            'Fuc(a1-2)Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc': 10,
            'Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-3)Gal(b1-4)Glc': 8, 'Neu5Ac(a2-3)Gal(b1-4)Glc': 6}
net = construct_network(list(measured))
fig, ax = vc.network(net, glyphs = 'glycan', size = measured, edge_labels = 'diffs',
                     figsize = (8, 8), legend = 'below',
                     hue = {g: 'Measured' if g in measured else 'Inferred' for g in net.nodes},
                     hue_order = ['Measured', 'Inferred'], palette = 'lumen',
                     title = 'Milk, one sugar at a time')
```
