title: Protein track
group: Sets and networks
order: 4
lead: A sequence with its domains, its sites, and the glycans that sit on them.
api: ax.protein
instead: lollipop plots and domain maps drawn by hand
---
Domains are `(from, to, name)`, and `sites` names what each residue carries. `motifs` finds sequons, or any pattern, in the sequence.

```python figure
import viscose as vc

sequence = ('APPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVG'
            'QQAVEVWQGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGA'
            'QKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGEACRTGDR')
arm, core = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc', 'Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
two = f'{arm}(b1-2)Man(a1-6)[{arm}(b1-2)Man(a1-3)]{core}'
four = f'{arm}(b1-2)[{arm}(b1-6)]Man(a1-6)[{arm}(b1-2)[{arm}(b1-4)]Man(a1-3)]{core}'
fig, ax = vc.subplots(figsize = (12, 5.6), palette = 'lumen')
fig.suptitle('Erythropoietin', 'Three N-glycans and one O-glycan on 166 residues')
ax.protein(sequence, [(8, 26, 'Helix A'), (55, 83, 'Helix B'), (92, 112, 'Helix C'),
                      (138, 161, 'Helix D')],
           {24: two, 38: four, 83: four, 126: 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc'},
           glyphs = 'glycan', motifs = {'Sequon': 'N[^P][ST]'}, legend = 'below')
```

## Numbers at the sites

`size` and `hue` map data to the sites, here how many percent of the molecules carry a glycan. A length does where the sequence is not at hand.

```python figure
import viscose as vc

occupied = {36: 92, 68: 41, 103: 88, 160: 97, 211: 23, 267: 76, 320: 95, 342: 58}
fig, ax = vc.subplots(figsize = (10, 3.6), palette = 'lumen')
ax.protein(380, [(25, 140, 'Ig-like V'), (165, 250, 'Ig-like C1'), (290, 372, 'Ig-like C2')],
           [f'N{n}' for n in occupied], size = occupied)
```
