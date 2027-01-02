"""Writes the tables and pictures that the docs' examples read into docs/data/: python docs/make_data.py
Needs glycowork and glycontact for most of them, CandyCrunch and its repository's example file for the spectrum, whose
path may follow (../candycrunch by default), and a clone of glycowork beside viscose for its commits. The tables are
in the repository, so building the docs needs none of these."""
import ast
import pickle
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import viscose as vc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'docs' / 'data'
# The milk oligosaccharides by the names that the field gives them
MILK = {'Fuc(a1-2)Gal(b1-4)Glc': "2'-FL", 'Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc': 'LNT',
        'Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-3)Gal(b1-4)Glc': 'LNFP II',
        'Fuc(a1-2)Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc': 'LNFP I',
        'Fuc(a1-2)Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-3)Gal(b1-4)Glc': 'LNDFH I', 'Neu5Ac(a2-3)Gal(b1-4)Glc': "3'-SL",
        'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc': 'LST c', 'Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc': 'LNnT'}


def write(table, name, digits = 4):
    table.round(digits).to_csv(OUT / f'{name}.csv', index = False, lineterminator = '\n')
    print(f'{name}.csv: {len(table)} rows, {(OUT / f"{name}.csv").stat().st_size / 1000:.0f} kB')


def colorectal():
    """O-glycans of 12 colorectal carcinomas and the healthy tissue beside them: a row per sample, its traits in long
    form, and the change of every glycan in tumors."""
    from glycowork.glycan_data.loader import glycomics_data_loader
    from glycowork.motif.analysis import get_differential_expression
    table = glycomics_data_loader.human_colorectal_O_PMC9254241.groupby('glycan', sort = False).sum()
    shares = table.filter(regex = r'^[CT]\d+$').astype(float)
    shares = shares / shares.sum() * 100
    glycans = shares.index.to_series()
    traits = pd.DataFrame({trait: shares[glycans.str.contains(pattern)].sum() for trait, pattern in {
        'Sialylated': 'Neu5Ac', 'Fucosylated': 'Fuc', 'Sulfated': r'(?:Gal|GlcNAc)(?:\d|O)S',
        'Core 2': r'GlcNAc\(b1-6\)\]?(?:\[.*\])?GalNAc$', 'Core 3': r'GlcNAc\(b1-3\)\]?GalNAc$'}.items()})
    traits.insert(0, 'tissue', np.where(traits.index.str[0] == 'C', 'Healthy', 'Tumor'))
    traits.insert(0, 'patient', 'Patient ' + traits.index.str[1:])
    traits = traits.rename_axis('sample').reset_index()
    clr = np.log(shares.to_numpy() + 0.1)
    clr -= clr.mean(axis = 0)
    u, sv, _ = np.linalg.svd(clr.T - clr.T.mean(axis = 0), full_matrices = False)
    print('PC1 and PC2 hold', (100 * sv[:2] ** 2 / (sv ** 2).sum()).round(1))
    write(traits.assign(PC1 = u[:, 0] * sv[0], PC2 = u[:, 1] * sv[1]), 'colorectal', 3)
    # Nearly every O-glycan here is sialylated, so that trait would flatten the others on one axis
    long = traits.drop(columns = 'Sialylated').melt(['sample', 'patient', 'tissue'], var_name = 'trait',
                                                    value_name = 'share')
    write(long, 'traits', 3)
    healthy, tumor = ([c for c in shares.columns if c[0] == k] for k in 'CT')
    # The glycans that both tissues have in several samples, as one that a whole group lacks has no fold change
    table = table[((shares[healthy] > 0).sum(axis = 1) > 2) & ((shares[tumor] > 0).sum(axis = 1) > 2)]
    found = get_differential_expression(table.reset_index(), healthy, tumor, paired = True)
    change, p = found['Log2FC'].astype(float), found['corr p-val'].astype(float)
    direction = np.where(p > 0.05, 'Unchanged', np.where(change > 0, 'Up in tumors', 'Down in tumors'))
    write(pd.DataFrame({'glycan': found['Glycan'], 'change': change, 'significance': -np.log10(p),
                        'direction': direction}), 'changes', 3)


def n_glycans():
    """The 24 most abundant N-glycans of five colorectal tumors (T) and the normal tissue beside them (N)."""
    from glycowork.glycan_data.loader import glycomics_data_loader
    table = glycomics_data_loader.human_colorectal_N_PMID26085185
    shares = table.iloc[:, 1:].astype(float).rename(columns = lambda c: c.replace('Avg_RA_', ''))
    shares = (shares / shares.sum() * 100).assign(glycan = table['glycan']).groupby('glycan', sort = False).sum()
    top = shares.loc[shares.mean(axis = 1).nlargest(24).index]
    write(top[sorted(top.columns)].reset_index(), 'n_glycans', 3)


def milk():
    """The eight most abundant milk oligosaccharides of six mothers over six weeks of lactation."""
    from glycowork.glycan_data.loader import glycomics_data_loader
    table = glycomics_data_loader.time_series_HMO_PMID22649065
    amounts = table.iloc[:, 1:].astype(float)
    shares = amounts.div(amounts.sum(axis = 1), axis = 0) * 100
    mother, day = (table['ID'].str.extract(v)[0] for v in (r'^L(\d+)_', r'_d(\d+)_'))
    rows = shares[list(MILK)].assign(mother = 'Mother ' + mother, day = day.astype(int)).melt(
        ['mother', 'day'], var_name = 'glycan', value_name = 'share')
    rows.insert(2, 'name', rows['glycan'].map(MILK))
    write(rows, 'milk', 3)


def lectins():
    """How the binding of 104 lectins and antibodies to lung cells changes with influenza, alone and with an inhibitor
    of IRE1."""
    from glycowork.glycan_data.loader import lectin_array_data_loader
    from scipy.stats import ttest_ind
    table = lectin_array_data_loader.A549_influenza_PMID33046650
    group = table['Group'].str.replace(r'_\d$', '', regex = True)
    values = table.drop(columns = 'Group').astype(float)
    bare, flu, both = (values[group == g] for g in ('Vech.', 'PR8', 'PR8+inhib64'))
    write(pd.DataFrame({'lectin': values.columns.str.replace(r'_\d$', '', regex = True), 'influenza': (
        flu.mean() - bare.mean()).values, 'inhibitor': (both.mean() - bare.mean()).values, 'p': [
        float(f'{p:.3g}') for p in ttest_ind(flu, bare, equal_var = False).pvalue]}), 'lectins', 6)


def torsions():
    """The torsion angles of five glycosidic linkages in the structures that glycontact ships, and how flexible the
    sugar behind each is."""
    rows = []
    for held in pickle.loads((files('glycontact') / 'glycan_graphs.pkl').read_bytes()).values():
        for g in held if isinstance(held, (list, tuple)) else [held]:
            for n, bond in g.nodes(data = True):
                if 'phi_angle' in bond:
                    # The sugar a bond belongs to is the neighbor that names it
                    sugar = next((g.nodes[m] for m in [*g.successors(n), *g.predecessors(n)] if bond['string_labels'] in
                                  str(g.nodes[m].get('Monosaccharide'))), {})
                    rows.append((f"{sugar.get('string_labels')}({bond['string_labels']})", bond['phi_angle'],
                                 bond['psi_angle'], sugar.get('flexibility')))
    angles = pd.DataFrame(rows, columns = ['linkage', 'phi', 'psi', 'flexibility'])
    # Structures without a simulation have a flexibility of 0
    kept = angles[angles.linkage.isin(['Gal(b1-3)', 'Gal(b1-4)', 'Neu5Ac(a2-3)', 'Neu5Ac(a2-6)', 'Fuc(a1-6)'])
                  & (angles.flexibility > 0.05)]
    write(kept.groupby('linkage', sort = False).head(600), 'torsions', 2)


def species():
    """Which of six species each glycan of glycowork's database is known from, as a yes or no per species."""
    from glycowork.glycan_data.loader import df_species
    latin = {'Human': 'Homo_sapiens', 'Mouse': 'Mus_musculus', 'Pig': 'Sus_scrofa', 'Cow': 'Bos_taurus',
             'Chicken': 'Gallus_gallus', 'Rat': 'Rattus_norvegicus'}
    known = {name: set(df_species.glycan[df_species.Species == full]) for name, full in latin.items()}
    members = sorted(set().union(*known.values()))
    write(pd.DataFrame({name: [int(g in held) for g in members] for name, held in known.items()}), 'species')


def spectrum(candycrunch):
    """The MS/MS spectrum of an O-glycan of m/z 895.35 from CandyCrunch's example file, its fragments named by
    CandyCrumbs."""
    from candycrunch.analysis import CandyCrumbs
    glycan = 'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc'
    table = pd.read_excel(Path(candycrunch) / 'examples' / 'JC_171002Y1_extracted_spectra.xlsx')
    near = table[(table.reducing_mass - 895.35).abs() < 0.6]
    peaks = pd.Series(ast.literal_eval(near.loc[near.intensity.idxmax(), 'peak_d']))
    peaks = 100 * peaks / peaks.max()
    top = peaks.nlargest(60)
    found = CandyCrumbs(glycan, list(top.index), 0.5, intensities = list(top))
    rows = pd.DataFrame({'mz': peaks.index.astype(float), 'intensity': peaks.values, 'fragment': ''})
    greek = {'Alpha': 'α', 'Beta': 'β'}
    for i, mz in enumerate(peaks.index):
        names = (found.get(mz) or {}).get('Domon-Costello nomenclatures')
        # Ions of one cleavage read at a glance
        if names and len(names[0]) == 1 and names[0][0][0] in 'BCYZ':
            kind, number, *branch = names[0][0].split('_')
            rows.loc[i, 'fragment'] = f'{kind}_{{{number}{greek.get("".join(branch), "")}}}'
    rows = rows[rows.intensity > 0.3].sort_values('intensity', ascending = False)
    # A fragment measured in several neighboring peaks keeps its name on the highest
    rows.loc[rows.fragment.duplicated() & (rows.fragment != ''), 'fragment'] = ''
    write(rows.sort_values('mz'), 'spectrum', 3)


def commits():
    """Commits to glycowork by week."""
    days = subprocess.run(['git', '-C', str(ROOT.parent / 'glycowork'), 'log', '--format=%as'], capture_output = True,
                          text = True, check = True).stdout.split()
    weeks = pd.Series(1, index = pd.to_datetime(days)).resample('W').sum()
    write(pd.DataFrame({'week': weeks.index.strftime('%Y-%m-%d'), 'commits': weeks.values}), 'commits')


def pictures():
    """A simulated blot with its loading control and a simulated micrograph, as the lab's own are unpublished."""
    sys.path.insert(0, str(ROOT / 'examples'))
    from readme_figures import blot, cells
    rng = np.random.default_rng(4)
    Image.fromarray(blot([(92, (1, 0, 0.9, 0, 0, 0)), (186, (0.05, 1, 0.05, 0.95, 0, 0))], 300, rng)).save(
        OUT / 'blot.png', optimize = True)
    Image.fromarray(blot([(34, (0.9, 0.95, 0.9, 1, 0.95, 0.9))], 70, rng)).save(OUT / 'control.png', optimize = True)
    Image.fromarray(cells(vc.get_palette('aura'), rng)).save(OUT / 'cells.png', optimize = True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok = True)
    for make in (colorectal, n_glycans, milk, lectins, torsions, species, commits, pictures):
        make()
    spectrum(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / 'candycrunch')
