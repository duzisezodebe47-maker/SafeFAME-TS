"""Plot only the extension CSVs; never loads or modifies legacy data/models."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def make_figures(folder):
    if not folder.resolve().is_relative_to(HERE):
        raise ValueError('Results and figures must remain inside this extension')
    targets = [folder/'retention.png', folder/'cross_groups.png']
    if any(p.exists() for p in targets):
        raise FileExistsError('Refuse to replace existing plots; select a fresh analysis output')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':220})
    curves, groups = read(folder/'retention.csv'), read(folder/'groups.csv')
    colors = {'disagreement':'#167C80','volatility13':'#C56D3D','random':'#697887'}
    labels = {'disagreement':'Model disagreement','volatility13':'Past 13-week volatility','random':'Random retention'}
    fig, axes = plt.subplots(2,2,figsize=(11,7.4),layout='constrained')
    for i,h in enumerate((4,12)):
        for j,model in enumerate(('SelectedNumeric','DirectFusion')):
            ax=axes[i,j]
            for method in colors:
                rows=[r for r in curves if int(r['horizon'])==h and r['model']==model and r['method']==method]
                x=np.array([float(r['actual_coverage']) for r in rows])
                ax.plot(x,[float(r['mse']) for r in rows],label=labels[method],color=colors[method],marker='o',markersize=3)
                if method=='random':
                    ax.fill_between(x,[float(r['mse_mc025']) for r in rows],[float(r['mse_mc975']) for r in rows],alpha=.13,color=colors[method])
            ax.set(title=f'H={h} | {model}',xlabel='Retained proportion',ylabel='MSE (training-standardized scale)')
            ax.grid(axis='y',alpha=.2);ax.set_xlim(.08,1.02)
    axes[0,0].legend(fontsize=8)
    fig.savefig(targets[0]);plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    combinations=[('low','stable'),('high','stable'),('low','large'),('high','large')]
    for ax,h in zip(axes,(4,12)):
        x=np.arange(4)
        for j,model in enumerate(('SelectedNumeric','DirectFusion')):
            rows=[next(r for r in groups if int(r['horizon'])==h and r['model']==model and (r['disagreement_group'],r['change_group'])==pair) for pair in combinations]
            values=[float(r['mse']) if r['mse'] else np.nan for r in rows]
            ax.bar(x+(j-.5)*.34,values,width=.34,label=model,color=('#376E9B','#D18B42')[j])
        counts=[next(r['origins'] for r in groups if int(r['horizon'])==h and r['model']=='SelectedNumeric' and (r['disagreement_group'],r['change_group'])==pair) for pair in combinations]
        ax.set_xticks(x,[f'{d.title()} disagreement\n{c.title()} change\nn={n}' for (d,c),n in zip(combinations,counts)],fontsize=8)
        ax.set(title=f'H={h}',ylabel='MSE (training-standardized scale)')
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(targets[1]);plt.close(fig)
    print('Saved retention.png and cross_groups.png; random band is a Monte Carlo reference, not a confidence interval.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=HERE/'results')
    make_figures(p.parse_args().results.resolve())
