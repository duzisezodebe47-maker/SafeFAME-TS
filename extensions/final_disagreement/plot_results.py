"""Read extension CSVs and draw print-sized figures without loading old evidence."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def make_figures(folder):
    if not folder.is_relative_to(HERE):
        raise ValueError('Figures must remain inside this extension')
    targets = [folder/'retention.png', folder/'cross_groups.png']
    if any(p.exists() for p in targets):
        raise FileExistsError('Choose fresh analysis output instead of replacing figures')
    plt.rcParams.update({'font.family':'sans-serif',
        'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],
        'font.size':9.5, 'axes.spines.top':False, 'axes.spines.right':False,
        'figure.dpi':160, 'savefig.dpi':260, 'axes.unicode_minus':False})
    curves, groups = read(folder/'retention.csv'), read(folder/'groups.csv')
    colors = {'disagreement':'#167C80', 'volatility13':'#C46D35', 'random':'#768493'}
    labels = {'disagreement':'模型分歧', 'volatility13':'前13周波动', 'random':'随机保留'}
    models = (('SelectedNumeric','原选模型'), ('DirectFusion','文本融合'))
    fig, axes = plt.subplots(2,2,figsize=(6.9,5.4),layout='constrained')
    for i,h in enumerate((4,12)):
        for j,(model,title) in enumerate(models):
            ax = axes[i,j]
            for method in colors:
                rows = [r for r in curves if int(r['horizon'])==h and r['model']==model and r['method']==method]
                x = np.array([float(r['actual_coverage']) for r in rows])
                ax.plot(x,[float(r['mse']) for r in rows],label=labels[method],
                        color=colors[method],marker='o',markersize=2.5,linewidth=1.4)
                if method=='random':
                    ax.fill_between(x,[float(r['mse_mc025']) for r in rows],
                                    [float(r['mse_mc975']) for r in rows],alpha=.12,color=colors[method])
            ax.set(title=f'{h}周  {title}',xlabel='保留比例',ylabel='MSE',xlim=(.08,1.02))
            ax.set_xticks([.1,.3,.5,.7,.9,1.]);ax.grid(axis='y',alpha=.18)
    axes[0,0].legend(fontsize=8.2,frameon=False,loc='upper right')
    fig.savefig(targets[0]);plt.close(fig)

    combinations = [('low','stable'),('high','stable'),('low','large'),('high','large')]
    fig, axes = plt.subplots(1,2,figsize=(6.9,3.3),layout='constrained')
    for ax,h in zip(axes,(4,12)):
        x=np.arange(4)
        for j,(model,title) in enumerate(models):
            rows=[next(r for r in groups if int(r['horizon'])==h and r['model']==model
                       and (r['disagreement_group'],r['change_group'])==pair) for pair in combinations]
            ax.bar(x+(j-.5)*.36,[float(r['mse']) if r['mse'] else np.nan for r in rows],
                   width=.36,label=title,color=('#376E9B','#D18B42')[j],zorder=3)
        counts=[int(next(r['origins'] for r in groups if int(r['horizon'])==h and r['model']=='SelectedNumeric'
                         and (r['disagreement_group'],r['change_group'])==pair)) for pair in combinations]
        ticklabels=[f'{"低" if d=="low" else "高"}分歧\n{"平稳" if c=="stable" else "大变化"}\nn={n}{"*" if n<20 else ""}'
                    for (d,c),n in zip(combinations,counts)]
        ax.set_xticks(x,ticklabels,fontsize=8.5)
        ax.set(title=f'{h}周任务',ylabel='MSE');ax.grid(axis='y',alpha=.18,zorder=0)
    axes[0].legend(fontsize=8.5,frameon=False,loc='upper left')
    fig.savefig(targets[1]);plt.close(fig)
    print('Saved two figures from CSV; random band is a Monte Carlo reference, not a confidence interval.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE/'results')
    make_figures(parser.parse_args().results.resolve())
