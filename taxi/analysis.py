"""Summarize saved evaluation outputs; never changes policies or re-runs test."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .experiment import write_csv, write_json

LABELS = {'all':'Все заказы','per_minute':'Порог ₽/мин','per_km':'Порог ₽/км',
          'dp':'ДП','dp_no_zone':'ДП без района','oracle_dp':'ДП: истинная модель'}
COLORS = {'all':'#8794a2','per_minute':'#dd8b29','per_km':'#a65a91','dp':'#157f83',
          'dp_no_zone':'#bf5b51','oracle_dp':'#304a79'}
METHODS = list(LABELS)
METRICS = ['reward','income_per_hour','rides','waiting_share','pickup_share','distance_share',
           'distance','time_violation','distance_violation','offers','rejected','infeasible']


def load_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def savefig(fig, folder, name):
    fig.savefig(folder/f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(folder/f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def analyze(out, figures):
    frozen=json.loads((out/'frozen.json').read_text()); c=frozen['config']
    data=load_rows(out/'validation_episodes.csv')+load_rows(out/'test_episodes.csv')
    groups=defaultdict(list)
    for r in data: groups[r['split'],r['scenario'],r['method']].append(r)
    summary=[]
    for (split,sid,method),rows in sorted(groups.items()):
        entry=dict(split=split,scenario=sid,method=method,n=len(rows))
        for metric in METRICS:
            vals=np.array([float(r[metric]) for r in rows])
            entry[metric+'_mean']=float(vals.mean()); entry[metric+'_sd']=float(vals.std(ddof=1))
        summary.append(entry)
    write_csv(out/'summary.csv',summary)
    test={(sid,m):sorted(rows,key=lambda r:int(r['seed'])) for (s,sid,m),rows in groups.items() if s=='test'}
    sids=sorted({s for s,m in test})
    comparisons=[]
    rng=np.random.default_rng(c['bootstrap_seed'])
    for sid in sids:
        dp=np.array([float(r['reward']) for r in test[sid,'dp']])
        for method in ['all','per_minute','per_km','dp_no_zone','oracle_dp']:
            rows=test[sid,method]
            assert [r['seed'] for r in rows]==[r['seed'] for r in test[sid,'dp']]
            b=np.array([float(r['reward']) for r in rows]); diff=dp-b
            idx=rng.integers(0,len(dp),size=(c['bootstrap_repetitions'],len(dp)))
            lo,hi=np.percentile(diff[idx].mean(axis=1),[2.5,97.5])
            comparisons.append(dict(scenario=sid,method='dp',baseline=method,split='test',n=len(dp),
              dp_mean=float(dp.mean()),baseline_mean=float(b.mean()),difference=float(diff.mean()),
              relative_percent=float(100*diff.mean()/b.mean()),ci_low=float(lo),ci_high=float(hi),
              difference_sd=float(diff.std(ddof=1))))
    write_csv(out/'comparisons.csv',comparisons)
    write_json(out/'summary.json',summary)
    write_json(out/'comparisons.json',comparisons)
    # Check the model-aware reference against its exact expected initial value.
    oracle_checks=[]
    for sid in sids:
        v=np.load(out/'models'/f'{sid}_oracle_dp.npz')['values']
        expected=float(v[c['horizon'],c['distance_budget'],c['start_zone']])
        vals=np.array([float(r['reward']) for r in test[sid,'oracle_dp']])
        se=float(vals.std(ddof=1)/np.sqrt(len(vals)))
        oracle_checks.append(dict(scenario=sid,exact_expected=expected,test_mean=float(vals.mean()),
                                 standard_error=se,z_score=float((vals.mean()-expected)/se)))
    write_csv(out/'oracle_consistency.csv',oracle_checks)
    figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#25394a'})
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,base,title in zip(axes,['per_minute','dp_no_zone'],['ДП против порога ₽/мин','ДП против абляции без района']):
        matrix=np.array([r['relative_percent'] for r in comparisons if r['baseline']==base]).reshape(3,3)
        bound=max(.1,float(np.abs(matrix).max()))
        im=ax.imshow(matrix,cmap='BrBG',vmin=-bound,vmax=bound,aspect='auto')
        for i in range(3):
            for j in range(3): ax.text(j,i,f'{matrix[i,j]:+.2f}%',ha='center',va='center',color='black',fontsize=12,
                                      bbox=dict(facecolor='white',alpha=.78,edgecolor='none',pad=2))
        ax.set(xticks=range(3),xticklabels=c['demand_ratios'],yticks=range(3),yticklabels=c['base_rates'],
               xlabel='Спрос центра / окраины',ylabel='Базовая вероятность заказа',title=title)
    fig.suptitle('Test: относительная разница среднего дохода за смену',fontsize=13)
    savefig(fig,figures,'gain_heatmaps')
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True,layout='constrained')
    for ax,base in zip(axes,['per_minute','dp_no_zone']):
        rr=[r for r in comparisons if r['baseline']==base]
        y=np.arange(9); delta=np.array([r['difference'] for r in rr])
        ax.errorbar(delta,y,xerr=[delta-np.array([r['ci_low'] for r in rr]),np.array([r['ci_high'] for r in rr])-delta],
                    fmt='o',color=COLORS['dp'],capsize=3)
        ax.axvline(0,color='#8794a2',ls='--',lw=1)
        ax.set(yticks=y,yticklabels=[s.replace('q','q=').replace('_r',', R=') for s in sids],
               xlabel='ДП минус база, усл. руб./смену',title='База: '+LABELS[base])
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('Test: 95% парные bootstrap-интервалы, 300 смен на ячейку',fontsize=12)
    savefig(fig,figures,'paired_intervals')
    traj=load_rows(out/'test_trajectories.csv'); sid=c['trace_scenario']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method in ['all','per_minute','dp_no_zone','dp']:
        rr=[r for r in traj if r['scenario']==sid and r['method']==method]
        for ax,metric in zip(axes,['reward','waiting_minutes']):
            ax.plot([int(r['minute']) for r in rr],[float(r[metric]) for r in rr],label=LABELS[method],
                    color=COLORS[method],ls='--' if method in ['dp','per_minute'] else '-',lw=1.8)
    axes[0].set(xlabel='Минуты смены',ylabel='Средний накопленный доход, усл. руб.')
    axes[1].set(xlabel='Минуты смены',ylabel='Среднее накопленное ожидание, мин')
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    fig.suptitle('Test: заранее выбранный сценарий q=0.15, R=4; совпадающие линии наложены',fontsize=11)
    savefig(fig,figures,'trajectories')
    fig,axes=plt.subplots(3,3,figsize=(11,9),layout='constrained',sharey=True)
    for ax,sid in zip(axes.ravel(),sids):
        methods=['all','per_minute','dp_no_zone','dp']
        vals=[[float(r['reward']) for r in test[sid,m]] for m in methods]
        boxes=ax.boxplot(vals,tick_labels=['Все','₽/мин','Без зоны','ДП'],showfliers=False,patch_artist=True)
        for box,m in zip(boxes['boxes'],methods): box.set_facecolor(COLORS[m]); box.set_alpha(.6)
        ax.set_title(sid.replace('q','q=').replace('_r',', R='),fontsize=10)
        ax.tick_params(axis='x',labelsize=8)
    for ax in axes[:,0]: ax.set_ylabel('Доход, усл. руб./смену')
    fig.suptitle('Test: распределения дохода, 300 смен; выбросы скрыты только на рисунке',fontsize=12)
    savefig(fig,figures,'distributions')
    # Validation figure shows all candidates, including weak settings.
    tuning=load_rows(out/'validation_tuning.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,method in zip(axes,['per_minute','per_km']):
        for sid in sids:
            rr=[r for r in tuning if r['scenario']==sid and r['method']==method]
            ax.plot([float(r['parameter']) for r in rr],[float(r['mean_reward']) for r in rr],label=sid,lw=1)
        ax.set(xlabel='Порог '+('усл. руб./мин' if method=='per_minute' else 'усл. руб./км'),
               ylabel='Средний доход, усл. руб./смену',title=LABELS[method])
    axes[1].legend(fontsize=7,ncol=2)
    fig.suptitle('Validation: весь перебор порогов, 200 смен на сценарий',fontsize=12)
    savefig(fig,figures,'validation_tuning')
    print('Wrote summaries, paired intervals, and five figure pairs.')
    for r in comparisons:
        if r['baseline'] in ['per_minute','dp_no_zone']:
            print(r['scenario'],r['baseline'],round(r['difference'],2),
                  f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]",f"{r['relative_percent']:+.3f}%")
    print('Maximum oracle |z|:',max(abs(r['z_score']) for r in oracle_checks))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='results'); p.add_argument('--figures',default='figures')
    a=p.parse_args(); analyze(Path(a.output),Path(a.figures))


if __name__=='__main__': main()
