"""Version-two report: all numeric tables and verdicts come from saved outputs."""
import csv
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def compose(out,figures,dest):
    from scripts.build_report import table
    summary=json.loads((out/'summary.json').read_text());comparisons=json.loads((out/'comparisons.json').read_text())
    frozen=json.loads((out/'frozen.json').read_text());receipt=json.loads((out/'test_complete.json').read_text())
    hypotheses=json.loads((out/'hypotheses.json').read_text());h1,h2=hypotheses
    idx={(r['split'],r['scenario'],r['method']):r for r in summary}
    main=[r for r in comparisons if r['baseline']=='per_minute'];abl=[r for r in comparisons if r['baseline']=='dp_no_zone']
    sids=sorted(frozen['selected']);c=frozen['config']
    with (out/'oracle_consistency.csv').open() as stream: oracle=list(csv.DictReader(stream))
    with (out/'test_episodes.csv').open() as stream: episodes=list(csv.DictReader(stream))
    violations=sum(float(r['time_violation'])>0 or float(r['distance_violation'])>0 for r in episodes)
    def cell(sid):return sid.replace('q','').replace('_r',' / ')
    def interval(r):return f"[{r['ci_low']:.2f}; {r['ci_high']:.2f}]"
    def fig(name,alt):return f"![{alt}]({Path(os.path.relpath(figures/f'{name}.png',dest)).as_posix()})"
    def verdict(r):return 'поддержана' if r['supported'] else 'не получила поддержки'
    selected=table(['q / R','Порог ₽/мин','Порог ₽/км','α ДП'],[[cell(s),frozen['selected'][s]['per_minute'],frozen['selected'][s]['per_km'],frozen['selected'][s]['dp']] for s in sids])
    all_methods=['all','per_minute','per_km','dp','dp_no_zone','oracle_dp']
    validation=table(['q / R','Все','₽/мин','₽/км','ДП','Без района','Истинная'],[
       [cell(s)]+[f"{idx['validation',s,m]['reward_mean']:.1f}" for m in all_methods] for s in sids])
    vviol=max(r[k] for r in summary if r['split']=='validation' for k in ['time_violation_mean','distance_violation_mean'])
    result=table(['q / R','ДП: среднее ± SD','₽/мин: среднее ± SD','Разница; 95% ДИ'],[
      [cell(r['scenario']),f"{r['dp_mean']:.1f} ± {idx['test',r['scenario'],'dp']['reward_sd']:.1f}",
       f"{r['baseline_mean']:.1f} ± {idx['test',r['scenario'],'per_minute']['reward_sd']:.1f}",f"{r['difference']:+.2f}; {interval(r)}"] for r in main])
    ablation=table(['q / R','ДП − без района','95% ДИ','Изменение'],[[cell(r['scenario']),f"{r['difference']:+.2f}",interval(r),f"{r['relative_percent']:+.2f}%"] for r in abl])
    metrics=table(['q / R','Доход/час','Поездки','Простой','Подача','Пробег / 200'],[
      [cell(s),f"{idx['test',s,'dp']['income_per_hour_mean']:.1f}",f"{idx['test',s,'dp']['rides_mean']:.2f}",
       f"{100*idx['test',s,'dp']['waiting_share_mean']:.1f}%",f"{100*idx['test',s,'dp']['pickup_share_mean']:.1f}%",f"{100*idx['test',s,'dp']['distance_share_mean']:.1f}%"] for s in sids])
    examples=json.loads((out/'decision_examples.json').read_text())
    example=table(['Остаток, мин','Отклонить: W','Принять: A','Решение'],[
      [e['minutes_left'],f"{e['wait_value']:.2f}",f"{e['accept_value']:.2f}",'принять' if e['accept_value']>=e['wait_value'] else 'отклонить'] for e in examples])
    positive=sum(r['ci_low']>0 for r in main);negative=sum(r['ci_high']<0 for r in main)
    zero=sum(frozen['selected'][s]['per_minute']==0 for s in sids)
    template=(ROOT/'report/report_template.md').read_text()
    values=dict(selected=selected, validation=validation, result=result, ablation=ablation,
                metrics=metrics, example=example, zero=zero, positive=positive, negative=negative,
                episodes=f"{len(episodes):,}".replace(',', ' '), violations=violations,
                h1_gain=f"{h1['difference']:+.2f}", h2_gain=f"{h2['difference']:+.2f}",
                h1_percent=f"{h1['relative_percent']:+.2f}", h2_percent=f"{h2['relative_percent']:+.2f}",
                h1_ci=interval(h1), h2_ci=interval(h2), h1_verdict=verdict(h1), h2_verdict=verdict(h2),
                oracle_z=f"{max(abs(float(r['z_score'])) for r in oracle):.2f}",
                prepare_seconds=f"{frozen['prepare_seconds']:.2f}", test_seconds=f"{receipt['test_seconds']:.2f}",
                validation_figure=fig('validation_tuning','График настройки порогов на validation')[1:],
                interval_figure=fig('paired_intervals','Парные интервалы разности дохода на test'),
                heatmap_figure=fig('gain_heatmaps','Разница среднего дохода в процентах'),
                trajectory_figure=fig('trajectories','Динамика дохода и ресурсов'))
    import re
    def substitute(match):
        return str(values[match.group(1)])
    return re.sub(r"\{\{(\w+)\}\}", substitute, template)
