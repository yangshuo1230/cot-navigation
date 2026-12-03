"""Render one key figure and a compact report from completed aggregates."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;O=P/'harder'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
cases=['main','deep','wide','larger','hard_dag']
names={'main':'__COT_PRIVATE_TEXT_00000__','deep':'__COT_PRIVATE_TEXT_00001__','wide':'__COT_PRIVATE_TEXT_00002__','larger':'N144','hard_dag':'__COT_PRIVATE_TEXT_00003__'}
data={c:read(O/(c+'.json')) for c in cases if c!='main'}
assert all(d['finished'] for d in data.values())
main=read(P/'main.json');main['value']=read(P/'graph_values_visited.json');data['main']=main
main_roles=read(P/'graph_value_roles.json')
fields=read(O/'deep_fields_batch16.json');assert fields['finished']
def attention(c,arm,layer,feature):return data[c]['attention'][arm][layer-1][2][feature]
def value(c,arm,condition,group=1):
    d=data[c]['value'][arm]
    if c=='main' and arm=='clean' and condition in ('marker_contextfree_V','endpoint_contextfree_V'):d=main_roles
    return d['means'][group][d['conditions'].index(condition)][0]*100
def pct(x):return f'{x:.2f}%'
lines=['__COT_PRIVATE_TEXT_00004__','',
'__COT_PRIVATE_TEXT_00005__','',
'__COT_PRIVATE_TEXT_00006__','',
'__COT_PRIVATE_TEXT_00007__',
'',
'__COT_PRIVATE_TEXT_00008__','',
'__COT_PRIVATE_TEXT_00009__','',
'__COT_PRIVATE_TEXT_00010__','',
'__COT_PRIVATE_TEXT_00011__','',
'__COT_PRIVATE_TEXT_00012__',
'|---|---:|---:|---:|---:|']
for c in cases:
    if c=='hard_dag':lines.append('__COT_PRIVATE_TEXT_00013__');continue
    if c=='main':nav=[239/256*100,246/256*100]
    else:
        n=data[c]['navigation'];nav=[n[a+'_correct']/n['n']*100 for a in ('clean','error')]
    fs=[]
    for arm in ('clean','error'):
        f=read(P.parent/'accuracy_source_20261023'/f'prefix_dfs_{arm}_{c}.json')
        fs.append(f['correct']/f['n']*100)
    lines.append(f'|{names[c]}|{pct(nav[0])}|{pct(nav[1])}|{pct(fs[0])}|{pct(fs[1])}|')
lines+=['','__COT_PRIVATE_TEXT_00014__','',
'__COT_PRIVATE_TEXT_00015__','',
'__COT_PRIVATE_TEXT_00016__',
'|---|---:|---:|---:|---:|---:|']
for c in cases:
    row=[attention(c,'clean',4,5)*100,attention(c,'error',2,5)*100,attention(c,'clean',5,9)*100,attention(c,'error',5,9)*100]
    lines.append('|'+names[c]+'|'+'|'.join(pct(v) for v in row)+f'|{attention(c,"error",5,18):.4f}|')
lines+=['','__COT_PRIVATE_TEXT_00017__','',
'__COT_PRIVATE_TEXT_00018__','',
'__COT_PRIVATE_TEXT_00019__','',
'__COT_PRIVATE_TEXT_00020__',
'|---|---:|---:|---:|---:|']
for c in cases:
    for arm in ('clean','error'):
        conds=['identity','all_graph_contextfree_V','marker_contextfree_V','endpoint_contextfree_V']
        v=data[c]['value'][arm]
        vals=[pct(value(c,arm,k)) if k in v['conditions'] or (c=='main' and arm=='clean' and k in main_roles['conditions']) else '__COT_PRIVATE_TEXT_00021__' for k in conds]
        lines.append('|'+names[c]+'/'+('baseline' if arm=='clean' else '__COT_PRIVATE_TEXT_00022__')+'|'+'|'.join(vals)+'|')
lines+=['','__COT_PRIVATE_TEXT_00023__','',
'__COT_PRIVATE_TEXT_00024__','',
'__COT_PRIVATE_TEXT_00025__',
'|---|---:|---:|---:|---:|']
for c in cases:
    for arm,layer in [('clean',4),('error',2)]:
        conds=[f'identity_L{layer}',f'visited_all_L{layer}',f'visited_current_L{layer}',f'visited_other_L{layer}']
        v=data[c]['value'][arm]
        vals=[pct(value(c,arm,k)) if k in v['conditions'] else '__COT_PRIVATE_TEXT_00026__' for k in conds]
        lines.append('|'+names[c]+'/'+('baseline' if arm=='clean' else '__COT_PRIVATE_TEXT_00027__')+f'/L{layer}|'+'|'.join(vals)+'|')
lines+=['','__COT_PRIVATE_TEXT_00028__','',
'__COT_PRIVATE_TEXT_00029__','',
'__COT_PRIVATE_TEXT_00030__','|---|---:|---:|']
for key,label in [('correct','__COT_PRIVATE_TEXT_00031__'),('first_legal','__COT_PRIVATE_TEXT_00032__'),('duplicate_fields','__COT_PRIVATE_TEXT_00033__'),('wrong_after_legal_first','__COT_PRIVATE_TEXT_00034__'),('duplicate_after_legal_first','__COT_PRIVATE_TEXT_00035__'),('unclosed','__COT_PRIVATE_TEXT_00036__')]:
    lines.append(f'|{label}|{fields["clean"]["counts"][key]}|{fields["error"]["counts"][key]}|')
lines+=['','__COT_PRIVATE_TEXT_00037__','',
'__COT_PRIVATE_TEXT_00038__','',
'__COT_PRIVATE_TEXT_00039__','',
'__COT_PRIVATE_TEXT_00040__','|---|---:|---:|---:|---:|---:|']
for c in cases[1:]:
    v=data[c]['coverage']
    lines.append('__COT_PRIVATE_TEXT_00041__')
lines+=['',
'__COT_PRIVATE_TEXT_00042__',
'',
'__COT_PRIVATE_TEXT_00043__',
'',
'__COT_PRIVATE_TEXT_00044__']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

fig,axes=plt.subplots(1,3,figsize=(16,4.4),layout='constrained')
x=np.arange(len(cases));labels=['Main\nN100','Deep\nN100','Wide\nN100','Larger\nN144','Hard DAG\nN100']
axes[0].plot(x,[attention(c,'clean',4,5)*100 for c in cases],'o-',label='Baseline L4')
axes[0].plot(x,[attention(c,'error',2,5)*100 for c in cases],'o-',label='Error-trained L2')
axes[0].set_title('Visited attention at candidate prediction');axes[0].set_ylabel('Attention mass (%)');axes[0].legend(fontsize=8)
for arm,label in [('clean','Baseline'),('error','Error-trained')]:
    axes[1].plot(x,[attention(c,arm,5,9)*100 for c in cases],'o-',label=label)
axes[1].set_title('L5 attention to eligible edge destinations');axes[1].set_ylabel('Attention mass (%)');axes[1].legend(fontsize=8)
for j,(cond,label) in enumerate([('identity_L2','Identity'),('all_graph_contextfree_V','Context-free graph V (L5)'),('visited_all_L2','Block visited (L2)')]):
    axes[2].bar(x+(j-1)*.23,[value(c,'error',cond) for c in cases],width=.23,label=label)
axes[2].set_title('Error-trained: local causal interventions');axes[2].set_ylabel('Legal next token, nonempty states (%)');axes[2].legend(fontsize=7)
for ax in axes:
    ax.set_xticks(x,labels);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Same frozen simple-graph checkpoints evaluated on harder graphs',fontsize=13)
fig.savefig(O/'key_results.png',dpi=180);plt.close(fig)
print('Wrote',O/'REPORT.md',O/'key_results.png')
