"""Make one key figure and an explicit-scope, reproducible report."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
names=['simple_fixed','simple_context','hard_fixed','hard_context']
runs={name:json.loads((HERE/f'{name}.json').read_text()) for name in names}
labels=['Input graph','Input query/world','Current stack','Current visited','Current delimiters','Previous record','Older CoT']
indices=[0,1,2,3,5,6,7]
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for ax,name in zip(axes.flat,names):
    r=runs[name];v=np.asarray(r['reference']['roles']['candidate_nonempty']['raw_mass'])
    a=100*v[:,indices].T
    im=ax.imshow(a,cmap='YlOrRd',vmin=0,vmax=100,aspect='auto')
    ax.set(xticks=np.arange(6),xticklabels=[f'L{i}' for i in range(1,7)],yticks=np.arange(7),yticklabels=labels,
           title=f"{name.replace('_',' ').title()} (best step {r['step']//1000}k)")
    for y in range(7):
        for x in range(6):
            if a[y,x]>=5:ax.text(x,y,f'{a[y,x]:.0f}',ha='center',va='center',fontsize=9,color='white' if a[y,x]>65 else 'black')
fig.colorbar(im,ax=axes.ravel().tolist(),label='Attention mass (%)',shrink=.8)
fig.suptitle('__COT_PRIVATE_TEXT_00000__',fontsize=14)
fig.savefig(HERE/'dfs_attention_comparison.png',dpi=180);fig.savefig(HERE/'dfs_attention_comparison.pdf');plt.close(fig)

lines=['__COT_PRIVATE_TEXT_00001__','',
       '__COT_PRIVATE_TEXT_00002__','',
       '__COT_PRIVATE_TEXT_00003__','',
       '__COT_PRIVATE_TEXT_00004__','',
       '__COT_PRIVATE_TEXT_00005__','|---|---|---:|---:|',
       '__COT_PRIVATE_TEXT_00006__','__COT_PRIVATE_TEXT_00007__',
       '__COT_PRIVATE_TEXT_00008__','__COT_PRIVATE_TEXT_00009__','',
       '__COT_PRIVATE_TEXT_00010__','',
       '__COT_PRIVATE_TEXT_00011__','',
       '__COT_PRIVATE_TEXT_00012__','',
       '__COT_PRIVATE_TEXT_00013__',
       '__COT_PRIVATE_TEXT_00014__',
       '__COT_PRIVATE_TEXT_00015__',
       '__COT_PRIVATE_TEXT_00016__',
       '__COT_PRIVATE_TEXT_00017__',
       '__COT_PRIVATE_TEXT_00018__',
       '__COT_PRIVATE_TEXT_00019__','',
       '__COT_PRIVATE_TEXT_00020__','',
       '__COT_PRIVATE_TEXT_00021__',
       '|---|---|---:|---:|---:|---:|---|']
for name,layer in [('simple_fixed',3),('simple_fixed',5),('hard_fixed',2),('simple_context',4),('simple_context',6),('hard_context',4),('hard_context',6)]:
    r=runs[name];a=r['reference']['roles']['candidate_nonempty']['raw_mass'][layer-1]
    b=r['native_legal_prefix']['roles']['candidate_nonempty']['raw_mass'][layer-1]
    lines.append('__COT_PRIVATE_TEXT_00022__')
lines += ['', '__COT_PRIVATE_TEXT_00023__','',
          '__COT_PRIVATE_TEXT_00024__','',
          '__COT_PRIVATE_TEXT_00025__','',
          '__COT_PRIVATE_TEXT_00026__','|---|---:|']
for name,layer,k in [('simple_fixed',4,8),('simple_fixed',5,10),('hard_fixed',2,8),('simple_context',4,10),('hard_context',4,8)]:
    value=runs[name]['reference']['roles']['candidate_nonempty']['distance_centered_density'][layer-1][k]
    role='__COT_PRIVATE_TEXT_00027__' if k==8 else '__COT_PRIVATE_TEXT_00028__'
    lines.append(f'|{name} L{layer} {role}|{value:+.4f}|')
lines += ['', '__COT_PRIVATE_TEXT_00029__','',
          '__COT_PRIVATE_TEXT_00030__','',
          '__COT_PRIVATE_TEXT_00031__']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Wrote report and one figure')
