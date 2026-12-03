'__COT_PRIVATE_TEXT_00000__'
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

P=Path(__file__).resolve().parent
TASKS=[
    ('n16','__COT_PRIVATE_TEXT_00001__',0.),
    ('n24','__COT_PRIVATE_TEXT_00002__',1.),
    ('n32','__COT_PRIVATE_TEXT_00003__',2.),
    ('n36','__COT_PRIVATE_TEXT_00004__',3.),
    ('n64','__COT_PRIVATE_TEXT_00005__',4.),
    ('main','__COT_PRIVATE_TEXT_00006__',5.),
    ('deep','__COT_PRIVATE_TEXT_00007__',6.4),
    ('wide','__COT_PRIVATE_TEXT_00008__',7.4),
    ('larger','__COT_PRIVATE_TEXT_00009__',8.8),
    ('hard_dag','__COT_PRIVATE_TEXT_00010__',10.2),
]


def load_data():
    output=[]
    for case,label,x in TASKS:
        pair=[]
        for arm in ('clean','error'):
            if case in ('n16','n24','n32','n36'):
                path=P.parent/'accuracy_source_20261023/small'/f'dfs_{arm}_{case}.json'
            elif case=='main':
                path=P.parent/'accuracy_source_20261023/strict'/f'dfs_{arm}_main.json'
            elif case=='hard_dag':
                path=P/'hard_retest'/f'simple_{arm}_navigation.json'
            else:
                path=P/'task_comparison/batch16_audits'/f'dfs_{arm}_{case}.json'
            d=json.loads(path.read_text(encoding='utf-8'));rows=d['rows']
            assert d['batch_size']==16 and len(rows)==256 and len({r['query_id'] for r in rows})==256,path
            assert all(r.get('matches_saved',True) for r in rows),f'Answer drift: {path}'
            if 'finished' in d:assert d['finished'],path
            legal=[bool(r['effective_prefix_valid'] and r['terminal'] in ('FOUND','EXHAUST')) for r in rows]
            pair.append(dict(model=arm,n=len(rows),correct=sum(r['correct'] for r in rows),legal=sum(legal),
                legal_wrong_answer=sum(valid and not r['correct'] for valid,r in zip(legal,rows)),
                ids=[r['query_id'] for r in rows],labels=[r['label'] for r in rows],source=str(path),
                checkpoint=d.get('checkpoint',d.get('metadata',{}).get('checkpoint')),
                expected_checkpoint='full_l16/checkpoints/latest.pt' if arm=='clean' else 'p30_l16/checkpoints/latest.pt'))
            assert pair[-1]['checkpoint'].replace('\\','/').endswith(pair[-1]['expected_checkpoint']),path
        assert pair[0]['ids']==pair[1]['ids'] and pair[0]['labels']==pair[1]['labels'],case
        for item in pair:item.pop('ids');item.pop('labels')
        output.append(dict(task=case,label=label,x=x,models=pair))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=P/'task_comparison')
    args=parser.parse_args();args.out_dir.mkdir(exist_ok=True,parents=True)
    data=load_data()
    fonts={f.name for f in font_manager.fontManager.ttflist}
    chosen=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in fonts),None)
    if not chosen:raise RuntimeError('A Chinese font is required')
    plt.rcParams.update({'font.family':chosen,'axes.unicode_minus':False,'svg.fonttype':'path'})
    positions=np.array([d['x'] for d in data]);colors=['#3077B5','#E98B2A']
    for metric,title,filename in [('correct','__COT_PRIVATE_TEXT_00011__','answer_accuracy_by_task'),
                                 ('legal','__COT_PRIVATE_TEXT_00012__','cot_legality_by_task')]:
        fig,ax=plt.subplots(figsize=(19,7.2))
        fig.subplots_adjust(left=.058,right=.985,bottom=.30,top=.77)
        for mi,legend in enumerate(('__COT_PRIVATE_TEXT_00013__','__COT_PRIVATE_TEXT_00014__')):
            ys=np.array([d['models'][mi][metric]/d['models'][mi]['n']*100 for d in data])
            xs=positions+(mi-.5)*.35
            ax.bar(xs,ys,width=.32,color=colors[mi],label=legend,zorder=3)
            for x,y in zip(xs,ys):ax.text(x,y+1.3,f'{y:.2f}%',ha='center',va='bottom',fontsize=9)
        ax.set_ylim(0,112);ax.set_yticks(range(0,101,20));ax.set_yticklabels([f'{n}%' for n in range(0,101,20)],fontsize=11)
        ax.set_xlim(-.7,10.9);ax.set_xticks(positions,[d['label'] for d in data],fontsize=10)
        ax.tick_params(axis='both',length=0,pad=9)
        ax.grid(axis='y',color='#DEE4EA',linewidth=.8,zorder=0)
        ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#C8D0D9')
        for boundary in (5.7,8.1,9.5):ax.axvline(boundary,color='#CBD3DD',linestyle='--',linewidth=1,zorder=1)
        for a,b,text in [(-.5,5.5,'__COT_PRIVATE_TEXT_00015__'),(5.95,7.85,'__COT_PRIVATE_TEXT_00016__'),(8.3,9.3,'__COT_PRIVATE_TEXT_00017__'),(9.7,10.7,'__COT_PRIVATE_TEXT_00018__')]:
            ax.text((a+b)/2,1.035,text,transform=ax.get_xaxis_transform(),ha='center',fontsize=11,color='#56616F')
        deltas=[]
        for x,d in zip(positions,data):
            diff=(d['models'][1][metric]-d['models'][0][metric])/256*100;deltas.append(diff)
            ax.text(x,-.315,f'{diff:+.2f}',transform=ax.get_xaxis_transform(),ha='center',fontsize=10,
                    color='#26734D' if diff>0 else '#B3473E' if diff<0 else '#65717E')
        fig.text(.018,.147,'__COT_PRIVATE_TEXT_00019__',fontsize=9,color='#65717E')
        fig.suptitle('__COT_PRIVATE_TEXT_00020__'+title,fontsize=22,fontweight='bold',y=.975)
        fig.text(.5,.91,'__COT_PRIVATE_TEXT_00021__',ha='center',fontsize=12,color='#56616F')
        fig.legend(loc='upper center',bbox_to_anchor=(.5,.875),ncol=2,frameon=False,fontsize=12)
        if metric=='correct':
            definition='__COT_PRIVATE_TEXT_00022__'
        else:
            definition='__COT_PRIVATE_TEXT_00023__'
        fig.text(.058,.09,definition,fontsize=10.5,color='#46515F')
        fig.text(.058,.04,'__COT_PRIVATE_TEXT_00024__',fontsize=10.5,color='#65717E')
        for ext in ('png','svg'):fig.savefig(args.out_dir/(filename+'.'+ext),dpi=180,facecolor='white')
        plt.close(fig)
    (args.out_dir/'metrics.json').write_text(json.dumps(dict(tasks=data,
        definition='CoT validity is checked independently of final answer; complete effective semantic DFS with cancellations',
        n_per_task=256,batch_size=16,checkpoint='last200k'),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Rendered two figures for',len(data),'paired DFS tasks.')
    for d in data:print(d['task'],[(m['correct'],m['legal']) for m in d['models']])


if __name__=='__main__':main()
