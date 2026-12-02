"""Combine completed old and new runs using the original frozen evaluation panels."""
import gzip
import json
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from setup_matrix import LEGACY, OLD, OUT, SIZES
from cot_navigation.data.shards import atomic_json

font_manager.fontManager.addfont(str(LEGACY/'paper_font.ttc'))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(LEGACY/'paper_font.ttc')).get_name(),
                     'pdf.fonttype':42,'axes.unicode_minus':False,'font.size':9,'axes.spines.right':False,'axes.spines.top':False})
FAMILY={'hard':'困难图','simple':'简单图'}
COLORS={3:'#2267a8',4:'#6081b2',5:'#ae795b',6:'#b25c1c',9:'#178162',12:'#8b4a97'}
METRICS={'accuracy':'答案准确率','valid_rate':'完整 CoT 合法率','recall':'召回率','f1':'F1','precision':'精确率','specificity':'特异度',
         'balanced_accuracy':'平衡准确率','answer_coverage':'有效答案覆盖率','tp':'TP / 全体','fn':'FN / 全体','fp':'FP / 全体','tn':'TN / 全体'}
ERROR_NAMES={'non_edge':'非边跳转','repeated_node':'重复访问','early_stop':'过早结束','wrong_start':'起点错误',
             'skipped_unexplored_branch':'跳过未探索分枝','candidate_mismatch':'候选集合错误','visited_mismatch':'已访问状态错误',
             'frontier_mismatch':'栈状态错误','wrong_action':'动作错误','malformed_action':'动作格式错误','push_not_first_candidate':'未选首候选',
             'continued_after_exhaustion':'搜索耗尽后继续','non_node_token':'非节点符号','goal_stop_error':'目标停止错误','unfinished_record':'记录未完成'}

def flatten(row):
    s=row['strata']['all']
    values={key:s[key]/s['n'] if key in ('tp','fn','fp','tn') else s[key] for key in METRICS}
    for k in ['first_step','first_token']: values[k]=s[k]['median']
    values.update({'err_'+k:v/s['n'] for k,v in s['error_types'].items()})
    return {**{k:row[k] for k in ['train_family','test_family','protocol','pool','depth','seed','step','panel','n_nodes','kind']},**values}

def page(doc,folder,rows,key,axis,title,metrics,ticks=None,percent=True):
    available={r[key] for r in rows}
    values=[v for v in ticks if v in available] if ticks else sorted(available)
    by_key={(r['depth'],r['seed'],r[key]):r for r in rows}
    assert len(by_key)==len(rows)
    cols=min(4,len(metrics))
    nrows=(len(metrics)+cols-1)//cols
    fig,axs=plt.subplots(nrows,cols,figsize=(max(7,3.45*cols),2.75*nrows+1),squeeze=False)
    x=np.arange(len(values)) if ticks else np.array(values)
    for (metric,label),ax in zip(metrics.items(),axs.flat):
        for depth in sorted({r['depth'] for r in rows}):
            def value(seed,v):
                r=by_key.get((depth,seed,v))
                return None if r is None else r.get(metric,0 if metric.startswith('err_') else None)
            a=np.array([[value(s,v) for s in range(4)] for v in values],dtype=float)*(100 if percent else 1)
            ax.plot(x,a.mean(axis=1),color=COLORS[depth],marker='o',lw=1.4,ms=3,label=f'L{depth}')
            ax.fill_between(x,a.min(axis=1),a.max(axis=1),color=COLORS[depth],alpha=.13,linewidth=0)
        ax.set(title=label+('（%）' if percent else ''),xlabel=axis)
        if ticks:ax.set_xticks(x,[ticks[v] for v in values])
        if percent and not metric.startswith('err_'):ax.set_ylim(-2,102)
        if metric in ('train_loss',):ax.set_yscale('log')
        ax.grid(axis='y',alpha=.2)
    for ax in list(axs.flat)[len(metrics):]:ax.remove()
    fig.suptitle(title,fontsize=14)
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=len(handles),loc='upper center',bbox_to_anchor=(.5,.945),frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    doc.savefig(fig)
    fig.savefig(folder/(title+'.png'),dpi=155)
    plt.close(fig)

def training_rows(jobs):
    import pathlib
    rows=[]
    for j in jobs:
        p=pathlib.Path(j['output'])
        f,proto,depth,seed,pool=j['name'].split('/')
        logs={}
        for line in (p/'metrics.jsonl').read_text().splitlines():
            v=json.loads(line)
            if 'total_loss' in v: logs[v['step']]=v['total_loss']
        history=sorted(logs)
        for step in range(40000,300001,10000):
            file=(p/'eval'/f'free_{step:08d}.json') if step>40000 else next((p/'eval').glob('panel_00040000_*_n64_*.json'))
            v=json.loads(file.read_text())
            window=[logs[t] for t in history if step-2100<t<=step]
            assert window and v['overall']['n']==512
            rows.append(dict(train_family=f,protocol=proto,pool=pool,depth=int(depth[1:]),seed=int(seed[1:]),step=step//1000,
                             train_loss=np.mean(window),accuracy=v['overall']['answer_accuracy'],valid_rate=v['semantic']['valid_rate']))
    return rows

def render(rows,jobs,dest):
    dest.mkdir(parents=True,exist_ok=True)
    from contextlib import ExitStack
    smooth=training_rows(jobs)
    with ExitStack() as stack:
        docs={}
        for name in ['训练数据量','训练过程','训练步数','图规模','图结构','结构OOD','首错位置','首错类型']:
            folder=dest/name;folder.mkdir(exist_ok=True)
            doc=stack.enter_context(PdfPages(dest/(name+'.pdf')))
            docs[name]=(doc,folder)
        def emit(name,*args,**kwargs):
            doc,folder=docs[name]
            page(doc,folder,*args,**kwargs)
        for f in FAMILY:
            for proto in ('dfs_nodes','dfs_state'):
                sub=[r for r in rows if r['train_family']==f and r['protocol']==proto]
                title=FAMILY[f]+' · DFS '+('Node' if proto=='dfs_nodes' else 'State')
                own=[r for r in sub if r['panel']==f+'_n64']
                if f=='hard':
                    data=[dict(r,size=SIZES[r['pool']]) for r in own if r['step']==300000]
                    emit('训练数据量',data,'size','每规模可用查询数',title+' · N64 · 300k',METRICS,ticks={v:f'{v//1024}K' for v in SIZES.values()})
                for pool in sorted({r['pool'] for r in own}):
                    it=[dict(r,k=r['step']//1000) for r in own if r['pool']==pool]
                    caption=title+f' · {SIZES[pool]//1024}K 池 · N64'
                    emit('训练步数',it,'k','全局训练步数（千）',caption,METRICS)
                    hist=[r for r in smooth if (r['train_family'],r['protocol'],r['pool'])==(f,proto,pool)]
                    emit('训练过程',hist,'step','全局训练步数（千）',caption+' · 损失',{'train_loss':'训练总损失'},percent=False)
                    emit('训练过程',hist,'step','全局训练步数（千）',caption+' · 验证',{'accuracy':'N64 验证准确率','valid_rate':'N64 验证合法率'})
                end=[r for r in sub if r['step']==300000 and r['pool']=='large']
                for test in FAMILY:
                    size=[r for r in end if r['test_family']==test]
                    caption=title+'训练 · '+FAMILY[test]+'测试 · 大池 300k'
                    emit('图规模',size,'n_nodes','测试节点数',caption,METRICS)
                    emit('首错位置',size,'n_nodes','测试节点数',caption,{'first_token':'首错 token 位置中位数','first_step':'首错搜索步中位数'},percent=False)
                    errors=sorted({k for r in size for k in r if k.startswith('err_')})
                    emit('首错类型',size,'n_nodes','测试节点数',caption,{k:ERROR_NAMES.get(k[4:],k[4:]) for k in errors})
                for n in (64,100):
                    basic=[r for r in end if r['kind']=='basic' and r['n_nodes']==n]
                    caption=title+f'训练 · N{n}'+(' 规模外推' if n==100 else '')+' · 大池 300k'
                    emit('图结构',basic,'test_family','测试图结构',caption,METRICS,ticks={'simple':FAMILY['simple'],'hard':FAMILY['hard']})
                    for suffix,regime in [('', '常规'),('_dense','高密度')]:
                        labs={'layered'+suffix:'分层 DAG','random'+suffix:'随机 DAG'}
                        struct=[r for r in end if r['test_family'] in labs and r['n_nodes']==n]
                        emit('结构OOD',struct,'test_family','测试图结构',caption+' · '+regime,METRICS,ticks=labs)

def main():
    dest=OUT/'paper_results'
    dest.mkdir(exist_ok=True)
    old=json.load(gzip.open(OLD/'paper_results/matrix_complete.json.gz','rt'))
    rows=[flatten(r) for r in old['rows']]
    assert len(rows)==13056
    del old
    for host in (0,1):
        with gzip.open(OUT/f'host{host}_evaluated.jsonl.gz','rt') as stream:
            rows.extend(flatten(json.loads(line)) for line in stream)
    jobs=[j for root in (OLD,OUT) for j in json.loads((root/'manifest.json').read_text())['jobs']]
    assert len(jobs)==240 and len(rows)==32640
    keys=['train_family','protocol','pool','depth','seed','step','panel']
    assert len({tuple(r[k] for k in keys) for r in rows})==len(rows)
    with gzip.open(dest/'metrics.jsonl.gz','wt') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    render(rows,jobs,dest)
    atomic_json(dest/'COMPLETE.json',dict(models=len(jobs),panels=len(rows),depths=list(COLORS),shade='seed_min_max'))

if __name__=='__main__': main()
