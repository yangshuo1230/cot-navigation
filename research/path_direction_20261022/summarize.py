"""Compact figures/report and independent graph/metric verification."""
from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def bfs(adj,s):
    seen={s};todo=[s]
    for u in todo:
        for v in adj[u]:
            if v not in seen:seen.add(v);todo.append(v)
    return seen

def enrich(setting):
    p=HERE/f'{setting}.json';r=json.loads(p.read_text())
    cfg=load_config([Path(r['manifest']['run'])/'resolved_config.yaml'])
    tok=Tokenizer.from_config(cfg);world=ParametricWorld(Path(cfg.data.root)/'main-seed0')
    adj=world.adj();nodes=world.node_vocab_ids(tok);inv={int(v):i for i,v in enumerate(nodes)}
    reach=np.eye(100,dtype=bool)
    assert all(v>u for u in range(100) for v in adj[u])
    for u in reversed(range(100)):
        for v in adj[u]:reach[u]|=reach[v]
    for u in range(100):assert set(np.flatnonzero(reach[u]))==bfs(adj,u)
    first=[]
    for line in gzip.open(OLD/f'{setting}_path_queries.jsonl.gz','rt'):
        row=json.loads(line)
        if row['split']!=2 or row['label']!=1 or len(row['trace'])<2:continue
        u=row['source'];t=row['target'];v=inv.get(row['trace'][1],-1)
        assert inv[row['trace'][0]]==u
        good={v for v in adj[u] if reach[v,t]}
        if not good or len(good)==len(adj[u]):continue
        first.append(dict(q=row['query_ids'],u=u,t=t,v=v,good=good,correct=v in good,trace=row['trace'],pred=row['pred']))
    pair_queries=set();bad_queries=set();badexamples=[];pair_count=0
    for a,b in itertools.combinations(first,2):
        if a['u']!=b['u'] or a['good']&b['good']:continue
        pair_count+=1;pair_queries|={a['q'],b['q']}
        for z in (a,b):
            if not z['correct']:
                bad_queries.add(z['q'])
                if len(badexamples)<5 and not any(e['query']==z['q'] for e in badexamples):
                    badexamples.append(dict(query=z['q'],current=tok.name(nodes[z['u']]),target=tok.name(nodes[z['t']]),
                        useful=[tok.name(nodes[v]) for v in sorted(z['good'])],chosen=tok.name(nodes[z['v']]),
                        generated=tok.decode(z['trace']),final_pred=z['pred']))
    assert pair_count==r['target_pairs']['n']
    r['target_pairs'].update(unique_queries=len(pair_queries),unique_wrong_queries=len(bad_queries),
        first_mixed_test_queries=len(first),first_mixed_correct=sum(z['correct'] for z in first),
        failure_examples=badexamples,warning='Pairs share sources and queries; pair percentages are descriptive, not independent samples.')
    # Numerical/causal-capture validation: observation hooks have no output effect.
    assert r['observation_hooks_vs_native']['max_abs_logit_difference']==0
    assert abs(linear.auc([0,1],[0,0])-.5)<1e-12
    check=ranking(np.array([[1,0,0]]),np.array([[2,1,0]]))
    assert check['auc']==1 and check['top1_hit']==1
    r['verification']=dict(reachability='reverse DP equals independent BFS for all 100 sources',
        pair_counts_reconstructed=True,observer_exactly_preserves_native_logits=True,
        attention='reconstructed QK weights from native SDPA inputs; train-only exact-distance centering',
        replay_warning='Full-sequence BF16 replay and cached free generation differ slightly; saved native tokens define behavioral choices.')
    write(p,r);return r

def fmt(x):return f'{100*x:.1f}%'

def main():
    results={s:enrich(s) for s in ('simple','hard')}
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for row,(setting,r) in enumerate(results.items()):
        ax=axes[row,0];sub=r['sublayer_logit_lens'];xx=np.arange(13)
        ax.plot(xx,[z['successor_node_conditional_mass'] for z in sub],'o-',label='Mass on true successors (node-conditioned)')
        ax.plot(xx,[z['useful_within_successors']['top1_hit'] for z in sub],'s-',label='Useful next choice within successors')
        ax.axhline(sub[-1]['useful_within_successors']['random_top1'],ls=':',color='grey',label='Uniform successor choice')
        ax.set(xticks=xx,xticklabels=['E']+[s for l in range(1,7) for s in (f'A{l}',f'F{l}')],ylim=(-.03,1.04),title=f'{setting}: trained output head, no probe fit',ylabel='Probability mass / hit rate')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        ax=axes[row,1];features=r['probes']['query_split']['features']
        ax.plot(range(7),[z['within_successors']['auc'] for z in features['residual']['useful']['layers']],'o-',label='Residual useful-successor probe')
        for color,(name,label) in zip(('tab:orange','tab:green','tab:red'),[('current_embedding','Current embedding'),('target_embedding','Target embedding'),('random_target_embedding','Random target identity')]):
            ax.axhline(features[name]['useful']['layers'][0]['within_successors']['auc'],ls='--',color=color,label=label)
        ax.set(xticks=range(7),xticklabels=['E']+[f'L{l}' for l in range(1,7)],ylim=(.45,1.02),title=f'{setting}: useful vs dead REAL successors',ylabel='Macro decision AUROC')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(HERE/'next_node_stages.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for row,(setting,r) in enumerate(results.items()):
        group=r['attention']['groups']['mixed_useful_dead']
        for col,(key,title) in enumerate([('raw_mass','Raw attention mass'),('distance_centered_mass','Distance-centered mass (signed)')]):
            ax=axes[row,col];a=np.asarray(group[key]);lo,hi=(0,1) if col==0 else (-.9,.9)
            im=ax.imshow(a,vmin=lo,vmax=hi,cmap='viridis' if col==0 else 'RdBu_r',aspect='auto')
            ax.set(xticks=range(6),xticklabels=['syntax','source','target','bar','past path','current'],yticks=range(6),yticklabels=[f'L{i}' for i in range(1,7)],title=f'{setting}: {title}')
            for i in range(6):
                for j in range(6):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(a[i,j])>.5 else 'black')
            fig.colorbar(im,ax=ax,shrink=.8)
    fig.savefig(HERE/'attention_roles.png',dpi=170);plt.close(fig)
    lines=['__COT_PRIVATE_TEXT_00000__','',
        '__COT_PRIVATE_TEXT_00001__',
        '', '__COT_PRIVATE_TEXT_00002__','',
        '__COT_PRIVATE_TEXT_00003__',
        '', '__COT_PRIVATE_TEXT_00004__',
        '', '__COT_PRIVATE_TEXT_00005__','',
        '__COT_PRIVATE_TEXT_00006__','',
        '__COT_PRIVATE_TEXT_00007__','|---|---|---:|---:|']
    for setting,r in results.items():
        for i in (0,1,2,3,4,6,8,12):
            z=r['sublayer_logit_lens'][i];lines.append('__COT_PRIVATE_TEXT_00008__')
    lines+=['','__COT_PRIVATE_TEXT_00009__','',
        '__COT_PRIVATE_TEXT_00010__',
        '', '__COT_PRIVATE_TEXT_00011__',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for setting,r in results.items():
        f=r['probes']['query_split']['features'];ss=f['residual']['successor']['layers'];uu=f['residual']['useful']['layers']
        values=[fmt(ss[0]['recall_at_true_k']),fmt(ss[6]['recall_at_true_k'])]+[f"{uu[l]['within_successors']['auc']:.3f}" for l in (0,2,4,6)]+[f"{f[n]['useful']['layers'][0]['within_successors']['auc']:.3f}" for n in ('target_embedding','random_target_embedding')]
        lines.append('| '+setting+' | '+' | '.join(values)+' |')
    lines+=['',
        '__COT_PRIVATE_TEXT_00012__',
        '', '__COT_PRIVATE_TEXT_00013__','|---|---:|---:|---:|']
    for setting,r in results.items():
        q=r['probes']['query_split'];h=r['probes']['query_and_current_heldout']
        lines.append('__COT_PRIVATE_TEXT_00014__')
    lines+=['','__COT_PRIVATE_TEXT_00015__','',
        '__COT_PRIVATE_TEXT_00016__','']
    for setting,r in results.items():
        a=r['attention']['groups']['mixed_useful_dead'];raw=np.asarray(a['raw_mass']);cen=np.asarray(a['distance_centered_mass'])
        lines.append('__COT_PRIVATE_TEXT_00017__')
    lines+=['','__COT_PRIVATE_TEXT_00018__','',
        '__COT_PRIVATE_TEXT_00019__','',
        '__COT_PRIVATE_TEXT_00020__','']
    for setting,r in results.items():
        p=r['target_pairs'];lines.append('__COT_PRIVATE_TEXT_00021__')
        for e in p['examples'][:1]:lines.append('__COT_PRIVATE_TEXT_00022__')
        for e in p['failure_examples'][:2]:lines.append('__COT_PRIVATE_TEXT_00023__')
    lines+=['','__COT_PRIVATE_TEXT_00024__','']
    for setting,r in results.items():
        lines.append('__COT_PRIVATE_TEXT_00025__')
    lines+=['',
        '__COT_PRIVATE_TEXT_00026__',
        '', '__COT_PRIVATE_TEXT_00027__',
        '', '__COT_PRIVATE_TEXT_00028__',
        '', '__COT_PRIVATE_TEXT_00029__']
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':main()
