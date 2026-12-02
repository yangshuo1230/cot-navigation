"""Chinese paper-style static figures. Does not read or write any HTML."""
import argparse,collections,csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager

STEPS=[40000,50000,60000,80000,120000,160000,220000,300000]
COLORS=['#9b9b9b','#56b4e9','#0072b2','#009e73','#e6ab02','#e69f00','#cc79a7','#b13e39']
FAMILY={'simple':'简单图','hard':'困难图','layered':'分层图·常规','layered_dense':'分层图·高分枝','random':'随机图·常规','random_dense':'随机图·高分枝'}
ERR={'candidate_mismatch':'候选集合错误','frontier_mismatch':'栈状态错误','visited_mismatch':'已访问集合错误','wrong_action':'动作错误','push_not_first_candidate':'未选择首候选','malformed_action':'动作格式错误','unfinished_record':'记录未完成','non_edge':'非边跳转','skipped_unexplored_branch':'跳过未探索分枝','repeated_node':'重复访问','wrong_start':'起点错误','goal_stop_error':'目标停止错误','continued_after_exhaustion':'耗尽后继续','terminal_inconsistent':'终态矛盾','early_stop':'过早停止','non_node_token':'非法节点符号','unknown':'未知'}
def configure(font):
    font_manager.fontManager.addfont(str(font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'grid.alpha':.22,'grid.linewidth':.5,'lines.linewidth':1.4,'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,'savefig.facecolor':'white'})
def value(r,k):
    s=r['strata']['all']
    if k in ['tp','tn','fp','fn']:return s[k]/s['n']
    if k=='invalid':return (s['invalid_positive']+s['invalid_negative'])/s['n']
    if k.startswith('positive:'):return r['strata']['positive'][k.split(':')[1]]
    if k.startswith('negative:'):return r['strata']['negative'][k.split(':')[1]]
    if k.startswith('fits:'):return r['strata']['reference_fits'][k.split(':')[1]]
    if k.startswith('position:'):return s[k.split(':')[1]]['mean']
    if k.startswith('type:'):return s['error_types'].get(k.split(':')[1],0)/s['n']
    if k.startswith('composition:'):return s['error_types'].get(k.split(':')[1],0)/s['error_count'] if s['error_count'] else None
    return s[k]
def curves(rows,metrics,title,percent=True,cols=3):
    nr=math.ceil(len(metrics)/cols);fig,axes=plt.subplots(nr,cols,figsize=(4*cols,2.6*nr),squeeze=False,layout='constrained')
    present=sorted({r['step'] for r in rows});ns=sorted({r['n_nodes'] for r in rows})
    for ax,(key,label) in zip(axes.flat,metrics):
        for step in present:
            rr=sorted([r for r in rows if r['step']==step],key=lambda x:x['n_nodes'])
            yy=[value(r,key) for r in rr];xx=[r['n_nodes'] for r in rr]
            yy=[np.nan if y is None else y*(100 if percent else 1) for y in yy]
            ax.plot(xx,yy,color=COLORS[STEPS.index(step)],marker='o',ms=3,label=f't={(step-40000)//1000}k')
        ax.set_title(label);ax.set_xlabel('图节点数 N');ax.set_xticks(ns);ax.grid(axis='y')
        ax.set_ylabel('比例（%）' if percent else '条件均值')
        if percent:ax.set_ylim(-2,102)
        else:ax.set_ylim(bottom=0);ax.margins(y=.1)
        if len(ns)>2 and ns[-1]>64:ax.axvspan(64.5,ns[-1]+2,color='#eeeeee',zorder=-2);ax.set_xlim(min(ns)-2,max(ns)+2)
    for ax in list(axes.flat)[len(metrics):]:ax.remove()
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=8,frameon=False,fontsize=8)
    fig.suptitle(title+'\n独立测试集；t = 全局步数 − 40k；缺失评测不补点',fontsize=11)
    return fig
def confusion(rows,title):
    steps=sorted({r['step'] for r in rows});ns=sorted({r['n_nodes'] for r in rows})
    fig,axs=plt.subplots(len(steps),len(ns),figsize=(2.25*len(ns),2.25*len(steps)+.6),squeeze=False,layout='constrained')
    lookup={(r['step'],r['n_nodes']):r for r in rows}
    for i,step in enumerate(steps):
        for j,n in enumerate(ns):
            ax=axs[i,j];r=lookup.get((step,n))
            if r is None:ax.axis('off');continue
            s=r['strata']['all'];a=np.array([[s['tp'],s['fn']],[s['fp'],s['tn']]])
            ax.imshow(a/s['n']*100,vmin=0,vmax=50,cmap='Blues')
            for u,v in np.ndindex(2,2):ax.text(v,u,f"{[['TP','FN'],['FP','TN']][u][v]} {a[u,v]}\n{a[u,v]/s['n']*100:.1f}%",ha='center',va='center',fontsize=8,color='white' if a[u,v]/s['n']>.28 else '#183348')
            ax.set_xticks([0,1],['预测是','预测否']);ax.set_yticks([0,1],['实际是','实际否']);ax.tick_params(length=0,labelsize=7)
            ax.set_title(f"N{n} · t={(step-40000)//1000}k",fontsize=9)
            ax.set_xlabel(f"无效答案：正 {s['invalid_positive']} / 负 {s['invalid_negative']}",fontsize=7)
    fig.suptitle(title+'\n四相百分比分母为全体 1,024 题；无效答案列于矩阵外',fontsize=11)
    return fig
def render_job(job,rows,out):
    folder=out/'figures'/('数据量矩阵' if rows[0]['pool']!='large' else '主矩阵')/Path(job)
    folder.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(json.dumps([(r['panel'],r['step'],r['receipt_sha']) for r in rows],sort_keys=True).encode()).hexdigest()
    stamp=folder/'render_identity.txt'
    if stamp.exists() and stamp.read_text()==signature:return
    tmp=folder/'结果图.tmp.pdf'
    with PdfPages(tmp) as pdf:
        for family in FAMILY:
            rr=[r for r in rows if r['test_family']==family]
            if not rr:continue
            base=f"训练：{FAMILY[rr[0]['train_family']]} · {'State' if rr[0]['protocol']=='dfs_state' else 'Node'} · L{rr[0]['depth']} · seed {rr[0]['seed']} · {rr[0]['pool']}池｜测试：{FAMILY[family]}"
            specs=[('分类指标', [('accuracy','完整准确率'),('precision','Precision（有效二元输出）'),('recall','Recall（有效正类）'),('f1','F1（有效二元输出）'),('specificity','Specificity（有效负类）'),('balanced_accuracy','Balanced accuracy'),('all_positive_support_recall','全部正例召回'),('all_negative_support_specificity','全部负例特异度'),('answer_coverage','有效答案覆盖率')],True),
                   ('四相比例',[('tp','TP / 全体'),('tn','TN / 全体'),('fp','FP / 全体'),('fn','FN / 全体'),('invalid','无效答案 / 全体'),('accuracy','完整准确率')],True),
                   ('CoT合法率',[('valid_rate','全体 CoT 合法率'),('positive:valid_rate','正例 CoT 合法率'),('negative:valid_rate','负例 CoT 合法率'),('joint_rate','答案与轨迹联合正确率'),('fits:valid_rate','完整参考可容纳子集合法率'),('reference_budget_exceeded','完整参考超预算占比'),('budget_terminated','生成预算终止占比'),('invalid_trace_correct_answer','轨迹非法但答案正确 / 全体'),('valid_given_correct','答案正确条件下轨迹合法率')],True),
                   ('首错位置',[('position:first_token','首错 token 位置（从 1 起）'),('position:first_step','首错搜索步（从 1 起）'),('position:relative_first_token','首错 token / 完整参考 CoT 长度')],False)]
            fig=confusion(rr,base);pdf.savefig(fig)
            if family==rr[0]['train_family']:fig.savefig(folder/'四相矩阵.png',dpi=180)
            plt.close(fig)
            for name,metrics,pct in specs:
                title=base
                if name=='首错位置':title+='\n仅算法/格式首错样本；预算先终止单列；分母与四分位数见统计 JSON'
                fig=curves(rr,metrics,title,pct);pdf.savefig(fig)
                if family==rr[0]['train_family']:fig.savefig(folder/(name+'.png'),dpi=180)
                plt.close(fig)
            kinds=sorted({k for r in rr for k in r['strata']['all']['error_types']})
            for start in range(0,len(kinds),9):
                kk=kinds[start:start+9]
                metrics=[('type:'+k,ERR.get(k,k)+' / 全体') for k in kk]
                if start==0:metrics += [('first_budget_rate','预算先终止 / 全体'),('unknown_rate','未归类 / 全体')]
                fig=curves(rr,metrics,base+'\n互斥首错类型；分母为全体查询');pdf.savefig(fig)
                if family==rr[0]['train_family']:fig.savefig(folder/f'首错类型_{start//9+1}.png',dpi=180)
                plt.close(fig)
                fig=curves(rr,[('composition:'+k,ERR.get(k,k)) for k in kk],base+'\n首错组成比；分母为算法/格式首错数，排除预算先终止');pdf.savefig(fig);plt.close(fig)
    tmp.replace(folder/'结果图.pdf');stamp.write_text(signature)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--font',type=Path,required=True);ap.add_argument('--overview-only',action='store_true');a=ap.parse_args();configure(a.font)
    out=a.root/'paper_results';d=json.loads((out/'results.json').read_text());rows=d['rows']
    # Machine-readable complete metric tables preserve every seed/class/panel/step.
    tab=[]
    for r in rows:
        for label,s in r['strata'].items():
            tab.append({**{k:r[k] for k in ['job','train_family','protocol','depth','seed','pool','step','main_iter','panel','test_family','n_nodes']},'class_or_subset':label,**{k:v for k,v in s.items() if not isinstance(v,dict)}})
    if tab:
        with (out/'指标汇总.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
    if not a.overview_only:
        grouped=collections.defaultdict(list)
        for r in rows:grouped[r['job']].append(r)
        for j,rr in grouped.items():render_job(j,rr,out)
    final=[r for r in rows if r['step']==300000 and r['pool']=='large' and r['test_family']==r['train_family'] and r['n_nodes'] in [64,100]]
    if final:
        fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
        cols=['#0072b2','#d55e00','#009e73','#cc79a7']
        for ri,n in enumerate([64,100]):
            for ci,(metric,label) in enumerate([('accuracy','答案准确率'),('valid_rate','CoT 合法率'),('joint_rate','联合正确率')]):
                ax=axes[ri,ci]
                for gi,(fam,prot) in enumerate([('simple','dfs_state'),('simple','dfs_nodes'),('hard','dfs_state'),('hard','dfs_nodes')]):
                    xx=[];yy=[];sd=[]
                    for depth in [3,6,9,12]:
                        rr=[r for r in final if (r['train_family'],r['protocol'],r['n_nodes'],r['depth'])==(fam,prot,n,depth)]
                        for r in rr:
                            ax.scatter(depth+(r['seed']-1.5)*.07,value(r,metric)*100,s=10,color=cols[gi],alpha=1-.17*r['seed'])
                        if len(rr)==4:
                            vals=[value(r,metric)*100 for r in rr];xx.append(depth);yy.append(np.mean(vals));sd.append(np.std(vals,ddof=1))
                    if xx:ax.errorbar(xx,yy,yerr=sd,marker='o',ms=3,capsize=2,color=cols[gi],label=FAMILY[fam]+' '+('State' if prot=='dfs_state' else 'Node'))
                ax.set_title(f"N{n} {'ID' if n==64 else '规模 OOD'} · {label}");ax.set_ylim(-2,102);ax.set_xticks([3,6,9,12]);ax.set_xlabel('模型层数');ax.set_ylabel('比例（%）');ax.grid(axis='y')
        handles={}
        for ax in axes.flat:
            hh,ll=ax.get_legend_handles_labels();handles.update(zip(ll,hh))
        fig.legend(handles.values(),handles.keys(),loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle(f"独立测试结果 · 全局 300k（主阶段 260k）\n点为逐 seed；仅四 seed 齐全时画均值 ± 标准差；已完成 {d['completed']}/{d['expected']} 个面板",fontsize=12)
        for ext in ['pdf','png']:fig.savefig(out/('主结果_容量_ID与OOD.'+ext),dpi=200)
        plt.close(fig)
    (out/'README.md').write_text(f"# 独立测试与 OOD 静态图\n\n已完成 {d['completed']}/{d['expected']} 个面板。进行中的快照，缺失项不补值。\n\nPDF 为矢量图；PNG 为预览。每个运行分别包含自身及跨图族/结构面板。横轴节点数，线为主阶段 checkpoint；seed 分开。主结果均值线只在四个 seed 齐全时显示。\n\n完整准确率和四相比例以全体样本为分母；conventional 指标仅用有效二元答案。invalid 保留类别支持。合法率包括全部查询；可容纳参考子集另列，不能代替总体。首错位置排除预算先终止，无错不记作零位置。首错类型分别给全体发生率与条件组成比。所有原始统计在 results.json，分类指标在 CSV。\n\n简单图训练本身使用 Layered 生成机制，因此 Layered 测试应视为参数分布变化，不能直接称新生成族。Random 为显式随机前向边生成器。N100 是规模外推；严格 CoT 长度 OOD 需另按完整训练支持审计，不能仅凭 N100 名称判定。\n\n本目录不生成或同步 HTML。\n",encoding='utf-8')
    print('PLOTS',d['completed'],'panels',flush=True)
if __name__=='__main__':main()
