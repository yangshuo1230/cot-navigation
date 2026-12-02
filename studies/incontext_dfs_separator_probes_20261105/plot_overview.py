"""Render frozen results only: all targets/scales in the paired-separator style.

Ordinary settings use identical query-records across four boundaries per target.
External settings preserve their existing all-defined-position populations.
No inference, fitting, new threshold selection, or cross-scale averaging.
"""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
SITES=['bar1','bar2','bar3','semicolon']
SITE_LABELS=['栈后 |','visited 后 |','候选后 |','记录末 ;']
FIELDS=['frontier','visited','candidates','action']
FIELD_LABELS=['栈内部','visited 内部','候选内部','动作内部']
COMBINED_LABELS=[label for pair in zip(FIELD_LABELS,SITE_LABELS) for label in pair]
SETTINGS=['n16','n24','n32','n36','n64','n100','deep','wide','larger']
NAMES=dict(n16='N16',n24='N24',n32='N32',n36='N36',n64='N64',n100='N100',deep='N100 窄深',wide='N100 宽浅',larger='N144')
TARGETS=['stack','top','visited','succ','unsucc','prev_op','prev_arg','candidates']
TITLES={'stack':'栈节点集合','top':'栈顶节点','visited':'visited 节点集合',
    'succ':'栈顶直接后继','unsucc':'栈顶未访问直接后继','prev_op':'上一动作操作符',
    'prev_arg':'上一动作节点参数','candidates':'实际打印候选集合'}
CLASS={'top','prev_op','prev_arg'}


def collect(data,source,target,sites=SITES,paired=True):
    key=f'{source}/{target}'
    if paired and key in data.get('paired_boundary_records',{}):
        entry=data['paired_boundary_records'][key]
        assert entry['status']=='ok'
        stats=entry['sites'];population='paired';records=[entry['records']]*4
    else:
        stats={s:[l['primary_0.5'] for l in data['tasks'][f'{source}/{s}/{target}']['layers']] for s in sites}
        population='all_defined';records=[stats[s][0].get('n_rows',stats[s][0]['n']) for s in sites]
    metric='accuracy' if target in CLASS else 'f1'
    values=np.array([[np.nan if stats[s][l].get(metric) is None else stats[s][l][metric]*100 for s in sites] for l in range(7)])
    assert values.shape==(7,4)
    assert np.all((values[np.isfinite(values)]>=0)&(values[np.isfinite(values)]<=100+1e-8))
    queries=[]
    for s in sites:
        m=stats[s][0]
        queries.append(m.get('n_queries',int(m.get('macro_query_defined',0) or 0)+int(m.get('macro_query_undefined',0) or 0)))
    return dict(values=values,metric=metric,population=population,records=records,queries=queries)


def support(values):
    return str(values[0]) if len(set(values))==1 else f'{min(values)}–{max(values)}'


def draw_panel(fig,ax,target,c,labels,limits):
    z=c['values'];vmax=limits[target]
    cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('#D5D8DC')
    im=ax.imshow(np.ma.masked_invalid(z),aspect='auto',cmap=cmap,vmin=0,vmax=vmax)
    metric='准确率' if target in CLASS else 'F1（阈值0.5）'
    ax.set_title(f'{TITLES[target]} · {metric}\n评分位置 {support(c["records"])}；查询 {support(c["queries"])}',fontsize=11)
    ax.set_xticks(range(len(labels)),labels,rotation=27,ha='right',fontsize=9)
    ax.set_yticks(range(7),['Embedding']+[f'第{l}层' for l in range(1,7)],fontsize=9)
    for i in range(7):
        for j in range(len(labels)):
            ax.text(j,i,'N/A' if np.isnan(z[i,j]) else f'{z[i,j]:.1f}',ha='center',va='center',fontsize=9,
                color='white' if np.isfinite(z[i,j]) and z[i,j]>.60*vmax else 'black')
    if len(labels)==8:
        for x in [1.5,3.5,5.5]:ax.axvline(x,color='#777777',lw=.8,alpha=.7)
    cb=fig.colorbar(im,ax=ax,fraction=.045,pad=.035);cb.set_label('%',fontsize=9);cb.ax.tick_params(labelsize=8)


def main():
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'none'})
    data={n:json.loads((ROOT/'metrics'/f'{n}.json').read_text(encoding='utf-8')) for n in SETTINGS}
    field_data={n:json.loads((ROOT.parent/'incontext_dfs_probe_20261104_v2/metrics'/f'{n}.json').read_text(encoding='utf-8')) for n in SETTINGS}
    cubes={};field_cubes={}
    for n,d in data.items():
        for source in ['true','printed']:
            for target in TARGETS:
                if source=='true' and target=='candidates':continue
                cubes[n,source,target]=collect(d,source,target)
                field_cubes[n,source,target]=collect(field_data[n],source,target,sites=FIELDS,paired=False)
    # Same target uses the same scale across graph settings AND state sources.
    # Different targets have different scales, matching the reference figure.
    limits={t:max(5, min(100,5*math.ceil(max(float(np.nanmax(c['values'])) for k,c in list(cubes.items())+list(field_cubes.items()) if k[2]==t)/5))) for t in TARGETS}
    out=ROOT/'figures'/'overview';out.mkdir(parents=True,exist_ok=True)
    manifest={'scales':limits,'figures':[],'notes':'Percentages. Set micro-F1 at .5; class argmax accuracy. Content fields: original all-defined token samples. Boundaries: ordinary paired, external all-defined. Combined view is not eight-way paired. Color ranges shared per target across all graphs/sources/views.'}
    for n,d in data.items():
        for source in ['true','printed']:
            targets=[t for t in TARGETS if not(source=='true' and t=='candidates')]
            fig,axes=plt.subplots(2,4,figsize=(19,11))
            fig.subplots_adjust(top=.86,bottom=.17,hspace=.47,wspace=.38,left=.065,right=.97)
            for ax,target in zip(axes.flat,targets):
                draw_panel(fig,ax,target,cubes[n,source,target],SITE_LABELS,limits)
            for ax in list(axes.flat)[len(targets):]:ax.axis('off')
            source_label='真实搜索状态' if source=='true' else '打印状态'
            paired=n not in ['deep','wide','larger']
            subtitle='每个目标在四位置使用相同测试记录；不同目标支持数可不同。' if paired else '冻结 N100 探针外测；各位置使用全部有效标签，支持数可能不同，未进行四位置配对评分。'
            fig.suptitle(f'{NAMES[n]}：四个分隔符上的{source_label}线性读出',fontsize=20,fontweight='bold',y=.97)
            fig.text(.5,.905,subtitle,ha='center',fontsize=11,color='#444444')
            note='数值为百分比；同一目标在所有图规模和两种状态来源中共用色标，不同目标色标不同。\n集合 F1 与分类准确率不能直接比较；节点参数包含 NONE 类；分号使用本记录动作前标签。'
            if source=='printed':note+='\n打印后继由打印栈顶/visited结合真实图推导；“实际打印候选集合”另列。打印字段尚未输出时，目标仍是其最终打印内容。'
            if not paired:note+='\n外测探针不重新训练，不重新选择阈值。'
            fig.text(.5,.035,note,ha='center',fontsize=10,color='#444444',linespacing=1.5)
            path=out/f'{n}_{source}_all_targets.png';fig.savefig(path,dpi=170);plt.close(fig)
            manifest['figures'].append({'setting':n,'source':source,'population':'paired' if paired else 'all_defined','path':path.relative_to(ROOT).as_posix()})
            # Interleave content fields with their closing boundaries. Retain
            # each existing population: there is no fictitious eight-way pair.
            fig,axes=plt.subplots(4,2,figsize=(20,20))
            fig.subplots_adjust(top=.91,bottom=.09,hspace=.58,wspace=.25,left=.075,right=.96)
            for ax,target in zip(axes.flat,targets):
                f=field_cubes[n,source,target];s=cubes[n,source,target]
                z=np.empty((7,8));z[:,0::2]=f['values'];z[:,1::2]=s['values']
                combined={'values':z,'records':f['records']+s['records'],'queries':f['queries']+s['queries']}
                draw_panel(fig,ax,target,combined,COMBINED_LABELS,limits)
            for ax in list(axes.flat)[len(targets):]:ax.axis('off')
            fig.suptitle(f'{NAMES[n]}：字段内部与分隔符的{source_label}解码',fontsize=21,fontweight='bold',y=.98)
            fig.text(.5,.94,'八个位置按生成顺序排列；字段内部与分隔符使用各自原始抽样，不是八位置配对实验。',ha='center',fontsize=12)
            note='数值为百分比；分类为准确率，集合为阈值0.5的micro-F1。同一目标跨图、跨状态来源、跨两种视图共用色标。\n字段内部：全部有效抽样token；分隔符：'+('同一目标四边界配对记录。' if paired else '外测全部有效标签。')
            note+='\n字段内部一条记录可有多个token；记录/查询组成、上下文长度、标签分布可能不同，不能把分数差异直接当作位置因果效应。\n节点参数包含NONE；分号使用动作前标签。打印字段可能尚未生成；实际打印候选与图推导后继是不同目标。'
            fig.text(.5,.025,note,ha='center',fontsize=11,linespacing=1.6)
            path=out/f'{n}_{source}_fields_and_separators.png';fig.savefig(path,dpi=150);plt.close(fig)
            manifest['figures'].append({'setting':n,'source':source,'population':'mixed_existing_populations','path':path.relative_to(ROOT).as_posix()})
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 字段与分隔符状态探针完整热图','',
        '新增八位置视图：栈内部、栈后|、visited内部、visited后|、候选内部、候选后|、动作内部、记录末;。字段与分隔符为各自原始抽样，不是八位置配对。','',
        '每张图覆盖 embedding 和全部六层、所选位置，以及该状态来源的所有目标。数值为百分比，集合使用阈值0.5的micro-F1，分类使用argmax准确率。',
        '普通规模使用同一目标在四个位置的配对测试记录；外测仅有各位置全部有效样本结果，已在图上单独注明。不同目标可具有不同支持数。',
        '同一目标在不同图和真实/打印来源中共享色标；不同目标色标不同。灰色N/A表示无定义。','',
        '|图设置|字段+分隔符：真实|字段+分隔符：打印|仅分隔符|','|---|---|---|---|']
    for n in SETTINGS:lines.append(f'|{NAMES[n]}|[查看](figures/overview/{n}_true_fields_and_separators.png)|[查看](figures/overview/{n}_printed_fields_and_separators.png)|[真实](figures/overview/{n}_true_all_targets.png) / [打印](figures/overview/{n}_printed_all_targets.png)|')
    (ROOT/'HEATMAP_INDEX.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # A lightweight offline selector for the actual matplotlib artifacts.
    names=json.dumps(NAMES,ensure_ascii=False)
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>字段与分隔符探针 · 完整热图</title>
<style>body{margin:24px;font:16px system-ui,"Microsoft YaHei",sans-serif;background:#f5f6f8;color:#202630}h1{font-size:24px}select{padding:7px;margin-right:18px;font:inherit}p{line-height:1.7}img{display:block;width:100%;height:auto;background:white;border:1px solid #dde0e5}a{color:#2269aa}.controls{padding:16px;background:white;margin-bottom:16px;border-radius:8px}</style>
<h1>字段内部与分隔符的状态探针：完整结果</h1>
<p>可切换八位置视图与原四分隔符视图，纵轴为 embedding 与六层激活。每张图包含全部状态目标，单元格数值为百分比。集合采用阈值0.5的 F1，分类采用准确率。</p>
<div class="controls"><label>图设置 <select id="graph"></select></label><label>状态来源 <select id="source"><option value="true">真实搜索状态</option><option value="printed">打印状态</option></select></label><label>展示位置 <select id="mode"><option value="combined">字段内部＋分隔符（八位置）</option><option value="separators">仅分隔符（四位置）</option></select></label><a id="full" target="_blank">打开原图</a><p id="population"></p></div><img id="figure" alt="完整逐层探针结果热图">
<p>同一目标跨图共用色标，不同目标色标不同。节点参数包含 NONE；分号标签为动作前状态。打印状态目标为完整字段的实际内容，在早期边界可能尚未输出。</p>
<script>const names=NAMES;const g=document.getElementById('graph'),s=document.getElementById('source'),v=document.getElementById('mode');Object.entries(names).forEach(([k,label])=>g.add(new Option(label,k)));const params=new URLSearchParams(location.hash.slice(1));g.value=names[params.get('graph')]?params.get('graph'):'n100';s.value=['true','printed'].includes(params.get('source'))?params.get('source'):'true';v.value=params.get('mode')==='separators'?'separators':'combined';function render(){const path='figures/overview/'+g.value+'_'+s.value+(v.value==='combined'?'_fields_and_separators.png':'_all_targets.png');document.getElementById('figure').src=path;document.getElementById('full').href=path;let note=['deep','wide','larger'].includes(g.value)?'外测：冻结N100探针，各位置使用全部有效标签，未做四位置配对评分。':'分隔符：每个目标四位置使用相同测试记录；不同目标支持数可能不同。';if(v.value==='combined')note+=' 字段内部使用其原始抽样token，与分隔符不是同一批记录；八位置比较是描述性对比，不能直接归因于位置。';document.getElementById('population').textContent=note;history.replaceState(null,'','#graph='+g.value+'&source='+s.value+'&mode='+v.value)}g.onchange=s.onchange=v.onchange=render;render();</script></html>'''.replace('NAMES',names)
    (ROOT/'heatmap_gallery.html').write_text(html,encoding='utf-8')
    print('Wrote 36 heatmaps (18 combined + 18 separator), gallery, index and shared scale manifest.')


if __name__=='__main__':main()
