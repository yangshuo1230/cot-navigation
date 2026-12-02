"""Final-answer confusion matrices from frozen generations, without inference."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def metrics(c):
    tp, tn, fp, fn = (c[k] for k in ['tp','tn','fp','fn'])
    def div(a,b): return a/b if b else None
    recall, specificity = div(tp,tp+fn), div(tn,tn+fp)
    return dict(precision=div(tp,tp+fp), recall=recall, f1=div(2*tp,2*tp+fp+fn),
        specificity=specificity,
        balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
        accuracy=div(tp+tn,c['n']), coverage=div(tp+tn+fp+fn,c['n']),
        strict_recall=div(tp,c['positive_support']))


def aggregate(manifest_path):
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    base=ROOT/manifest['output'];assert not (base/'DEPRECATED.json').exists()
    # This frozen behavior protocol evaluates only reachable queries. Do not infer
    # labels from predictions or silently pretend negative examples were tested.
    assert manifest['settings']['population']=='reachable'
    grouped=defaultdict(list);sources={}
    for model in manifest['models']:
        for task in manifest['tasks']:
            path=base/'results'/f"{model['id']}__{task}.json.gz"
            with gzip.open(path,'rt') as f: data=json.load(f)
            assert data['complete'] and data['identity']['model']['id']==model['id']
            sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
            c=Counter(dict.fromkeys(['tp','tn','fp','fn','invalid_positive','invalid_negative',
                                    'positive_support','negative_support','n'],0))
            for r in data['rows']:
                c.update(n=1,positive_support=1)
                pred=r['pred']
                if pred==1: c['tp']+=1
                elif pred==0: c['fn']+=1
                else:
                    assert pred is None
                    c['invalid_positive']+=1
                assert r['correct']==(pred==1)
            assert sum(c[k] for k in ['tp','tn','fp','fn','invalid_positive','invalid_negative'])==c['n']==256
            grouped[task,model['group']].append(dict(seed=model['seed'],counts=dict(c),metrics=metrics(c)))
    result=dict(cohort=manifest['cohort'],population='reachable_only',groups={},sources=sources,
        positive='reachable / YES',negative='unreachable / NO',
        confusion_scope='valid YES/NO answers only; invalid answers separate and failures for full-sample accuracy',
        recall_scope='standard recall: valid answers; strict_recall: all positive queries including invalid answers')
    lines=['# 导航最终回答：混淆矩阵与分类指标','','**当前测试仅含可达正样本，没有不可达负样本。**',
        'TP=可达回答YES；FN=可达回答NO；TN=不可达回答NO；FP=不可达回答YES。',
        '无效回答单列，不归入 FN；全样本 Accuracy 将无效回答计错。标准 Recall=TP/(TP+FN)，严格召回率=TP/全部正样本。',
        '负样本支持量为0：TN/FP观测计数为0，Specificity/Balanced accuracy为N/A；Precision/F1不能用于证明负类表现。',
        '指标按两种子合并计数计算；每种子结果保留在 answer_metrics.json。']
    names={'n32':'N32','n64':'N64','main':'普通 N100','deep':'窄深 N100','hard':'困难 N100'}
    for task in manifest['tasks']:
        lines+=['','## '+names[task],'','|模型|正/负样本|TP|TN|FP|FN|无效回答|Precision|Recall|F1|Specificity|Balanced accuracy|Accuracy 全样本|严格召回率|覆盖率|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for (tt,g),rows in sorted(grouped.items()):
            if tt!=task: continue
            counts={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']}
            m=metrics(counts)
            result['groups'].setdefault(task,{})[g]=dict(counts=counts,metrics=m,per_seed=rows)
            fmt=lambda v:'N/A' if v is None else f'{v:.2%}'
            cells=[g,f"{counts['positive_support']}/{counts['negative_support']}"]
            cells += [str(counts[k]) for k in ['tp','tn','fp','fn']]
            cells += [str(counts['invalid_positive']+counts['invalid_negative'])]
            cells += [fmt(m[k]) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy','strict_recall','coverage']]
            lines.append('|'+'|'.join(cells)+'|')
    out=ROOT/'outputs/analysis/correction_mechanisms'/manifest['cohort']
    (out/'answer_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'ANSWER_METRICS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('ANSWER METRICS',len(sources),'frozen files; no inference')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    aggregate(p.parse_args().manifest)
