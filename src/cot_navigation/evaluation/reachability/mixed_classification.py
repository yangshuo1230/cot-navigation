def classify(rows):
    c=dict(tp=0,tn=0,fp=0,fn=0,invalid_positive=0,invalid_negative=0,
           positive_support=0,negative_support=0,forced_positive=0,forced_negative=0,
           interrupted_positive=0,interrupted_negative=0)
    for r in rows:
        y=int(r['label']);suffix='positive' if y else 'negative'
        c[suffix+'_support']+=1
        c['forced_'+suffix]+=int(bool(r.get('forced_stop')))
        c['interrupted_'+suffix]+=int(bool(r.get('cot_interrupted')))
        if r.get('pred') not in (0,1) or r.get('format_fail',False):c['invalid_'+suffix]+=1
        elif y:c['tp' if r['pred']==1 else 'fn']+=1
        else:c['tn' if r['pred']==0 else 'fp']+=1
    tp,tn,fp,fn=[c[k] for k in ['tp','tn','fp','fn']]
    div=lambda x,y:x/y if y else None
    recall=div(tp,tp+fn);specificity=div(tn,tn+fp)
    return {**c,'precision':div(tp,tp+fp),'recall':recall,'specificity':specificity,
        'f1':div(2*tp,2*tp+fp+fn),'accuracy':div(tp+tn,len(rows)),
        'balanced_accuracy':(recall+specificity)/2 if recall is not None and specificity is not None else None,
        'coverage':div(tp+tn+fp+fn,len(rows)),
        'positive_recall':div(tp,c['positive_support']),'negative_accuracy':div(tn,c['negative_support'])}
