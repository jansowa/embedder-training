"""Step0, saved teacher scores only; no GPU, training, or CPU speed measurements."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now


def main():
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import softmax
    from scipy.stats import kendalltau
    data=ROOT/'datasets/arms/rq-20261113'
    source=ROOT/'datasets/arms/n5-plus-kj-mined-tens400.jsonl'
    rows=[json.loads(line) for line in source.open()]
    assert len(rows)==20292 and digest(source)=='ca34728d757be5d2c3865fe2838ed9bfbac770f0910919de5526addd13c14b4a'
    old=[np.asarray(r['pos_scores']+r['neg_scores'],dtype=float) for r in rows]
    teachers={'current':old}
    for name,filename in [('roberta-v3','R1-rr0-scores.json'),('BGE','R1-rr1-scores.json')]:
        teachers[name]=[np.asarray(v,dtype=float) for v in json.loads((data/filename).read_text())]
        assert len(teachers[name])==len(rows)
        assert all(len(v)==len(old[i]) for i,v in enumerate(teachers[name]))
    def mm(v):
        return (v-v.min())/(v.max()-v.min()) if v.max()>v.min() else np.zeros_like(v)
    normalized=[mm(v) for v in old]
    def cases(values):
        for row,v in zip(rows,values):
            n=len(row['pos'])
            for j in range(n):yield np.r_[v[j],v[n:]]
    original=list(cases(old));norm=list(cases(normalized))
    target=float(np.median([softmax(v/2)[0] for v in original]))
    temperature=brentq(lambda t:np.median([softmax(v/t)[0] for v in norm])-target,1e-5,1000)
    r1=json.loads((data/'R1-scored.jsonl.teacher.json').read_text())
    r1temp=r1['effective_teacher_temperature']
    def distribution(values):
        a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
        return {'n':len(a),'mean':float(a.mean()) if len(a) else None,
            'quantiles':dict(zip(['min','p10','p25','median','p75','p90','max'],np.quantile(a,[0,.1,.25,.5,.75,.9,1]).tolist())) if len(a) else {}}
    stats={}
    for name,values in teachers.items():
        row_hits=[];case_hits=[]
        for row,v in zip(rows,values):
            n=len(row['pos']);negative=v[n:]
            row_hits.append(v[:n].max()>negative.max())
            case_hits.extend(x>negative.max() for x in v[:n])
        stats[name]={'row_any_positive_strictly_top1_fraction':float(np.mean(row_hits)),
                     'expanded_positive_strictly_top1_fraction':float(np.mean(case_hits))}
    concordance={}
    names=list(teachers)
    for i,name in enumerate(names):
        for other in names[i+1:]:
            taus=[kendalltau(a[len(r['pos']):],b[len(r['pos']):]).statistic
                  for r,a,b in zip(rows,teachers[name],teachers[other])]
            finite=np.asarray(taus)[np.isfinite(taus)]
            bins=[-1,-.5,0,.5,.75,.9,1.000001]
            concordance[name+' vs '+other]=dict(distribution(taus),undefined=int(len(taus)-len(finite)),
                histogram_edges=bins,histogram_counts=np.histogram(finite,bins=bins)[0].tolist())
    targets={}
    for label,t in [('minmax_matched_median',temperature),('C0_same_R1_temperature',r1temp)]:
        kl=[];reverse=[];delta_p=[];delta_h=[];old_h=[];new_h=[];negative_mass=[];pvalues=[];negative_entropy=[]
        for a,b in zip(original,norm):
            p=softmax(a/2);q=softmax(b/t)
            kl.append(float(np.sum(p*np.log(np.maximum(p,1e-300)/np.maximum(q,1e-300)))))
            reverse.append(float(np.sum(q*np.log(np.maximum(q,1e-300)/np.maximum(p,1e-300)))))
            hp=float(-np.sum(p*np.log(np.maximum(p,1e-300))));hq=float(-np.sum(q*np.log(np.maximum(q,1e-300))))
            old_h.append(hp);new_h.append(hq);delta_p.append(q[0]-p[0]);delta_h.append(hq-hp)
            negative_mass.append(float(q[1:].sum()));pvalues.append(q[0])
            cond=q[1:]/max(float(q[1:].sum()),1e-300)
            negative_entropy.append(float(-np.sum(cond*np.log(np.maximum(cond,1e-300)))))
        targets[label]={'temperature':t,'median_p_pos':float(np.median(pvalues)),
            'KL_old_to_mm':distribution(kl),'KL_mm_to_old':distribution(reverse),
            'entropy_old_nats':distribution(old_h),'entropy_mm_nats':distribution(new_h),
            'conditional_negative_entropy_mm_nats':distribution(negative_entropy),
            'negative_probability_mass_mm':distribution(negative_mass),
            'fraction_abs_delta_p_pos_gt_0_10':float(np.mean(np.abs(delta_p)>.10)),
            'fraction_abs_delta_entropy_gt_0_25_nats':float(np.mean(np.abs(delta_h)>.25))}
    order_changes=sum(not np.array_equal(np.argsort(a,kind='stable'),np.argsort(b,kind='stable')) for a,b in zip(old,normalized))
    result={'completed_at':now(),'rows':len(rows),'expanded_positive_cases':len(original),'source_sha256':digest(source),
        'teachers':stats,'kendall_negative_ranks':concordance,'original_target_median_p_pos':target,
        'normalization_targets':targets,'candidate_order_changes_after_minmax':order_changes,
        'descriptive_thresholds':'abs delta P(pos)>0.10 or abs delta entropy>0.25 nats; descriptive, not significance thresholds',
        'C0_definition':'minmax current ensemble alone; fixed identical R1 effective temperature, NOT re-fit for training',
        'R1_existing_statistics':r1,'gpu_used':False}
    path=EXP/'results/data/reranker-step0-20261114.json';save_json(path,result)
    report=EXP/'results/summary_5070_reranker_step0_20261114.md'
    report.write_text('# Rerankery krok0 — zapisane oceny\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
