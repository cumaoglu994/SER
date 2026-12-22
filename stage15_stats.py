"""Recompute out-of-fold metrics, paired speaker tests and sensitivity."""
from pathlib import Path
from itertools import product
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn import metrics as m

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs'
OUT=ROOT/'tez_asama15'
TAB=OUT/'tablolar'
LABELS=['Happy','Sad','Calm','Angry']
TR=['Mutlu','Üzgün','Sakin','Kızgın']
SOURCE={
'HGB':('20261222-181407-310200-hgb-opt-record','prediction',1581),
'Akustik stacking':('20261222-190307-stage6','prior',1639),
'RBF-SVM':('20261222-190307-stage6','rbf',1650),
'RBF-SVM / LOSO':('20261222-190907-loso','loso',818),
'Base':('20261222-195103-stage10','base_control',1312),
'Hibrit':('20261222-195103-stage10','hybrid',1345),
'Center Loss':('20261222-stage12','center',1346),
'İç LOSO':('stage14-selection','predicted',1398),
'Sabit 50/50':('stage14-pad-raw','0.5',1404)}
A,B='Center Loss','İç LOSO'


def compute():
    TAB.mkdir(parents=True,exist_ok=True)
    files=set()
    def check(path):
        files.add(path)
        return path
    d=pd.read_csv(check(ROOT/'data/clean/manifest.csv'))
    assert len(d)==1735 and d.speaker.nunique()==6
    assert all(d[k].is_unique for k in ['name','source_hash','pcm_hash'])
    assert d.groupby('speaker_fold').speaker.nunique().eq(1).all()
    assert set(d.record_fold)==set(range(1,6)) and set(d.speaker_fold)==set(range(1,7))
    y=d.emotion.values
    groups=sorted(d.speaker.unique())
    idx=[d.speaker.values==s for s in groups]
    results=[]; cms={}; correct={}; classes=[]; folds=[]
    for j,(key,(folder,col,n)) in enumerate(SOURCE.items()):
        file=RUN/folder/('rbf_predictions.csv' if col=='rbf' else 'predictions.csv')
        p=pd.read_csv(check(file))
        np.testing.assert_array_equal(d.name,p.name)
        for k in ['emotion','speaker','speaker_fold','record_fold']:
            if k in p: np.testing.assert_array_equal(d[k],p[k])
        fold='record_fold' if j<3 else 'speaker_fold'
        assert fold in p and p[col].isin(LABELS).all()
        if key=='RBF-SVM / LOSO': np.testing.assert_array_equal(p.record,d['RBF-SVM'])
        if key==B: np.testing.assert_array_equal(p.prior,d[A])
        d[key]=p[col]
        z=p[col].values
        hit=correct[key]=z==y
        assert hit.sum()==n,(key,hit.sum())
        cms[key]=np.stack([m.confusion_matrix(y[i],z[i],labels=LABELS) for i in idx])
        results.append(dict(model=key,protocol=fold,correct=n,accuracy=hit.mean(),
            macro_f1=m.f1_score(y,z,average='macro'),uar=m.balanced_accuracy_score(y,z),
            speaker_mean=np.mean([hit[i].mean() for i in idx]),kappa=m.cohen_kappa_score(y,z)))
        for t in sorted(d[fold].unique()):
            ix=d[fold]==t
            folds.append(dict(model=key,protocol=fold,fold=t,speaker=str(d.speaker[ix].iloc[0]) if j>=3 else '',
                n=ix.sum(),correct=hit[ix].sum(),accuracy=hit[ix].mean()))
        for label,row in zip(TR,zip(*m.precision_recall_fscore_support(y,z,labels=LABELS))):
            classes.append([key,label,*row])
    choices=json.loads(check(RUN/'stage14-selection/report.json').read_text())['choices']
    scores=np.full((len(d),4),np.nan)
    candidates=['single-clean','single-original','final','raw-pair','pad-raw','original']
    reports={k:json.loads(check(RUN/f'stage14-{k}/report.json').read_text()) for k in candidates}
    for t,c in choices.items():
        mask=d.speaker_fold.values==int(t)
        best=max(candidates,key=lambda k:reports[k]['choices'][t]['ranking'][0][:2])
        r=reports[best]
        assert best==c['views'] and r['labels']==LABELS
        assert r['choices'][t]['n']==int((~mask).sum())
        win=r['choices'][t]['ranking'][0][2]
        assert r['weights'][win]==c['weight']
        with np.load(check(RUN/f'stage14-{best}/scores.npz')) as f:
            scores[mask]=f['grid'][win,mask]
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(np.array(LABELS)[scores.argmax(1)],d[B])
    for key,rows in [('modeller',results),('katlar',folds)]:
        pd.DataFrame(rows).to_csv(TAB/(key+'.csv'),index=False)
    pd.DataFrame(classes,columns=['model','class','precision','recall','f1','n']).to_csv(TAB/'siniflar.csv',index=False)
    for key,file in [(A,'onceki'),(B,'ana')]:
        pd.DataFrame(cms[key].sum(0),index=TR,columns=TR).to_csv(TAB/('matris_'+file+'.csv'))
    curves=[]
    for j,cl in enumerate(TR):
        truth=y==LABELS[j]
        curves.append(dict(emotion=cl,auc=m.roc_auc_score(truth,scores[:,j]),
                           ap=m.average_precision_score(truth,scores[:,j]),prevalence=truth.mean()))
    pd.DataFrame(curves).to_csv(TAB/'roc_pr.csv',index=False)
    # Enumerate all ordered samples of six speakers, resampling paired outcomes jointly.
    weights=np.eye(6,dtype=int)[np.array(list(product(range(6),repeat=6)))].sum(1)
    def boot(k):
        cm=(weights@cms[k].reshape(6,16)).reshape(-1,4,4)
        tp=cm.diagonal(axis1=1,axis2=2)
        support=cm.sum(2)
        ok=(support>0).all(1)
        return {'accuracy':tp.sum(1)/cm.sum((1,2)),
            'macro_f1':(2*tp[ok]/(support[ok]+cm[ok].sum(1))).mean(1),
            'uar':(tp[ok]/support[ok]).mean(1)}
    old,new=boot(A),boot(B)
    intervals=[]
    for metric in new:
        for k,v in [(A,old[metric]),(B,new[metric]),('Fark',new[metric]-old[metric])]:
            lo,hi=np.quantile(v,[.025,.975])
            intervals.append(dict(model=k,metric=metric,n=len(v),low=lo,high=hi))
    pd.DataFrame(intervals).to_csv(TAB/'bootstrap.csv',index=False)
    dif=correct[B].astype(int)-correct[A]
    delta=np.array([dif[i].sum() for i in idx])
    signs=np.array(list(product([-1,1],repeat=6)))
    pval=np.mean(abs(signs@delta)>=abs(delta.sum()))
    sp=[]
    for s,i in zip(groups,idx):
        sp.append(dict(speaker=s,n=i.sum(),old=correct[A][i].mean(),new=correct[B][i].mean(),
            gain=(dif[i]==1).sum(),loss=(dif[i]==-1).sum(),change=dif[i].mean(),
            without=correct[B][~i].mean(),change_without=dif[~i].mean()))
    pd.DataFrame(sp).to_csv(TAB/'konusmacilar.csv',index=False)
    summary=dict(accuracy_delta=dif.mean(),corrected=int((dif==1).sum()),regressed=int((dif==-1).sum()),
                 both_correct=int((correct[A]&correct[B]).sum()),both_wrong=int((~correct[A]&~correct[B]).sum()),
                 permutations=len(signs),two_sided_p=pval,macro_auc=np.mean([r['auc'] for r in curves]),
                 macro_ap=np.mean([r['ap'] for r in curves]))
    (TAB/'ozet.json').write_text(json.dumps(summary,indent=2))
    (TAB/'kaynak_sha256.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(ROOT))+'\n' for f in sorted(files)))
    return y,scores


if __name__=='__main__':
    compute()
