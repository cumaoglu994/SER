"""Repeat the entire inner speaker search using a linear kernel."""
from stage16 import (BASE,OUT,TAB,RUN,WEIGHTS,CANDIDATES,load_data,read,normalize,
                      CLEAN,train,RIDGE,threadpool_limits,json,pd,np,LABELS,splits)
from loso_train import schedule
from stage16 import analyze,SEARCH
from stage14_ridge import ranking
from sklearn.metrics import f1_score,balanced_accuracy_score,confusion_matrix


def run():
    df=load_data()[0]
    y=df.label.values
    sets={k:json.loads((RUN/f'stage14-{k}/report.json').read_text())['views'] for k in CANDIDATES}
    xs={v:read(v,df) for v in ['original','clean','pad']}
    with np.load(CLEAN/'hubert.npz') as f:
        np.testing.assert_array_equal(f['ids'],df.pcm_hash.to_numpy(str))
        h=f['X']
    hh=sum(u@u.T for u in (normalize(z.astype(float)) for z in h.transpose(1,0,2)))/5
    jobs=list(schedule(df))
    folds=list(splits(df,'speaker'))
    candidates=[]
    scores=[]
    valid=[]
    for views,names in sets.items():
        x=np.mean([xs[v] for v in names],axis=0).astype(float)
        x=normalize(x-x.mean(1,keepdims=True))
        bb=x@x.T
        for w in WEIGHTS:
            k=(1-w)*bb+w*hh
            p=np.full((len(y),4),np.nan)
            v=np.full((6,len(y),4),np.nan)
            for tag,a,b in jobs:
                z=k[np.ix_(b,a)]@train(k[np.ix_(a,a)],y[a],RIDGE)+.25
                if '_' not in tag: p[b]=z
                else:
                    for t in np.unique(df.speaker_fold.values[b]):
                        take=df.speaker_fold.values[b]!=t
                        v[t-1,b[take]]=z[take]
            scores.append(p);valid.append(v);candidates.append((views,w))
        print(views,flush=True)
    scores=np.stack(scores);valid=np.stack(valid)
    new=np.full_like(scores[0],np.nan)
    prior=np.load(TAB/'skorlar.npz')
    old=json.loads((RUN/'stage14-selection/report.json').read_text())
    choices=[]
    for t,a,b in folds:
        v=valid[:,t-1]
        assert np.isfinite(v[:,a]).all() and np.isnan(v[:,b]).all()
        rank=ranking(y[a],v[:,a])
        # In ties prefer the earlier view set, then the larger weight index.
        best=max(rank,key=lambda r:(r[0],r[1],-(r[2]//len(WEIGHTS)),r[2]))
        i=best[2]
        new[b]=scores[i,b]
        c=old['choices'][str(t)]
        j=candidates.index((c['views'],c['weight']))
        np.testing.assert_allclose(scores[j,b],prior['linear'][b],atol=1e-7)
        choices.append([t,*candidates[i],best[0],len(a),int((new[b].argmax(1)==y[b]).sum()),len(b)])
    assert np.isfinite(new).all()
    z=new.argmax(1)
    summary=dict(correct=int((z==y).sum()),accuracy=float((z==y).mean()),
                 f1=float(f1_score(y,z,average='macro')),uar=float(balanced_accuracy_score(y,z)),
                 cm=confusion_matrix(y,z).tolist())
    pd.DataFrame(choices,columns=['fold','views','weight','inner_correct','inner_n','correct','n']).to_csv(TAB/'dogrusal_secim.csv',index=False)
    table=df[['name','speaker','emotion']].copy()
    table['predicted']=np.array(LABELS)[z]
    table.to_csv(TAB/'dogrusal_tahmin.csv',index=False)
    (TAB/'dogrusal.json').write_text(json.dumps(summary,indent=2))
    SEARCH["sel_linear"]="Doğrusal çekirdek, yeniden seçim"
    analyze(df,{**dict(prior), "sel_linear":new})
    np.save(TAB/"dogrusal_skor.npy",new)
    print(summary)


if __name__=='__main__':
    with threadpool_limits(2): run()
