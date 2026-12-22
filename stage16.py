"""Stage 16: paired ablations conditional on the stage 14 inner selections."""
import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn import metrics
from threadpoolctl import threadpool_limits
from stage14 import BASE,CLEAN,LABELS,read,load_data,splits
from stage14_select import CANDIDATES
from stage14_final import WEIGHTS,GAMMA,RIDGE,train,gram

OUT=BASE/'tez_asama16'
TAB=OUT/'tablolar'
RUN=BASE/'runs'
LAYERS=[2,4,6,9,12]
TR=['Mutlu','Üzgün','Sakin','Kızgın']
TESTS={
'full':'Tam model','no_base':'Base çıkarıldı','no_hub':'HuBERT çıkarıldı',
'no_original':'Kırpılmamış sürüm çıkarıldı','no_pad':'Dolgulu sürüm çıkarıldı',
'no_clean':'Temiz sürüm çıkarıldı','unpad':'Dolgu yerine temiz ses',
'clean_only':'Yalnız temiz sürüm','original_only':'Yalnız kırpılmamış sürüm',
'pad_only':'Yalnız dolgulu sürüm',
'no_center':'Base merkezleme kaldırıldı','no_norm':'Kayıt bazlı L2 kaldırıldı',
'no_mean':'Zaman ortalaması çıkarıldı','no_std':'Standart sapma çıkarıldı',
'no_base_sd':'Base standart sapması çıkarıldı','no_hub_sd':'HuBERT standart sapması çıkarıldı',
'unregularized':'Ridge cezası kaldırıldı','linear':'Doğrusal çekirdek','equal':'Eşit ağırlık',
**{f'drop{k}':f'HuBERT katman {k} çıkarıldı' for k in LAYERS},
**{f'only{k}':f'HuBERT yalnız katman {k}' for k in LAYERS}}
SEARCH={'sel_full':'Tüm adaylar','sel_base':'HuBERT olmadan','sel_clean':'Yalnız temiz sürüm',
'sel_raw':'Yalnız kırpılmamış sürüm','sel_pair':'Dolgu ve kırpılmamış sürüm',
'sel_equal':'Eşit ağırlık','sel_single':'Tek sürüm seçimi','sel_nopad':'Dolgulu sürüm olmadan',
'sel_noraw':'Kırpılmamış sürüm olmadan','sel_noclean':'Temiz sürüm olmadan'}


def restrict(key,views,w):
    return {'sel_full':True,'sel_base':w==0,'sel_clean':views==['clean'],
        'sel_raw':views==['original'],'sel_pair':views==['pad','original'],
        'sel_equal':w==.5,'sel_single':len(views)==1,'sel_nopad':'pad' not in views,
        'sel_noraw':'original' not in views,'sel_noclean':'clean' not in views}[key]


def transform(name,vs,w,base,hub,a):
    views=list(vs)
    if name in ('no_original','no_pad','no_clean'):
        views=[v for v in views if v!=name[3:]]
    if name=='unpad':
        views=['clean' if v=='pad' else v for v in views]
    if name.endswith('_only'): views=[name[:-5]]
    if name=='equal': w=.5
    if name=='no_base': w=1.
    if name=='no_hub': w=0.
    layers=[i for i,k in enumerate(LAYERS) if name!=f'drop{k}' and
            (not name.startswith('only') or name==f'only{k}')]
    def block(x,branch):
        x=x.astype(float)
        if name=='no_mean': x=x[:,768:]
        if name in ('no_std','no_'+branch+'_sd'): x=x[:,:768]
        if branch=='base' and name!='no_center': x=x-x.mean(1,keepdims=True)
        if name=='no_norm':
            return x/np.sqrt((x[a]**2).sum(1).mean())
        return normalize(x)
    b=block(np.mean([base[v] for v in views],axis=0),'base')
    h=np.column_stack([block(hub[:,i],'hub') for i in layers])
    return np.column_stack([b*np.sqrt(1-w),h*np.sqrt(w/len(layers))])


def fit_predict(x,a,b,y,name):
    dot=x@x[a].T
    if name=='linear': k=dot
    elif name=='no_norm':
        n=(x*x).sum(1)
        k=np.exp(-GAMMA*np.maximum((n[:,None]+n[a])/2-dot,0))
    else: k=np.exp(-GAMMA*np.maximum(1-dot,0))
    return k[b]@train(k[a],y[a],0. if name=="unregularized" else RIDGE)+.25


def analyze(df,results):
    y=df.label.values
    pred=df[['name','speaker','speaker_fold','emotion']].copy()
    speakers=sorted(df.speaker.unique())
    masks=np.array([df.speaker.values==s for s in speakers])
    signs=np.array(list(product([-1,1],repeat=6)))
    weights=np.eye(6,dtype=int)[np.array(list(product(range(6),repeat=6)))].sum(1)
    n=weights@masks.sum(1)
    ref=results['full'].argmax(1)
    hits=(ref==y).astype(int)
    stats=[]; per=[]; cl=[]
    for key,label in {**TESTS,**SEARCH}.items():
        z=results[key].argmax(1)
        pred[key]=np.array(LABELS)[z]
        ok=(z==y).astype(int)
        delta=hits-ok
        ds=masks@delta
        lo,hi=np.quantile(100*(weights@ds)/n,[.025,.975])
        p=(np.abs(signs@ds)>=abs(ds.sum())).mean()
        stats.append(dict(key=key,label=label,n_correct=ok.sum(),accuracy=ok.mean(),
            f1=metrics.f1_score(y,z,average='macro'),uar=metrics.balanced_accuracy_score(y,z),
            net=delta.sum(),pp=100*delta.mean(),changed=(ref!=z).sum(),
            helped=(delta==1).sum(),hurt=(delta==-1).sum(),positive=(ds>0).sum(),
            negative=(ds<0).sum(),low=lo,high=hi,p=p))
        for s,mask in zip(speakers,masks):
            per.append([key,s,mask.sum(),ok[mask].sum(),ok[mask].mean(),100*delta[mask].mean()])
        for i,(pr,rec,f1,cnt) in enumerate(zip(*metrics.precision_recall_fscore_support(
                y,z,labels=range(4),zero_division=0))):
            cl.append([key,TR[i],cnt,pr,rec,f1,100*delta[y==i].mean()])
    stats=pd.DataFrame(stats).set_index('key')
    tests=stats.drop(['full','sel_full']).p.sort_values()
    stats['holm']=(tests*np.arange(len(tests),0,-1)).cummax().clip(upper=1)
    stats.loc[['full','sel_full'],'p']=np.nan
    stats.to_csv(TAB/'sonuclar.csv')
    pd.DataFrame(per,columns=['key','speaker','n','correct','accuracy','pp']).to_csv(TAB/'konusmaci.csv',index=False)
    pd.DataFrame(cl,columns=['key','class','n','precision','recall','f1','pp']).to_csv(TAB/'sinif.csv',index=False)
    pred.to_csv(TAB/'tahminler.csv',index=False)
    print(stats[['n_correct','pp','positive','negative','p']].round(3).to_string())


def main():
    TAB.mkdir(exist_ok=True,parents=True)
    df=load_data()[0]
    y=df.label.values
    assert len(df)==1735 and list(df.emotion)==list(np.array(LABELS)[y])
    ref=pd.read_csv(RUN/'stage14-selection/predictions.csv')
    np.testing.assert_array_equal(ref.name,df.name)
    cfg=json.loads((RUN/'stage14-selection/report.json').read_text())
    reports={}; grids={}
    for key in CANDIDATES:
        folder=RUN/f'stage14-{key}'
        r=reports[key]=json.loads((folder/'report.json').read_text())
        assert r['weights']==WEIGHTS and r['labels']==LABELS and r['gamma']==GAMMA and r['ridge']==RIDGE
        pred=pd.read_csv(folder/'predictions.csv')
        np.testing.assert_array_equal(pred.name,df.name)
        grids[key]=np.load(folder/'scores.npz')['grid']
        for i,w in enumerate(WEIGHTS):
            np.testing.assert_array_equal(np.array(LABELS)[grids[key][i].argmax(1)],pred[str(w)])
    base={k:read(k,df) for k in ('clean','pad','original')}
    with np.load(CLEAN/'hubert.npz') as f:
        np.testing.assert_array_equal(f['ids'],df.pcm_hash.to_numpy(str))
        np.testing.assert_array_equal(f['layers'],LAYERS)
        h=f['X']
    scores={k:np.full((len(y),4),np.nan) for k in [*TESTS,*SEARCH]}
    choices=[]
    for t,a,b in splits(df,'speaker'):
        c=cfg['choices'][str(t)]
        assert c['speaker']==str(df.speaker.iloc[b[0]])
        v=reports[c['views']]['views']
        for k in SEARCH:
            options=[]
            for key,r in reports.items():
                choice=r['choices'][str(t)]
                assert choice['n']==len(a)
                for count,neg_mse,i in choice['ranking']:
                    if restrict(k,r['views'],WEIGHTS[i]):
                        options.append((count,neg_mse,key,i))
            count,_,view,i=max(options,key=lambda z:z[:2])
            scores[k][b]=grids[view][i,b]
            choices.append([t,k,view,WEIGHTS[i],count,len(a)])
            if k=='sel_full': assert view==c['views'] and WEIGHTS[i]==c['weight']
        for k in TESTS:
            x=transform(k,v,c['weight'],base,h,a)
            scores[k][b]=fit_predict(x,a,b,y,k)
        np.testing.assert_allclose(scores['full'][b],scores['sel_full'][b],atol=1e-7)
        print('fold',t,flush=True)
    assert all(np.isfinite(x).all() for x in scores.values())
    np.testing.assert_array_equal(np.array(LABELS)[scores['full'].argmax(1)],ref.predicted)
    pd.DataFrame(choices,columns=['fold','key','views','weight','correct_inner','n_inner']).to_csv(TAB/'secimler.csv',index=False)
    np.savez_compressed(TAB/'skorlar.npz',**scores)
    analyze(df,scores)


if __name__=='__main__':
    with threadpool_limits(2): main()
