"""Independent consistency checks for generated stage 16 results."""
from stage16 import TAB,RUN,pd,np,metrics,LABELS,TR,load_data
from itertools import product
import json

df=load_data()[0]
table=pd.read_csv(TAB/'tahminler.csv')
stats=pd.read_csv(TAB/'sonuclar.csv',index_col='key')
sp=pd.read_csv(TAB/'konusmaci.csv')
cl=pd.read_csv(TAB/'sinif.csv')
assert len(stats)==40 and stats.p.notna().sum()==38
np.testing.assert_array_equal(df.name,table.name)
np.testing.assert_array_equal(table.full,pd.read_csv(RUN/'stage14-selection/predictions.csv').predicted)
np.testing.assert_array_equal(table.full,table.sel_full)
np.testing.assert_array_equal(table.sel_linear,pd.read_csv(TAB/'dogrusal_tahmin.csv').predicted)
y=table.emotion
ref=(table.full==y).astype(int)
raw=dict(np.load(TAB/'skorlar.npz'))
raw['sel_linear']=np.load(TAB/'dogrusal_skor.npy')
for key,r in stats.iterrows():
    z=table[key]
    np.testing.assert_array_equal(np.array(LABELS)[raw[key].argmax(1)],z)
    dif=ref-(z==y).astype(int)
    assert r.n_correct==(z==y).sum()==sp[sp.key==key].correct.sum()
    assert r.net==r.helped-r.hurt==dif.sum()
    np.testing.assert_allclose([r.pp,r.f1,r.uar],[100*dif.mean(),metrics.f1_score(y,z,average='macro'),metrics.balanced_accuracy_score(y,z)])
    np.testing.assert_allclose(cl[cl.key==key].pp,[100*dif[y==l].mean() for l in LABELS],atol=1e-8)
    delta=dif.groupby(table.speaker).sum().to_numpy()
    if pd.notna(r.p):
        extreme=sum(abs(np.dot(sign,delta))>=abs(r.net) for sign in product([-1,1],repeat=6))
        assert r.p==extreme/64 and r.holm>=r.p
    assert r.low<=r.pp+1e-9 and r.high>=r.pp-1e-9
for key,folder in [('sel_pair','pad-raw'),('sel_clean','single-clean'),('sel_raw','single-original')]:
    np.testing.assert_array_equal(table[key],pd.read_csv(RUN/f'stage14-{folder}/predictions.csv').nested)
assert table.name.is_unique and len(table)==1735
print('OK: 40 rows, 1735 predictions each, 38 paired comparisons')
