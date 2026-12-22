from pathlib import Path
from itertools import product
import unicodedata as u
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
here=Path(__file__).parent
root=here.parent
d=pd.read_csv(root/'data/clean/manifest.csv')
def read(file):
 t=pd.read_csv(root/file,keep_default_na=False)
 np.testing.assert_array_equal(t.name,d.name)
 return t
def norm(s):
 return ''.join(c for c in u.normalize('NFC',s).replace('I','ı').replace('İ','i').lower() if c.isalnum())
texts=read('data/clean/mm_texts.csv')
match=texts.asr.map(norm)==texts.reference.map(norm)
mm=read('tez_asama18/crossgate_loso.csv')
mr=read('runs/20261222-184401-mm/predictions.csv')
final=read('runs/stage14-selection/predictions.csv')
pair=read('runs/20261222-190907-loso/predictions.csv')
models={'record':pair.record,'loso':pair.loso,'mm':mm.asr,'control':mm.no_text,'ref':mm.reference,'main':final.predicted,'prior':final.prior}
y=d.emotion
def paired(k,l):
 a=(models[k]==y).astype(int)
 b=(models[l]==y).astype(int)
 v=(a-b).groupby(d.speaker).sum().values
 print(k,l,v,sum(abs(np.dot(t,v))>=abs(v.sum()) for t in product([-1,1],repeat=6))/64)
paired('mm','control');paired('ref','control')
rows=[]
for name,mask in [('all',d.name.notna()),('four',d.speaker.isin([1234,1358,1984,6783])),('match',match),('other',~match)]:
 for key,p in models.items():
  rows.append([name,key,int(mask.sum()),int((p[mask]==y[mask]).sum()),(p[mask]==y[mask]).mean(),f1_score(y[mask],p[mask],average='macro')])
df=pd.DataFrame(rows,columns=['subset','model','n','correct','accuracy','f1'])
df.to_csv(here/'duyarlilik.csv',index=False)
print(df.round(4).to_string(index=False))
for k in [mm,mr]:
 for field in ['asr','reference']:
  a=k[field].eq(y);b=k.no_text.eq(y)
  print(field,int((a&~b).sum()),int((~a&b).sum()),int((k[field]!=k.no_text).sum()))
print(pd.crosstab(pair.record==y,pair.loso==y))
print(pd.crosstab(y,match))
print('Word counts per fold',[(d.loc[d.speaker!=p,'word_group'].nunique(),d.loc[d.speaker==p,'word_group'].nunique()) for p in d.speaker.unique()])
