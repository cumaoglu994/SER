"""Publication figures, stage 16."""
from stage16 import OUT,TAB,LAYERS,TR,pd,np
from stage15_figures import INK,TEAL,GOLD,GREY,LIGHT,fmt,axis,plt,LinearSegmentedColormap
FIG=OUT/'grafikler'


def save(f,name):
    for ext in ['png','pdf']:
        f.savefig(FIG/(name+'.'+ext),dpi=350,facecolor='white')
    plt.close(f)


def signed(x):
    return ('+' if x>0 else '−' if x<0 else '')+fmt(abs(x))


def figures():
    FIG.mkdir(exist_ok=True)
    s=pd.read_csv(TAB/'sonuclar.csv',index_col='key')
    f,ax=plt.subplots(figsize=(8.5,3.05))
    f.subplots_adjust(left=.295,right=.945,top=.95,bottom=.21)
    axis(ax)
    keys=['full','no_hub','no_base']
    for i,k in enumerate(keys):
        r=s.loc[k]
        ax.barh(i,100*r.accuracy,color=[TEAL,INK,GREY][i],height=.5)
        ax.text(100*r.accuracy+1,i,fmt(100*r.accuracy),va='center',fontweight='bold')
    ax.set(yticks=range(3),yticklabels=['Base + HuBERT','Yalnız Base','Yalnız HuBERT'],xlabel='Doğruluk (%)',xlim=(0,100),ylim=(2.5,-.5))
    save(f,'01_kodlayicilar')
    keys=['no_original','no_mean','no_hub','no_pad','no_std','no_norm','no_center','equal','no_clean','linear']
    f,ax=plt.subplots(figsize=(8.5,4.4))
    f.subplots_adjust(left=.34,right=.94,top=.96,bottom=.155)
    axis(ax)
    ax.axvline(0,color=INK,lw=.85)
    for i,k in enumerate(keys):
        r=s.loc[k]
        color=TEAL if r.pp>=0 else GOLD
        ax.errorbar(r.pp,i,xerr=[[r.pp-r.low],[r.high-r.pp]],fmt='o',lw=1.4,color=color,capsize=3)
        ax.text(6.5,i,signed(r.pp),va='center',color=color,fontweight='bold',fontsize=9)
    ax.set(yticks=range(len(keys)),yticklabels=['Kırpılmamış ses yok','Zaman ortalaması yok','HuBERT yok','Dolgulu ses yok','Standart sapma yok','Kayıt bazlı L2 yok','Merkezleme yok','Eşit ağırlık','Temiz sürüm yok','Doğrusal çekirdek'],
           xlim=(-2,7.6),ylim=(len(keys)-.5,-.5),xlabel='Tam model − değiştirilen model (yüzde puan)')
    save(f,'02_farklar')
    f,ax=plt.subplots(figsize=(8.5,3.65))
    f.subplots_adjust(left=.28,right=.955,top=.855,bottom=.07)
    cl=pd.read_csv(TAB/'sinif.csv').pivot(index='key',columns='class',values='pp')
    keys=['no_hub','no_original','no_pad','no_mean','no_std','linear']
    vals=cl.loc[keys,TR].values
    ax.imshow(vals,cmap=LinearSegmentedColormap.from_list('d',[GOLD,'#f7f8fa',TEAL]),vmin=-6,vmax=6,aspect='auto')
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,signed(v),ha='center',va='center',color='white' if abs(v)>3.5 else INK,weight='bold')
    ax.set(xticks=range(4),xticklabels=TR,yticks=range(6),yticklabels=['HuBERT yok','Kırpılmamış ses yok','Dolgulu ses yok','Zaman ortalaması yok','Standart sapma yok','Doğrusal çekirdek'])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=9)
    save(f,'03_duygular')
    f,ax=plt.subplots(figsize=(8.5,3.45))
    f.subplots_adjust(left=.13,right=.96,top=.8,bottom=.21)
    ax.axhline(0,color=INK,lw=1)
    ax.grid(axis='y',color=LIGHT)
    for j,(key,color,title) in enumerate([('drop',TEAL,'Belirtilen katman çıkarıldı'),('only',INK,'Yalnız belirtilen katman kullanıldı')]):
        values=[int(s.loc[key+str(l),'net']) for l in LAYERS]
        ax.bar(np.arange(5)+(.32*j-.16),values,width=.30,color=color,label=title)
    ax.set(xticks=range(5),xticklabels=LAYERS,xlabel='HuBERT katmanı',ylabel='Doğru sayısı farkı',yticks=range(-4,3),ylim=(-4.5,2.5))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=9)
    save(f,'04_katmanlar')
    f,ax=plt.subplots(figsize=(8.5,3.7))
    f.subplots_adjust(left=.32,right=.97,top=.82,bottom=.19)
    axis(ax)
    pairs=[('no_original','sel_noraw'),('no_pad','sel_nopad'),('no_hub','sel_base'),('linear','sel_linear'),('equal','sel_equal')]
    for i,(a,b) in enumerate(pairs):
        for j,key in enumerate([a,b]):
            v=s.loc[key,'pp']
            ax.plot(v,i+(-.13 if not j else .13),'o' if not j else 'D',ms=7,color=[TEAL,INK][j],
                    label=['Ayarlar korundu','İç seçim tekrarlandı'][j] if not i else None)
    ax.axvline(0,color=GREY,ls='--',lw=.8)
    ax.set(yticks=range(5),yticklabels=['Kırpılmamış ses yok','Dolgulu ses yok','HuBERT yok','Doğrusal çekirdek','Eşit ağırlık'],ylim=(4.5,-.5),xlim=(-1,3.55),xlabel='Tam model − değiştirilen model (yüzde puan)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,fontsize=9)
    save(f,'05_yeniden_secim')
    return s
