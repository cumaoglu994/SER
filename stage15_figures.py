"""Produce Turkish thesis figures from the checked outer predictions."""
import os
from stage15_stats import OUT,TAB,TR,LABELS,A,B,compute,pd,np,m
os.environ.setdefault("MPLCONFIGDIR",str(OUT.parent/'runs/mpl15'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap

FIG=OUT/'grafikler'
INK='#142f48'; TEAL='#00766e'; GREY='#65798d'; GOLD='#ac4b15'; LIGHT='#dfe7eb'
COLORS=[TEAL,'#37599e',GOLD,'#794283']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
 'axes.labelcolor':INK,'axes.titleweight':'bold','axes.titlecolor':INK,'axes.edgecolor':LIGHT,
 'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'axes.axisbelow':True,'axes.grid':False,'legend.frameon':False})


def fmt(x,d=2):
    return f'{x:.{d}f}'.replace('.',',')


def save(f,name):
    for ext in ['png','pdf']:
        f.savefig(FIG/(name+'.'+ext),dpi=350,facecolor='white')
    plt.close(f)


def axis(a):
    a.grid(axis='x',color=LIGHT,lw=.7)
    a.tick_params(length=0,pad=6)
    a.spines['left'].set_visible(False)


def figures():
    FIG.mkdir(exist_ok=True,parents=True)
    y,scores=compute()
    models=pd.read_csv(TAB/'modeller.csv')
    sp=pd.read_csv(TAB/'konusmacilar.csv')
    f=plt.figure(figsize=(8.5,5.1))
    for k,(start,stop,title) in enumerate([(0,3,'Kayıt bazlı  ·  5 kat'),(3,9,'Konuşmacı bağımsız  ·  6 dış kat')]):
        ax=f.add_axes([.275,.66 if not k else .105,.65,.22 if not k else .43])
        axis(ax)
        for i,r in enumerate(models.iloc[start:stop].itertuples()):
            c=TEAL if r.model==B else (GOLD if r.model=='Sabit 50/50' else GREY)
            v=r.accuracy*100
            ax.hlines(i,0,v,color=c,lw=2)
            ax.plot(v,i,'o',color=c,ms=7)
            ax.text(v+2,i,fmt(v),va='center',color=c,fontweight='bold')
        ax.set(yticks=range(stop-start),yticklabels=models.model.iloc[start:stop].str.replace('RBF-SVM / LOSO','RBF-SVM'),
               ylim=(stop-start-.5,-.5),xlim=(0,107),xticks=range(0,101,20))
        ax.set_title(title,loc='left',pad=8,fontsize=12)
        if k: ax.set_xlabel('Doğruluk (%)')
        else: ax.tick_params(labelbottom=False)
    save(f,'01_protokoller')
    f,ax=plt.subplots(figsize=(8.5,4.35))
    f.subplots_adjust(left=.21,right=.86,top=.83,bottom=.18)
    axis(ax)
    for i,r in enumerate(sp.itertuples()):
        ax.plot([100*r.old,100*r.new],[i,i],color='#b2c1cb',lw=2.5)
        ax.plot(100*r.old,i,'o',ms=8,mfc='white',mec=GREY,mew=1.8,label=A if not i else None)
        ax.plot(100*r.new,i,'D',ms=7,color=TEAL,label='İç LOSO' if not i else None)
        ax.text(99,i,('+' if r.change>0 else '−')+fmt(abs(r.change)*100),color=TEAL if r.change>0 else GOLD,va='center',fontweight='bold')
    ax.text(99,-.83,'Fark (puan)',fontsize=9)
    ax.set(yticks=range(6),yticklabels=[f'{r.speaker}   (n={r.n})' for r in sp.itertuples()],
           ylim=(5.55,-.55),xlim=(68,98),xticks=range(70,96,5),xlabel='Doğruluk (%)')
    ax.legend(loc='lower left',bbox_to_anchor=(-.03,1.02),ncol=2)
    save(f,'02_konusmacilar')
    f,axes=plt.subplots(1,2,figsize=(8.5,4.1))
    f.subplots_adjust(left=.106,right=.985,top=.85,bottom=.17,wspace=.31)
    cmap=LinearSegmentedColormap.from_list('deniz',['#f4f8fa','#aad9d3',TEAL,INK])
    for ax,file,title in zip(axes,['onceki','ana'],[A,'İç LOSO']):
        cm=pd.read_csv(TAB/f'matris_{file}.csv',index_col=0).values
        rates=cm/cm.sum(1,keepdims=True)
        ax.imshow(rates,vmin=0,vmax=1,cmap=cmap)
        for i,j in np.ndindex(cm.shape):
            c='white' if rates[i,j]>.55 else INK
            ax.text(j,i-.10,str(cm[i,j]),ha='center',va='center',color=c,weight='bold',fontsize=11)
            ax.text(j,i+.17,'%'+fmt(100*rates[i,j],1),ha='center',va='center',color=c,fontsize=8)
        ax.set(xticks=range(4),yticks=range(4),xticklabels=TR,yticklabels=TR,xlabel='Tahmin')
        ax.tick_params(length=0,labelsize=9)
        ax.set_title(title,pad=11)
    axes[0].set_ylabel('Gerçek sınıf')
    save(f,'03_karisiklik')
    f,axes=plt.subplots(1,2,figsize=(8.5,4.45))
    f.subplots_adjust(left=.09,right=.98,top=.87,bottom=.16,wspace=.28)
    for k,ax in enumerate(axes):
        ax.grid(color=LIGHT,lw=.6)
        ax.set_xlim(0,1.015); ax.set_ylim(0,1.015)
        for axis_ in [ax.xaxis,ax.yaxis]: axis_.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,1)))
        if k==0: ax.plot([0,1],[0,1],color=GREY,lw=1,ls=':')
        for j,cl in enumerate(TR):
            truth=y==LABELS[j]; s=scores[:,j]
            if k==0:
                x,v,_=m.roc_curve(truth,s); val=m.roc_auc_score(truth,s)
            else:
                v,x,_=m.precision_recall_curve(truth,s); val=m.average_precision_score(truth,s)
            ax.step(x,v,where='post' if not k else 'pre',color=COLORS[j],ls=['-','--','-.',':'][j],
                    lw=1.65,label=f'{cl}    {fmt(val,3)}')
        ax.set_xlabel(['Yanlış pozitif oranı','Duyarlılık'][k])
        ax.set_ylabel(['Doğru pozitif oranı','Kesinlik'][k])
        ax.set_title(['ROC eğrileri  ·  AUC','Kesinlik–duyarlılık  ·  AP'][k],pad=10,fontsize=11)
        ax.legend(loc='lower left' if k else 'lower right',fontsize=9,frameon=True,edgecolor='white',framealpha=.95)
    save(f,'04_roc_pr')
    f,axes=plt.subplots(2,1,figsize=(8.5,4.25),gridspec_kw={'height_ratios':[1.6,1]})
    f.subplots_adjust(left=.21,right=.95,top=.91,bottom=.15,hspace=.94)
    iv=pd.read_csv(TAB/'bootstrap.csv').query("metric=='accuracy'")
    for i,r in enumerate(iv.itertuples()):
        a=axes[int(i==2)]; axis(a)
        center=100*([models.accuracy[6],models.accuracy[7],models.accuracy[7]-models.accuracy[6]][i])
        y0=1 if not i else 0; col=GREY if not i else TEAL
        a.errorbar(center,y0,xerr=[[center-r.low*100],[r.high*100-center]],fmt='o',capsize=5,color=col,lw=2)
        for val in [100*r.low,center,100*r.high]:
            a.text(val,y0+.24,fmt(val),ha='center',color=col,fontsize=9,weight='bold' if val==center else 'normal')
    axes[0].set(xlim=(72,86),ylim=(-.45,1.62),yticks=[0,1],yticklabels=[B,A],xlabel='Doğruluk (%)')
    axes[1].set(xlim=(-1,7),ylim=(-.42,.65),yticks=[0],yticklabels=['Eşleşmiş fark'],xlabel='Doğruluk farkı (yüzde puan)')
    for a,x in zip(axes,[80,0]): a.axvline(x,color=GOLD,ls='--',lw=1,zorder=0)
    save(f,'05_belirsizlik')


if __name__=='__main__':
    figures()
