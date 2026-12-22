"""Build vector report and editable Markdown from the stage 15 tables."""
from stage15_figures import FIG,OUT,TAB,fmt,pd,plt,figures,TR
from matplotlib.font_manager import findfont,FontProperties
import fitz
import zipfile
from pathlib import Path

doc=fitz.open()
md=['# Türkçe konuşmada duygu tanıma — Bulgular ve tartışma']
ink=(.08,.18,.28); teal=(0,.43,.41); gray=(.29,.37,.45); rule=(.83,.88,.9)
fonts={k:findfont(FontProperties(family='DejaVu Sans',weight=w)) for k,w in [('reg','normal'),('bold','bold')]}
metrics={k:fitz.Font(fontfile=f) for k,f in fonts.items()}


def text(x,y,s,size=10,color=ink,font='reg'):
    assert x+metrics[font].text_length(s,fontsize=size)<574,s
    page.insert_text((x,y),s,fontsize=size,fontname=font,color=color)


def start(section,title):
    global page,yy
    page=doc.new_page(width=595,height=842)
    for k,f in fonts.items(): page.insert_font(fontname=k,fontfile=f)
    text(40,38,'TurEV-DB    /    BULGULAR VE TARTIŞMA',9,teal,'bold')
    text(425,38,section,9,gray,'bold')
    page.draw_line((40,51),(555,51),color=rule)
    text(40,86,title,21,ink,'bold')
    page.draw_line((40,795),(555,795),color=rule)
    text(40,814,'Türkçe konuşmada duygu tanıma    /    1.735 kayıt    /    6 konuşmacı',8,gray)
    text(521,814,f'{len(doc):02d} / 05',8,teal,'bold')
    md.append('## '+title)
    yy=111


def para(s,small=False):
    global yy
    md.append(s)
    size=9 if small else 10.4
    line=''
    for word in s.split():
        trial=(line+' '+word).strip()
        if metrics['reg'].text_length(trial,fontsize=size)>513:
            text(40,yy,line,size,gray if small else ink)
            yy+=size*1.46
            line=word
        else: line=trial
    text(40,yy,line,size,gray if small else ink)
    yy+=size*1.46+9


def sub(s):
    global yy
    yy+=3
    text(40,yy,s,12,teal,'bold')
    yy+=20
    md.append('### '+s)


def plot(name,cap):
    global yy
    path=FIG/(name+'.pdf')
    with fitz.open(path) as pdf:
        h=515*pdf[0].rect.height/pdf[0].rect.width
        page.show_pdf_page(fitz.Rect(40,yy-7,555,yy-7+h),pdf,0)
    yy+=h+7
    md.append(f'![{cap}](grafikler/{name}.png)')
    para(cap,True)


def table(rows,xs):
    global yy
    lines=[]
    for i,row in enumerate(rows):
        if i%2==0:
            page.draw_rect((40,yy-12,555,yy+6),color=None,fill=(.91,.96,.96) if not i else (.964,.975,.98))
        for x,v in zip(xs,row):
            text(x,yy,str(v),9.1,teal if not i else ink,'bold' if not i else 'reg')
        lines.append('| '+' | '.join(map(str,row))+' |')
        if not i: lines.append('|'+'---|'*len(row))
        yy+=18
    md.append('\n'.join(lines))
    yy+=10


def end():
    print(len(doc),round(yy))
    assert yy<802


def report():
    figures()
    models=pd.read_csv(TAB/'modeller.csv').set_index('model')
    assert models.loc['İç LOSO','correct']==1398
    import json
    assert json.loads((TAB/'ozet.json').read_text())['two_sided_p']==.15625
    assert pd.read_csv(TAB/'konusmacilar.csv').without.lt(.8).sum()==2
    start('01    DEĞERLENDİRME','Yeni konuşmacılarda doğruluk %80,58')
    para('TurEV-DB üzerinde her konuşmacı bir kez dış test için ayrıldı. Emotion2Vec+ Base ve HuBERT özelliklerini birleştiren model, 1.735 kaydın 1.398’ini doğru sınıflandırdı. Makro F1 0,8040, sınıf duyarlılıklarının ortalaması (UAR) %80,38 ve Cohen κ değeri 0,7397 oldu.')
    plot('01_protokoller','Şekil 1. Dış kat tahminlerinden elde edilen doğruluklar. Üst panelde bir konuşmacı eğitim ve testte yer alabilir. Alt panelde test konuşmacısının hiçbir kaydı eğitimde kullanılmaz.')
    sub('Aynı veri, iki farklı değerlendirme sorusu')
    para('Beş katlı kayıt bazlı değerlendirmede RBF-SVM birleştiricisi %95,10 doğruluk verdi. Aynı yaklaşım, konuşmacı dışarıda bırakıldığında %47,15’e geriledi. Aradaki 47,95 yüzde puanlık fark, modelin yeni konuşmacılara aktarımını ayrıca ölçmenin önemini gösteriyor. Eğitim kümesinin büyüklüğü ve sınıf dağılımı da değiştiği için farkın tamamı konuşmacı kimliğiyle açıklanamaz.')
    para('Ana değerlendirmede her dış turun beş eğitim konuşmacısı arasında iç LOSO uygulandı. Altı ses hazırlama seçeneği ve altı HuBERT ağırlığı karşılaştırıldı. Ridge sınıflandırıcısı, tek bir kaydın farklı sürümlerini işledi. Test konuşmacısından ek kalibrasyon kaydı alınmadı.')
    para('Sabit 50/50 deneyinde kırpılmamış ses ve sessizlik eklenen sürüm kullanıldı. Base ile HuBERT eşit ağırlık aldığında %80,92 elde edildi. Bu ayar dış sonuçlar karşılaştırıldıktan sonra öne çıktığı için ana bulgu olarak iç seçimli %80,58 raporlandı.')
    end()
    start('02    KONUŞMACILAR','Altı konuşmacının beşinde artış')
    para('Önceki Center Loss modeli 1.346 kaydı doğru sınıflandırdı. Yeni yöntem 153 hatayı düzeltti ve önceki modelin doğru bildiği 101 kaydı yanlış sınıflandırdı. Net kazanç 52 kayıt, yani 3,00 yüzde puandı.')
    plot('02_konusmacilar','Şekil 2. Her satır aynı test konuşmacısındaki iki modelin doğruluğunu gösterir. Sağ sütundaki farklar yuvarlanmamış değerlerden hesaplandı.')
    sp=pd.read_csv(TAB/'konusmacilar.csv')
    table([['Konuşmacı','Kayıt','Önceki (%)','Yeni (%)','Düzelen','Yeni hata']]+
          [[r.speaker,r.n,fmt(r.old*100),fmt(r.new*100),r.gain,r.loss] for r in sp.itertuples()],
          [47,151,219,321,408,482])
    sub('Kişi başına eşit ağırlık verildiğinde')
    para('Altı doğruluk değerinin aritmetik ortalaması %81,31 oldu. Ana sonuçta her kayda eşit ağırlık verildiği için %80,58 elde edildi. En yüksek doğruluğa sahip 1157 kodlu konuşmacının yalnızca üzgün ve kızgın kayıtları vardır. Bu kişinin sonucu dört sınıflı diğer konuşmacılarla aynı kapsamda yorumlanamaz.')
    para('Her seferinde bir konuşmacının tahminleri toplamdan çıkarıldığında doğruluk %79,62 ile %81,81 arasında değişti. Altı senaryonun ikisinde %80 eşiğinin altına inildi. Model yeniden eğitilmedi. Bu kontrol, örneklemin bileşimine duyarlılığı gösterir.')
    end()
    start('03    HATA ANALİZİ','En zor sınıf sakin konuşma')
    para('Sakin sınıfındaki 408 kaydın 285’i doğru tahmin edildi. Bu sınıfta F1 değeri 0,6966 oldu. Diğer üç sınıfta F1 değerleri 0,8391 ile 0,8427 arasında değişti.')
    plot('03_karisiklik','Şekil 3. Karışıklık matrislerinde her hücre kayıt sayısını ve gerçek sınıf içindeki yüzdesini gösterir. Renkler iki panelde aynı ölçeği kullanır.')
    cl=pd.read_csv(TAB/'siniflar.csv').query("model=='İç LOSO'")
    table([['Sınıf','Kayıt','Kesinlik','Duyarlılık','F1']]+[[r[1],r[-1],*[fmt(v,4) for v in r[2:5]]] for r in cl.values],
          [47,157,244,356,475])
    sub('Hatalar hangi yönde değişti?')
    para('Model 64 üzgün kaydı sakin, 57 sakin kaydı üzgün olarak sınıflandırdı. Bu iki yön toplam 337 hatanın 121’ini (%35,91) oluşturdu. Önceki modelde aynı iki yönde 138 hata vardı. Sakin sınıfının doğru sayısı 257’den 285’e çıktı.')
    para('Her hata türü azalmadı. Kızgın kayıtların mutlu olarak tahmin edilme sayısı 16’dan 25’e çıktı. Bir sonraki hata incelemesinde bu iki karışıklık çiftinin örnekleri, konuşmacı ve sözcük dengesi korunarak dinlenebilir.')
    end()
    start('04    SINIF SKORLARI','Sınıf skorlarının ayırt etme gücü')
    para('Her duygu sırayla pozitif, kalan üç duygu negatif kabul edildi. Dış katların karar skorları birleştirildiğinde makro ROC-AUC 0,9443, sınıf bazlı ortalama kesinliklerin (AP) aritmetik ortalaması 0,8649 oldu.')
    plot('04_roc_pr','Şekil 4. Bire karşı diğerleri yöntemiyle ROC ve kesinlik–duyarlılık eğrileri. Kesikli gri köşegen rastgele sıralamayı gösterir. AP, basamaklı eğri üzerinden hesaplanmıştır.')
    curves=pd.read_csv(TAB/'roc_pr.csv')
    table([['Duygu','Sınıf payı (%)','ROC-AUC','AP']]+[[r.emotion,fmt(100*r.prevalence),fmt(r.auc,4),fmt(r.ap,4)] for r in curves.itertuples()],
          [47,184,329,465])
    sub('Yüksek AUC nasıl yorumlanmalı?')
    para('Sakin sınıfında AP 0,7408 ile en düşük düzeydedir. Bu sonuç karışıklık matrisindeki güçlükle tutarlıdır. ROC-AUC, bir sınıfın örneklerinin diğerlerinden ne kadar iyi sıralandığını ölçer. Dört sınıf arasından en yüksek skoru seçerek elde edilen doğrulukla farklı soruları yanıtlar.')
    para('Karar skorları kalibre edilmiş olasılıklar değildir. Her dış kat ayrı bir modelden geldiği için skor ölçekleri farklılaşabilir. Bu eğriler betimleyici amaçla sunulmuştur.',True)
    end()
    start('05    BELİRSİZLİK','Gözlenen artışın belirsizliği')
    para('Yeni modelin doğruluğu çalışma örnekleminde %80 hedefini aştı. Konuşmacı düzeyindeki %95 bootstrap aralığı %77,59–%83,97 olduğundan, yeni bir konuşmacı grubunda da %80’in aşılacağı sonucuna varılamaz.')
    plot('05_belirsizlik','Şekil 5. Noktalar gözlenen sonuçları, çizgiler konuşmacı kümeleriyle hesaplanan %95 yüzdelik aralıklarını gösterir. Dikey çizgiler üstte %80 hedefini, altta sıfır farkı gösterir.')
    sub('Eşleştirilmiş karşılaştırma')
    para('Aynı kişinin tüm tahminleri birlikte tutularak iki modelin tahminleri konuşmacı düzeyinde yer değiştirdi. 64 olası işaret düzeninin 10’unda mutlak doğruluk farkı gözlenen kadar büyük veya daha büyüktü. İki yönlü p = 0,15625 bulundu. Bu bulgu %5 düzeyinde istatistiksel üstünlük için yeterli kanıt sağlamadı.')
    para('Altı kişilik gruptan, her seçimde aynı kişinin yeniden seçilebildiği altılı örneklemler oluşturuldu. Olası 46.656 sıralı örneklemin tamamında eşleştirilmiş doğruluk farkı hesaplandı. %95 yüzdelik aralığı +0,40 ile +5,47 puandı. Bu aralık ile işaret sınaması farklı varsayımlara dayanır. Altı kümede yüzdelik yöntemi belirsizliği eksik yansıtabilir.')
    sub('Tezde yorum sınırı')
    para('Analiz mevcut dış tahminlere koşulludur. Modeller her örneklemde yeniden eğitilmedi. Dış katların eğitim verileri örtüşür ve aynı altı konuşmacı geliştirme boyunca tekrar kullanılmıştır. İşaret sınaması da konuşmacılar arasında bağımsız işaret değişimini varsayar. Sonuçlar keşifseldir. Doğrulama için önceden sabitlenmiş bir model ve yeni konuşmacılar gerekir.')
    end()
    doc.set_metadata({'title':'TurEV-DB | Konuşmacı bağımsız duygu tanıma','subject':'Aşama 15 • Bulgular ve tartışma'})
    doc.subset_fonts()
    doc.save(OUT/'Bulgular.pdf',garbage=4,deflate=True)
    (OUT/'Bulgular.md').write_text('\n\n'.join(md)+'\n')


if __name__=='__main__':
    report()
