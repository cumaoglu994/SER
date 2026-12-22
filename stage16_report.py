"""Build vector report and editable Markdown from the stage 16 tables."""
from stage16_figures import FIG,OUT,TAB,fmt,pd,plt,figures,TR,signed
from matplotlib.font_manager import findfont,FontProperties
import fitz
import zipfile
from pathlib import Path

doc=fitz.open()
md=['# Türkçe konuşmada duygu tanıma — Bileşen analizi']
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
    text(40,38,'TurEV-DB    /    BİLEŞEN ANALİZİ',9,teal,'bold')
    text(425,38,section,9,gray,'bold')
    page.draw_line((40,51),(555,51),color=rule)
    text(40,86,title,21,ink,'bold')
    page.draw_line((40,795),(555,795),color=rule)
    text(40,814,'Türkçe konuşmada duygu tanıma    /    1.735 kayıt    /    6 konuşmacı',8,gray)
    text(521,814,f'{len(doc):02d} / 06',8,teal,'bold')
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


def appendix(rows,y):
    lines=[]
    for i,row in enumerate(rows):
        if i%2==0 or i==29:
            page.draw_rect((40,y-10,555,y+4),color=None,fill=(.91,.96,.96) if i in (0,29) else (.964,.975,.98))
        for x,v in zip([46,285,343,430,480,514],row):
            text(x,y,v,8.2,teal if i==0 else ink,'bold' if i==0 else 'reg')
        lines.append('| '+' | '.join(row)+' |')
        if i==0: lines.append('|'+'---|'*len(row))
        y+=15.5
    assert y<793
    md.append('\n'.join(lines))


def report():
    s=figures()
    assert s.loc['full','n_correct']==1398 and s.p.count()==38
    def comparison(keys):
        rows=[['Deney','Doğru','Doğruluk (%)','Makro F1','Fark (puan)']]
        for key in keys:
            r=s.loc[key]
            rows.append([r.label,int(r.n_correct),fmt(r.accuracy*100),fmt(r.f1,4),signed(r.pp)])
        table(rows,[47,268,332,420,486])

    start('01    KODLAYICILAR','En büyük kayıp Base çıkarılınca görüldü')
    para('TurEV-DB’de tek kayıtla duygu tanıyan model, konuşmacıların sırayla dışarıda tutulduğu altı katta 1.735 kaydın 1.398’ini doğru sınıflandırdı. Emotion2Vec+ Base dalı çıkarıldığında 558, HuBERT dalı çıkarıldığında 17 doğru tahmin kaybedildi. Her karşılaştırmada aynı kayıtlar kullanıldı.')
    plot('01_kodlayicilar','Şekil 1. Tam model ve tek kodlayıcılı modellerin dış kat doğruluğu. Tek dal kaldığında o dalın ağırlığı 1’e getirildi. Diğer ayarlar aynı tutuldu.')
    comparison(['full','no_base','no_hub'])
    sub('HuBERT’in katkısı konuşmacılara nasıl dağıldı?')
    para('Base dalına HuBERT eklendiğinde 29 hata düzeldi, 12 yeni hata oluştu. Beş kişide doğru sayısı arttı, birinde değişmedi. En büyük artış 7895 kodlu konuşmacıda gerçekleşti. Bu kişinin 273 kaydında doğru tahmin sayısı 195’ten 202’ye çıktı.')
    para('HuBERT tek başına %48,41 doğruluğa ulaştı. Bu sonuç, Base ile birlikte seçilmiş ayarların korunduğu deney için geçerlidir. HuBERT’in tek başına ulaşabileceği en yüksek performansı göstermez.')
    para('Okuma kılavuzu — Fark, tam modelin doğruluğundan karşılaştırılan modelin doğruluğu çıkarılarak hesaplandı. Pozitif değer, bileşen kaldırıldığında doğruluğun düştüğünü gösterir. Etkiler birbirine bağlı olduğu için farklar toplanamaz.',True)
    end()

    start('02    ÖZELLİKLER','Ses hazırlama ve zaman özetleri')
    para('Base dalında aynı kaydın kırpılmamış, temizlenmiş ve iki ucuna 150 ms sessizlik eklenmiş temiz sürümleri kullanıldı. İç doğrulama beş dış katta kırpılmamış ve dolgulu sesleri, bir katta üç sürümü birlikte seçti. HuBERT her zaman temiz sesi aldı.')
    plot('02_farklar','Şekil 2. Seçili deneylerde doğruluk farkı ve konuşmacı bazlı %95 bootstrap aralığı. Sıfır çizgisinin solunda kalan noktalar değiştirilen modelin daha çok doğru tahmin ürettiğini gösterir.')
    sub('Kırpılmamış sesin etkisi')
    para('Kırpılmamış sürüm çıkarıldığında altı konuşmacının tümünde doğruluk düştü. Net kayıp 56 kayıttı. Dolgulu sürüm çıkarıldığında kayıp 10, aynı sürümün yerine temiz ses verildiğinde beş kayıttı. İkinci karşılaştırma sürüm sayısını koruyarak sessizlik eklemenin etkisini sınar.')
    sub('Zaman ortalaması ve standart sapma')
    para('Her iki dalda zaman ortalaması kaldırıldığında 36, standart sapma kaldırıldığında 10 doğru tahmin kaybedildi. Ortalama ve standart sapmayı birlikte kullanmak bu modelde daha iyi sonuç verdi. Base merkezlemesi kaldırıldığında bir, kayıt bazlı L2 normalizasyonu değiştirildiğinde iki doğru tahmin kaybedildi.')
    end()

    start('03    DUYGULAR','Etki duygu sınıfına göre değişiyor')
    para('Kırpılmamış sürüm çıkarıldığında en büyük duyarlılık kaybı üzgün sınıfında görüldü. Zaman ortalaması kaldırıldığında ise en büyük düşüş sakin sınıfındaydı. Bu farklar genel doğrulukta görülen değişimin hangi sınıflardan kaynaklandığını gösterir.')
    plot('03_duygular','Şekil 3. Tam model ile değiştirilen model arasındaki duyarlılık farkı (yüzde puan). Her sütunun paydası o duygunun gerçek kayıt sayısıdır. Turuncu hücrelerde değiştirilen model daha başarılıdır.')
    sub('HuBERT hangi sınıflarda katkı sağladı?')
    cls=pd.read_csv(TAB/'sinif.csv').pivot(index='key',columns='class',values='recall')
    totals=[357,483,408,487]
    rows=[['Duygu','Kayıt','Yalnız Base (%)','Tam model (%)','Ek doğru']]
    for cl,n in zip(TR,totals):
        old,new=cls.loc['no_hub',cl],cls.loc['full',cl]
        rows.append([cl,n,fmt(100*old),fmt(100*new),round((new-old)*n)])
    table(rows,[47,155,239,366,489])
    para('HuBERT’in en belirgin katkısı kızgın sınıfında görüldü. Buna rağmen sınıf değiştiren hatalar tek yönde ilerlemedi. Örneğin standart sapmanın çıkarılması mutlu sınıfında duyarlılığı 1,96 puan düşürürken sakin sınıfında 0,49 puan artırdı.')
    para('Sınıf bazlı karşılaştırmalar betimleyicidir. Her sınıf için ayrı anlamlılık testi yapılmadı.',True)
    end()

    start('04    KATMANLAR','Katman seçiminin etkisi sınırlı kaldı')
    para('HuBERT’in 2, 4, 6, 9 ve 12. katmanları iki deney dizisinde incelendi. İlkinde her seferinde bir katman çıkarıldı. İkincisinde HuBERT dalında tek bir katman bırakıldı. Her iki dizide Base dalı korundu ve HuBERT’in toplam ağırlığı etkin katmanlara eşit dağıtıldı.')
    plot('04_katmanlar','Şekil 4. Doğru tahmin sayısı farkı. Örneğin 9. katman çıkarıldığında tam modele göre dört ek kayıt doğru sınıflandırıldı. Tüm değişimler 1.735 kayıt üzerinden hesaplandı.')
    rows=[['Katman','Çıkarılınca (%)','Tek başına (%)¹','Çıkarılınca değişen tahmin']]
    for k in [2,4,6,9,12]:
        a=s.loc[f'drop{k}'];b=s.loc[f'only{k}']
        rows.append([k,fmt(a.accuracy*100),fmt(b.accuracy*100),int(a.changed)])
    table(rows,[47,130,252,363])
    para('¹ Tek katman deneyi yalnızca HuBERT dalını sınırlar. Base dalındaki tüm seçili özellikler korunur.',True)
    sub('Daha basit bir model mümkün mü?')
    para('Yalnız 12. katmanı kullanmak 1.399 doğru tahminle tam modele çok yakın sonuç verdi. HuBERT özellik vektörü 7.680’den 1.536 boyuta indi. Son katmana ulaşmak için önceki katmanların yine hesaplanması gerektiğinden, bu deney çıkarım süresinin azaldığını kanıtlamaz.')
    para('Bir katman çıkarıldığında net değişim bir kayıp ile dört ek doğru arasında kaldı. Bu küçük farklar tek bir katmanın vazgeçilmez olduğu sonucunu desteklemiyor.')
    end()

    start('05    YORUM','Ayarlar yeniden seçilince sonuç değişti')
    para('Her dış katta diğer beş kişi arasında iç LOSO uygulandı. İlk karşılaştırmada tam modelin seçtiği kalan ayarlar korundu. İkinci karşılaştırmada kısıta uygun ses sürümleri ve HuBERT ağırlıkları iç doğrulama sonuçlarına göre yeniden seçildi.')
    plot('05_yeniden_secim','Şekil 5. Aynı değişikliğin iki seçim düzeninde tam modele göre etkisi. Dikey çizgi sıfır farkı gösterir. Doğrusal modelde iç eğitimler yeniden yapıldı.')
    sub('Sınıflandırıcı ve düzenleme')
    para('Ridge düzenleme katsayısını 0,25’ten sıfıra indirmek 93 doğru tahmin kaybına yol açtı (%75,22). Doğrusal çekirdek, önceki ayarlarla %81,15 doğruluk verdi. Kendi iç seçiminden sonra %80,17’ye indi. Bu nedenle tezdeki ana sonuç %80,58 olarak korundu.')
    para('Kırpılmamış ses çıkarıldığında 3,23 puanlık kayıp yeniden seçimle 0,40 puana düştü. Eşit ağırlık kullanımı doğru sayısını değiştirmedi. Ağırlık seçiminin ek katkısı bu veri üzerinde gösterilemedi.')
    sub('İstatistiksel sınırlar ve tez sonucu')
    para('Konuşmacı düzeyindeki 64 işaret düzeniyle iki yönlü sınama yapıldı. En düşük ham p değeri 0,03125’ti. 38 karşılaştırma için Holm düzeltmesinden sonra hiçbir fark %5 düzeyinde anlamlı değildi. Altı konuşmacı ve örtüşen eğitim kümeleri çıkarımı sınırlar.')
    para('Bu örneklemde en büyük katkı Base dalından geldi. Ridge düzenlemesi ve zaman ortalaması korunmalı. HuBERT’in daha küçük ek katkısının genellenebilirliği bağımsız konuşmacılarda sınanmalıdır.')
    end()
    start('06    EK TABLO','Tüm karşılaştırmalar')
    para('İlk 28 satırda kalan ayarlar korunmuştur. Son 10 satırda iç seçim kısıta göre tekrarlanmıştır. Fark, tam modelin net doğru sayısı avantajını gösterir. p sütununda düzeltilmemiş iki yönlü değerler yer alır. Holm düzeltmesinden sonra tüm p değerleri 1,000 oldu.',True)
    rows=[['Deney','Doğru','Doğruluk (%)','F1','Fark','p']]
    for key,r in s.drop(['full','sel_full']).iterrows():
        label=('İç seçim / ' if key.startswith('sel_') else '')+r.label
        rows.append([label,str(int(r.n_correct)),fmt(r.accuracy*100),fmt(r.f1,4),str(int(r.net)),fmt(r.p,4)])
    appendix(rows,yy)
    doc.set_metadata({'title':'TurEV-DB | Bileşen analizi','subject':'Aşama 16'})
    doc.subset_fonts()
    doc.save(OUT/'Bilesen_analizi.pdf',garbage=4,deflate=True)
    (OUT/'Bilesen_analizi.md').write_text('\n\n'.join(md)+'\n')


if __name__=='__main__':
    report()
