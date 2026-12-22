"""Create a private Passenger application archive from the local model cache."""
import csv
import io
from pathlib import Path
from zipfile import ZipFile
from huggingface_hub import hf_hub_download
from dann_features import REPO, REV
from stage6_features import HUBERT

ROOT = Path(__file__).resolve().parent
FILES = """passenger_wsgi.py stage17.py stage14_audio.py stage14_final.py
stage14_predict.py stage14_views.py stage14_ridge.py stage14.py stage6_features.py
dann_features.py egit.py loso_train.py veri_hazirla.py wav_features.py
demo17/app.js demo17/capture.js demo17/favicon.svg demo17/style.css
runs/stage14-pad-raw/features.npz runs/stage14-pad-raw/nested.npz""".split()


def build():
    target = ROOT / 'emotion.khidmatgo.com.zip'
    with ZipFile(target.with_suffix('.tmp'), 'w') as archive:
        for name in FILES:
            archive.write(ROOT / name, name)
        archive.write(ROOT / 'requirements-web.txt', 'requirements.txt')
        html = (ROOT / 'demo17/index.html').read_text()
        notice = 'Ses bu bilgisayarda işlenir ve diske kaydedilmez.'
        if notice not in html:
            raise RuntimeError('Yayın öncesi ses bilgilendirmesini kontrol edin.')
        html = html.replace(notice, 'Mikrofonu başlattığınızda veya dosya seçtiğinizde ses parçaları analiz için emotion.khidmatgo.com sunucusuna gönderilir. Yalnızca paylaşma izniniz olan sesleri kullanın.')
        html = html.replace('<title>', '<link rel="canonical" href="https://emotion.khidmatgo.com/"><title>')
        html = ''.join(line for line in html.splitlines(True) if '<b>Örnekler</b>' not in line)
        archive.writestr('demo17/index.html', html)
        ids = io.StringIO()
        writer = csv.writer(ids)
        writer.writerow(['pcm_hash'])
        with (ROOT / 'data/clean/manifest.csv').open() as manifest:
            writer.writerows([row['pcm_hash']] for row in csv.DictReader(manifest))
        archive.writestr('data/clean/manifest.csv', ids.getvalue())
        for repo, rev, files in [(REPO, REV, ['emotion2vec_plus_base.onnx']),
                                 (*HUBERT, ['config.json', 'pytorch_model.bin'])]:
            for filename in files:
                src = hf_hub_download(repo, filename, revision=rev, local_files_only=True)
                archive.write(src, f"models/models--{repo.replace('/', '--')}/snapshots/{rev}/{filename}")
    target.with_suffix('.tmp').replace(target)
    print(target)


if __name__ == '__main__':
    build()
