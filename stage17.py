"""Loopback-only Turkish speech demonstrator. Audio and predictions stay in memory."""
import argparse
import io
import json
import os
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from threading import Lock
from time import perf_counter
import webbrowser

os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'

import numpy as np
import soundfile as sf
import torch
from stage14_audio import encode_waveform,encoder,load_encoder
from stage14_final import combine,gram,train,LABELS
from veri_hazirla import BASE,RAW,EMOTIONS

APP=BASE/'demo17'
OUT=BASE/'runs/stage14-pad-raw'
WORDS={'sevgi':'Sevgi','gunes':'Güneş'}
SAMPLES={f'{word}-{i}': RAW/'Sound Source'/emotion/f'1984_{EMOTIONS[emotion]}_{word}.wav'
         for word in WORDS for i,emotion in enumerate(LABELS)}
ASSETS={'/favicon.svg':('favicon.svg','image/svg+xml'),'/':('index.html','text/html; charset=utf-8'),'/style.css':('style.css','text/css'),
        '/app.js':('app.js','text/javascript'),'/capture.js':('capture.js','text/javascript')}
LIMIT=6*96000*4
LOCK=Lock()


class Recognizer:
    def __init__(self, *, include_examples=True):
        torch.set_num_threads(3)
        self.encoders=encoder(),load_encoder(False)
        import pandas as pd
        from veri_hazirla import CLEAN
        d=pd.read_csv(CLEAN/'manifest.csv')
        with np.load(OUT/'features.npz') as f,np.load(OUT/'nested.npz') as m:
            np.testing.assert_array_equal(f['ids'],d.pcm_hash.to_numpy(str))
            np.testing.assert_array_equal(m['labels'],LABELS)
            self.names=m['names'].tolist()
            self.weight=float(m['weight'])
            self.gamma=float(m['gamma'])
            ref=combine(f['base'],f['hubert'],self.weight)
            self.full=(ref,m['alpha'])
        self.examples={}
        if not include_examples:
            return
        # The built-in recordings use the original held-out speaker fold.
        choice=json.loads((BASE/'runs/stage14-selection/report.json').read_text())['choices']['4']
        if (choice['speaker'],choice['views'],choice['weight'],self.names)!=('1984','pad-raw',self.weight,['pad','original']):
            raise ValueError('Beklenmeyen dış kat ayarı')
        ids=d.speaker.values!=1984
        assert ids.sum()==1407 and (d.speaker_fold.values[~ids]==4).all()
        x=ref[ids]
        self.demo=(x,train(gram(x,x,self.gamma),d.label.values[ids],.25))
        for key,path in SAMPLES.items():
            if path.is_file():
                self.examples[key]=path.read_bytes()

    def analyze(self,x,sr,example=False):
        start=perf_counter()
        if not 8000<=sr<=96000 or not .20*sr<=len(x)<=6*sr:
            raise ValueError('Ses parçası 0,2–6 saniye olmalı.')
        if not np.isfinite(x).all() or np.max(np.abs(x))>4:
            raise ValueError('Geçersiz ses verisi.')
        if np.std(x)<.0008 or np.ptp(x)<.005:
            raise ValueError('Ses çok düşük. Mikrofona daha yakın konuşun.')
        b,h=encode_waveform(x,sr,self.names,*self.encoders)
        query=combine(b,h,self.weight)
        ref,alpha=self.demo if example else self.full
        z=(gram(query,ref,self.gamma)@alpha+.25)[0]
        if not np.isfinite(z).all():
            raise ValueError('Ses çözümlenemedi.')
        return dict(scores=z.tolist(),winner=int(z.argmax()),ms=round((perf_counter()-start)*1000),
                    seconds=len(x)/sr,heldout=example)

    def sample(self,key):
        x,sr=sf.read(io.BytesIO(self.examples[key]),always_2d=True)
        return self.analyze(x.mean(1),sr,True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,data,status=200,kind='application/json'):
        if isinstance(data,dict):
            data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Permissions-Policy','microphone=(self), camera=()')
        self.send_header('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'")
        self.end_headers()
        try: self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError): pass

    def allowed(self):
        host='127.0.0.1:'+str(self.server.server_port)
        if self.headers.get('Host')==host and self.headers.get('Origin') in (None,'http://'+host):
            return True
        self.reply({'error':'Erişim engellendi.'},403)

    def do_GET(self):
        if not self.allowed(): return
        if self.path in ASSETS:
            name,kind=ASSETS[self.path]
            return self.reply((APP/name).read_bytes(),kind=kind)
        if self.path=='/status':
            return self.reply(dict(samples=list(self.server.model.examples),words=WORDS))
        if self.path.startswith('/sample/'):
            key=self.path[8:]
            if key in self.server.model.examples:
                return self.reply(self.server.model.examples[key],kind='audio/wav')
        self.reply({},404)

    def do_POST(self):
        if not self.allowed(): return
        if self.headers.get('Content-Type')!='application/octet-stream':
            return self.reply({},415)
        try:
            length=int(self.headers.get('Content-Length','-1'))
            if not 0<=length<=LIMIT or length%4: raise ValueError('Geçersiz ses uzunluğu.')
            self.connection.settimeout(10)
            data=self.rfile.read(length)
            if len(data)!=length: raise ValueError('Eksik ses.')
            with LOCK:
                if self.path=='/analyze':
                    sr=int(self.headers.get('X-Rate','0'))
                    result=self.server.model.analyze(np.frombuffer(data,dtype='<f4').astype(float),sr)
                elif self.path.startswith('/demo/') and self.path[6:] in self.server.model.examples:
                    result=self.server.model.sample(self.path[6:])
                else: return self.reply({},404)
            self.reply(result)
        except (ValueError,IndexError):
            self.reply({'error':'Ses yetersiz veya geçersiz. Daha belirgin ve uzun konuşun.'},422)
        except Exception:
            self.reply({'error':'Analiz tamamlanamadı. Kısa bir kayıtla tekrar deneyin.'},500)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--open',action='store_true')
    parser.add_argument('--port',type=int,default=8717)
    args=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        print('Ses modelleri hazırlanıyor…',flush=True)
        server.model=Recognizer()
        url=f'http://127.0.0.1:{server.server_port}/'
        print('Hazır',url,flush=True)
        if args.open: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass


if __name__=='__main__': main()
