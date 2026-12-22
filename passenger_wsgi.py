"""WSGI entry point for the public DuyguLab site."""
import json
import os
import sys
from http import HTTPStatus
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if (ROOT / 'models').is_dir():
    os.environ['HF_HUB_CACHE'] = str(ROOT / 'models')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '3'

import numpy as np
from stage17 import APP, ASSETS, LIMIT, LOCK, Recognizer

HOST = 'emotion.khidmatgo.com'
ORIGIN = 'https://' + HOST
MODEL = Recognizer(include_examples=False)


def application(env, start_response):
    def reply(status, content, mime='application/json; charset=utf-8'):
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode()
        start_response(f'{status} {HTTPStatus(status).phrase}', [
            ('Content-Type', mime), ('Content-Length', str(len(content))),
            ('Cache-Control', 'no-store'), ('X-Content-Type-Options', 'nosniff'),
            ('Permissions-Policy', 'microphone=(self), camera=()'),
            ('Referrer-Policy', 'no-referrer'),
            ('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; "
             "media-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'"),
        ])
        return [] if method == 'HEAD' else [content]

    method = env['REQUEST_METHOD']
    path = env['PATH_INFO']
    if env.get('HTTP_HOST', '').lower() not in (HOST, HOST + ':443'):
        return reply(403, {})
    if method in ('GET', 'HEAD'):
        if path == '/status':
            return reply(200, dict(samples=[], words={}))
        if path in ASSETS:
            name, mime = ASSETS[path]
            return reply(200, (APP / name).read_bytes(), mime)
        return reply(404, {})
    if method != 'POST' or path != '/analyze':
        return reply(404, {})
    if env.get('HTTP_ORIGIN') != ORIGIN:
        return reply(403, {})
    if env.get('CONTENT_TYPE') != 'application/octet-stream':
        return reply(415, {})
    try:
        size = int(env.get('CONTENT_LENGTH') or '0')
        rate = int(env.get('HTTP_X_RATE', '0'))
        if size > LIMIT:
            return reply(413, {'error': 'Ses çok uzun.'})
        if size <= 0 or size % 4 or not 8000 <= rate <= 96000:
            raise ValueError
        body = env['wsgi.input'].read(size)
        if len(body) != size:
            raise ValueError
        if not LOCK.acquire(timeout=3):
            return reply(503, {'error': 'Sunucu yoğun. Lütfen tekrar deneyin.'})
        try:
            result = MODEL.analyze(np.frombuffer(body, dtype='<f4').astype(float), rate)
        finally:
            LOCK.release()
        return reply(200, result)
    except (ValueError, IndexError, OverflowError):
        return reply(422, {'error': 'Ses yetersiz veya geçersiz. Daha belirgin ve uzun konuşun.'})
    except Exception as exc:
        print('Analiz hatası', type(exc).__name__, file=sys.stderr)
        return reply(500, {'error': 'Analiz tamamlanamadı. Lütfen tekrar deneyin.'})
