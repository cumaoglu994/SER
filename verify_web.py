"""Exercise the extracted ZIP without using the development model cache."""
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf


def verify():
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as folder:
        with ZipFile(root / 'emotion.khidmatgo.com.zip') as archive:
            assert not any(name.endswith(('.wav', '.mp3')) for name in archive.namelist())
            archive.extractall(folder)
        sys.path.insert(0, folder)
        os.environ['HF_HOME'] = str(Path(folder) / 'empty')
        from passenger_wsgi import application, HOST, ORIGIN, ROOT, MODEL
        from huggingface_hub.constants import HF_HUB_CACHE
        assert ROOT == Path(folder).resolve() and Path(HF_HUB_CACHE) == ROOT / 'models'
        assert not MODEL.examples

        def call(path, status, body=None, **kwargs):
            env = dict(REQUEST_METHOD='GET' if body is None else 'POST', PATH_INFO=path,
                       HTTP_HOST=HOST, HTTP_ORIGIN=ORIGIN, HTTP_X_RATE=str(rate),
                       CONTENT_TYPE='application/octet-stream', CONTENT_LENGTH=str(len(body or b'')))
            env['wsgi.input'] = io.BytesIO(body or b'')
            env.update(kwargs)
            result = []
            payload = b''.join(application(env, lambda code, headers: result.append(code)))
            assert result[0].startswith(str(status)), (path, result)
            return payload

        x, rate = sf.read(root / 'data/raw/TurEV-DB/Sound Source/Happy/1984_mt_sevgi.wav')
        if x.ndim == 2:
            x = x.mean(1)
        body = x.astype('<f4').tobytes()
        assert ORIGIN.encode() in call('/', 200)
        for path in ['/app.js', '/capture.js', '/style.css', '/favicon.svg']:
            assert call(path, 200)
        assert json.loads(call('/status', 200))['samples'] == []
        call('/status', 403, HTTP_HOST='example.com')
        call('/passenger_wsgi.py', 404)
        call('/sample/sevgi-0', 404)
        call('/analyze', 403, body, HTTP_ORIGIN='https://example.com')
        call('/analyze', 415, body, CONTENT_TYPE='text/plain')
        call('/analyze', 413, body, CONTENT_LENGTH='9000000')
        call('/analyze', 422, bytes(len(body)))
        call('/analyze', 422, body, HTTP_X_RATE='abc')
        result = json.loads(call('/analyze', 200, body))
        assert len(result['scores']) == 4 and not result['heldout']
        from stage14_audio import predict, encode_waveform
        raw = encode_waveform(x.astype('<f4').astype(float), rate, MODEL.names, *MODEL.encoders)
        np.testing.assert_allclose(result['scores'], predict(root/'runs/stage14-pad-raw', 'nested', raw), atol=1e-6)
        print('WSGI OK', result)


if __name__ == '__main__':
    verify()
