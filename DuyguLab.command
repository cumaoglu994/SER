#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    echo "SER içindeki Python ortamı bulunamadı."
    exit 1
fi
echo "DuyguLab başlatılıyor. Bu pencereyi açık tutun. Çıkış için Control + C."
exec .venv/bin/python -u stage17.py --port 0 --open
