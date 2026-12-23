#!/bin/sh
set -eu
cd "$(dirname "$0")"
fetch_encoder() {
    dir=runs/stage22/$1
    mkdir -p "$dir"
    for file in config.json pytorch_model.bin; do
        if [ ! -f "$dir/$file" ]; then
            curl -fsSL --retry 4 -C - "https://huggingface.co/$2/resolve/$3/$file" -o "$dir/$file.part"
            mv "$dir/$file.part" "$dir/$file"
        fi
    done
    echo "$4  $dir/pytorch_model.bin" | shasum -a 256 -c -
}
fetch_encoder wavlm microsoft/wavlm-large c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d &
first=$!
fetch_encoder xlsr facebook/wav2vec2-xls-r-300m 1a640f32ac3e39899438a2931f9924c02f080a54 d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0
wait "$first"
