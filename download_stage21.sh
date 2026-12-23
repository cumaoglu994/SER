#!/bin/sh
# Download only CREMA-D audio and the associated public metadata.
set -eu
cd "$(dirname "$0")"
mkdir -p runs/stage21
cd runs/stage21
commit=1658cd342dff90010aa843eaeebd53610a08b1dc
repo=CheyneyComputerScience/CREMA-D
base="https://raw.githubusercontent.com/$repo/$commit"
fetch_crema_file() {
    if [ ! -f "$2" ]; then
        curl -fL --retry 3 "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
fetch_crema_file "https://api.github.com/repos/$repo/git/trees/$commit?recursive=1" tree.json
for item in processedResults/summaryTable.csv processedResults/tabulatedVotes.csv LICENSE.txt README.md
do
    fetch_crema_file "$base/$item" "${item##*/}"
done
fetch_crema_file 'https://huggingface.co/datasets/myleslinder/crema-d/resolve/8a11ae8cb89df0d49a85ab0a64410a9f354c11e4/data/crema_d.tar.gz' crema_d.tar.gz
echo '87b9dcce1fdcad68f8769201e047b505ff31cb38c782a6757aa2fb59c31e5590  crema_d.tar.gz' | shasum -a 256 -c -
