#!/usr/bin/env bash
# Downloads the four logs used in the paper into the CURRENT directory/s (~20 GB free space recommended).
# Run from the folder where you will run the baseline script(s):  bash 00_data/get_data.sh
set -euo pipefail

# 1) BGL and Thunderbird: Loghub, Zenodo record 8196385
curl -L -o BGL.zip 'https://zenodo.org/records/8196385/files/BGL.zip?download=1'
unzip -o -j BGL.zip '*BGL.log' -d . && rm BGL.zip
# Thunderbird: only the FIRST 10,000,000 lines are used (file name TB_10M.log)
curl -L 'https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1' \
  | tar -xzO --wildcards '*Thunderbird.log' | head -n 10000000 > TB_10M.log || true

# 2) Spirit (Spirit1G.log) and the second Thunderbird window (Thunderbird10M.log): NeuralLog, Zenodo record 5176176
#    Download NeuralLog.zip from https://zenodo.org/records/5176176 into this folder (check the exact file link
#    on that page; it was not scripted in the original runs). Then:
if [ -f NeuralLog.zip ]; then
  unzip -o -j NeuralLog.zip '*Spirit1G.log' -d .
  # Thunderbird10M.log is extracted by 01_baselines/11_tb2_pairs.py itself
else
  echo "NeuralLog.zip not found: download it from https://zenodo.org/records/5176176 (needed for Spirit and TB2)"
fi

# 3) check: the paper's runs used files with these line counts and md5 sums
wc -l BGL.log TB_10M.log          # expect 4747963 and 10000000
md5sum BGL.log TB_10M.log         # expect 59be144c165e0c8562aa0bd2eb453885 and b1ab23e0aa807a5ae1bde7645c8a5c54
