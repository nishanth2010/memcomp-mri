#!/usr/bin/env bash
# Downloads the candidate external sets (Mendeley Data, CC BY 4.0) into external_raw/<name>.zip.
# Run from the repository root:  bash 13_external_validation_bench/ext_fetch.sh
# If a download fails, open the dataset page in a browser, press "Download All" and save the zip as
# external_raw/<name>.zip (the name in the first column below). Then run the next step as usual.
set -u
mkdir -p external_raw
SETS="bdneuro:zwr4ntf94j mc1200:82mtzd8x72 pmram:m7w55sw88b"
[ "${WITH_BRISC:-0}" = 1 ] && SETS="$SETS brisc:c7dj4pwhcv"
for s in $SETS; do
  name=${s%%:*}; id=${s#*:}
  out=external_raw/$name.zip
  if [ -s "$out" ] && unzip -tq "$out" > /dev/null 2>&1; then echo "$name: already here"; continue; fi
  ok=0
  for v in 10 9 8 7 6 5 4 3 2 1; do
    url="https://data.mendeley.com/public-api/zip/$id/download/$v"
    if curl -fsL --retry 2 -o "$out.part" "$url" && unzip -tq "$out.part" > /dev/null 2>&1; then
      mv "$out.part" "$out"; echo "$name: version $v, $(du -h "$out" | cut -f1)"; ok=1; break
    fi
  done
  rm -f "$out.part"
  [ $ok = 1 ] || echo "$name: download failed. Get it by hand: https://data.mendeley.com/datasets/$id -> Download All -> save as $out"
done
ls -lh external_raw
