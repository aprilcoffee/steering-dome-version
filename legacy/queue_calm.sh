#!/bin/sh
# sh legacy/queue_calm.sh  -> every line of out/calm/runs.txt (model strength steps) as a hexagon run with the slow plan.
# Writes out/calm/<name>/ frames + info.json, out/dome/calm_<name>_1920.mp4, and appends to out/calm/params.md.
FF=$(.venv/Scripts/python -c "import imageio_ffmpeg as i;print(i.get_ffmpeg_exe().replace(chr(92),'/'))")
tr -d '\r' < out/calm/runs.txt | while read m s n; do
  [ -z "$m" ] && continue
  name=${m}_s${s}_${n}steps_hex; out=out/calm/$name; mkdir -p $out
  [ -f $out/info.json ] || .venv/Scripts/python legacy/mosaic.py $out --model $m --strength $s --steps $n --shape hex --plan calm > $out/log.txt 2>&1 </dev/null
  [ -f $out/info.json ] || { echo "FAILED $name"; tail -3 $out/log.txt; continue; }
  "$FF" -y -loglevel error -framerate 12 -i $out/%04d.jpg -vf "scale=1920:1920:out_color_matrix=bt709:out_range=tv" \
    -c:v libx264 -b:v 6500k -maxrate 9000k -bufsize 14000k -r 60 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -movflags +faststart out/dome/calm_${name}_1920.mp4 </dev/null
  echo "$(date +%H:%M) $name $(ls $out/*.jpg | wc -l) frames $(grep seconds_total $out/info.json)"
done
