#!/bin/sh
# sh legacy/encode.sh out/flock/run1 NAME  -> out/dome/NAME_5120.mp4 and NAME_1920.mp4 (12fps pictures in a 60fps file)
FF=$(.venv/Scripts/python -c "import imageio_ffmpeg as i;print(i.get_ffmpeg_exe().replace(chr(92),'/'))")
C="out_color_matrix=bt709:out_range=tv"; T="-r 60 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart"
"$FF" -y -loglevel error -framerate 12 -i "$1/%04d.jpg" -vf "scale=5120:5120:$C" -c:v hevc_nvenc -preset p5 -cq 20 -tag:v hvc1 $T "out/dome/$2_5120.mp4"
"$FF" -y -loglevel error -framerate 12 -i "$1/%04d.jpg" -vf "scale=1920:1920:flags=lanczos:$C" -c:v libx264 -b:v 6500k -maxrate 9000k -bufsize 14000k $T "out/dome/$2_1920.mp4"
for s in 5120 1920; do ls -l "out/dome/$2_$s.mp4"; "$FF" -i "out/dome/$2_$s.mp4" -f null - 2>&1 | grep -oE "Duration: [0-9:.]+|Video: [a-z0-9]+|[0-9]{4}x[0-9]{4}|frame= *[0-9]+" | tail -8 | tr '\n' ' '; done
