#!/bin/bash
# encode_sound.sh <frames dir> <audio> <out.mp4> [generations per second, default 12]
# h264 at 1920 and 60 fps, with the sound. Below 12 generations per second, the frames in between are
# linear blends of the two neighbouring generations (a cross-fade), not repeats.
G=${4:-12}
FF=$(.venv/Scripts/python -c "import imageio_ffmpeg as i;print(i.get_ffmpeg_exe().replace(chr(92),'/'))")
BLEND=""
[ "$G" -lt 12 ] && BLEND=",framerate=fps=60:interp_start=0:interp_end=255:scene=100"
"$FF" -y -loglevel error -framerate $G -i $1/%04d.jpg -i $2 -vf "scale=1920:1920:out_color_matrix=bt709:out_range=tv$BLEND" \
  -c:v libx264 -b:v 6500k -maxrate 9000k -bufsize 14000k -r 60 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 256k -shortest -movflags +faststart $3 </dev/null
