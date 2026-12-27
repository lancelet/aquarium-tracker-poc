#!/usr/bin/env bash
# Make a movie from rendered frames, with a restrained film-lens finish added here rather than in the render,
# so the frames themselves stay clean: slight darkening toward the corners, a trace of colour fringing, fine grain.
#
#   scripts/encode_movie.sh data/renders/movie/frames data/renders/movie/medaka_wild.mp4 [fps]
set -euo pipefail
frames=${1:?frames directory}
out=${2:?output .mp4}
fps=${3:-24}
ffmpeg -loglevel error -y -framerate "$fps" -start_number "$(ls "$frames" | sed -n 's/^frame_0*\([0-9][0-9]*\)\.png$/\1/p' | sort -n | head -1)" \
  -i "$frames/frame_%04d.png" \
  -vf "rgbashift=rh=1:bh=-1,vignette=angle=PI/7,noise=alls=3:allf=t,format=yuv420p" \
  -c:v libx264 -crf 14 -preset slow -movflags +faststart "$out"
echo "wrote $out"
