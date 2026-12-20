#!/bin/bash
# Real-world style test media for the validation harness: a real photo
# panning, with a moving frame counter on top, in the codecs, containers
# and colour tags that cameras and phones write; and stills in the formats
# and profiles they save.
#
#   tools/validation/make_media.sh MEDIA_DIR
#
# The photo is the first camera RAW file in MEDIA_DIR/raw (fetch_raw.py
# downloads some), developed by macOS. Needs ffmpeg with libx264, libx265,
# libvpx, libsvtav1; macOS for sips.
set -u
M=$1; P=$M/work/photo.jpg; V=$M/video
mkdir -p "$M/work" "$M/video" "$M/still" "$M/pq"
if [ ! -f "$P" ]; then
  first=$(ls "$M"/raw/* 2>/dev/null | head -1)
  [ -n "$first" ] || { echo "put a camera RAW file in $M/raw first (see fetch_raw.py)"; exit 1; }
  sips -s format jpeg -s formatOptions 95 -Z 4000 "$first" --out "$P" >/dev/null
fi
src() { # width height fps seconds [primaries trc matrix range]
  local pr=${5:-bt709} trc=${6:-bt709} mx=${7:-bt709} rg=${8:-tv}
  echo "-loop 1 -framerate $3 -i $P -f lavfi -i testsrc2=s=480x270:r=$3 -filter_complex [0:v]scale=-2:$(( $2 * 13 / 10 )),crop=$1:$2:x='(in_w-out_w)*t/$4':y=0[bg];[bg][1:v]overlay=40:40:shortest=1,setsar=1,scale=out_range=$rg:out_color_matrix=$mx,format=yuv444p16le,setparams=range=$rg:color_primaries=$pr:color_trc=$trc:colorspace=$mx -t $4"
}
f() { name=$1; shift; [ -f "$V/$name" ] && return; ffmpeg -hide_banner -loglevel error -y "$@" "$V/$name" && echo "made $name" || echo "FAILED $name"; }
f h264_1080p2398.mp4  $(src 1920 1080 24000/1001 3) -c:v libx264 -pix_fmt yuv420p -crf 18 -color_primaries bt709 -color_trc bt709 -colorspace bt709
f h264_fullrange.mp4 $(src 1920 1080 30 2 bt709 bt709 bt709 pc) -c:v libx264 -pix_fmt yuvj420p -crf 20 -color_range pc
f h264_1080i_2997.mp4 $(src 1920 1080 30000/1001 2) -c:v libx264 -pix_fmt yuv420p -flags +ildct+ilme -x264opts tff=1 -crf 20
f h264_444_odd_size.mov $(src 1279 719 24 2) -c:v libx264 -pix_fmt yuv444p -crf 18
f hevc_10bit_hdr10_pq.mov $(src 3840 2160 25 2 bt2020 smpte2084 bt2020nc) -c:v libx265 -pix_fmt yuv420p10le -tag:v hvc1 -x265-params log-level=error:hdr10=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G\(13250,34500\)B\(7500,3000\)R\(34000,16000\)WP\(15635,16450\)L\(10000000,1\):max-cll=1000,400 -color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc
f hevc_10bit_hlg_iphone.mov $(src 1920 1080 30 2 bt2020 arib-std-b67 bt2020nc) -c:v libx265 -pix_fmt yuv420p10le -tag:v hvc1 -x265-params log-level=error -color_primaries bt2020 -color_trc arib-std-b67 -colorspace bt2020nc
f hevc_8bit_4k60.mp4 $(src 3840 2160 60 2) -c:v libx265 -pix_fmt yuv420p -x265-params log-level=error -tag:v hvc1
f prores_422hq_25.mov $(src 1920 1080 25 2) -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le -color_primaries bt709 -color_trc bt709 -colorspace bt709
f prores_4444_alpha.mov $(src 1920 1080 24 2) -c:v prores_ks -profile:v 4 -pix_fmt yuva444p10le
f dnxhr_hqx.mov $(src 1920 1080 24 2) -c:v dnxhd -profile:v dnxhr_hqx -pix_fmt yuv422p10le
f mjpeg.avi $(src 1280 720 30 2 bt709 bt709 bt470bg pc) -c:v mjpeg -q:v 3 -pix_fmt yuvj422p
f vp9.webm $(src 1280 720 30 2) -c:v libvpx-vp9 -crf 30 -b:v 0 -pix_fmt yuv420p
f av1_screen.mp4 $(src 1920 1080 30 2) -c:v libsvtav1 -crf 35 -pix_fmt yuv420p10le
f ffv1_rgb48.mkv $(src 1280 720 24 1 bt709 bt709 bt709 pc) -c:v ffv1 -pix_fmt rgb48le
f h264_long_gop_bframes.mp4 $(src 1920 1080 24 6) -c:v libx264 -pix_fmt yuv420p -crf 20 -g 240 -bf 8 -b_strategy 2
# Phone portrait video: landscape frames plus a display matrix.
[ -f $V/h264_phone_rotated.mp4 ] || ffmpeg -hide_banner -loglevel error -y -display_rotation 90 -i $V/h264_1080p2398.mp4 -c copy $V/h264_phone_rotated.mp4
# Variable frame rate (every fourth frame dropped, timestamps kept), as phones record.
[ -f $V/h264_vfr_phone.mp4 ] || ffmpeg -hide_banner -loglevel error -y -i $V/h264_long_gop_bframes.mp4 -vf "select='mod(n\,4)-3'" -fps_mode vfr -c:v libx264 -crf 20 -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 $V/h264_vfr_phone.mp4
# No colour tags in the stream or the container.
if [ ! -f $V/h264_untagged_720p25.mp4 ]; then
  ffmpeg -hide_banner -loglevel error -y -i $V/h264_1080p2398.mp4 -t 2 -vf scale=1280:720 -r 25 -c:v libx264 -crf 20 -pix_fmt yuv420p $M/work/tagged.mp4
  ffmpeg -hide_banner -loglevel error -y -i $M/work/tagged.mp4 -c copy -bsf:v h264_metadata=colour_primaries=2:transfer_characteristics=2:matrix_coefficients=2 -color_primaries unspecified -color_trc unspecified -colorspace unspecified $V/h264_untagged_720p25.mp4
fi
# HDR10 within 1000 nits (Facet's PQ mastering peak), so the round trip is exact.
[ -f $M/pq/hevc_pq_under_1000nits.mov ] || ffmpeg -hide_banner -loglevel error -y -loop 1 -framerate 25 -i $P -f lavfi -i testsrc2=s=480x270:r=25 -filter_complex "[0:v]scale=-2:2808,crop=3840:2160:x='(in_w-out_w)*t/2':y=0[bg];[bg][1:v]overlay=40:40:shortest=1,setsar=1,format=gbrp16le,colorlevels=romax=0.68:gomax=0.68:bomax=0.68,scale=out_range=tv:out_color_matrix=bt2020nc,format=yuv444p16le,setparams=range=tv:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc" -t 2 -c:v libx265 -pix_fmt yuv420p10le -tag:v hvc1 -x265-params log-level=error $M/pq/hevc_pq_under_1000nits.mov
# Stills
S=$M/still; [ -f $S/p3.jpg ] || cp $P $S/p3.jpg
sips -s format heic $P --out $S/iphone.heic >/dev/null
sips -s format png -Z 2400 $P --out $S/p3.png >/dev/null
sips -m "/System/Library/ColorSync/Profiles/sRGB Profile.icc" -s format tiff -Z 2400 $P --out $S/srgb.tif >/dev/null
sips -s format jpeg -s formatOptions 90 -Z 1600 -m "/System/Library/ColorSync/Profiles/sRGB Profile.icc" $P --out $S/srgb.jpg >/dev/null
sips -m "/System/Library/ColorSync/Profiles/Generic Gray Profile.icc" -s format jpeg -Z 1600 $P --out $S/grey.jpg >/dev/null
ffmpeg -hide_banner -loglevel error -y -i $P -vf scale=1600:-2 -pix_fmt rgb48be $S/sixteen_bit.png
ffmpeg -hide_banner -loglevel error -y -i $P -vf scale=1200:-2,format=gbrpf32le -compression 3 $S/linear.exr 2>/dev/null || echo "no exr encoder"
sips -s format jpeg -Z 1600 -r 90 $P --out $S/rotated_pixels.jpg >/dev/null
# A camera JPEG upright by its EXIF orientation tag (6: turn clockwise).
python3 - "$S/srgb.jpg" "$S/exif_orientation_6.jpg" <<'PY'
import struct, sys
src, dst = sys.argv[1:]
b = open(src, 'rb').read()
tiff = b'II*\x00' + struct.pack('<I', 8) + struct.pack('<H', 1) + struct.pack('<HHIHH', 0x0112, 3, 1, 6, 0) + struct.pack('<I', 0)
app1 = b'Exif\x00\x00' + tiff
open(dst, 'wb').write(b[:2] + b'\xff\xe1' + struct.pack('>H', len(app1) + 2) + app1 + b[2:])
PY
ls $V $S $M/pq
