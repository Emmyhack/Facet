# Real-world validation

Facet's tests mostly use synthetic pictures. This page describes how Facet
is checked against real files: camera RAW from current bodies, and video
and stills in the codecs, containers and colour tags that cameras and
phones write. It records the latest results.

## How it works

A harness in `crates/facet_app/src/validate.rs` runs each file in a folder
through the same steps as the app:

1. It probes the file and takes the input transform the app would guess on
   import.
2. It exports the file through the app's GPU export path, once ungraded and
   once with a typical grade.
3. It compares the ungraded export with an independent decode of the
   source, as mean ΔE2000:
   - **Video:** ffmpeg decodes the first and last exported frames of the
     source and the export. ffmpeg also makes its own round trip with
     Facet's codec settings. A file fails if Facet loses more than 0.5 ΔE
     beyond ffmpeg's loss, so the codec's own cost isn't counted against
     Facet. A wrong frame index or a wrong size also fails.
   - **Stills:** macOS `sips` converts the source and the export to sRGB
     using their embedded profiles. A file fails above 2 ΔE.
   - **Camera RAW:** the reference is macOS's own RAW engine. It renders
     differently on purpose (tone curve, sharpening, its own look), so the
     number is a check for colour casts and wrong matrices, not a pass mark.
     The report gives the mean L\*a\*b\* of both renderings.

```sh
python3 tools/validation/fetch_raw.py ~/facet-media/raw   # CC0 RAW samples, about 500 MB
tools/validation/make_media.sh ~/facet-media              # video and stills from one of them
FACET_VALIDATE=~/facet-media FACET_VALIDATE_REPORT=report.md \
  cargo test --release -p facet_app validate -- --ignored --nocapture
```

Point `FACET_VALIDATE` at any folder of your own footage to check it the
same way. `FACET_VALIDATE_FRAMES` sets the frames exported per clip
(default 24). `FACET_VALIDATE_KEEP=1` keeps the exports. The harness needs
macOS (for `sips`) and the ffmpeg command line tools.

## Media

- **Camera RAW**, from [raw.pixls.us](https://raw.pixls.us) (public
  domain):
  - Canon EOS R5 and R6 (CR3), Canon EOS 5D Mark IV (CR2);
  - Nikon D850 and Z 6 (NEF), Nikon Z 8 (High Efficiency NEF);
  - Sony A7 III and A7 IV (ARW);
  - Fujifilm X-T3 and X-T4 (RAF, X-Trans);
  - Panasonic GH5 and S5 (RW2), Olympus E-M1 II (ORF);
  - Leica M10 and Sigma fp (DNG);
  - iPhone 12 Pro ProRAW and Pixel 7 Pro (DNG);
  - GoPro HERO10 (GPR).
- **Video:**
  - H.264: 23.976p, 1080i at 29.97, full range, untagged, 4:4:4 at an
    odd size, long GOP with eight B-frames, and VFR and portrait phone
    clips;
  - HEVC: 10-bit HDR10 (PQ), 10-bit HLG, 8-bit 4K60;
  - ProRes 422 HQ, ProRes 4444 with alpha, DNxHR HQX;
  - MJPEG (BT.601, full range), VP9, AV1, FFV1 RGB 16-bit.
- **Stills:**
  - JPEG: Display P3, sRGB, greyscale profile, and an EXIF orientation tag;
  - HEIC; PNG (8-bit P3 and 16-bit); TIFF; linear EXR.

## Results (Facet 0.5, Apple M5 Pro)

47 files; 44 pass. Facet's ΔE is given with ffmpeg's in brackets, at the
first and last frame.

| Video | ΔE2000, Facet (ffmpeg) | Export fps, ungraded / graded |
| --- | --- | --- |
| H.264 1080p 23.976 | 0.21 (0.18) | 48 / 46 |
| H.264 1080i 29.97 | 0.18 (0.13) | 51 / 46 |
| H.264 full range | 1.09 (1.04) | 51 / 46 |
| H.264 untagged 720p | 0.20 (0.11) | 127 / 77 |
| H.264 4:4:4, odd size | 1.28 (1.27) | 116 / 85 |
| H.264 long GOP, B-frames | 0.19 (0.16) | 24 / 26 |
| H.264 VFR (phone) | 0.19 (0.15) | 33 / 32 |
| H.264 portrait (phone, display matrix) | 0.34 (0.15) | 44 / 43 |
| HEVC 10-bit HLG | 0.34 (0.25) | 40 / 33 |
| HEVC 10-bit PQ, within 1000 nits | 0.16 (0.14) | 4 / 4 (4K, H.265) |
| HEVC 8-bit 4K60 | 0.04 (0.02) | 8 / 7 |
| ProRes 422 HQ | 0.13 (0.09) | 50 / 41 |
| ProRes 4444 + alpha | 1.16 (1.13) | 42 / 40 |
| DNxHR HQX | 0.17 (0.12) | 43 / 41 |
| MJPEG | 1.01 (0.84) | 108 / 78 |
| VP9 | 0.24 (0.15) | 108 / 91 |
| AV1 10-bit | 0.13 (0.07) | 49 / 44 |
| FFV1 RGB 16-bit | 1.44 (2.03) | 79 / 57 |

The higher numbers for 4:4:4 and RGB sources come from the export codec's
4:2:2 chroma, and ffmpeg loses the same.

Stills round-trip at 0.00 to 0.06 ΔE for PNG and TIFF, 0.21 for EXR, 0.27
to 0.53 for greyscale JPEG and HEIC, and 1.2 to 1.7 for colour JPEG. The
JPEG difference is between JPEG decoders. Facet's decode is closer to
libjpeg (PSNR 46.3 dB) than either is to Apple's (44.5 and 44.1 dB).

Camera RAW: 16 of 18 files develop and export. A 45 MP file takes 1.5 to
2.5 s to JPEG with a grade. These are the 15 files macOS can also render
(the iPhone file is left out, because `sips` ignores its orientation):

| RAW look | Mean ΔE vs macOS | Mean ΔL\* | Chroma vs macOS |
| --- | --- | --- | --- |
| Neutral (scene linear) | 13.3 | −11.4 | 0.60× |
| Photographic (default for new clips) | 8.8 | −1.4 | 0.63× |

### Expected failures

- **Nikon High Efficiency NEF** and **GoPro GPR:** LibRaw 0.22 cannot
  decode their compression. Facet says so, and suggests lossless NEF or a
  DNG conversion.
- **HDR10 with highlights near 10,000 nits:** Facet's PQ output is mastered
  to 1000 nits, so it rolls off what lies above. A PQ clip within 1000
  nits round-trips exactly (0.16 ΔE against ffmpeg's 0.14).

## What validation fixed

- **Phone portrait video** came in sideways. Facet now honours the display
  matrix as players do, the way it honours EXIF orientation for stills.
- **Video export** was 5 to 10 times slower than it should be. The encoder
  ran on one thread; 1080p ProRes export went from 8 to 43 fps. Decoding,
  the GPU and encoding now overlap. The GPU stage now limits the speed:
  float readback and 16-bit upload take most of its time.
- **DNG BaselineExposure** was ignored. Phone DNGs and some cameras use it,
  and it is now applied.
- **GoPro GPR** gave a cryptic FFmpeg error. It is now recognised as RAW,
  with a clear message.

- **RAW opened about a stop darker** than in photo editors. Cameras put
  mid grey about three stops below sensor white, to keep headroom for
  highlights, and Facet showed that as it was. New clips now open with the
  **Photographic** look:
  - it lifts shadows and mid tones by about a stop;
  - it rolls highlights into white instead of clipping them;
  - white balance applies before the curve, so neutrals stay neutral;
  - it includes the DNG baseline.

  **Neutral** keeps the scene linear rendering. Clips saved before the
  option existed stay Neutral, so their grades don't change.

## Open questions

- **Saturation.** Facet's Photographic look keeps the camera's measured
  colour, about 0.6 times the chroma of Apple's rendering, which adds
  punch as part of its look. A saturation boost in the default look is a
  question for colourists. Until then, the photo tools' vibrance control
  covers it.
