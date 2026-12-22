# Changelog

All notable changes to Facet are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions 0.1 to 0.4 were development milestones and were not released
separately.

## [Unreleased]

### Added

- Aspect ratio crops in batch export (the 4:5 and 9:16 delivery presets,
  "Exact size") centre on faces, else the subject, when the smart mask
  models are installed. A clip's crop is placed from its first frame.
  "Crop around faces or the subject" turns it off.
- XMP packets over 64 KB (Lightroom edit histories, for example) are kept
  in JPEG: they are written and read as ExtendedXMP, so no metadata is
  lost on import or export. They used to be dropped with a warning.
- EXR export keeps EXIF, IPTC and XMP, and fills the standard OpenEXR
  attributes that other readers show: capture date and time zone, owner,
  comments, exposure time, aperture and ISO. EXR import reads the blocks
  back.

### Fixed

- A damaged project file whose id counter was at its limit crashed Facet
  on open. It is now refused with a message saying the project is damaged.

## [0.6.0] - 2026-12-21

For photographers who also shoot video: RAW files open looking like a
photo editor's, one look spans a shoot's photos and clips, Lightroom
settings come across, and a shoot goes out in the formats it is delivered
in.

### Added

- Delivery presets in batch export (Instagram 4:5, 9:16 vertical, YouTube
  4K, YouTube HDR, client gallery, master and print). Each sets the photo
  format, video codec, size and output colour space for photos and video
  separately. A new "Exact size" resize centre-crops to an aspect ratio
  before scaling.
- Fuzz testing for every parser of outside data (LUTs, projects,
  timelines, EXIF, IPTC, XMP, ICC, lensfun, ONNX, MIDI, Tangent), on stable
  Rust as part of `cargo test`.
- Every `unsafe` block documents why it is sound, enforced by clippy.
- Real-world validation: a harness that runs camera RAW, video and stills
  through import and export against ffmpeg and macOS references, scripts
  for the sample media, and the results in `docs/VALIDATION.md`.
- DNG BaselineExposure is applied (phone DNGs depend on it).
- Lightroom import: develop settings in a photo's XMP sidecar or
  embedded XMP become an editable layer, with the RAW white balance. Settings
  with no faithful equivalent (tone curves, HSL, colour grading, masks,
  crop) are listed instead.
- Match shoot: one look shared by every photo and clip in a project,
  through one group, with an editable per-shot layer that evens out
  exposure and balance before the look (RAW photo and S-Log3 video of one
  scene: 18.7 ΔE apart under one look, 1.6 after the match).
- A Photographic RAW look, the default for new clips: RAW files open about
  a stop brighter, with highlights rolled off into white, as in photo
  editors. Neutral (scene linear) is a click away in the RAW panel, and
  clips in existing projects keep it.
- GoPro GPR files are recognised, with a clear message when LibRaw cannot
  decode them.

### Changed

- Video export is about 5 times faster: the encoder uses every core, and
  decoding, rendering and encoding run in parallel.
- Video export converts to the codec's Y'CbCr on the GPU, so it reads back
  a fifth of the data and skips a CPU pass: 4K ProRes 422 HQ goes from
  about 14 to 20 fps, H.264 from 14 to 24, H.265 from 7 to 10.5, and 1080p
  ProRes from 43 to 64 fps (Apple silicon). HDR10, after-grade plugin
  effects and resized exports keep the CPU path.

### Fixed

- Portrait video from phones was shown and exported sideways; the stream's
  display matrix is now applied, as players do.
- A project with an embedded LUT shorter than its size crashed on load;
  LUTs are now checked when read.
- Opening a damaged older project could crash during migration.
- XMP location stripping and PNG raw profile (IPTC) decoding crashed on
  some malformed metadata.
- A panic in an export, a decoder or a thumbnail no longer freezes the job
  or kills the worker; it is reported as an error. A crashed smart mask
  model fails that frame's mattes instead of the app.
- A lock held by a thread that panicked no longer cascades into further
  panics.
- OpenFX: a plugin asking for a huge allocation could get a short block;
  Metal buffer reads and texture sizes are bounds checked.
- A camera RAW file with a malformed embedded preview size is rejected
  instead of overflowing.
- An OCIO config that fails validation no longer leaks.

## [0.5.0] - 2026-12-20

### Added

- Look and LUT packs: import a folder, zip or loose files; search,
  favourite, rename and delete; preview on hover.
- Node view of the grade, editing the same layers as the layer list.
- Control panels: Tangent panels through Tangent Hub, and generic MIDI
  controllers with learnable controls.
- OpenFX plugin host: clip effects before or after the grade, in the
  viewer and in exports, and in `facet_render` with the `ofx` feature.
- Keyframes for every OpenFX effect parameter: numbers ease between keys,
  integers, choices, booleans and text hold until the next key.
- OpenFX Metal rendering on macOS (buffers and textures, OpenFX 1.5) for
  plugins that cannot render on the CPU. Plugins that need OpenGL, CUDA or
  OpenCL are skipped with the reason.
- Layer blend modes: Add, Multiply, Screen, Lighten, Darken, Color and
  Luminosity (project schema 3).

### Changed

- Smart mask playback refreshes the sky matte on every other frame: 12.4
  fps at 1080p with subject, face and sky together (was about 9 fps).
  Exports and the frame the viewer stops on still compute every mask.
- Stills decode off the UI thread.
- The minimum Rust version is 1.95 (required by egui 0.38), declared in
  every crate.

### Fixed

- Grain keeps its size on proxies and still previews.

## [0.4.0] - 2026-12-18

### Added

- Auto balance.
- Scene match across a sequence.
- Look suggestions from a reference image or a style label.
- Smart masks (subject, face, sky, background) from on-device models
  through ONNX Runtime: U2-Net subject, YuNet face and U2-Net sky.

## [0.3.0] - 2026-12-18

### Added

- HDR (Rec.2020 PQ and HLG) and Display P3 output transforms.
- Skin tone engine: skin matte, Skin Fidelity, Skin Protect, and the Monk
  skin tone benchmark.
- Shot match and reference image match.
- Prism round trip: timeline interchange, an embeddable renderer
  (`facet_render`), "Open in Facet" and a live link.

## [0.2.0] - 2026-12-17

### Added

- Project schema 2: masks (power windows, HSL qualifier), keyframes and
  clip groups.
- Blur pyramid, photo controls (highlights, shadows, clarity, texture,
  dehaze and more) and qualifier denoise.
- Clip strip, grade management, gallery stills.
- Crop, straighten, rotate, flip and lens correction (lensfun).
- Camera RAW through LibRaw.
- Proxies and the render queue.
- Media browser with ratings, batch export, grade sync and looks.
- OpenColorIO configs, baked to LUTs.
- Window tracking.

### Fixed

- MP4 exports no longer lose their last frame.

## [0.1.0] - 2026-12-17

### Added

- Colour maths, the grade data model and a CPU reference for every
  operation (`facet_core`).
- Input and output transforms and the ACEScct working space
  (`facet_colour`).
- The wgpu grade pipeline, with CPU/GPU parity tests (`facet_gpu`).
- GPU scopes: waveform, RGB parade, vectorscope and histogram.
- The `.facet` project file with schema migrations and undo/redo.
- FFmpeg decode and encode, still images with ICC profiles and metadata.
- The egui grading application and the performance benchmark suite.
- Golden image tests and CI on macOS, Linux and Windows.

[Unreleased]: https://github.com/Emmyhack/Facet/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/Emmyhack/Facet/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Emmyhack/Facet/releases/tag/v0.5.0
[0.4.0]: https://github.com/Emmyhack/Facet/commits/main
[0.3.0]: https://github.com/Emmyhack/Facet/commits/main
[0.2.0]: https://github.com/Emmyhack/Facet/commits/main
[0.1.0]: https://github.com/Emmyhack/Facet/commits/main
