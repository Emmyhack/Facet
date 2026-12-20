# Changelog

All notable changes to Facet are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions 0.1 to 0.4 were development milestones and were not released
separately.

## [Unreleased]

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

[Unreleased]: https://github.com/Emmyhack/Facet/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/Emmyhack/Facet/releases/tag/v0.5.0
[0.4.0]: https://github.com/Emmyhack/Facet/commits/main
[0.3.0]: https://github.com/Emmyhack/Facet/commits/main
[0.2.0]: https://github.com/Emmyhack/Facet/commits/main
[0.1.0]: https://github.com/Emmyhack/Facet/commits/main
