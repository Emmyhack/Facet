# Facet

[![CI](https://github.com/Emmyhack/Facet/actions/workflows/ci.yml/badge.svg)](https://github.com/Emmyhack/Facet/actions/workflows/ci.yml)
![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)
![Licence: Proprietary](https://img.shields.io/badge/licence-proprietary-red)

Facet is a colour grading application for video and stills, written in
Rust. It is the companion to the [Prism](https://github.com/Emmyhack/prism)
editor: Prism cuts, Facet grades, and a Facet grade renders the same in
both.

- **32-bit float throughout.** Every grade runs in ACEScct on the GPU
  (wgpu: Metal, Vulkan, DirectX 12). Each operation also has a CPU
  reference, and tests hold the GPU within 1e-4 of it.
- **Nondestructive.** A grade is data, a stack of layers. Sources are
  never modified.
- **On-device only.** No accounts, no telemetry, no cloud calls. Machine
  learning features run local ONNX models. Without a model, its feature is
  hidden and the rest of the app works.

## Contents

- [Features](#features)
- [Platform support](#platform-support)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Architecture](#architecture)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Project status](#project-status)
- [Contributing](#contributing)
- [Licence](#licence)

## Features

### Grading

- Layers with opacity, blend modes (Add, Multiply, Screen, Lighten,
  Darken, Color, Luminosity), masks and keyframes.
- Primaries: exposure, temperature and tint, lift, gamma, gain and offset
  wheels, contrast and pivot, saturation.
- Curves, hue curves, 3D LUTs, and photo tools: highlights, shadows,
  whites, blacks, clarity, texture, dehaze, vibrance, vignette and grain.
- Masks: qualifiers, windows, tracking, and smart masks (subject,
  background, face, sky).
- Skin Fidelity, Skin Protect, auto balance and shot matching.
- **Match shoot:** one look for every photo and clip in a project
  (**Match > Match shoot**). The look moves into a shared group, and each
  shot gets an editable layer that evens out its exposure and balance
  first. A RAW photo and S-Log3 footage of one scene then grade to within
  2 ΔE of each other. Edit the look once and every shot follows.
- Clip groups that share a look, gallery stills, and before/after and wipe
  comparison.
- A node view of the grade (**View > Node view**) that edits the same
  layers as the layer list.

### Colour management

- **Input transforms:** Rec.709, sRGB, linear Rec.709, ACEScg, S-Log3
  (S-Gamut3 and S-Gamut3.Cine), V-Log, Canon Log 3, LogC3, LogC4, BMD Film
  Gen 5, Apple Log, Rec.2020 PQ and HLG, and embedded ICC profiles for
  stills.
- **Output transforms:** Rec.709, sRGB, Display P3, Rec.2020 PQ
  (1000 nits) and Rec.2020 HLG.
- OpenColorIO configs, baked to LUTs.
- Lens correction from the bundled lensfun database.

### Media

- Video through FFmpeg. Export to ProRes 422 HQ, H.264 or H.265.
- Camera RAW opens with a Photographic look: about a stop brighter, with
  highlights rolled off, as in photo editors. Neutral (scene linear) is
  one click away.
- Stills: JPEG, PNG, TIFF, WebP, EXR, HEIC and camera RAW (LibRaw). ICC
  profiles and EXIF, IPTC and XMP metadata are kept on export.
- A media browser with ratings, proxies, an export queue and naming
  templates.
- **Delivery presets** in batch export: Instagram feed (4:5), Reels,
  TikTok, Shorts and Stories (9:16), YouTube 4K, YouTube HDR (HDR10), a
  client gallery, and master and print. A shoot's photos and clips go out
  together, each in the right format and colour space. The social formats
  crop to their aspect ratio around the faces or subject that the smart
  mask models find (centred without them). Everything stays editable, and
  "Exact size" does the same for any size.
- **Coming from Lightroom:** a photo's develop settings, from its XMP
  sidecar or embedded XMP, become an editable "Lightroom" layer on import.
  That covers exposure, contrast, highlights, shadows, whites and blacks,
  texture, clarity, dehaze, vibrance, saturation, vignette and grain, and a
  RAW photo's white balance. Ratings and flags come across too. Tone
  curves, HSL, colour grading, masks and crops have no faithful
  equivalent, so they are listed instead of guessed.

### Scopes, looks and integrations

- **Scopes:** waveform, RGB parade, vectorscope and histogram, computed on
  the GPU.
- **Looks and LUT packs:** import a folder, a zip or loose files. Search,
  favourite, rename and delete them. Hover over an item to preview it on
  the picture, and click it to add it as layers.
- **Control panels** (**File > Control panels…**): generic MIDI
  controllers with learnable controls, and Tangent panels through Tangent
  Hub.
- **OpenFX:** OFX image effect plugins run as clip effects, before or
  after the grade, in the viewer and in exports. Every parameter can be
  keyframed. GPU-only plugins that render through Metal run on macOS. See
  [docs/OPENFX.md](docs/OPENFX.md).
- **Prism round trip:** "Open in Facet" from Prism, and a live link. Prism
  renders saved grades with the `facet_render` crate. See
  [docs/PRISM.md](docs/PRISM.md).

## Platform support

| Platform | GPU backend | Status |
| --- | --- | --- |
| macOS (Apple silicon) | Metal | Primary development platform. Built and tested in CI |
| Linux (Ubuntu 24.04) | Vulkan | Built and tested in CI |
| Windows (x64) | DirectX 12 / Vulkan | Built and tested in CI |

## Getting started

### Prerequisites

- Rust 1.95 or newer ([rustup](https://rustup.rs))
- Native libraries: FFmpeg, libheif, Little CMS 2, LibRaw and OpenColorIO

#### macOS (Homebrew)

```sh
brew install pkg-config ffmpeg libheif little-cms2 libraw opencolorio
```

#### Ubuntu 24.04

```sh
sudo apt-get install pkg-config clang \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libavfilter-dev libavdevice-dev \
  libheif-dev libheif-plugin-libde265 libheif-plugin-x265 liblcms2-dev libraw-dev libopencolorio-dev
```

#### Windows (vcpkg)

```powershell
vcpkg install ffmpeg[avcodec,avformat,swscale,x264,x265]:x64-windows libheif:x64-windows lcms:x64-windows libraw:x64-windows opencolorio:x64-windows
```

Then set `VCPKG_ROOT` to your vcpkg folder and `FFMPEG_DIR` to
`%VCPKG_ROOT%\installed\x64-windows`, and add that folder's `bin` to
`PATH`, as [the CI workflow](.github/workflows/ci.yml) does.

### Build and run

```sh
git clone https://github.com/Emmyhack/Facet.git
cd Facet
cargo run --release -p facet_app
```

The binary is named `facet` and is written to `target/release/facet`.

### Smart masks (optional)

Smart masks need ONNX Runtime and the models.

1. Install ONNX Runtime (`brew install onnxruntime` on macOS). Facet loads
   it at run time: it looks at `FACET_ORT_DYLIB` first, then beside the
   executable, then the usual system folders.
2. Download the models:

   ```sh
   scripts/fetch_models.sh            # into ~/Library/Application Support/Facet/models
   scripts/fetch_models.sh /some/dir  # or a folder you name (then set FACET_MODELS)
   ```

   The script checks each file's SHA-256. Licences and sources are listed
   in [models/README.md](models/README.md).

On macOS the models run through Core ML. During playback the sky matte
is refreshed on every other frame. Exports and the frame you stop on
always compute every mask.

## Usage

Start Facet empty, or pass one file to open:

```sh
facet                                    # empty project
facet MyGrade.facet                      # a Facet project
facet path/to/Interview.facet-timeline.json  # a timeline sent from Prism
facet path/to/clip.mov                   # import a clip or still
```

A typical session:

1. Import clips or stills, or open the media browser (⌘L).
2. Set each clip's input transform and the project's output transform.
3. Build the grade as a stack of layers, using the scopes to check it.
   Use B for before/after and W for a wipe.
4. Save the project (⌘S) as a `.facet` file. Grab stills (G) to compare
   and reuse looks.
5. Export from the export dialog or the export queue.

## Configuration

Facet has no settings file to edit by hand. These environment variables
change how it runs:

| Variable | Effect |
| --- | --- |
| `FACET_MODELS` | Extra folder to search for smart mask models |
| `FACET_ORT_DYLIB` | Path to the ONNX Runtime library |
| `FACET_ML_CPU=1` | Run models on the CPU instead of Core ML |
| `FACET_ML_TRACE=1` | Print model timings |
| `OFX_PLUGIN_PATH` | Extra folders to search for OpenFX plugins (path list) |

### Where Facet looks for files

| What | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Presets | `~/Library/Application Support/Facet/presets` | `$XDG_CONFIG_HOME/facet/presets` (default `~/.config/facet/presets`) | `%APPDATA%\Facet\presets` |
| Models | `~/Library/Application Support/Facet/models` | `~/.local/share/facet/models` | `models` beside `facet.exe` |
| OpenFX plugins | `/Library/OFX/Plugins` | `/usr/OFX/Plugins` | `C:\Program Files\Common Files\OFX\Plugins` |

Facet also looks for models in a `models` folder beside the executable
(and in `../Resources/models` inside a macOS app bundle).

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| Space | Play or pause |
| J / K / L | Reverse, stop, forward (press again for faster) |
| ← / → | Previous or next frame |
| Home / End | First or last frame |
| B | Before/after (bypass the grade) |
| W | Wipe |
| G | Grab a gallery still |
| F | Fit to window |
| 1 | Zoom to 100% |
| ⌘Z, ⇧⌘Z or ⌘Y | Undo, redo |
| ⌘S | Save the project |
| ⌘L | Media browser |

On Windows and Linux, use Ctrl in place of ⌘.

## Architecture

Facet is a Cargo workspace. `facet_core` and `facet_gpu` contain no UI
code.

| Crate | What it holds |
| --- | --- |
| `facet_core` | Colour maths, the grade data model, and the CPU reference for every operation |
| `facet_colour` | Input and output transforms, the ACEScct working space, the CPU pipeline |
| `facet_gpu` | The wgpu pipeline: WGSL for every operation, matching `facet_core` |
| `facet_scopes` | Waveform, parade, vectorscope and histogram |
| `facet_io` | FFmpeg decode and encode, the frame cache, the background clip reader |
| `facet_image` | Still decode and encode, ICC profiles, metadata, camera RAW |
| `facet_lens` | Lens correction profiles (lensfun) |
| `facet_ocio` | OpenColorIO configs baked to LUTs |
| `facet_ml` | On-device models (smart masks) through ONNX Runtime |
| `facet_project` | The `.facet` project file, schema migrations, undo history |
| `facet_render` | The engine for hosts such as Prism. Opt-in features: `ocio`, `smart`, `ofx` |
| `facet_ofx` | The OpenFX plugin host |
| `facet_panels` | Tangent and MIDI control panels |
| `facet_app` | The application (egui) |
| `facet_bench` | Performance and accuracy benchmarks, and `facet_blind`, a blind test tool |

Other folders:

- `docs/`: integration guides ([OpenFX](docs/OPENFX.md),
  [Prism](docs/PRISM.md)).
- `models/`: smart mask model manifests and their licences.
- `scripts/`: helper scripts, such as `fetch_models.sh`.

## Development

### Tests

```sh
cargo test --workspace --release
```

- GPU tests use the machine's GPU, or a software adapter where one is
  installed, and skip with a message when there is none.
- The OpenFX tests build a small test plugin with the system C compiler
  (`cc`, or the one named in `CC`).
- GPU golden images are regenerated with
  `FACET_BLESS=1 cargo test --release -p facet_gpu --test golden`.
- Some still and RAW tests use your own files. Set `FACET_TEST_PHOTO` or
  `FACET_RAW_SAMPLES` and run with `-- --ignored`. See the comments in
  `crates/facet_image/tests`.

### Fuzzing

Every parser that reads files or data from outside Facet has a fuzz
target in its crate's `tests/fuzz.rs`. That covers LUTs, projects,
timelines, EXIF, IPTC, XMP (including Lightroom settings), ICC profiles,
lensfun XML, ONNX models, MIDI and the Tangent protocol. The fuzzer runs
on stable Rust as part of `cargo test`, a few thousand inputs per target.
For a longer run:

```sh
FACET_FUZZ_ITERS=1000000 cargo test --release --test fuzz
FACET_FUZZ_SEED=7 cargo test --release --test fuzz   # a different sequence
```

An input that panics is saved to the temp directory, and its path is
printed. Add it as a regression test before fixing the bug.

### Real-world validation

The validation harness runs a folder of real footage through import and
export, and compares the result with ffmpeg and macOS decodes. See
[docs/VALIDATION.md](docs/VALIDATION.md) for the method, the media and the
latest results.

```sh
FACET_VALIDATE=/path/to/media cargo test --release -p facet_app validate -- --ignored --nocapture
```

### Benchmarks

```sh
cargo run --release -p facet_bench        # benchmarks against the release targets
```

### Continuous integration

[GitHub Actions](.github/workflows/ci.yml) builds every target and runs
the full test suite on macOS, Ubuntu 24.04 and Windows for each push to
`main` and each pull request. A lint job checks formatting, runs clippy
with warnings as errors, and builds with the minimum Rust version (1.95).

## Troubleshooting

- **The build fails to find FFmpeg, libheif or another library.** Install
  the [prerequisites](#prerequisites), including `pkg-config`. On Windows,
  check `VCPKG_ROOT` and `FFMPEG_DIR`.
- **Smart masks are missing from the app.** ONNX Runtime or the models
  could not be found. Install ONNX Runtime, run `scripts/fetch_models.sh`,
  and set `FACET_ORT_DYLIB` or `FACET_MODELS` if they live somewhere
  unusual.
- **An OpenFX plugin doesn't appear.** Install it in the standard OFX
  folder for your platform or add its folder to `OFX_PLUGIN_PATH`. The
  Effects panel lists the reason a plugin was skipped. Plugins that render
  only through OpenGL, CUDA or OpenCL aren't supported, nor GPU-only
  plugins outside macOS.
- **The app reports that it needs the wgpu renderer.** No suitable GPU
  adapter was found. Update your graphics drivers.

## Project status

Facet is at version 0.6.0. The five planned versions (v0.1 to v0.5) are
built, and v0.6 adds the workflow for photographers who also shoot video.
See [CHANGELOG.md](CHANGELOG.md) for what each added. Known gaps:

- The auto balance acceptance test needs colourists. `facet_blind make`
  builds the image pairs and `facet_blind score` scores the answers.
- Tangent support has been tested against a mock hub only, not real
  panels. OpenFX has been tested with Facet's own test plugins (CPU and
  Metal), not commercial plugins.
- OpenFX GPU rendering covers Metal (buffers and textures) on macOS only.
  OpenGL, CUDA and OpenCL plugins are not supported.

Open items are marked `TODO` in the code.

## Contributing

Bug reports and suggestions are welcome as
[GitHub issues](https://github.com/Emmyhack/Facet/issues). Facet is
proprietary software, so please open an issue to discuss a change before
sending a pull request.

Before submitting code:

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
```

Formatting follows `rustfmt.toml`; workspace-wide clippy settings are in
the root `Cargo.toml`. Note user-facing changes in
[CHANGELOG.md](CHANGELOG.md).

Every GPU operation needs a CPU reference in `facet_core` and a test that
holds the two together.

## Related projects

- [Prism](https://github.com/Emmyhack/prism), the editor Facet grades for.

## Licence

Facet is proprietary software. All rights reserved. See [LICENSE](LICENSE).

Third-party components keep their own licences:

- OpenFX headers: BSD-3-Clause (`crates/facet_ofx/openfx`)
- lensfun database: CC BY-SA 3.0 (`crates/facet_lens/data`)
- Smart mask models: see [models/README.md](models/README.md)
