# Facet

Facet is a colour grading application written in Rust: a professional
grading tool for video and stills, and the companion to the
[Prism](https://github.com/Emmyhack/prism) editor. Prism cuts, Facet
grades, and a Facet grade renders the same in both.

- **32-bit float throughout.** Every grade runs in ACEScct on the GPU
  (wgpu: Metal, Vulkan, DirectX 12). Each operation also has a CPU
  reference, and tests hold the GPU within 1e-4 of it.
- **Nondestructive.** A grade is data, a stack of layers. Sources are
  never modified.
- **On-device only.** No accounts, no telemetry, no cloud calls. Machine
  learning features run local ONNX models. Without a model, its feature is
  hidden and the rest of the app works.

## Features

**Grading**
- Layers with opacity, blend modes (Add, Multiply, Screen, Lighten,
  Darken, Color, Luminosity), masks and keyframes.
- Primaries: exposure, temperature and tint, lift, gamma, gain and offset
  wheels, contrast and pivot, saturation.
- Curves, hue curves, 3D LUTs, and photo tools: highlights, shadows,
  whites, blacks, clarity, texture, dehaze, vibrance, vignette and grain.
- Masks: qualifiers, windows, tracking, and smart masks (subject,
  background, face, sky).
- Skin Fidelity, Skin Protect, auto balance and shot matching.
- Clip groups that share a look, gallery stills, and before/after and wipe
  comparison.
- A node view of the grade (View > Node view). It edits the same layers as
  the layer list.

**Colour management**
- Input transforms: Rec.709, sRGB, linear Rec.709, ACEScg, S-Log3
  (S-Gamut3 and S-Gamut3.Cine), V-Log, Canon Log 3, LogC3, LogC4, BMD Film
  Gen 5, Apple Log, Rec.2020 PQ and HLG, and embedded ICC profiles for
  stills.
- Output transforms: Rec.709, sRGB, Display P3, Rec.2020 PQ (1000 nits)
  and Rec.2020 HLG.
- OpenColorIO configs, baked to LUTs.
- Lens correction from the bundled lensfun database.

**Media**
- Video through FFmpeg. Export to ProRes 422 HQ, H.264 or H.265.
- Stills: JPEG, PNG, TIFF, WebP, EXR, HEIC and camera RAW (LibRaw), with
  ICC profiles and EXIF, IPTC and XMP metadata kept on export.
- A media browser with ratings, proxies, an export queue and naming
  templates.

**Scopes:** waveform, RGB parade, vectorscope and histogram, computed on
the GPU.

**Looks and LUT packs:** import a folder, zip or loose files. Search,
favourite, rename and delete them. Hover an item to preview it on the
picture; click it to add it as layers.

**Control panels** (File > Control panels…): generic MIDI controllers
with learnable controls, and Tangent panels through Tangent Hub.

**OpenFX:** OFX image effect plugins run as clip effects, before or
after the grade, in the viewer and in exports, with keyframed numeric
parameters. See [docs/OPENFX.md](docs/OPENFX.md).

**Prism round trip:** "Open in Facet" from Prism, and a live link. Prism
renders saved grades with the `facet_render` crate. See
[docs/PRISM.md](docs/PRISM.md).

## Building

You need Rust 1.80 or newer and these native libraries: FFmpeg, libheif,
Little CMS 2, LibRaw and OpenColorIO.

```sh
# macOS
brew install pkg-config ffmpeg libheif little-cms2 libraw opencolorio

# Ubuntu 24.04
sudo apt-get install pkg-config clang \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libavfilter-dev libavdevice-dev \
  libheif-dev libheif-plugin-libde265 libheif-plugin-x265 liblcms2-dev libraw-dev libopencolorio-dev

# Windows (vcpkg; set VCPKG_ROOT and FFMPEG_DIR, as in .github/workflows/ci.yml)
vcpkg install ffmpeg[avcodec,avformat,swscale,x264,x265]:x64-windows libheif:x64-windows lcms:x64-windows libraw:x64-windows opencolorio:x64-windows
```

Then build and run:

```sh
cargo run --release -p facet_app          # the app (binary: facet)
cargo run --release -p facet_app -- path/to/Interview.facet-timeline.json
```

Development happens on macOS on Apple silicon. CI builds and tests on
macOS, Ubuntu and Windows.

### Smart masks (optional)

Smart masks need ONNX Runtime and the models.

1. Install ONNX Runtime (`brew install onnxruntime` on macOS). Facet
   loads it at run time. It looks at `FACET_ORT_DYLIB` first, then beside
   the executable, then the usual system folders.
2. Download the models:

   ```sh
   scripts/fetch_models.sh            # into ~/Library/Application Support/Facet/models
   scripts/fetch_models.sh /some/dir  # or a folder you name (then set FACET_MODELS)
   ```

   The script checks each file's SHA-256. Licences and sources are listed
   in [models/README.md](models/README.md).

On macOS the models run through Core ML. Set `FACET_ML_CPU=1` to force
the CPU, or `FACET_ML_TRACE=1` to print timings.

## Keyboard

| Key | Action |
|---|---|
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

## Workspace

| Crate | What it holds |
|---|---|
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

`facet_core` and `facet_gpu` contain no UI code.

## Testing

```sh
cargo test --workspace --release
cargo run --release -p facet_bench        # benchmarks against the release targets
```

GPU tests skip with a message when no GPU is available. The OpenFX tests
build a small test plugin with the system C compiler.

## Status

All five planned versions (v0.1 to v0.5) are built. Known gaps:

- The auto balance acceptance test needs colourists. `facet_blind make`
  builds the image pairs and `facet_blind score` scores the answers.
- With subject, face and sky masks all in one grade, 1080p playback
  reaches about 9 fps. Each mask on its own runs faster than 10 fps.
- Tangent support has been tested against a mock hub only, not real
  panels. OpenFX has been tested with Facet's own test plugin, not
  commercial plugins.
- OpenFX: only numeric effect parameters can be keyframed, and GPU-only
  plugins aren't supported.

Open items are marked `TODO` in the code.

## Licence

Proprietary (see `Cargo.toml`). Third-party components keep their own
licences: the OpenFX headers (BSD-3-Clause, `crates/facet_ofx/openfx`),
the lensfun database (CC BY-SA 3.0, `crates/facet_lens/data`), and the smart mask models (see
[models/README.md](models/README.md)).
