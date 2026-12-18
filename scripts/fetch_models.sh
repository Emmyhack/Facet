#!/bin/sh
# Download Facet's smart mask models, verify them, and install them with
# their manifests. Usage: scripts/fetch_models.sh [DEST]
# Default DEST: ~/Library/Application Support/Facet/models
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-"$HOME/Library/Application Support/Facet/models"}
mkdir -p "$dest"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fetch() { # file url sha256
    if [ -f "$dest/$1" ] && [ "$(shasum -a 256 "$dest/$1" | cut -d' ' -f1)" = "$3" ]; then
        echo "ok      $1 (already installed)"
        return
    fi
    echo "fetch   $1"
    curl -fsSL -o "$tmp/$1" "$2"
    got=$(shasum -a 256 "$tmp/$1" | cut -d' ' -f1)
    if [ "$got" != "$3" ]; then
        echo "error: $1 has SHA-256 $got, expected $3" >&2
        exit 1
    fi
    mv "$tmp/$1" "$dest/$1"
}

fetch u2netp.onnx https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx 309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8
fetch face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
fetch skyseg.onnx https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39
cp "$here/models/subject.json" "$here/models/face.json" "$here/models/sky.json" "$dest/"
echo "Installed in $dest"
