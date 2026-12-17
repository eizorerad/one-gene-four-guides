#!/bin/sh
# TeX reads all relative paths from the source directory.
set -eu
output="$PWD/build"
mkdir -p "$output"
cd "$1"
for document in main supplement; do
    tectonic -X compile --untrusted --outdir "$output" "$document.tex"
done
