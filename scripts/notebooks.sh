#!/bin/sh
# Keep the submitted source tree unchanged. Only the working copy is executed.
set -eu
mkdir -p build/source/figures build/source/tables build/notebooks
cp -R notebooks/. build/notebooks/
cp -R source/. build/source/
cd build
sh notebooks/run_all.sh
