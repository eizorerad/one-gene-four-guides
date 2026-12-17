#!/usr/bin/env bash
# The root workspace handles presentation. Keep R and the original statistical stack isolated.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo 'The raw analysis uses Linux x86-64. The short reproduction also runs on Apple Silicon.' >&2
    exit 2
fi
export OGFG_WORK="$(realpath -m "${OGFG_WORK:-$PWD/analysis/work}")"
if [[ -n "${OGFG_RAW:-}" ]]; then
    export OGFG_RAW="$(realpath -m "$OGFG_RAW")"
fi
run_analysis() {
    pixi run --manifest-path "$PWD/analysis/pixi.toml" --locked python -u "$PWD/analysis/pipeline/$1.py" "${@:2}"
}
case "${1:-all}" in
    all)
        if [[ -z "${OGFG_RAW:-}" ]]; then run_analysis fetch; fi
        run_analysis workflow
        python scripts/raw_report.py
        ;;
    fetch) shift; run_analysis fetch "$@" ;;
    convert|panel|external|calibrate|smoke)
        run_analysis workflow "$1" ;;
    figures) python scripts/raw_report.py --figures-only ;;
    report) python scripts/raw_report.py ;;
    *) echo 'Choose all, fetch, convert, panel, external, smoke, calibrate, figures or report.' >&2; exit 2 ;;
esac
