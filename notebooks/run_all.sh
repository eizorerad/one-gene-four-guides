#!/bin/sh
# Run every notebook of this folder again, in place.
#
#   sh run_all.sh                       (uses python3)
#   PYTHON=path/to/python sh run_all.sh (a python that has the packages of requirements.txt)
#
# Each notebook reads the saved result tables of data/ (compared with data/inputs.tsv first),
# compares the numbers it states with those tables, and makes one figure or one table of the
# report. After a notebook is saved, the PNG bytes of its image output are written unchanged to
# ../source/figures/, a table is written by its cell to ../source/tables/, and the record in
# records/ is completed. The kernel is the same python; its files live in .kernel_tmp/ while the
# script runs and are removed at the end.
set -eu
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
KDIR="$(pwd)/.kernel_tmp"
rm -rf "$KDIR"
mkdir -p "$KDIR/runtime" "$KDIR/ipython"
trap 'rm -rf "$KDIR"' EXIT
"$PYTHON" -m ipykernel install --prefix "$KDIR" --name reportpy > /dev/null 2>&1

for book in *.ipynb; do
  name="${book%.ipynb}"
  JUPYTER_PATH="$KDIR/share/jupyter" JUPYTER_RUNTIME_DIR="$KDIR/runtime" IPYTHONDIR="$KDIR/ipython" \
    "$PYTHON" - "$book" <<'PYEOF'
import sys

import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
book = nbformat.read(path, as_version=4)
NotebookClient(book, timeout=None, kernel_name='reportpy', resources={'metadata': {'path': '.'}}).execute()
nbformat.write(book, path)
print('%s: executed and saved' % path)
PYEOF
  "$PYTHON" figstyle.py complete "$name"
done
echo "all notebooks were run again"
