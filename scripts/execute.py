"""Run the short walkthrough with the current Pixi interpreter, leaving sources intact."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
out = root / "build"
out.mkdir(exist_ok=True)

with TemporaryDirectory() as tmp:
    os.environ.update(
        JUPYTER_PATH=str(Path(tmp) / "share/jupyter"),
        IPYTHONDIR=str(Path(tmp) / "ipython"),
        JUPYTER_RUNTIME_DIR=str(Path(tmp) / "runtime"),
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ipykernel",
            "install",
            "--prefix",
            tmp,
            "--name",
            "reportpy",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    book = nb.read(root / "walkthrough.ipynb", as_version=4)
    NotebookClient(book, kernel_name="reportpy", timeout=180).execute(cwd=str(root))
    nb.validate(book)
    nb.write(book, out / "walkthrough.ipynb")
print("Executed build/walkthrough.ipynb")
