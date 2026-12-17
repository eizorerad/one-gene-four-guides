"""Batch detailed unit records on Lustre; expand verified bytes only on node-local scratch."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import zipfile

from .manifest import sha256_file


def copy_verified(source, destination, chunk_bytes=64*1024):
    """Publish a closed local archive only after a bounded, fsynced copy agrees.

    A failed copy remains at its .partial path; an existing destination is never
    replaced. Archive construction itself must happen on node-local scratch.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    partial = destination.with_name(destination.name + ".partial")
    expected = sha256_file(source)
    with source.open("rb") as input_file, partial.open("xb", buffering=0) as output_file:
        for block in iter(lambda: input_file.read(chunk_bytes), b""):
            remaining = memoryview(block)
            while remaining:
                written = os.write(output_file.fileno(), remaining)
                if written <= 0:
                    raise OSError("Archive copy made no progress")
                remaining = remaining[written:]
        os.fsync(output_file.fileno())
    if sha256_file(partial) != expected or sha256_file(source) != expected:
        raise ValueError(f"Archive copy checksum mismatch: {destination}")
    # link() gives atomic publication without overwriting a concurrent file.
    os.link(partial, destination)
    partial.unlink()
    return dict(path=str(destination), bytes=destination.stat().st_size, sha256=expected)


def pack_directory(root):
    root = Path(root)
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    assert paths and not any(p.is_symlink() or p.name.endswith(".sha256") for p in paths)
    inventory = {}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inventory[str(path.relative_to(root))] = digest
        path.with_name(path.name+".sha256").write_text(digest+"  "+path.name+"\n")
    inventory_path = root / "contents.json"
    inventory_path.write_text(json.dumps(inventory, indent=2)+"\n")
    inventory_path.with_name("contents.json.sha256").write_text(
        hashlib.sha256(inventory_path.read_bytes()).hexdigest()+"  contents.json\n")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            entry = zipfile.ZipInfo(str(path.relative_to(root)), date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())
    return output.getvalue()


@contextmanager
def unpack_bytes(payload):
    with tempfile.TemporaryDirectory(prefix="ogfg_external_verify_", dir="/tmp") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = archive.namelist()
            assert len(names) == len(set(names))
            for name in names:
                relative = PurePosixPath(name)
                assert not relative.is_absolute() and ".." not in relative.parts
                assert not archive.getinfo(name).is_dir()
                assert archive.getinfo(name).external_attr >> 16 == 0o100644
            contents = archive.read("contents.json")
            assert archive.read("contents.json.sha256").decode() == hashlib.sha256(contents).hexdigest()+"  contents.json\n"
            inventory = json.loads(contents)
            expected = {"contents.json", "contents.json.sha256"} | set(inventory) | {p+".sha256" for p in inventory}
            assert set(names) == expected
            for name, digest in inventory.items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
                assert archive.read(name+".sha256").decode() == digest+"  "+PurePosixPath(name).name+"\n"
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
        yield root


@contextmanager
def unit_directory(project, row):
    with tarfile.open(Path(project) / row["archive_path"], "r") as archive:
        member = archive.getmember(row["archive_member"])
        assert member.isfile()
        payload = archive.extractfile(member).read()
    with unpack_bytes(payload) as root:
        folder = root / row["archive_prefix"]
        assert folder.is_dir()
        yield folder
