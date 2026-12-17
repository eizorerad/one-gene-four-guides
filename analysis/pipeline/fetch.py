"""Acquire only the public study files used in the report. Verify SHA-256 before use."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import subprocess
from convert import BASE, RAW, HASH, verify


def sources():
    with (BASE / "config/sources.tsv").open() as stream:
        table = list(csv.DictReader(stream, delimiter="\t"))
    urls = {row["path"]: row["url"] for row in table}
    if len(urls) != len(table) or urls.keys() != HASH.keys():
        raise ValueError("URL and checksum manifests disagree")
    for path, url in urls.items():
        if (
            Path(path).is_absolute()
            or ".." in Path(path).parts
            or not url.startswith("https://")
        ):
            raise ValueError(path)
    return urls


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Only verify local files")
    cli.add_argument(
        "--list",
        action="store_true",
        help="Show input locations without accessing them",
    )
    args = cli.parse_args()
    for key, url in sources().items():
        if args.list:
            print(key, url)
            continue
        dest = RAW / key
        if dest.is_file() or args.check:
            verify(key)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--retry",
                    "5",
                    "--retry-delay",
                    "10",
                    "--connect-timeout",
                    "60",
                    "--continue-at",
                    "-",
                    "--output",
                    str(part),
                    url,
                ],
                check=True,
            )
            with part.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != HASH[key]:
                    raise ValueError(
                        f"Checksum mismatch for {part}. Inspect it before retrying."
                    )
            part.replace(dest)
        print("Verified", key, flush=True)


if __name__ == "__main__":
    main()
