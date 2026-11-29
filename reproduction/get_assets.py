"""Download, verify, and unpack the immutable experiment inputs and weights."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PREFIXES = {
    "weights": ("the_end_pth",),
    "splits": ("inputs/hsfcl", "inputs/external_baselines"),
    "matrices": ("inputs/hsfcl/matrix",),
    "conformers": ("inputs/external_baselines/geometry_cache",),
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path, metadata):
    if path.stat().st_size != metadata["bytes"] or sha256(path) != metadata["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path}")


def download(url, path, metadata):
    if path.is_file():
        print(f"Verifying {path.name}", flush=True)
        verify(path, metadata)
        return
    print(f"Downloading {path.name} ({metadata['bytes'] / 2**20:.1f} MiB)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        request = Request(url, headers={"User-Agent": "HSFCL-reproduction"})
        with urlopen(request, timeout=60) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        verify(temporary, metadata)
        temporary.replace(path)


def prepare_archive(base_url, directory, item, offline):
    path = directory / item["file"]
    if path.is_file():
        verify(path, item)
        return path
    if "parts" not in item:
        if offline:
            verify(path, item)
        else:
            download(f"{base_url}/{quote(item['file'])}", path, item)
        return path

    for part in item["parts"]:
        source = directory / part["file"]
        if offline:
            verify(source, part)
        else:
            download(f"{base_url}/{quote(part['file'])}", source, part)

    print(f"Combining {len(item['parts'])} parts into {path.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        temporary = Path(scratch) / path.name
        with temporary.open("wb") as target:
            for part in item["parts"]:
                with (directory / part["file"]).open("rb") as source:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        verify(temporary, item)
        temporary.replace(path)
    return path


def unpack(path, output, kind, expected_entries):
    print(f"Unpacking {path.name} into {output}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    base = output.resolve()
    prefixes = [PurePosixPath(prefix).parts for prefix in PREFIXES[kind]]
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != expected_entries or len(set(archive.namelist())) != len(members):
            raise ValueError(f"Unexpected archive inventory: {path}")
        destinations = []
        for member in members:
            name = PurePosixPath(member.filename)
            allowed = any(name.parts[:len(prefix)] == prefix and len(name.parts) > len(prefix)
                          for prefix in prefixes)
            if (member.is_dir() or not allowed or name.is_absolute() or ".." in name.parts
                    or "\\" in member.filename or ":" in member.filename):
                raise ValueError(f"Unexpected ZIP member: {member.filename}")
            target = base.joinpath(*name.parts)
            if not target.resolve().is_relative_to(base):
                raise ValueError(f"Output path escapes {base}: {target}")
            destinations.append(target)
        for member, target in zip(members, destinations):
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                with archive.open(member) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != sha256(target):
                        raise FileExistsError(f"Existing file differs from the release: {target}")
                continue
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    with archive.open(member) as source:
                        shutil.copyfileobj(source, handle, length=1024 * 1024)
                    handle.close()
                    temporary.replace(target)
                finally:
                    handle.close()
                    temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="*", metavar="ASSET",
                        help="weights, splits, matrices, conformers or all (default)")
    parser.add_argument("--cache-dir", type=Path, default=HERE / ".downloads",
                        help="location of downloaded or existing release ZIP files")
    parser.add_argument("--output", type=Path, default=HERE,
                        help="extract here (default: reproduction directory)")
    parser.add_argument("--download-only", action="store_true",
                        help="leave verified ZIP files in the cache without extracting")
    parser.add_argument("--offline", action="store_true",
                        help="read verified ZIP files already in the cache")
    args = parser.parse_args()
    requested = list(dict.fromkeys(args.assets or ["all"]))
    if set(requested) - {*PREFIXES, "all"}:
        parser.error("assets must be weights, splits, matrices, conformers or all")
    if "all" in requested:
        requested = list(PREFIXES)
    manifest = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))
    base_url = f"https://github.com/{manifest['repository']}/releases/download/{quote(manifest['tag'])}"
    for kind in requested:
        item = manifest["archives"][kind]
        local = prepare_archive(base_url, args.cache_dir, item, args.offline)
        if not args.download_only:
            unpack(local, args.output, kind, item["entries"])


if __name__ == "__main__":
    main()
