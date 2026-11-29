"""Stage the official Windows DGL package with the recorded optional-import updates."""

import argparse
from hashlib import file_digest, sha256
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve


ARCHIVE_URL = "https://conda.anaconda.org/dglteam/label/cuXX/win-64/dgl-2.2.1.cu121-py312_0.tar.bz2"
ARCHIVE_SHA256 = "53ece9cf10ff66ef71b6231511aa2dacb6b1e8af86fe3c1995cc3d5e74675353"
PATCHES = {
    "Lib/site-packages/dgl/__init__.py": (
        "695d8085308e38ae8f7f92ce78db86b02c908ce0c35630f52a9e36368b8483b4",
        "ac3f42777ef5ffa1976f138893d4fc6509f30be9fb8b27cb471baff5a1aad14b",
        b'if backend_name == "pytorch":\r\n    from . import distributed\r\n',
    ),
    "Lib/site-packages/dgl/dataloading/__init__.py": (
        "dca170f1ecfdf03f2f29abea40a69694315feb6f0bda27748d941a3c7c345a1a",
        "f2aa1c8d3f9e36fe36ea74618c0e454042382166f659b4b37ac3a00012a1c7af",
        b'if F.get_preferred_backend() == "pytorch":\r\n'
        b"    from .spot_target import *\r\n"
        b"    from .dataloader import *\r\n"
        b"    from .dist_dataloader import *\r\n",
    ),
}


def stage(archive, destination):
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"DGL archive SHA-256 did not match: {archive}")
    with tarfile.open(archive, mode="r:bz2") as package:
        members = (member for member in package if member.name.startswith(("Lib/site-packages/", "info/licenses/")))
        package.extractall(destination, members=members, filter="data")
    for name, (official, staged, imports) in PATCHES.items():
        path = destination / name
        content = path.read_bytes()
        if sha256(content).hexdigest() != official or content.count(imports) != 1:
            raise ValueError(f"Unexpected DGL source bytes: {name}")
        patched = content.replace(imports, b"\r\n", 1)
        if sha256(patched).hexdigest() != staged:
            raise ValueError(f"Patched DGL source SHA-256 did not match: {name}")
        path.write_bytes(patched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local copy of the official archive")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the isolated DGL package")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage-dgl-", dir=output.parent) as directory:
        workspace = Path(directory)
        archive = args.archive
        if archive is None:
            archive = workspace / "dgl.tar.bz2"
            urlretrieve(ARCHIVE_URL, archive)
        staged = workspace / "package"
        stage(archive, staged)
        staged.rename(output)
    print(output / "Lib" / "site-packages")


if __name__ == "__main__":
    main()
