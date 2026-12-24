"""Download and verify the public research bundles without reading credentials."""

import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request


def sha256(path):
    """Return a file's SHA-256 digest in lowercase hexadecimal."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _filename(s):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", s):
        raise ValueError(f"Invalid asset filename {s!r}")
    return s


class _GitHubRedirect(urllib.request.HTTPRedirectHandler):
    """Follow HTTPS redirects only to the GitHub release asset service."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlparse(newurl)
        if target.scheme != "https" or target.netloc not in {
            "github.com",
            "release-assets.githubusercontent.com",
            "objects.githubusercontent.com",
        }:
            raise ValueError("Unexpected asset download host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(entry, destination):
    """Accept a cached file only when its content matches the registry."""
    filename = _filename(entry["filename"])
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.is_symlink():
        raise ValueError("Refusing a symbolic link in the download cache")
    if target.exists():
        if sha256(target) == entry["sha256"]:
            return target
        raise ValueError(f"Unrecognized file in the download cache: {target}")
    prefix = "https://github.com/chenyl-cloud/quadrotor-predictive-control/releases/download/"
    if not re.fullmatch(
        re.escape(prefix) + r"v[0-9]+\.[0-9]+\.[0-9]+/" + re.escape(filename),
        entry["url"],
    ):
        raise ValueError("Use the versioned registry supplied with this project")
    request = urllib.request.Request(
        entry["url"], headers={"User-Agent": "quadrotor-predictive-control"}
    )
    opener = urllib.request.build_opener(_GitHubRedirect())
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        part = Path(scratch) / filename
        with part.open("xb") as out, opener.open(request, timeout=120) as response:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if part.stat().st_size != entry["bytes"] or sha256(part) != entry["sha256"]:
            raise ValueError(f"Asset checksum or size mismatch for {filename}")
        os.link(part, target)
    return target


def fetch_bundle(entry, destination):
    """Support both individual files and ordered, individually hashed parts."""
    if not entry.get("parts"):
        return fetch(entry, destination)
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / _filename(entry["filename"])
    if target.is_symlink():
        raise ValueError("Invalid destination")
    if target.exists():
        if sha256(target) == entry["sha256"]:
            return target
        raise ValueError("Existing file differs from the registered archive")
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        partial = Path(scratch) / "assembled"
        with partial.open("xb") as stream:
            for part in entry["parts"]:
                with fetch(part, folder).open("rb") as inp:
                    shutil.copyfileobj(inp, stream, 1024 * 1024)
        if sha256(partial) != entry["sha256"]:
            raise ValueError("Reassembled archive checksum mismatch")
        os.link(partial, target)
    return target


def extract(archive, destination, expected=None):
    """Stage regular files in a fresh directory and verify the complete set."""
    destination = Path(destination)
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(f"Choose a new extraction directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        root = Path(stage) / "files"
        root.mkdir()
        observed = set()
        with tarfile.open(archive, "r|*") as reader:
            for item in reader:
                name = item.name
                rel = PurePosixPath(name)
                if (
                    not item.isfile()
                    or not rel.parts
                    or rel.is_absolute()
                    or ".." in rel.parts
                    or "\\" in name
                    or ":" in name
                    or rel.as_posix() != name
                    or name in observed
                ):
                    raise ValueError(f"Invalid member {name!r}")
                if expected is not None and (
                    name not in expected or expected[name]["bytes"] != item.size
                ):
                    raise ValueError(f"Unexpected member or size for {name!r}")
                observed.add(name)
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                with reader.extractfile(item) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                if expected is not None and sha256(path) != expected[name]["sha256"]:
                    raise ValueError(f"Member checksum mismatch for {name!r}")
        if not observed or (expected is not None and observed != set(expected)):
            raise ValueError("Archive file set differs from the index")
        root.rename(destination)
