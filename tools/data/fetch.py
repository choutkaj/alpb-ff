"""Fetch datasets into ``ALPBFF_DATA`` and record them in ``sources.lock.json``.

Stdlib only, idempotent. Every source is pinned (git commit or repository bitstream id). A file
with the recorded sha256 or the publisher's MD5 is not downloaded again; partial files are resumed.
Archives are extracted with ``tarfile``'s ``data`` filter into ``raw/<source>/repo``; from zip
archives only the listed members, after a path check. Nothing downloaded is imported or executed.
See ``docs/DATA.md``.

    python -I tools/data/fetch.py                               # all small files
    python -I tools/data/fetch.py freesolv                      # one source
    python -I tools/data/fetch.py --list                        # sources, URLs, sizes
    python -I tools/data/fetch.py --verify                      # re-hash files against the lock
    python -I tools/data/fetch.py riniker2024 --include-large   # also the 4.6 GB SDF
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field

LOCK_NAME = "sources.lock.json"
USER_AGENT = "alpbff-fetch/1 (python-urllib)"
CHUNK = 1 << 20

ETH_BITSTREAM = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/{}/content"
GITHUB_ARCHIVE = "https://github.com/{repo}/archive/{rev}.tar.gz"


@dataclass(frozen=True)
class RemoteFile:
    """One file to download."""

    url: str
    path: str  # relative to raw/<source>/
    size: int | None = None  # bytes, when the publisher states it
    md5: str | None = None  # publisher checksum, when available
    large: bool = False  # only fetched with --include-large
    extract_to: str | None = None  # extract this .tar, .tar.gz or .zip into raw/<source>/<extract_to>
    keep_top: bool = False  # keep the single top-level directory of a .tar
    inner_archives: tuple[str, ...] = ()  # .tar.gz files inside the extracted tree to unpack in place
    inner_zip: tuple[str, str] | None = None  # a .zip in the extracted tree and the directory raw/<source>/... it goes to
    zip_members: tuple[str, ...] = ()  # the members of a .zip to extract; a name ending in / stands for all below it


@dataclass(frozen=True)
class Source:
    """A pinned dataset source."""

    name: str
    version: str
    license: str
    homepage: str
    files: tuple[RemoteFile, ...] = field(default_factory=tuple)


FREESOLV_REV = "6c7d19b4b565537365ffd22006aa2cd4643200c6"  # v0.52 data + LICENSE/LICENSE_code (2026-04-03)
FLEXISOL_REV = "7b44798f26c888ef541faa6143a813136921483f"  # main, 2026-04-02
SOLPROP_RECORD = "5970538"  # Zenodo, SolProp v1.2 (2022-07-01)

SOURCES: tuple[Source, ...] = (
    Source(
        name="freesolv",
        version=f"v0.52 (tag 9d8a8097); archive at {FREESOLV_REV[:7]} = v0.52 + license files",
        license="CC-BY-4.0 (data), MIT (code)",
        homepage="https://github.com/MobleyLab/FreeSolv",
        files=(
            RemoteFile(
                url=GITHUB_ARCHIVE.format(repo="MobleyLab/FreeSolv", rev=FREESOLV_REV),
                path="archive/FreeSolv-0.52.tar.gz",
                extract_to="repo",
                inner_archives=("sdffiles.tar.gz",),
            ),
        ),
    ),
    Source(
        name="flexisol",
        version=f"grimme-lab/flexisol main {FLEXISOL_REV[:7]} (2026-04-02; tag 1.0.0 = 283f666)",
        license="MIT",
        homepage="https://github.com/grimme-lab/flexisol",
        files=(
            RemoteFile(
                url=GITHUB_ARCHIVE.format(repo="grimme-lab/flexisol", rev=FLEXISOL_REV),
                path=f"archive/flexisol-{FLEXISOL_REV[:7]}.tar.gz",
                extract_to="repo",
            ),
        ),
    ),
    Source(
        name="solprop",
        version=f"SolProp v1.2, Zenodo record {SOLPROP_RECORD} (doi:10.5281/zenodo.{SOLPROP_RECORD})",
        license="CC-BY-4.0",
        homepage=f"https://doi.org/10.5281/zenodo.{SOLPROP_RECORD}",
        files=(
            RemoteFile(
                url=f"https://zenodo.org/records/{SOLPROP_RECORD}/files/SolProp_v1.2.zip?download=1",
                path="archive/SolProp_v1.2.zip",
                size=268574239,
                md5="677d6f107df6fbd0e6d3963e32f06bdb",
                extract_to="repo",
                # The one table used: no model pickles, no Python files.
                zip_members=("SolProp_v1.2/Data/CombiSolv-Exp.xlsx",),
            ),
        ),
    ),
    Source(
        name="ionsolv_aq",
        version="IonSolv-Aq v1.0, Zenodo record 10081239 (doi:10.5281/zenodo.10081239)",
        license="CC-BY-4.0",
        homepage="https://doi.org/10.5281/zenodo.10081239",
        files=(
            RemoteFile(
                url="https://zenodo.org/api/records/10081239/files/ionsolv_v1a.csv/content",
                path="archive/ionsolv_v1a.csv",
                size=44036,
                md5="d64e7714f43bc51571dc161601d9d4e2",
            ),
            RemoteFile(
                url="https://zenodo.org/api/records/10081239/files/xyzs.zip/content",
                path="archive/xyzs.zip",
                size=1761841,
                md5="43fbedb2deb1369af81286fdff23c695",
                extract_to="xyzs",
                zip_members=("xyzs/ionsolv_aq/",),
            ),
        ),
    ),
    Source(
        name="dissolve",
        version="DISSOLVE v1, RADAR4Chem (doi:10.22000/883)",
        license="CC-BY-4.0",
        homepage="https://doi.org/10.22000/883",
        files=(
            RemoteFile(
                url="https://radar4chem.radar-service.eu/radar-backend/archives/mVSuHVilshMfrCiC/versions/1/content",
                path="archive/dissolve-mVSuHVilshMfrCiC-v1.tar",
                size=220160,
                md5="f46d35aa6251ad141db9a92e7eb2967b",
                extract_to="bag",
                keep_top=True,
                inner_zip=("10.22000-883/data/dataset/xyz_files.zip", "xyz"),
            ),
        ),
    ),
    Source(
        name="anion2025",
        version="DISSOLVE2-ANIONS v2a, Zenodo record 15604045 (doi:10.5281/zenodo.15604045)",
        license="CC-BY-4.0",
        homepage="https://doi.org/10.5281/zenodo.15604045",
        files=(
            RemoteFile(
                url="https://zenodo.org/api/records/15604045/files/data.zip/content",
                path="archive/data.zip",
                size=6016292,
                md5="b47a163bda1e7f858202b5b382902dba",
                extract_to="data",
                zip_members=("data/DISSOLVE2-ANIONS.csv", "data/xyz_info.json"),
            ),
        ),
    ),
    Source(
        name="riniker2024",
        version="ETH Research Collection 10.3929/ethz-b-000667722 (item 9a17b353-51ab-49db-a4f4-7f7a169f5cf5)",
        license="CC-BY-SA-4.0",
        homepage="https://doi.org/10.3929/ethz-b-000667722",
        files=(
            RemoteFile(
                url=ETH_BITSTREAM.format("8063217a-d24d-4228-863e-66c0410e6c54"),
                path="LICENSE.txt",
                size=20137,
                md5="22449197f5884b3a25aac08965bd83a3",
            ),
            RemoteFile(
                url=ETH_BITSTREAM.format("9a79cb6a-9d91-4fb3-a80d-02fa6105c7bd"),
                path="dataset.sdf.gz",
                size=4636007780,
                md5="70cf8ea44a777d6453c4395158992dfe",
                large=True,
            ),
        ),
    ),
)


def data_root() -> str:
    root = os.environ.get("ALPBFF_DATA")
    if not root:
        raise SystemExit("ALPBFF_DATA is not set. Set it to the data directory (for example C:/path/to/alpb-ff/data).")
    return root


def _hashes(path: str) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def _load_lock(root: str) -> dict:
    path = os.path.join(root, LOCK_NAME)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    return {"format": "alpb-ff/sources-lock", "version": 1, "sources": {}}


def _save_lock(root: str, lock: dict) -> None:
    path = os.path.join(root, LOCK_NAME)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(lock, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def _download(url: str, dest: str, expected_size: int | None, attempts: int = 5) -> None:
    """Download ``url`` to ``dest`` with resume (``dest + '.part'``) and retries."""
    part = dest + ".part"
    for attempt in range(1, attempts + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if expected_size is not None and have == expected_size:
            break
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", 200)
                mode = "ab" if have and status == 206 else "wb"
                if mode == "wb":
                    have = 0
                total = response.headers.get("Content-Length")
                total = int(total) + have if total else expected_size
                last = time.monotonic()
                with open(part, mode) as handle:
                    while chunk := response.read(CHUNK):
                        handle.write(chunk)
                        have += len(chunk)
                        if time.monotonic() - last > 30:
                            pct = f" ({100 * have / total:.1f}%)" if total else ""
                            print(f"    {os.path.basename(dest)}: {have / 1e6:.1f} MB{pct}", flush=True)
                            last = time.monotonic()
            if expected_size is None or os.path.getsize(part) == expected_size:
                break
            print(f"    short read ({os.path.getsize(part)} of {expected_size} bytes), resuming", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 416 and expected_size is None:
                break  # already complete
            print(f"    attempt {attempt} failed: {error}", flush=True)
            time.sleep(min(60, 5 * attempt))
    else:
        raise RuntimeError(f"download of {url} failed after {attempts} attempts")
    if expected_size is not None and os.path.getsize(part) != expected_size:
        raise RuntimeError(f"{dest}: size {os.path.getsize(part)} bytes, expected {expected_size} bytes")
    os.replace(part, dest)


def _safe_filter(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """``tarfile`` ``data`` filter that also skips names Windows cannot store (control characters)."""
    if any(ord(ch) < 32 for ch in member.name):
        print(f"    skip member with control characters: {member.name!r}")
        return None
    return tarfile.data_filter(member, dest)


def _extract_inner(archive: str, dest: str) -> None:
    """Unpack an archive nested in an extracted tree into ``dest`` (same safety filter)."""
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest, filter=_safe_filter)


def _extract_zip_members(archive: str, target: str, members: tuple[str, ...]) -> None:
    """Extract the named members of a zip into ``target`` (member paths kept), refusing unsafe names."""
    root = os.path.realpath(target)
    with zipfile.ZipFile(archive) as z:
        files = [n for n in z.namelist() if not n.endswith("/")]
        for member in members:
            if not any(n.startswith(member) if member.endswith("/") else n == member for n in files):
                raise RuntimeError(f"{archive} has no member {member}")
        folders = tuple(m for m in members if m.endswith("/"))
        for name in (n for n in files if n in members or n.startswith(folders)):
            dest = os.path.realpath(os.path.join(target, *name.split("/")))
            if os.path.isabs(name) or ".." in name.split("/") or not dest.startswith(root + os.sep):
                raise RuntimeError(f"{archive}: unsafe member name {name!r}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(name) as src, open(dest + ".part", "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
            os.replace(dest + ".part", dest)


def _extract(archive: str, target: str, keep_top: bool) -> None:
    """Extract a tar archive into ``target``, without its single top-level directory unless ``keep_top``."""
    staging = target + ".extracting"
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    with tarfile.open(archive, "r:*") as tar:
        tar.extractall(staging, filter=_safe_filter)
    tops = os.listdir(staging)
    drop = not keep_top and len(tops) == 1 and os.path.isdir(os.path.join(staging, tops[0]))
    inner = os.path.join(staging, tops[0]) if drop else staging
    if os.path.exists(target):
        shutil.rmtree(target)
    os.replace(inner, target)
    if os.path.exists(staging):
        shutil.rmtree(staging)


def fetch_source(source: Source, root: str, lock: dict, include_large: bool) -> None:
    base = os.path.join(root, "raw", source.name)
    os.makedirs(base, exist_ok=True)
    entry = lock["sources"].setdefault(source.name, {})
    entry.update(
        {"version": source.version, "license": source.license, "homepage": source.homepage, "local_path": f"raw/{source.name}"}
    )
    recorded = {f["path"]: f for f in entry.get("files", [])}
    files_out = []
    for remote in source.files:
        dest = os.path.join(base, remote.path)
        rel = f"raw/{source.name}/{remote.path}"
        old = recorded.get(rel)
        if remote.large and not include_large:
            print(f"  skip (large, use --include-large): {rel} {remote.size} bytes")
            if old:
                files_out.append(old)
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        fresh = False
        if os.path.exists(dest):
            sha, md5 = _hashes(dest)
            ok = (old is not None and old.get("sha256") == sha) or (remote.md5 is not None and remote.md5 == md5)
            if not ok and old is None and remote.md5 is None:
                ok = True  # first record of a file fetched earlier by hand: trust and record it
            if not ok:
                print(f"  checksum mismatch, refetching: {rel}")
                os.remove(dest)
        if not os.path.exists(dest):
            print(f"  fetch {rel} <- {remote.url}", flush=True)
            _download(remote.url, dest, remote.size)
            sha, md5 = _hashes(dest)
            fresh = True
        else:
            print(f"  ok    {rel}")
        if remote.md5 is not None and md5 != remote.md5:
            raise RuntimeError(f"{rel}: MD5 {md5} does not match the publisher's {remote.md5}")
        record = {
            "path": rel,
            "url": remote.url,
            "size": os.path.getsize(dest),
            "sha256": sha,
            "md5": md5,
            "fetched": _dt.date.today().isoformat() if fresh or old is None else old.get("fetched"),
        }
        if remote.md5:
            record["publisher_md5"] = remote.md5
        if remote.extract_to:
            target = os.path.join(base, remote.extract_to)
            marker = os.path.join(target, ".alpbff-extracted")
            stamp = " ".join([sha, *remote.inner_archives, *(remote.inner_zip or ()), *remote.zip_members])
            current = None
            if os.path.exists(marker):
                with open(marker, encoding="utf-8") as handle:
                    current = handle.read().strip()
            if current != stamp:
                print(f"  extract {rel} -> raw/{source.name}/{remote.extract_to}", flush=True)
                if remote.zip_members:
                    os.makedirs(target, exist_ok=True)
                    _extract_zip_members(dest, target, remote.zip_members)
                else:
                    _extract(dest, target, remote.keep_top)
                for inner in remote.inner_archives:
                    print(f"  extract inner {inner}", flush=True)
                    _extract_inner(os.path.join(target, inner), target)
                if remote.inner_zip:
                    archive, to = remote.inner_zip
                    print(f"  extract inner {archive}", flush=True)
                    _extract_zip_members(os.path.join(target, archive), os.path.join(base, to), ("xyz_files/",))
                with open(marker, "w", encoding="utf-8") as handle:
                    handle.write(stamp + "\n")
            record["extracted_to"] = f"raw/{source.name}/{remote.extract_to}"
            if remote.inner_archives:
                record["inner_archives_extracted"] = list(remote.inner_archives)
            if remote.zip_members:
                record["zip_members_extracted"] = list(remote.zip_members)
        files_out.append(record)
    entry["files"] = files_out


def verify(root: str, lock: dict) -> int:
    bad = 0
    for name, entry in lock.get("sources", {}).items():
        for record in entry.get("files", []):
            path = os.path.join(root, record["path"])
            if not os.path.exists(path):
                print(f"  MISSING {record['path']}")
                bad += 1
                continue
            sha, _ = _hashes(path)
            status = "ok" if sha == record["sha256"] else "MISMATCH"
            bad += status != "ok"
            print(f"  {status:8} {name}: {record['path']}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="*", help="source names (default: all)")
    parser.add_argument("--include-large", action="store_true", help="also fetch the 4.6 GB Riniker SDF")
    parser.add_argument("--list", action="store_true", help="list sources and exit")
    parser.add_argument("--verify", action="store_true", help="re-hash recorded files and exit")
    args = parser.parse_args(argv)
    root = data_root()
    names = {s.name: s for s in SOURCES}
    if args.list:
        for source in SOURCES:
            print(f"{source.name}: {source.version} [{source.license}]")
            for remote in source.files:
                size = f"{remote.size} bytes" if remote.size else "size unknown"
                flag = " (large)" if remote.large else ""
                print(f"  {remote.path}: {remote.url} {size}{flag}")
        return 0
    lock = _load_lock(root)
    if args.verify:
        return verify(root, lock)
    unknown = [n for n in args.sources if n not in names]
    if unknown:
        parser.error(f"unknown source(s): {', '.join(unknown)}; known: {', '.join(names)}")
    selected = [names[n] for n in args.sources] if args.sources else list(SOURCES)
    os.makedirs(root, exist_ok=True)
    for source in selected:
        print(f"{source.name} -> {root}/raw/{source.name}")
        fetch_source(source, root, lock, args.include_large)
        _save_lock(root, lock)
    print(f"lock: {os.path.join(root, LOCK_NAME)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
