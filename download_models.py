"""Download pinned releases with resumable byte ranges and integrity checks."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
from threading import local
import time
import uuid

import requests
from filelock import FileLock

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "weights"
DRIVE = {
    "path": "release/BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth",
    "url": "https://drive.usercontent.google.com/download?id=1whEi2dZuNakHOSMB4OgPSRWATAZNruj2&export=download&confirm=t",
    "size": 13475749713,
    # Locally pinned after checking the complete author archive and its ZIP CRC.
    "sha256": "f36705d9065708057e12a77ddfba6f95b2b2667c3259f2a64704de2611a5c15a",
}
CHUNK = 32 * 1024 * 1024
_THREAD = local()


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    return hash_file(path) == entry["sha256"]


def _parts(entry, root):
    dst = root / entry["path"]
    return [dst.with_name(f".{dst.name}.ranges") / f"{start:014d}"
            for start in range(0, entry["size"], CHUNK)]


def _fetch(entry, part, index):
    start = index * CHUNK
    end = min(entry["size"], start + CHUNK) - 1
    expected = end - start + 1
    part.parent.mkdir(parents=True, exist_ok=True)
    if part.is_file() and part.stat().st_size == expected:
        return
    partial = part.with_suffix(".partial")
    if not hasattr(_THREAD, "http"):
        _THREAD.http = requests.Session()
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset == expected:
                partial.replace(part)
                return
            if offset > expected:
                partial.unlink()
                offset = 0
            requested_start = start + offset
            headers = {
                "Range": f"bytes={requested_start}-{end}",
                "Accept-Encoding": "identity",
                "Accept": "application/octet-stream",
            }
            url = entry["url"]
            if attempt % 2 and "api" in entry:
                url = entry["api"]
            params = {"download": "true", "range_chunk": requested_start, "retry": attempt}
            if attempt:
                params["nonce"] = uuid.uuid4().hex[:10]
            with _THREAD.http.get(url, params=params, headers=headers, stream=True, timeout=(20, 60)) as resp:
                resp.raise_for_status()
                actual = resp.headers.get("Content-Range")
                if resp.status_code != 206 or actual != f"bytes {requested_start}-{end}/{entry['size']}":
                    raise IOError(f"unexpected range {resp.status_code} {actual!r}")
                with partial.open("ab" if offset else "wb") as output:
                    for data in resp.iter_content(1024 * 1024):
                        output.write(data)
            if partial.stat().st_size != expected:
                raise IOError(f"incomplete range {start}-{end}")
            partial.replace(part)
            return
        except (OSError, requests.RequestException) as exc:
            error = exc
            time.sleep(1 + attempt)
    raise IOError(f"{entry['path']} range {start}-{end}: {error}")


def _clear_parts(parts):
    for part in parts:
        part.unlink(missing_ok=True)
        part.with_suffix(".partial").unlink(missing_ok=True)
    folder = parts[0].parent
    if not any(folder.iterdir()):
        folder.rmdir()


def _assemble(entry, root, parts):
    dst = root / entry["path"]
    temporary = dst.with_suffix(dst.suffix + ".joining")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as f:
                shutil.copyfileobj(f, output, 1024 * 1024)
    if not _matches(temporary, entry):
        temporary.unlink()
        # The whole-file digest cannot identify the bad range. Discard this model's staging.
        _clear_parts(parts)
        raise IOError(f"SHA-256 mismatch: {dst}. Rerun to download fresh ranges for this file.")
    temporary.replace(dst)
    _clear_parts(parts)
    return dst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--set", choices=("all", "hub", "release", "7b"), default="all")
    parser.add_argument("--contains", help="Limit operation to paths containing this text")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8-sig"))
    entries = [e for e in manifest if args.set in ("all", "hub") and not e["path"].startswith("release/")
               or args.set in ("all", "release") and e["path"].startswith("release/")]
    if args.set in ("all", "7b"):
        entries.append(DRIVE)
    if args.contains:
        entries = [e for e in entries if args.contains.casefold() in e["path"].casefold()]
        if not entries:
            parser.error("No model path matches --contains")
    if args.workers < 1:
        parser.error("--workers must be positive")
    pending = []
    for entry in entries:
        path = args.output / entry["path"]
        if _matches(path, entry):
            print("verified", entry["path"], flush=True)
        else:
            pending.append(entry)
    if args.verify_only:
        if pending:
            parser.exit(1, "Missing or failed validation:\n" + "\n".join(e["path"] for e in pending) + "\n")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    license_file = Path(__file__).with_name("network") / "LICENSE-DINOv3.md"
    if not (args.output / license_file.name).exists():
        shutil.copyfile(license_file, args.output / license_file.name)
    errors = []
    with ExitStack() as locks, ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = {}
        counts = defaultdict(int)
        for entry in sorted(pending, key=lambda entry: entry["path"].casefold()):
            target = (args.output / entry["path"]).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            # All workers for a target share staging. Lock in a consistent order across commands.
            locks.enter_context(FileLock(str(target.with_name(f".{target.name}.download.lock"))))
            if _matches(target, entry):
                print("verified", entry["path"], flush=True)
                continue
            parts = _parts(entry, args.output)
            print(f"{entry['path']} [{len(parts)} ranges]", flush=True)
            for i, part in enumerate(parts):
                work[pool.submit(_fetch, entry, part, i)] = entry, parts
        for future in as_completed(work):
            entry, parts = work[future]
            name = entry["path"]
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
                print(errors[-1], flush=True)
                continue
            counts[name] += 1
            if counts[name] == len(parts):
                try:
                    _assemble(entry, args.output, parts)
                except OSError as error:
                    errors.append(str(error))
                    print(errors[-1], flush=True)
                else:
                    print("verified", name, flush=True)
            elif counts[name] % 20 == 0:
                print(f"{name} {counts[name]}/{len(parts)}", flush=True)
    if errors:
        parser.exit(1, f"{len(errors)} download errors. Rerun the same command to resume.\n")


if __name__ == "__main__":
    main()
