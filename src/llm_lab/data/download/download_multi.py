#!/usr/bin/env python
"""Multi-part resumable downloader for large HuggingFace files.

Splits the remote file into fixed-size parts, downloads them concurrently with
HTTP Range requests, then concatenates and optionally verifies SHA256.
"""
import argparse
import hashlib
import os
import random
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

PRINT_LOCK = threading.Lock()


def log(msg):
    with PRINT_LOCK:
        print(msg, flush=True)


def get_size(url, proxies):
    r = requests.head(url, allow_redirects=True, timeout=60, proxies=proxies)
    r.raise_for_status()
    n = r.headers.get("Content-Length")
    if not n:
        raise RuntimeError("server did not return Content-Length")
    return int(n)


def part_path(parts_dir, idx):
    return os.path.join(parts_dir, f"part_{idx:05d}")


def download_part(url, idx, start, end, parts_dir, proxies, retries, stats, lock):
    path = part_path(parts_dir, idx)
    want = end - start + 1
    if os.path.exists(path) and os.path.getsize(path) == want:
        with lock:
            stats["done_bytes"] += want
            stats["done_parts"] += 1
        return
    tmp = path + ".tmp"
    attempt = 0
    while True:
        attempt += 1
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if have > want:
                os.remove(tmp)
                have = 0
            if have == want:
                os.replace(tmp, path)
                with lock:
                    stats["done_bytes"] += want
                    stats["done_parts"] += 1
                return
            headers = {"Range": f"bytes={start + have}-{end}"}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 60),
                              proxies=proxies) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code} (expected 206)")
                mode = "ab" if have else "wb"
                attempt_start = time.time()
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if not chunk:
                            continue
                        if time.time() - attempt_start > 300:
                            raise RuntimeError("part attempt exceeded 300s")
                        f.write(chunk)
                        with lock:
                            stats["done_bytes"] += len(chunk)
            if os.path.getsize(tmp) == want:
                os.replace(tmp, path)
                with lock:
                    stats["done_parts"] += 1
                return
            raise RuntimeError(f"short part: {os.path.getsize(tmp)}/{want}")
        except Exception as e:
            if attempt >= retries:
                raise RuntimeError(f"part {idx} failed after {attempt} tries: {e}")
            time.sleep(min(2 * attempt, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conns", type=int, default=64)
    ap.add_argument("--part-mb", type=int, default=32)
    ap.add_argument("--proxy", default="http://127.0.0.1:7890")
    ap.add_argument("--sha256", default=None)
    ap.add_argument("--size", type=int, default=0,
                    help="file size in bytes (skip HEAD when the server omits Content-Length)")
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--shuffle", action="store_true",
                    help="randomise part start order to avoid slow tail parts")
    args = ap.parse_args()

    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    parts_dir = args.out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)

    # Guard against mixing part sizes (leftover .tmp files from an older run
    # would be resumed at the wrong byte offset).
    manifest = os.path.join(parts_dir, ".partsize")
    want_tag = str(args.part_mb * 1024 * 1024)
    if os.path.exists(manifest):
        old_tag = open(manifest).read().strip()
        if old_tag != want_tag:
            log(f"part size changed {old_tag} -> {want_tag}, clearing parts dir")
            shutil.rmtree(parts_dir, ignore_errors=True)
            os.makedirs(parts_dir, exist_ok=True)
    with open(manifest, "w") as f:
        f.write(want_tag)

    size = args.size or get_size(args.url, proxies)
    part_size = args.part_mb * 1024 * 1024
    ranges = []
    for i, start in enumerate(range(0, size, part_size)):
        ranges.append((i, start, min(start + part_size - 1, size - 1)))

    if args.shuffle:
        random.Random(size).shuffle(ranges)
    stats = {"done_bytes": 0, "done_parts": 0}
    lock = threading.Lock()
    t0 = time.time()
    log(f"file size: {size/1e9:.2f} GB, parts: {len(ranges)}, conns: {args.conns}, "
        f"shuffle={args.shuffle}")

    stop = threading.Event()

    def reporter():
        last_b = 0
        last_t = time.time()
        while not stop.wait(5):
            with lock:
                b = stats["done_bytes"]
                p = stats["done_parts"]
            now = time.time()
            speed = (b - last_b) / (now - last_t) / 1e6
            last_b, last_t = b, now
            log(f"  {b/1e9:5.2f}/{size/1e9:.2f} GB ({100*b/size:5.1f}%) "
                f"{speed:5.2f} MB/s  parts {p}/{len(ranges)}")

    th = threading.Thread(target=reporter, daemon=True)
    th.start()

    try:
        with ThreadPoolExecutor(max_workers=args.conns) as ex:
            futs = [ex.submit(download_part, args.url, i, s, e, parts_dir,
                              proxies, args.retries, stats, lock)
                    for i, s, e in ranges]
            for f in futs:
                f.result()
    finally:
        stop.set()

    log(f"all parts done in {time.time()-t0:.0f}s, assembling...")
    tmp_out = args.out + ".assembling"
    with open(tmp_out, "wb") as out:
        for i, _, _ in ranges:
            with open(part_path(parts_dir, i), "rb") as f:
                shutil.copyfileobj(f, out, 8 << 20)
    os.replace(tmp_out, args.out)
    shutil.rmtree(parts_dir, ignore_errors=True)

    if args.sha256:
        log("verifying sha256...")
        h = hashlib.sha256()
        with open(args.out, "rb") as f:
            for chunk in iter(lambda: f.read(16 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got.lower() != args.sha256.lower():
            log(f"SHA256 MISMATCH: {got} != {args.sha256}")
            sys.exit(2)
        log("sha256 OK")

    log(f"done: {args.out} ({os.path.getsize(args.out)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
