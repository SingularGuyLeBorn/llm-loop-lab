#!/usr/bin/env python
"""Download one byte range using N parallel sub-ranges into a single file."""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--proxy", default="")
    args = ap.parse_args()

    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
    total = args.end - args.start + 1
    step = total // args.conns + 1
    ranges = []
    for i in range(args.conns):
        s = args.start + i * step
        e = min(s + step - 1, args.end)
        if s <= args.end:
            ranges.append((i, s, e))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_dir = args.out + ".sub"
    os.makedirs(tmp_dir, exist_ok=True)

    def fetch(item):
        i, s, e = item
        path = os.path.join(tmp_dir, f"{i:03d}")
        for attempt in range(5):
            try:
                have = os.path.getsize(path) if os.path.exists(path) else 0
                if have == e - s + 1:
                    return
                headers = {"Range": f"bytes={s + have}-{e}"}
                with requests.get(args.url, headers=headers, stream=True,
                                  timeout=(20, 60), proxies=proxies) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    with open(path, "ab" if have else "wb") as f:
                        for b in r.iter_content(1 << 20):
                            if b:
                                f.write(b)
                if os.path.getsize(path) == e - s + 1:
                    return
            except Exception as ex:
                if attempt == 4:
                    raise
    with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        list(ex.map(fetch, ranges))

    with open(args.out, "wb") as out:
        for i, _, _ in ranges:
            with open(os.path.join(tmp_dir, f"{i:03d}"), "rb") as f:
                out.write(f.read())
    got = os.path.getsize(args.out)
    print(f"wrote {args.out}: {got} bytes (expected {total})")
    if got != total:
        sys.exit(1)
    for i, _, _ in ranges:
        os.remove(os.path.join(tmp_dir, f"{i:03d}"))
    os.rmdir(tmp_dir)


if __name__ == "__main__":
    main()
