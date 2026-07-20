#!/usr/bin/env python3
"""List or extract one prefix from a remote ZIP using HTTP range requests."""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path


class RemoteRangeFile(io.RawIOBase):
    def __init__(self, url: str, proxy: str | None = None):
        self.url = url
        handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
        self.opener = urllib.request.build_opener(*handlers)
        request = urllib.request.Request(url, method="HEAD")
        with self.opener.open(request) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            end = min(self.position + size - 1, self.size - 1)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with self.opener.open(request) as response:
            data = response.read()
        self.position += len(data)
        return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--proxy")
    parser.add_argument("--members", nargs="*", help="Exact member names to extract instead of a whole prefix")
    args = parser.parse_args()

    remote = RemoteRangeFile(args.url, args.proxy)
    with zipfile.ZipFile(remote) as archive:
        exact_members = set(args.members or [])
        members = [
            info
            for info in archive.infolist()
            if info.filename in exact_members or (not exact_members and info.filename.startswith(args.prefix))
        ]
        compressed = sum(info.compress_size for info in members)
        uncompressed = sum(info.file_size for info in members)
        print(f"members={len(members)} compressed={compressed} uncompressed={uncompressed}", flush=True)
        if args.output is None:
            for info in members:
                print(f"{info.compress_size}\t{info.file_size}\t{info.filename}")
            return
        args.output.mkdir(parents=True, exist_ok=True)
        for index, info in enumerate(members, start=1):
            print(f"[{index}/{len(members)}] {info.filename}", flush=True)
            archive.extract(info, args.output)


if __name__ == "__main__":
    main()
