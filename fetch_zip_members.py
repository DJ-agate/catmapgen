#!/usr/bin/env python3
"""Extract selected members from a remote ZIP using HTTP range requests (no full download).

    python3 fetch_zip_members.py URL OUTDIR PATTERN [PATTERN...]

Reads only the ZIP central directory plus the requested entries, so pulling two files out of
the 10.5 GB TopCoW archive costs ~their compressed size instead of the whole archive.
Standard library only (Python >= 3.6).
"""
import fnmatch
import os
import struct
import sys
import urllib.request
import zlib


def fetch(url, start, end):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise SystemExit("server ignored the Range header (status %s); cannot do partial fetch" % r.status)
        return r.read()


def total_size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def central_directory(url, size):
    tail = fetch(url, max(0, size - 65558), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise SystemExit("end of central directory not found")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:          # ZIP64
        j = tail.rfind(b"PK\x06\x07")
        (eocd64_off,) = struct.unpack("<Q", tail[j + 8:j + 16])
        rec = fetch(url, eocd64_off, eocd64_off + 55)
        cd_size, cd_off = struct.unpack("<QQ", rec[40:56])
    return fetch(url, cd_off, cd_off + cd_size - 1)


def entries(cd):
    p = 0
    while cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        nlen, xlen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        (off,) = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0                                                    # ZIP64 extra field
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals, k = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    (usize,) = struct.unpack("<Q", vals[k:k + 8]); k += 8
                if csize == 0xFFFFFFFF:
                    (csize,) = struct.unpack("<Q", vals[k:k + 8]); k += 8
                if off == 0xFFFFFFFF:
                    (off,) = struct.unpack("<Q", vals[k:k + 8]); k += 8
            q += 4 + hlen
        yield dict(name=name, method=method, crc=crc, csize=csize, usize=usize, off=off)
        p += 46 + nlen + xlen + clen


def extract(url, e, outdir):
    hdr = fetch(url, e["off"], e["off"] + 29)
    nlen, xlen = struct.unpack("<HH", hdr[26:30])
    start = e["off"] + 30 + nlen + xlen
    data = fetch(url, start, start + e["csize"] - 1)
    if e["method"] == 8:
        data = zlib.decompress(data, -15)
    elif e["method"] != 0:
        raise SystemExit("unsupported compression method %d for %s" % (e["method"], e["name"]))
    if zlib.crc32(data) & 0xFFFFFFFF != e["crc"]:
        raise SystemExit("CRC mismatch for %s" % e["name"])
    out = os.path.join(outdir, os.path.basename(e["name"]))
    with open(out, "wb") as f:
        f.write(data)
    return out, len(data)


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    url, outdir, pats = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    size = total_size(url)
    print("archive: %.1f GB" % (size / 1e9))
    found = [e for e in entries(central_directory(url, size)) if any(fnmatch.fnmatch(e["name"], p) for p in pats)]
    if not found:
        raise SystemExit("no entries match %s" % pats)
    for e in found:
        out, n = extract(url, e, outdir)
        print("extracted %s (%.1f MB, CRC ok)" % (out, n / 1e6))


if __name__ == "__main__":
    main()
