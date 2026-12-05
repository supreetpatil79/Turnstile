"""Extract the WILDTRACK zip, whose 32-bit entry offsets wrap past 4 GiB (no Zip64 records), so Info-ZIP's
unzip refuses it. Offsets are unwrapped assuming entries are stored in central-directory order; every entry's
local header is checked (signature and name) before anything is read, and zipfile checks each file's CRC as it
extracts it.

    python3 -I scripts/wildtrack_unzip.py Wildtrack_dataset_full.zip check                        # headers only
    python3 -I scripts/wildtrack_unzip.py Wildtrack_dataset_full.zip extract ~/datasets/wildtrack  # with CRC checks
"""

import struct
import sys
import zipfile
from pathlib import Path

WRAP = 1 << 32
zpath, mode = Path(sys.argv[1]), sys.argv[2]
z = zipfile.ZipFile(zpath)
infos = z.infolist()
size = zpath.stat().st_size
prev, k, bad = -1, 0, 0
with zpath.open("rb") as f:
    for x in infos:
        raw = x.header_offset % WRAP
        if raw < prev:
            k += 1
        prev = raw
        off = raw + k * WRAP
        f.seek(off)
        h = f.read(30)
        sig, n_name = h[:4], struct.unpack("<H", h[26:28])[0]
        name = f.read(n_name).decode("utf-8", "replace")
        if sig != b"PK\x03\x04" or name != x.filename or off >= size:
            bad += 1
            if bad <= 5:
                print("bad header", x.filename, off, sig, name)
        x.header_offset = off
# zipfile's overlap check (3.12) bounds each entry by the next one's offset, worked out from the wrapped
# offsets when the file was opened: recompute the bounds from the unwrapped ones (the last ends at the
# central directory, whose position zipfile found from the end record)
ordered = sorted(infos, key=lambda x: x.header_offset)
for x, nxt in zip(ordered, [*ordered[1:], None], strict=True):
    x._end_offset = nxt.header_offset if nxt is not None else z.start_dir  # type: ignore[attr-defined]
print(
    f"{len(infos)} entries, offsets wrapped {k} time(s), {bad} bad headers, "
    f"{sum(x.file_size for x in infos)} bytes uncompressed"
)
tops: dict[str, int] = {}
for x in infos:
    top = "/".join(x.filename.split("/")[:2])
    tops[top] = tops.get(top, 0) + 1
for t, n in sorted(tops.items()):
    print(f"  {t}: {n}")
if bad:
    sys.exit(1)
if mode == "extract":
    dest = Path(sys.argv[3])
    for i, x in enumerate(infos):
        z.extract(x, dest)  # raises BadZipFile on a CRC mismatch; sanitises names
        if i % 500 == 0:
            print(f"  {i}/{len(infos)}", flush=True)
    print(f"extracted {len(infos)} entries to {dest}, every CRC checked")
