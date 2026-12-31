"""Build byte corpora (public stand-ins for the paper's private 'audited' mixture).
train.bin   : exactly 1 GiB of FineWeb-Edu documents (sample-10BT shard 000), docs joined by blank lines
val.bin     : next 16 MiB of FineWeb-Edu docs (disjoint)
primary.bin : next 32 MiB of FineWeb-Edu docs (disjoint)  -> "Primary Holdout" stand-in
long.bin    : PG19 test-split books concatenated (~18 MB)   -> "Long32K Holdout" stand-in (coherent long docs)
"""
import os, sys, urllib.request
import pyarrow.parquet as pq

out = sys.argv[1] if len(sys.argv) > 1 else "/vol/data"
os.makedirs(out, exist_ok=True)
FW = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"
PG = "https://huggingface.co/datasets/emozilla/pg19/resolve/main/data/test-00000-of-00001-29a571947c0b5ccc.parquet"
fw, pg = f"{out}/fw000.parquet", f"{out}/pg19_test.parquet"
for url, f in ((FW, fw), (PG, pg)):
    if not os.path.exists(f):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, f + ".tmp"); os.replace(f + ".tmp", f)

GiB = 1 << 30
targets = [("train.bin", GiB), ("val.bin", 16 << 20), ("primary.bin", 32 << 20)]
pf = pq.ParquetFile(fw)
ti, buf, fh = 0, 0, open(f"{out}/{targets[0][0]}", "wb")
sep = b"\n\n"
done = False
for rg in range(pf.num_row_groups):
    for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
        b = t.encode("utf-8") + sep
        name, size = targets[ti]
        take = b[: size - buf]
        fh.write(take); buf += len(take)
        if buf >= size:
            fh.close(); print("wrote", name, buf, flush=True)
            ti += 1; buf = 0
            if ti == len(targets):
                done = True; break
            fh = open(f"{out}/{targets[ti][0]}", "wb")  # remainder of the doc boundary-straddling doc is dropped
    if done:
        break

books = pq.read_table(pg, columns=["text"]).column("text").to_pylist()
with open(f"{out}/long.bin", "wb") as f:
    n = 0
    for t in books:
        b = t.encode("utf-8") + sep
        f.write(b); n += len(b)
        if n >= 18_000_000:
            break
print("wrote long.bin", n, "from", len(books), "books", flush=True)
os.remove(fw)
