# downloads one big file in parallel pieces using HTTP range requests
# args: url, output file, number of threads
import os, sys, urllib.request, concurrent.futures as cf
url, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
part = 32 * 1024 * 1024
os.makedirs(out + ".parts", exist_ok=True)
def get(i):
    a, b = i * part, min(size, (i + 1) * part) - 1
    p = "%s.parts/%05d" % (out, i)
    # part already complete from an earlier run, so a rerun just resumes
    if os.path.exists(p) and os.path.getsize(p) == b - a + 1:
        return
    for attempt in range(20):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (a, b)}), timeout=60)
            data = r.read()
            if len(data) == b - a + 1:
                open(p + ".tmp", "wb").write(data); os.rename(p + ".tmp", p); return
        except Exception:
            pass
    raise RuntimeError("part %d failed" % i)
k = (size + part - 1) // part
with cf.ThreadPoolExecutor(n) as ex:
    list(ex.map(get, range(k)))
# stitch the parts together in order
with open(out, "wb") as f:
    for i in range(k):
        f.write(open("%s.parts/%05d" % (out, i), "rb").read())
assert os.path.getsize(out) == size
print("done", size)
