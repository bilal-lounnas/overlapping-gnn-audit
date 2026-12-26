"""Fetch the raw datasets into data/raw and record size and SHA-256. Existing files are not overwritten."""
import hashlib, json, pathlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
RAW = pathlib.Path(__file__).resolve().parent / "raw"
GH = "https://raw.githubusercontent.com/shchur/overlapping-community-detection/master/data/"
SN = "https://snap.stanford.edu/data/bigdata/communities/"
FILES = {f"nocd/mag_{x}.npz": GH + f"mag_{x}.npz" for x in ("cs", "eng", "chem", "med")}
FILES |= {f"nocd/fb_{x}.npz": GH + f"facebook_ego/fb_{x}.npz" for x in (348, 414, 686, 698, 1684, 1912)}
FILES |= {f"snap/{x}": SN + x for x in ("com-dblp.ungraph.txt.gz", "com-dblp.top5000.cmty.txt.gz",
                                       "com-amazon.ungraph.txt.gz", "com-amazon.top5000.cmty.txt.gz")}
def get(a):
    rel, url = a; f = RAW / rel; f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        t = f.with_suffix(f.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(t, "wb") as o:
            while (c := r.read(1 << 20)): o.write(c)
        t.rename(f)
    return rel, dict(url=url, bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex: man = dict(ex.map(get, FILES.items()))
    (RAW / "manifest.json").write_text(json.dumps(man, indent=1)); print(len(man), "files", round(sum(x["bytes"] for x in man.values()) / 1e6, 1), "MB")
