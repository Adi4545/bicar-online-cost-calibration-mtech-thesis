"""Encode all unique prompts of SPROUT-o3mini + RouterBench-0shot with all-MiniLM-L6-v2 (fastembed/ONNX, CPU,
max_length=128 tokens) in parallel shards; caches to cache/emb_minilm_{shard}.npy. Usage: emb_encode.py SHARD NSHARDS"""
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from fp_common import *
from fastembed import TextEmbedding
sh, ns = int(sys.argv[1]), int(sys.argv[2])
texts = sorted({str(p) for n in ["SPROUT-o3mini", "RouterBench-0shot"] for p in dataset(n).prompts}, key=lambda s: (len(s), s))
mine = texts[sh::ns]
e = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", max_length=128, threads=2)
t = time.time()
X = np.array(list(e.embed(mine, batch_size=64)), dtype=np.float32)
np.save(CACHE / f"emb_minilm_{sh}.npy", X)
(CACHE / f"emb_minilm_{sh}.txt").write_text("\n".join(f"{hashlib.md5(s.encode()).hexdigest()}" for s in mine))
print(sh, len(mine), time.time() - t)
