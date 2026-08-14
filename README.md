# latentpedia-shard-proto

The prototype from [Latentpedia Discussion #2](https://github.com/orgs/Latentpedia/discussions/2):
**Leiden-sharded wikidata, one Arrow Flight actor per shard, distributed personalized PageRank
via boundary-mass exchange — validated digit-for-digit against the monolithic engine.**

## The verdict

Distributed == monolithic to **7.7×10⁻¹⁴** (anchor set A1) and **3.7×10⁻¹⁴** (A2).
Top-25 ordering identical. Eight actors, 165M cut edges between them, 70 exchange rounds,
same answer as single-process `GDS_PPR` to floating-point noise.

| claim | measurement |
|---|---|
| Leiden minimizes cut edges | **22.2% cut fraction** (744.9M simple undirected edges; random 8-way sharding would cut 87.5% — ~4× better). Honest note: wikidata has a 20M-node giant community + 294k singletons |
| only boundary mass crosses the wire | **1.45 GB/round** vs an 11.1 GB total CSR |
| exactness | max abs delta **7.7e-14 / 3.7e-14**, top-25 order identical, tol 1e-9 both sides |
| viewpoint concentration | 3 anchors in shard 2 → **56.6%** of PPR mass stays in shard 2 (uniform = 12.5%) |

Wall time, honestly: 51 min distributed vs 234 s monolithic — Python + localhost gRPC, zero
optimization. This is an **exactness and communication-profile demo**, not a performance demo.
The datum that matters for the distributed design is the traffic shape.

The graph: `wikidata.lbdb` from
[ladybugdb/wikidata-20260401](https://huggingface.co/datasets/ladybugdb/wikidata-20260401)
— 91.6M nodes, 766.5M directed edges. All graph compute uses
[LadybugDB](https://github.com/LadybugDB/ladybug)'s merged GDS surface
(`PROJECT_GRAPH` eager arrow-CSR materialization, `GDS_LEIDEN`, `GDS_PPR`).

## Architecture

```
lane_a/    shard fabricator: GDS_LEIDEN → community→shard bin-packing → per-shard
           arrow artifacts (local CSR, global-id map + GLOBAL degrees, bridge edges)
actors/    shard_server.py — one pyarrow.flight server per shard (ppr_init/iterate/result,
           chunked DoGet of the CSR); coordinator.py — drives rounds, routes aggregated
           boundary mass, converges on global L2 < 1e-9
bench/     ground_truth.py (monolithic GDS_PPR at tol 1e-9), compare.py (verdicts),
           metrics.py, plus the captured ground truths and verdict JSONs (the receipts)
fixtures/  small graphs in the exact production formats — the two-cliques graph from the
           GDS_PPR test suite, and a seeded 10k random graph
tests/     11 end-to-end tests (real Flight servers, spawned and reaped)
CONTRACT.md  the frozen interface all three lanes were built against
```

Key property: **the actors never reimplement the algorithm.** Per-shard compute is ordinary
local sparse math; the distributed layer is one generic exchange (boundary mass, aggregated by
destination). The same exchange pattern covers the whole linear-algebra algorithm class —
algorithms don't need porting, the exchange does, once.

## Analysis notes

[`NOTES.md`](NOTES.md) — coloring vs community detection (placement vs scheduling), why
algorithms don't need per-language distributed rewrites (exchange patterns per algorithm
class do), and the measured consequences of the message-passing + shared-memory hybrid.

## Four things that only broke at scale

All fixtures were green the whole time; each of these appeared only on real shards:

1. **Single-record-batch Arrow layouts don't stream.** One batch = one gRPC frame; a 2 GB
   shard CSR overflows HTTP/2 flow-control. Chunk your `DoGet`.
2. **pyarrow Flight servers serve during `super().__init__`.** Bind after state load, or fast
   clients race your constructor. Invisible at ms loads, guaranteed at 30 s loads.
3. **Ship boundary mass aggregated by destination, not per bridge edge.** 73M rows/round into
   the largest shard blew call deadlines; summing per destination is semantics-free compression.
4. **Ground truth at default tolerance convicts correct implementations.** The engine's 1e-8
   stops ~9×10⁻⁸ short of the fixed point, flipping 6th-decimal digits at this scale. Validate
   both sides at 1e-9.

## Run it

```sh
python3 -m venv .venv && .venv/bin/pip install pyarrow numpy scipy
.venv/bin/python fixtures/build_fixtures.py            # ~40s
.venv/bin/python -m pytest tests/ -v                   # 11 tests, ~4s
.venv/bin/python actors/coordinator.py --root fixtures/two_cliques --top-k 8
# full wikidata run (needs the dataset + a LadybugDB build; see lane_a/run_all.sh):
.venv/bin/python actors/coordinator.py --root data --sources 0 --top-k 25
```

`data/` (27 GB of shard artifacts) is not in the repo; `lane_a/run_all.sh` rebuilds it from
the HuggingFace dataset (Leiden ~50 min, extraction ~6 min on an M1 Max / 64 GB).

## Provenance

Built in a day with Claude (three parallel agents against `CONTRACT.md`, plus orchestration),
in response to a design conversation. The interface was frozen before the agents ran; the
validator's ground truth was captured before the distributed system produced its first number;
the A2 anchors were chosen by a rule registered before the shard data existed.
