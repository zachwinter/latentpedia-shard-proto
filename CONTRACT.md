# latentpedia-shard-proto — the contract

The prototype from [Latentpedia Discussion #2](https://github.com/orgs/Latentpedia/discussions/2):
Leiden-sharded wikidata, one Flight actor per shard holding its arrow CSR, distributed
personalized PageRank via boundary-mass exchange, validated digit-for-digit against the
monolithic `GDS_PPR` ground truth.

**This file is the interface. All three lanes build against it. Do not renegotiate it in code —
if something here is wrong, say so in your report instead of silently deviating.**

## Environment

- Workspace: `~/Dev/latentpedia-shard-proto/`. Python: `.venv/bin/python` (pyarrow 21 + flight,
  numpy, scipy — already installed).
- Ladybug shell: `~/Dev/ladybug/build/relwithdebinfo/tools/shell/lbug` (current main: has
  GDS_LEIDEN, GDS_PPR, read-only PROJECT_GRAPH).
- Wikidata DB: `~/Dev/wikidata-scale-test/wikidata.lbdb` — open READ-ONLY (`-r`); 91.6M nodes
  (`wikidata_node`), 766.5M directed edges (`wikidata_rel`). Node identity = rowid (0-based).
- Machine: M1 Max, 64GB, 10 cores. Mind peak memory in Lane A; chunk where needed.

## Graph semantics (must match GDS exactly)

The GDS functions operate on the **simple undirected projection**: symmetrize (A + A.T),
coalesce parallel edges and reciprocal pairs, self-loops become a single entry. All lanes use
this projection. Isolated nodes exist and stay in the vector (degree 0).

## PPR definition (must match GDS_PPR / NetworKit forSources)

- damping d = 0.85; teleport vector e_S = uniform over source set S (|S| entries of 1/|S|).
- Iteration: `x_{k+1} = d * (A D^{-1}) x_k + (1-d) * e_S`, where D is the GLOBAL degree
  (zero-degree columns contribute nothing — mass leaks; NO sink redistribution).
- Convergence: iterate until L2 norm of (x_{k+1} - x_k) < 1e-9 (tighter than GDS's 1e-8 so
  norm-choice differences can't matter). x_0 = e_S.
- Validation bar: top-25 node ordering identical to monolithic GDS_PPR, values match to 6
  decimal places (the precision GDS test expectations use).

## Sharding (Lane A produces, everyone consumes)

K = 8 shards. Shard = a group of Leiden communities, bin-packed by community size
(largest-first onto lightest shard). One Leiden run only — save assignments, everything
downstream reads the saved file (Leiden randomizes; never rerun it mid-pipeline).

### Lane A output files (all under `data/`)

- `assignments.parquet` — columns: `node_id` int64 (global rowid), `cluster_id` int64 (Leiden
  community), `shard_id` int64 (0..7). One row per node, ALL 91.6M nodes.
- `shard_meta.json` — per shard: node count, intra-edge count, bridge-out edge count; plus
  global: total undirected simple edges, cut-edge count, cut fraction, Leiden community count,
  Leiden/materialization/extraction wall times.
- Per shard `data/shard_{i}/` (i = 0..7):
  - `nodes.arrow` (arrow IPC file) — columns: `global_id` uint64 (sorted ascending; local index
    = position in this array), `degree` uint64 (**GLOBAL** degree in the simple undirected
    graph: intra-shard + bridge edges — correctness-critical for D^{-1}).
  - `local_csr.arrow` — columns: `indptr` uint64 (len = local_n + 1) and `indices` uint64
    (LOCAL indices, per-row sorted) as two list-typed columns in one record, or two separate
    record batches — document which in shard_meta.json. Intra-shard undirected simple adjacency.
  - `bridge_out.arrow` — columns: `src_local` uint64, `dst_shard` int64, `dst_local` uint64.
    Every undirected bridge edge appears in BOTH endpoint shards' bridge_out (as an out-edge
    from each side) — the exchange is symmetric.

## Actors (Lane B)

- `actors/shard_server.py` — pyarrow.flight server, one process per shard:
  `--shard-dir data/shard_{i} --port 815{i}`. Loads nodes/local_csr/bridge_out at startup.
  Actions:
  - `ppr_init` (body: JSON `{"sources": [global_ids], "damping": 0.85}`) — sets up local state;
    sources not in this shard are fine (their teleport entries live elsewhere).
  - `ppr_iterate` (body: arrow record batch of incoming boundary mass: `dst_local` uint64,
    `mass` float64) — performs one local iteration using incoming mass + local matvec, returns
    (a) outgoing boundary contributions grouped by dst_shard (arrow), (b) local residual (L2^2
    contribution) as metadata.
  - `ppr_result` — returns `global_id` uint64, `score` float64 for local nodes.
  - `get_csr` (DoGet) — streams the shard's CSR record batches (proves the zero-copy ship
    claim; used by the bench to measure shard transfer).
- `actors/coordinator.py` — connects to all 8, drives init → iterate rounds (routing each
  shard's outgoing boundary batches to their dst shards) → convergence check (sum of residuals
  < tol) → gather results, merge, output top-K. Also records: iterations, wall time, boundary
  bytes exchanged per round (sum of arrow batch sizes).
- Develop against `fixtures/` FIRST (Lane B builds these): (1) the 8-node two-cliques+bridge
  graph from the GDS_PPR test (2 shards); (2) a seeded random graph ~10k nodes/~100k edges,
  4 shards via scipy-computed partition (any partition works for correctness — Leiden not
  needed for fixtures). Fixture ground truth via scipy monolithic PPR (same formula above).

## Validation & bench (Lane C)

- `bench/ground_truth.py` — drives the lbug shell on wikidata (read-only): monolithic
  `GDS_PPR('G', ANCHORS)` for the agreed anchor sets, captures full top-50 (SKIP/LIMIT to
  bypass the shell's 20-row display truncation). Also captures monolithic wall time.
- Anchor sets (global rowids): A1 = [0] (the top-PageRank entity, "global-ish viewpoint");
  A2 = pick 3 nodes from ONE shard once Lane A's assignments exist (the "viewpoint
  concentration" demo — report per-shard mass fraction). Until then, use fixture anchors.
- `bench/compare.py` — distributed result vs ground truth: top-25 order identity, max abs
  value delta, 6dp match assertion.
- `bench/metrics.py` + `bench/writeup.md` — the numbers table: cut fraction, bytes/round vs
  766M-edge total, iterations, distributed vs monolithic wall time, accuracy. Writeup skeleton
  mirrors the Discussion #2 claims one-by-one with a measurement each.

## Ports / process hygiene

Flight servers on 8150..8157, localhost only. Kill your own spawned processes when tests end.
Never write to the wikidata DB; never run Leiden twice; all heavy intermediates under `data/`
(gitignored if a repo is initialized).
