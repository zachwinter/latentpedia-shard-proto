# Leiden-sharded distributed personalized PageRank over Wikidata

*Prototype writeup for [Latentpedia Discussion #2](https://github.com/orgs/Latentpedia/discussions/2).*

> **Status: skeleton.** Prose framing is final; every `[[NUMBER: …]]` marker is a slot
> waiting on a measurement. Slots are filled by `bench/metrics.py`, which reads Lane A's
> `data/shard_meta.json`, Lane B's coordinator stats, and Lane C's ground-truth and
> comparison JSON. Do not hand-edit a number in here that `metrics.py` can produce —
> regenerate `bench/metrics.md` and copy it in, so the table and the prose can never drift.

---

## What this is

Discussion #2 proposes a shape for Latentpedia: partition the graph once with Leiden, hand
each partition to a long-lived actor that holds its slice as an Arrow CSR, and compute
graph algorithms by exchanging only the mass that crosses partition boundaries. The claim
bundle is attractive because each piece is individually plausible; the point of this
prototype is to find out whether the pieces survive contact with a real graph at real
scale, and whether the answer that comes out the other end is the *same answer*.

The test graph is Wikidata as loaded into LadybugDB: **91.6M nodes**, **766.5M directed
edges**, node identity = rowid. The algorithm is personalized PageRank, because it is the
trust/viewpoint primitive the Latentpedia design leans on — scores relative to a set of
anchors rather than a global ranking — and because Ladybug ships `GDS_PPR`, giving us a
monolithic implementation to check against that nobody in this prototype wrote.

The build ran as three lanes against a frozen interface (`CONTRACT.md`):

| lane | responsibility | outputs |
| --- | --- | --- |
| A | Leiden, bin-packing into K=8 shards, materializing per-shard Arrow CSR | `data/assignments.parquet`, `data/shard_meta.json`, `data/shard_{i}/` |
| B | one pyarrow Flight actor per shard, coordinator driving boundary-mass rounds | `actors/shard_server.py`, `actors/coordinator.py` |
| C | monolithic ground truth, comparison, metrics, this document | `bench/` |

Lane C never wrote to the database: every ground-truth run opens it with `-r`.

---

## Method

**Graph semantics.** All lanes operate on the simple undirected projection — symmetrize
`A + Aᵀ`, coalesce parallel and reciprocal edges, a self-loop is a single entry. Isolated
nodes stay in the vector at degree 0.

The self-loop rule is the one place the lanes could have disagreed silently: the CONTRACT
keeps a self-loop as a single entry, and a reference implementation that instead drops them
would compute a different degree and therefore a different `D⁻¹`. Checked directly against
the database — `MATCH (a)-[r:wikidata_rel]->(b) WHERE id(a) = id(b)` returns **0** in 4.6 s —
so on this graph the question is moot and no lane's choice can matter. Worth re-checking
before pointing this pipeline at a different corpus.

**PPR.** Damping `d = 0.85`; teleport `e_S` uniform over the anchor set;
`x_{k+1} = d · (A D⁻¹) x_k + (1−d) · e_S` with `D` the **global** degree, so zero-degree
columns contribute nothing and mass leaks (no sink redistribution); `x_0 = e_S`; iterate
until `‖x_{k+1} − x_k‖₂ < 1e-9`.

**Anchor sets.**

- **A1 = [0]** — the top-PageRank entity in the graph, a deliberately "global-ish"
  viewpoint whose mass has every reason to spread across all eight shards. This is the
  hard case for a boundary-exchange scheme.
- **A2 = three nodes drawn from a single shard** — the viewpoint-concentration case, where
  the design should look its best. Chosen after Lane A's assignments existed, so it could
  not be reverse-engineered from the answer.
  `[[NUMBER: A2 anchor ids and their shard]]`

### A note on tolerance, which turned out to matter

Before comparing anything, Lane C re-derived the CONTRACT's PPR formula in scipy and ran it
against the 8-node two-cliques fixture from Ladybug's own `gds_ppr.test`, whose expected
values are checked into the Ladybug repo. Our values missed the checked-in expectations at
the 6th decimal on two nodes (0.171522 vs 0.171523).

The formula was not wrong. `GDS_PPR`'s default tolerance is 1e-8, and at that tolerance the
GDS iteration is still **~9.1e-8 away from its own fixed point** — the checked-in
expectations are expectations about a truncated iteration, and node 1 lands close enough to
a rounding boundary that the truncation flips the printed digit. Re-running the same call
with `tolerance := 1e-12` and recovering the discarded digits (the shell prints 6dp in every
output mode, so the query returns `cast(rank * 1e15 AS INT64)` alongside) gives values that
agree with the scipy reference to **9.9e-10** — i.e. both sides sitting at the same fixed
point, each within its own convergence radius.

The consequence for this prototype: **a 6-decimal-place accuracy bar is only meaningful when
both sides converged.** A correct distributed implementation compared against a
default-tolerance monolithic run would show spurious 6dp failures at roughly the rate that
values land near rounding boundaries.

This is not hypothetical at Wikidata scale. Running A1 twice — once at the GDS default, once
at `tolerance := 1e-9` — and comparing the two monolithic runs against *each other*:

| | |
| --- | --- |
| top-25 ordering | identical |
| max abs delta across the top 25 | **2.5e-7** |
| nodes failing the 6dp bar | **1 of 25** — rowid 32623974 at position 8, 0.000874544 vs 0.000874474 (0.000875 vs 0.000874 at 6dp) |
| wall time, default tolerance vs 1e-9 | 178.1 s vs 234.3 s |

So the CONTRACT's ground-truth recipe as literally written — `GDS_PPR('G', ANCHORS)` at the
default tolerance — would have failed a *correct* distributed implementation on A1, on one
node out of twenty-five, for reasons having nothing to do with sharding. Ground truth is
therefore captured at matched tolerance (`bench/ground_truth_A1_tol1e-9.json` is the file the
verdict is taken against), `bench/compare.py` warns when handed a default-tolerance ground
truth, and the comparison above is kept in `bench/tolerance_effect_A1.json` as the evidence.
Cost of the fix: 56 seconds of extra monolithic compute.

---

## The claims, one at a time

### (i) "Leiden minimizes cut edges by construction"

Leiden optimizes modularity, which rewards keeping edges inside communities. Grouping those
communities into K=8 shards (largest-first bin-packing onto the lightest shard) is expected
to inherit that property, so that the great majority of edges have both endpoints in the same
shard. That is the load-bearing assumption for the whole design: if the cut fraction were
large, every iteration would ship a large fraction of the graph and the actor model would be
a distributed way to be slower.

The claim as stated is a bit stronger than what modularity actually guarantees — Leiden
minimizes cut *weighted by the modularity objective*, not cut count directly, and the
bin-packing step is cut-blind: it balances shard sizes and takes whatever cut falls out.
So this is a measurement, not a theorem.

| quantity | value |
| --- | --- |
| Leiden communities | `[[NUMBER: community count]]` |
| total undirected simple edges | `[[NUMBER: total edges]]` |
| cut edges (endpoints in different shards) | `[[NUMBER: cut edges]]` |
| **cut fraction** | `[[NUMBER: cut fraction %]]` |
| shard node counts (min / median / max) | `[[NUMBER: balance]]` |
| Leiden wall time | `[[NUMBER: leiden s]]` |

`[[PROSE: one paragraph — is the cut fraction small enough that the design holds? Name the
number the design would have needed to fail.]]`

### (ii) "Only boundary mass crosses the wire"

Each round, a shard sends one `(dst_local, mass)` pair per boundary edge that carries mass,
not the edges themselves. The edges are shipped exactly once, at setup. The comparison that
makes the point is bytes-per-round against the size of the graph those rounds are
traversing.

| quantity | value |
| --- | --- |
| boundary bytes per round | `[[NUMBER: bytes/round]]` |
| total boundary bytes, all rounds | `[[NUMBER: total bytes]]` |
| full CSR shipment (2 · E · 8 B) | `[[NUMBER: full graph bytes]]` |
| **total exchanged / full graph** | `[[NUMBER: ratio %]]` |
| per-shard CSR size at rest | `[[NUMBER: shard bytes]]` |

The honest framing: this ratio is small partly because PPR from a small anchor set is a
*sparse* computation — most of the vector is near zero, so most boundary edges carry
negligible mass. A dense algorithm over the same sharding would not enjoy the same ratio,
and the number here should not be read as a general claim about the architecture.

`[[PROSE: state the ratio plainly; note whether mass was thresholded and at what value, since
a threshold trades bytes for accuracy and we are also claiming 6dp accuracy.]]`

### (iii) Distributed wall time vs monolithic

Monolithic baseline, measured by Lane C on the same machine (M1 Max, 64 GB, 10 cores) via
the Ladybug shell:

| quantity | value |
| --- | --- |
| `PROJECT_GRAPH` (91.6M nodes / 766.5M edges) | 10.7 s / 9.2 s (two runs) |
| `GDS_PPR('G', [0])`, GDS default tolerance (1e-8) | 178.1 s |
| **`GDS_PPR('G', [0])`, tolerance 1e-9 — the comparison baseline** | **234.3 s** |
| distributed rounds to converge | `[[NUMBER: iterations]]` |
| distributed wall time | `[[NUMBER: distributed s]]` |
| **speedup** | `[[NUMBER: ×]]` |

Two caveats stated up front, because they cut in opposite directions.

*Against the distributed side:* all eight actors run on one machine, so they contend for the
same ten cores and the same memory bandwidth. This is not eight machines' worth of hardware,
and any speedup measured here is a floor for the parallel gain and a ceiling for the
communication cost.

*Against the monolithic side:* the 234 s figure is a single-shot cost that includes building
NetworKit's graph representation, whereas the actors are warm — their CSRs are already
resident. That is a real operational property of the actor design (this is exactly the point
of a long-lived actor holding its slice), but it means the comparison is warm-vs-cold, not
algorithm-vs-algorithm. Both numbers are reported; the setup cost is broken out so the
reader can choose the comparison they want.

`[[PROSE: report the numbers; say explicitly which comparison you think is the fair one and
why.]]`

### (iv) Digit-for-digit accuracy

The bar from `CONTRACT.md`: the top-25 node ordering identical to the monolithic run, values
matching to 6 decimal places.

| anchor set | top-25 order | 6dp values | max abs delta |
| --- | --- | --- | --- |
| A1 = [0] | `[[NUMBER: PASS/FAIL]]` | `[[NUMBER: PASS/FAIL]]` | `[[NUMBER: delta]]` |
| A2 (single shard) | `[[NUMBER: PASS/FAIL]]` | `[[NUMBER: PASS/FAIL]]` | `[[NUMBER: delta]]` |

This is the claim the whole exercise exists to test, and it is the one where a partial result
is worthless: "the top 20 matched" would mean the sharding perturbs the answer, and a
perturbed trust score is not a trust score. Both ground truth and the distributed run are
converged to the same tolerance (see the tolerance note above), so a mismatch here would be
a real disagreement rather than an artifact of where two iterations stopped.

Independent checks backing this up, so that a pass is not just Lane B agreeing with itself:

- Lane C's scipy reference reproduces Ladybug's `GDS_PPR` on the 8-node fixture to
  **9.9e-10** at matched tolerance — the CONTRACT's formula transcription is correct.
- Lane C's and Lane B's independently written scipy references agree **bitwise** on that
  fixture.
- A direct linear solve `(I − d A D⁻¹)⁻¹` agrees with both to ~1e-12.

`[[PROSE: verdict. If it fails, the interesting content is the failure mode — which nodes,
by how much, and whether the error concentrates on boundary nodes.]]`

### (v) Viewpoint concentration

The design's real argument is not raw speed, it is locality: a viewpoint anchored inside one
community keeps most of its mass inside that community, so most queries touch one shard and
the boundary exchange is nearly free. This is the claim that would make Latentpedia's
"scores relative to a viewpoint" cheap in practice. The 8-node fixture shows the effect in
miniature — anchored in clique A, the far clique scores 0.035 against the anchor's 0.288.

| anchor set | top shard's share of PPR mass | shards holding >1% | rounds to converge |
| --- | --- | --- | --- |
| A1 = [0] (global-ish) | `[[NUMBER: %]]` | `[[NUMBER: n]]` | `[[NUMBER: rounds]]` |
| A2 (single shard) | `[[NUMBER: %]]` | `[[NUMBER: n]]` | `[[NUMBER: rounds]]` |

Full per-shard mass distribution: `[[NUMBER: table from metrics.md]]`

A1 is the adversarial case by construction — node 0 is the highest-PageRank entity in
Wikidata, so its neighbourhood is exactly the part of the graph Leiden has the least excuse
to keep together. If concentration holds even for A1, the claim is strong; if it holds only
for A2, the honest statement is that the design is cheap for *local* viewpoints and no better
than monolithic for global ones — which is still a useful thing to know, and arguably the
more likely outcome.

`[[PROSE: contrast the two anchor sets. The A1/A2 gap is the finding, whichever way it goes.]]`

---

## What would falsify this

Stated in advance so the numbers can't be read charitably after the fact:

- **Cut fraction above ~10%** — boundary traffic starts to rival the graph itself and the
  architecture's premise weakens.
- **Any top-25 ordering difference** — the answer is not the same answer; nothing else in the
  writeup matters.
- **Round count materially above the monolithic iteration count** — the boundary exchange is
  not just redistributing work, it is adding some.
- **A1 mass spread evenly across all 8 shards** — no locality to exploit for global
  viewpoints; the design's benefit is limited to local ones.

---

## Reproducing

```bash
# Lane C: monolithic ground truth (read-only; ~190 s per anchor set)
.venv/bin/python bench/ground_truth.py --name A1 --anchors 0 --top 50 \
    --tolerance 0.000000001

# validate the CONTRACT's formula transcription against Ladybug's own test fixture
.venv/bin/python bench/ppr_reference.py

# choose A2 (3 nodes from one shard) once Lane A's assignments exist, then
# capture its ground truth with the command the script prints
.venv/bin/python bench/pick_anchors.py --assignments data/assignments.parquet

# distributed vs monolithic
.venv/bin/python bench/compare.py \
    --distributed data/ppr_A1_distributed.parquet \
    --ground-truth bench/ground_truth_A1_tol1e-9.json \
    --json-out bench/comparison_A1.json

# the numbers table
.venv/bin/python bench/metrics.py \
    --shard-meta data/shard_meta.json \
    --coordinator data/coordinator_stats.json \
    --ground-truth bench/ground_truth_A1_tol1e-9.json \
    --comparison bench/comparison_A1.json \
    --assignments data/assignments.parquet \
    --distributed data/ppr_A1_distributed.parquet
```

## Appendix: monolithic A1 top-10

`GDS_PPR('G', [0])` on Wikidata, both tolerances. Ordering is identical between them; the
values diverge in the 7th decimal, which is the whole point of the tolerance note above.

| # | rowid | score @ tol 1e-9 (baseline) | score @ GDS default | Δ |
| --- | --- | --- | --- | --- |
| 1 | 0 | 0.202180999836 | 0.202181251594 | 2.5e-7 |
| 2 | 22798254 | 0.027696914322 | 0.027697070052 | 1.6e-7 |
| 3 | 22827340 | 0.002237137053 | 0.002237144601 | 7.5e-9 |
| 4 | 23125664 | 0.001874669791 | 0.001874564409 | 1.1e-7 |
| 5 | 22798345 | 0.001830086063 | 0.001830097940 | 1.2e-8 |
| 6 | 1 | 0.001772455666 | 0.001772469299 | 1.4e-8 |
| 7 | 22798805 | 0.001132804522 | 0.001132812761 | 8.2e-9 |
| 8 | 32623974 | 0.000874544320 | 0.000874473807 | 7.1e-8 ← 6dp flip |
| 9 | 32747393 | 0.000798607400 | 0.000798605236 | 2.2e-9 |
| 10 | 32694535 | 0.000787117598 | 0.000787111721 | 5.9e-9 |

Anchor 0 keeps 20.2% of the mass; the second-place node holds 2.8%; everything below position
2 is under 0.25%. The distribution is steep, which is worth remembering when reading the
boundary-bytes number — most of the vector is negligible.

Full top-50 in `bench/ground_truth_A1_tol1e-9.json` (baseline) and `bench/ground_truth_A1.json`
(default tolerance).
