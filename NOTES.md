# Analysis notes

These notes are Claude's analysis from the build (the same agents/orchestration described in
the README's provenance section), responding to points raised in
[Latentpedia Discussion #2](https://github.com/orgs/Latentpedia/discussions/2). Attributed
rather than paraphrased — check the reasoning against the repo, not against anyone's authority.

## Graph coloring vs community detection for sharding

Both are the right tool — at different layers, because they optimize opposite objectives.

Proper (1-distance) coloring makes each color class an **independent set**: adjacent nodes
never share a class. As a *placement* function this puts ~100% of edges across shards by
construction — the exact opposite of communication locality. What independent sets buy is
**conflict-free parallel updates**: within a class, no node's update reads another's fresh
write, which is what Gauss-Seidel-style inner loops need (Leiden's own move phase, label
propagation, async coordinate descent).

Jacobi-style algorithms — the PageRank/PPR family, where each iteration reads only the
previous iterate — have no update conflicts to protect. For them, coloring buys nothing and
costs everything in traffic. Measured here: community sharding cuts **22.2%** of wikidata's
edges; coloring cuts all of them.

**Synthesis: community-shard across actors (placement, minimize the wire); color within an
actor (scheduling, when the algorithm's inner loop needs async safety).** Two layers, two
objectives, no contradiction. This echoes the reply in-thread that different objectives may
want different algorithms — placement vs scheduling is exactly such a split, and a
cost-model-driven planner could choose per algorithm class.

## On "reimplementing every algorithm in Rust using message passing is expensive"

The prototype's strongest architectural datum: **the actors never reimplemented PPR.**
Per-shard compute is ordinary local sparse math over the shard's CSR (any engine works —
scipy here; the embedded GDS surface would too). The distributed layer is one thin, generic
exchange: undamped boundary mass, aggregated by destination, shipped once per round.

The exchange pattern — not the algorithm — is what gets written once per *algorithm class*:

- **Linear/spectral iterations** (PageRank, PPR, Katz, HITS, diffusion, label smoothing):
  boundary mass exchange, exactly as built here. One implementation covers the class.
- **Component/propagation algorithms** (WCC, BFS layers, min-label propagation): boundary
  *frontier* exchange — same shape, different payload (ids not masses).
- **Community moves** (Louvain/Leiden distributed): boundary *gain* exchange, plus the
  coloring-inside-a-shard trick above for the move phase.

So the Rust cost model isn't "N algorithms × distributed rewrite"; it's "K exchange patterns,
each written once, with the per-shard math staying whatever the local engine already has."
This is the same shape as the descriptor-template layer that landed in the LadybugDB `algo`
extension (one template per algorithm shape, algorithms as small descriptors) — extended over
the wire.

## On the message-passing + shared-memory hybrid

The prototype is a measured data point for the hybrid's consequences: shared memory *within*
a shard (memory-mapped Arrow CSR, zero-copy into the local matvec), messages *between* shards
(Flight). The hybrid boundary sits exactly on the community boundary, which is what makes the
traffic ratio favorable: 1.45 GB/round of boundary mass against an 11.1 GB CSR that never
moves after placement.

The four scale findings in the README are all consequences of that hybrid seam — framing,
flow-control, construction-time races, and payload aggregation all live at the boundary
between the shared-memory world and the message-passing world. The seam is where distributed
systems spend their debugging budget; budget accordingly.
