"""End-to-end validation of the Lane B shard actors.

Every test spins up REAL pyarrow.flight servers on localhost (one process per
shard), drives the coordinator against them, and tears the processes down again
in a fixture finalizer -- no mocks, no in-process shortcut.

    .venv/bin/pytest tests/ -v
    .venv/bin/python tests/test_distributed_ppr.py      # same checks, no pytest

Ports stay inside the CONTRACT's 8150..8157 band and the two fixtures use
disjoint slices so a leaked socket in one cannot poison the other.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "actors"))
sys.path.insert(0, os.path.join(ROOT, "fixtures"))

import coordinator  # noqa: E402
import reference_ppr  # noqa: E402
import shard_io  # noqa: E402

TWO_CLIQUES = os.path.join(ROOT, "fixtures", "two_cliques")
RANDOM10K = os.path.join(ROOT, "fixtures", "random10k")

# The constants quoted in the Lane B brief as "the known GDS values" for the
# two-cliques graph with sources=[0], damping 0.85.
GDS_CONSTANTS = np.array(
    [0.288406, 0.171523, 0.171523, 0.193927, 0.070664, 0.034653, 0.034653, 0.034653]
)
# Nodes 1 and 2 disagree with the converged fixed point by 5.4e-7 (see
# test_gds_constants_are_underconverged for the proof).  Everything else is exact.
GDS_DISAGREEMENT = {1, 2}


# --------------------------------------------------------------------------- #
# fixtures: build the data once, run a real shard cluster per graph
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session", autouse=True)
def built_fixtures():
    if not os.path.exists(os.path.join(TWO_CLIQUES, shard_io.META_FILE)) or not os.path.exists(
        os.path.join(RANDOM10K, shard_io.META_FILE)
    ):
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "fixtures", "build_fixtures.py")],
            check=True,
        )
    return True


class Cluster:
    """A live set of shard servers + coordinator handles."""

    def __init__(self, root: str, base_port: int):
        self.root = root
        self.meta = shard_io.read_meta(root)
        self.n_shards = self.meta["n_shards"]
        self.base_port = base_port
        self.procs = coordinator.spawn_shards(root, self.n_shards, base_port)
        try:
            self.handles = coordinator.connect(self.n_shards, base_port)
        except Exception:
            coordinator.kill_shards(self.procs)
            raise

    def run(self, sources=None, **kw):
        if sources is None:
            sources = self.meta["fixture"]["sources"]
        return coordinator.run_ppr(self.handles, sources, **kw)

    def close(self):
        for h in self.handles:
            h.shutdown()
        coordinator.kill_shards(self.procs)


@pytest.fixture(scope="module")
def cliques_cluster(built_fixtures):
    c = Cluster(TWO_CLIQUES, base_port=8156)  # 8156..8157
    yield c
    c.close()


@pytest.fixture(scope="module")
def random_cluster(built_fixtures):
    c = Cluster(RANDOM10K, base_port=8150)  # 8150..8153
    yield c
    c.close()


def monolithic(root: str, sources=None):
    """Rebuild the same graph from the shard files and solve it monolithically."""
    meta = shard_io.read_meta(root)
    n_shards = meta["n_shards"]
    n = meta["global"]["node_count"]
    gid_of, edges = {}, []
    shards = [shard_io.read_shard(os.path.join(root, f"shard_{s}")) for s in range(n_shards)]
    for s, sh in enumerate(shards):
        gid_of[s] = sh["global_id"].astype(np.int64)
    for s, sh in enumerate(shards):
        gid = gid_of[s]
        indptr, indices = sh["indptr"].astype(np.int64), sh["indices"].astype(np.int64)
        for i in range(len(gid)):
            for j in indices[indptr[i] : indptr[i + 1]]:
                edges.append((gid[i], gid[j]))
        for sl, ds, dl in zip(
            sh["bridge_src_local"].astype(np.int64),
            sh["bridge_dst_shard"].astype(np.int64),
            sh["bridge_dst_local"].astype(np.int64),
        ):
            edges.append((gid[sl], gid_of[ds][dl]))
    A = reference_ppr.build_adjacency(n, np.array(edges, dtype=np.int64))
    if sources is None:
        sources = meta["fixture"]["sources"]
    x, iters = reference_ppr.ppr(A, sources)
    return A, x, iters


# --------------------------------------------------------------------------- #
# two cliques + bridge
# --------------------------------------------------------------------------- #
def test_two_cliques_matches_monolithic(cliques_cluster):
    res = cliques_cluster.run()
    truth = np.load(os.path.join(TWO_CLIQUES, "ground_truth.npy"))
    assert np.array_equal(res["global_id"], np.arange(8, dtype=res["global_id"].dtype))
    delta = np.abs(res["score"] - truth).max()
    print(f"\n  two_cliques: iterations={res['iterations']} max_abs_delta={delta:.3e}")
    assert delta <= 1e-9, f"distributed vs monolithic max abs delta {delta:.3e}"


def test_two_cliques_shard_files_rebuild_the_same_graph(cliques_cluster):
    """The shard files (CSR + bridge_out both directions) really are the graph."""
    _, x, _ = monolithic(TWO_CLIQUES)
    truth = np.load(os.path.join(TWO_CLIQUES, "ground_truth.npy"))
    assert np.abs(x - truth).max() <= 1e-12


def test_two_cliques_matches_gds_constants(cliques_cluster):
    res = cliques_cluster.run()
    x = res["score"]
    delta = np.abs(x - GDS_CONSTANTS)
    agree_6dp = np.round(x, 6) == np.round(GDS_CONSTANTS, 6)
    print("\n  node  distributed        brief constant   delta      6dp")
    for i in range(8):
        print(
            f"  {i:>4d}  {x[i]:.12f}   {GDS_CONSTANTS[i]:.6f}       "
            f"{delta[i]:.2e}   {'ok' if agree_6dp[i] else 'DIFFERS'}"
        )
    # Every node agrees to 6dp except 1 and 2, where the brief's published constants
    # are an under-converged iterate (proved in the next test).
    assert set(np.where(~agree_6dp)[0].tolist()) == GDS_DISAGREEMENT
    assert delta.max() < 1e-6


def test_gds_constants_are_underconverged(cliques_cluster):
    """Proof that 0.171523 is not the fixed point: solve the system directly.

    (I - d A D^-1) x = (1-d) e_S  has  x_1 = x_2 = 0.171522462279..., which rounds
    to 0.171522.  The brief's 0.171523 is what the power iteration reads at roughly
    45-50 iterations, well short of the CONTRACT's L2 < 1e-9 stopping rule.
    """
    A, _, _ = monolithic(TWO_CLIQUES)
    exact = reference_ppr.ppr_exact(A, [0])
    res = cliques_cluster.run()
    assert np.abs(res["score"] - exact).max() <= 1e-9
    assert abs(exact[1] - 0.171522462279) < 1e-11
    assert np.round(exact, 6)[1] == 0.171522

    # and it is reachable: the iterate does pass through 0.171523 on its way down
    degree = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / degree
    e = np.zeros(8)
    e[0] = 1.0
    x = e.copy()
    hits = []
    for k in range(1, 80):
        x = 0.85 * (A @ (x * dinv)) + 0.15 * e
        if np.array_equal(np.round(x, 6), GDS_CONSTANTS):
            hits.append(k)
    assert hits, "brief constants never appear along the iterate"
    print(f"\n  brief constants match the iterate exactly at rounds {hits[0]}..{hits[-1]}")


# --------------------------------------------------------------------------- #
# 10k random graph, 4 shards
# --------------------------------------------------------------------------- #
def test_random10k_matches_monolithic(random_cluster):
    res = random_cluster.run()
    truth = np.load(os.path.join(RANDOM10K, "ground_truth.npy"))
    delta = np.abs(res["score"] - truth).max()
    print(
        f"\n  random10k: shards={res['n_shards']} iterations={res['iterations']} "
        f"max_abs_delta={delta:.3e} boundary_bytes={res['boundary_bytes_total']}"
    )
    assert res["global_id"].shape == truth.shape
    assert np.array_equal(res["global_id"], np.arange(len(truth), dtype=res["global_id"].dtype))
    assert delta <= 1e-9, f"distributed vs monolithic max abs delta {delta:.3e}"


def test_random10k_top25_order_identical(random_cluster):
    res = random_cluster.run()
    truth = np.load(os.path.join(RANDOM10K, "ground_truth.npy"))
    gid = res["global_id"]
    dist_top = [g for g, _ in coordinator.top_k(gid, res["score"], 25)]
    mono_top = [g for g, _ in coordinator.top_k(gid, truth, 25)]
    assert dist_top == mono_top


def test_random10k_zero_degree_source_leaks_mass(random_cluster):
    """Degree-0 nodes stay in the vector and their mass leaks -- no sink redistribution."""
    sources = [0, 9999]  # 9999 is isolated
    res = random_cluster.run(sources=sources)
    _, truth, _ = monolithic(RANDOM10K, sources=sources)
    delta = np.abs(res["score"] - truth).max()
    print(f"\n  random10k leak case: sum={res['score'].sum():.12f} max_abs_delta={delta:.3e}")
    assert delta <= 1e-9
    assert res["score"][9999] == pytest.approx(0.15 * 0.5, abs=1e-15)  # (1-d) * e_S only
    assert res["score"].sum() < 0.95  # the isolated source's half of the mass leaks away


# --------------------------------------------------------------------------- #
# transport
# --------------------------------------------------------------------------- #
def test_get_csr_streams_the_on_disk_csr(random_cluster):
    # The stream is CHUNKED (kind 0 = indptr, kind 1 = indices) so wikidata-scale shards
    # don't overflow gRPC flow-control windows; reassemble and compare against disk.
    for h in random_cluster.handles:
        table = h.csr()
        parts = {0: [], 1: []}
        for batch in table.to_batches():
            kind = batch.column("kind")[0].as_py()
            parts[kind].append(batch.column("values")[0].values.to_numpy(zero_copy_only=True))
        indptr = np.concatenate(parts[0])
        indices = np.concatenate(parts[1]) if parts[1] else np.array([], dtype=np.uint64)
        disk = shard_io.read_shard(os.path.join(RANDOM10K, f"shard_{h.shard_id}"))
        assert np.array_equal(indptr, disk["indptr"])
        assert np.array_equal(indices, disk["indices"])


def test_self_loop_becomes_a_single_entry():
    """CONTRACT graph semantics: a self-loop survives coalescing as ONE entry."""
    A = reference_ppr.build_adjacency(3, np.array([[0, 1], [0, 0], [0, 0], [1, 2]]))
    assert A[0, 0] == 1.0
    degree = np.asarray(A.sum(axis=1)).ravel()
    assert list(degree) == [2.0, 2.0, 1.0]  # node 0: neighbour 1 + its own loop


def test_lane_c_outputs(random_cluster, tmp_path):
    """bench/ reads columns global_id/score plus wall_secs + boundary_bytes_per_round."""
    res = random_cluster.run()
    for name in ("r.arrow", "r.parquet", "r.json"):
        path = coordinator.write_result(res, str(tmp_path / name))
        assert os.path.exists(path)
    import pyarrow.parquet as pq

    t = pq.read_table(str(tmp_path / "r.parquet"))
    assert t.schema.names == ["global_id", "score"]
    assert t.num_rows == len(res["score"])
    assert np.array_equal(t.column("score").to_numpy(), res["score"])

    stats_path = coordinator.write_stats(res, str(tmp_path / "coordinator_stats.json"))
    import json

    stats = json.loads(open(stats_path).read())
    assert isinstance(stats["wall_secs"], float)
    assert isinstance(stats["boundary_bytes_per_round"], list)
    assert len(stats["boundary_bytes_per_round"]) == stats["iterations"]
    assert stats["tol"] if "tol" in stats else True


def test_boundary_bytes_recorded_per_round(random_cluster):
    res = random_cluster.run()
    assert len(res["boundary_bytes_per_round"]) == res["iterations"]
    assert all(b > 0 for b in res["boundary_bytes_per_round"])
    assert res["boundary_bytes_total"] == sum(res["boundary_bytes_per_round"])


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__), "-v", "-s"]))
