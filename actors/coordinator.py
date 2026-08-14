"""Coordinator: drives distributed personalized PageRank across the shard actors.

    .venv/bin/python actors/coordinator.py --root fixtures/two_cliques --sources 0 --top-k 8
    .venv/bin/python actors/coordinator.py --root data --sources 0 --spawn

Round structure (why ppr_init also returns boundary mass):

    init      every shard sets x_0 = e_S and hands back the boundary contributions
              OF x_0, so round 1 already sees its neighbours' mass.
    round k   coordinator routes the boundary batches produced from x_{k-1} to
              their destination shards; each shard computes x_k = local matvec on
              x_{k-1} + incoming mass + teleport, and returns its residual
              contribution ||x_k - x_{k-1}||^2 plus the boundary of x_k.
    converge  sqrt(sum of per-shard residual_sq) < 1e-9   (CONTRACT global L2)
    gather    ppr_result from every shard, concatenated -> the global vector.

Per-round it records boundary bytes exchanged (sum of Arrow IPC batch sizes) and
wall time; the summary carries iterations, total wall time and per-round bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.flight as flight

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shard_io  # noqa: E402

BASE_PORT = 8150
TOL = 1e-9


class ShardHandle:
    def __init__(self, shard_id: int, port: int):
        self.shard_id = shard_id
        self.port = port
        self.client = flight.FlightClient(f"grpc://127.0.0.1:{port}")

    def _call(self, name: str, body: bytes = b"", timeout: float = 3600.0):
        action = flight.Action(name, pa.py_buffer(body))
        opts = flight.FlightCallOptions(timeout=timeout)
        return [r.body.to_pybytes() for r in self.client.do_action(action, opts)]

    def ping(self) -> dict:
        return json.loads(self._call("ping", timeout=2.0)[0])

    def init(self, sources: list[int], damping: float) -> tuple[dict, list[bytes]]:
        body = json.dumps(
            {"sources": [int(s) for s in sources], "damping": damping}
        ).encode()
        res = self._call("ppr_init", body)
        return json.loads(res[0]), res[1:]

    def iterate(self, incoming: bytes) -> tuple[dict, list[bytes]]:
        res = self._call("ppr_iterate", incoming)
        return json.loads(res[0]), res[1:]

    def result(self) -> pa.RecordBatch:
        return shard_io.bytes_to_batch(self._call("ppr_result")[0])

    def csr(self) -> pa.Table:
        return self.client.do_get(flight.Ticket(b"csr")).read_all()

    def shutdown(self) -> None:
        try:
            self._call("shutdown", timeout=5.0)
        except Exception:
            pass
        try:
            self.client.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# process management
# --------------------------------------------------------------------------- #
def spawn_shards(
    root: str,
    n_shards: int,
    base_port: int = BASE_PORT,
    log_dir: str | None = None,
) -> list[subprocess.Popen]:
    here = os.path.dirname(os.path.abspath(__file__))
    python = sys.executable
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    procs = []
    for s in range(n_shards):
        sink = (
            open(os.path.join(log_dir, f"shard_{s}.log"), "w")
            if log_dir
            else subprocess.DEVNULL
        )
        procs.append(
            subprocess.Popen(
                [
                    python,
                    os.path.join(here, "shard_server.py"),
                    "--shard-dir", os.path.join(root, f"shard_{s}"),
                    "--port", str(base_port + s),
                    "--shard-id", str(s),
                ],
                stdout=sink,
                stderr=subprocess.STDOUT if log_dir else subprocess.DEVNULL,
            )
        )
    return procs


def kill_shards(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            p.kill()
            p.wait(timeout=5)


def connect(
    n_shards: int,
    base_port: int = BASE_PORT,
    timeout: float = 30.0,
    procs: list[subprocess.Popen] | None = None,
) -> list[ShardHandle]:
    deadline = time.time() + timeout
    handles: list[ShardHandle] = []
    for s in range(n_shards):
        while True:
            try:
                h = ShardHandle(s, base_port + s)
                h.ping()
                handles.append(h)
                break
            except Exception:
                # fail fast instead of blocking for the full timeout on a crashed server
                if procs and procs[s].poll() is not None:
                    raise RuntimeError(
                        f"shard {s} exited with code {procs[s].returncode} before "
                        f"binding :{base_port + s} (pass log_dir= to spawn_shards to see why)"
                    )
                if time.time() > deadline:
                    raise TimeoutError(f"shard {s} never came up on :{base_port + s}")
                time.sleep(0.05)
    return handles


# --------------------------------------------------------------------------- #
# the PPR drive loop
# --------------------------------------------------------------------------- #
def run_ppr(
    handles: list[ShardHandle],
    sources: list[int],
    damping: float = 0.85,
    tol: float = TOL,
    max_iter: int = 10_000,
    verbose: bool = False,
) -> dict:
    n_shards = len(handles)
    t0 = time.perf_counter()

    def route(headers_payloads) -> tuple[list[bytes], int]:
        """Gather every shard's outgoing batches into one incoming blob per shard."""
        buckets: list[list[pa.RecordBatch]] = [[] for _ in range(n_shards)]
        total_bytes = 0
        for header, payloads in headers_payloads:
            for spec, payload in zip(header["outgoing"], payloads):
                total_bytes += len(payload)
                buckets[spec["dst_shard"]].append(shard_io.bytes_to_batch(payload))
        blobs = []
        for b in buckets:
            if not b:
                blobs.append(b"")
            elif len(b) == 1:
                blobs.append(shard_io.batch_to_bytes(b[0]))
            else:
                merged = pa.Table.from_batches(b).combine_chunks().to_batches()[0]
                blobs.append(shard_io.batch_to_bytes(merged))
        return blobs, total_bytes

    init = [h.init(sources, damping) for h in handles]
    incoming, round_bytes = route(init)
    bytes_per_round = [round_bytes]  # bytes carrying x_0's boundary into round 1
    round_times: list[float] = []

    iterations = 0
    residual = math.inf
    for k in range(1, max_iter + 1):
        tk = time.perf_counter()
        out = [h.iterate(incoming[h.shard_id]) for h in handles]
        residual = math.sqrt(sum(hdr["residual_sq"] for hdr, _ in out))
        iterations = k
        if residual < tol:
            round_times.append(time.perf_counter() - tk)
            break
        incoming, round_bytes = route(out)
        bytes_per_round.append(round_bytes)
        round_times.append(time.perf_counter() - tk)
        if verbose and (k % 10 == 0 or k < 5):
            print(f"  round {k:4d}  residual={residual:.3e}  boundary_bytes={round_bytes}")
    else:  # pragma: no cover
        raise RuntimeError(f"no convergence in {max_iter} rounds (residual={residual:.3e})")

    iterate_secs = time.perf_counter() - t0

    batches = [h.result() for h in handles]
    gid = np.concatenate([b.column("global_id").to_numpy(zero_copy_only=False) for b in batches])
    score = np.concatenate([b.column("score").to_numpy(zero_copy_only=False) for b in batches])
    order = np.argsort(gid)
    gid, score = gid[order], score[order]
    wall_secs = time.perf_counter() - t0

    return {
        "global_id": gid,
        "score": score,
        "iterations": iterations,
        "residual": residual,
        "wall_secs": wall_secs,
        "iterate_secs": iterate_secs,
        "boundary_bytes_per_round": bytes_per_round,
        "boundary_bytes_total": int(sum(bytes_per_round)),
        "round_secs": round_times,
        "n_shards": n_shards,
        "sources": [int(s) for s in sources],
        "damping": damping,
    }


def top_k(gid: np.ndarray, score: np.ndarray, k: int = 25) -> list[tuple[int, float]]:
    idx = np.lexsort((gid, -score))[:k]
    return [(int(gid[i]), float(score[i])) for i in idx]


# --------------------------------------------------------------------------- #
# outputs consumed by Lane C (bench/metrics.py, bench/compare.py)
# --------------------------------------------------------------------------- #
def write_result(res: dict, path: str) -> str:
    """Write the merged PPR vector with columns exactly `global_id` / `score`.

    Format follows the extension: .parquet, .arrow / .ipc, or .json.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    gid = np.ascontiguousarray(res["global_id"], dtype=np.uint64)
    score = np.ascontiguousarray(res["score"], dtype=np.float64)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        with open(path, "w") as fh:
            json.dump(
                {"global_id": gid.tolist(), "score": score.tolist()}, fh
            )
        return path

    table = pa.table([pa.array(gid), pa.array(score)], schema=shard_io.RESULT_SCHEMA)
    if ext == ".parquet":
        import pyarrow.parquet as pq

        pq.write_table(table, path)
    else:
        with pa.OSFile(path, "wb") as sink:
            with pa.ipc.new_file(sink, table.schema) as w:
                w.write_table(table)
    return path


def write_stats(res: dict, path: str, **extra) -> str:
    """Dump the coordinator summary; bench/metrics.py reads `wall_secs` and
    `boundary_bytes_per_round`."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    stats = {k: v for k, v in res.items() if k not in ("global_id", "score")}
    stats["node_count"] = int(len(res["global_id"]))
    stats["score_sum"] = float(res["score"].sum())
    stats["top_25"] = [
        {"global_id": g, "score": s} for g, s in top_k(res["global_id"], res["score"], 25)
    ]
    stats.update(extra)
    with open(path, "w") as fh:
        json.dump(stats, fh, indent=2)
        fh.write("\n")
    return path


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir holding shard_meta.json + shard_*/")
    ap.add_argument("--sources", type=int, nargs="*", default=None)
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--base-port", type=int, default=BASE_PORT)
    ap.add_argument(
        "--out", default="data/ppr_result.arrow",
        help="merged PPR vector, columns global_id/score (.arrow/.parquet/.json)",
    )
    ap.add_argument(
        "--stats", default="data/coordinator_stats.json",
        help="coordinator summary dict for bench/metrics.py",
    )
    ap.add_argument("--log-dir", default=None, help="capture shard server stdout/stderr here")
    ap.add_argument("--spawn", action="store_true", help="start the shard servers too")
    ap.add_argument("--no-spawn", dest="spawn", action="store_false")
    ap.add_argument("--verbose", action="store_true")
    ap.set_defaults(spawn=True)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    meta = shard_io.read_meta(root)
    n_shards = meta["n_shards"]
    sources = args.sources if args.sources else meta.get("fixture", {}).get("sources", [0])

    procs = (
        spawn_shards(root, n_shards, args.base_port, log_dir=args.log_dir)
        if args.spawn
        else []
    )
    handles: list[ShardHandle] = []
    try:
        t_connect = time.perf_counter()
        handles = connect(n_shards, args.base_port, procs=procs or None)
        connect_secs = time.perf_counter() - t_connect

        # get_csr proves the zero-copy ship claim; measure the transfer.
        t_csr = time.perf_counter()
        csr_bytes = sum(h.csr().nbytes for h in handles)
        csr_secs = time.perf_counter() - t_csr

        res = run_ppr(handles, sources, args.damping, args.tol, verbose=args.verbose)

        print(f"root                 {root}")
        print(f"shards               {n_shards}  (ports {args.base_port}..{args.base_port + n_shards - 1})")
        print(f"sources              {sources}   damping={args.damping}")
        print(f"iterations           {res['iterations']}   final residual={res['residual']:.3e}")
        print(f"wall time            {res['wall_secs'] * 1e3:.1f} ms "
              f"(iterate {res['iterate_secs'] * 1e3:.1f} ms, connect {connect_secs * 1e3:.1f} ms)")
        print(f"boundary bytes       {res['boundary_bytes_total']} total, "
              f"{res['boundary_bytes_total'] / len(res['boundary_bytes_per_round']):.0f} avg/round")
        print(f"get_csr transfer     {csr_bytes} bytes in {csr_secs * 1e3:.1f} ms")
        print(f"score sum            {res['score'].sum():.12f}")
        print(f"\ntop-{args.top_k}:")
        for rank, (g, s) in enumerate(top_k(res["global_id"], res["score"], args.top_k), 1):
            print(f"  {rank:3d}  node {g:>10d}   {s:.12f}")

        truth_path = os.path.join(root, "ground_truth.npy")
        delta = None
        if os.path.exists(truth_path) and sources == meta.get("fixture", {}).get("sources"):
            truth = np.load(truth_path)
            delta = float(np.abs(res["score"] - truth).max())
            print(f"\nmax abs delta vs monolithic scipy PPR: {delta:.3e}")

        out = write_result(res, args.out)
        stats = write_stats(
            res,
            args.stats,
            root=root,
            connect_secs=connect_secs,
            csr_transfer_bytes=int(csr_bytes),
            csr_transfer_secs=csr_secs,
            result_path=os.path.abspath(out),
            max_abs_delta_vs_monolithic=delta,
            tol=args.tol,
        )
        print(f"\nwrote {out}  (global_id/score)")
        print(f"wrote {stats}")
    finally:
        for h in handles:
            h.shutdown()
        kill_shards(procs)


if __name__ == "__main__":
    main()
