"""One Flight actor per shard: holds the shard's Arrow CSR, runs local PPR
iterations, exchanges boundary mass with its peers via the coordinator.

    .venv/bin/python actors/shard_server.py --shard-dir data/shard_0 --port 8150

Actions (CONTRACT.md "Actors (Lane B)"):

  ppr_init     body = JSON {"sources": [global_ids], "damping": 0.85, "shard_id": i}
               Sets x_0 = e_S restricted to this shard.  Sources not in this shard
               are fine -- their teleport entries live elsewhere.  Returns the
               boundary contributions of x_0 (see wire format below) so that the
               very first iteration already sees its neighbours' mass.

  ppr_iterate  body = Arrow IPC stream of the incoming boundary batch
               (dst_local uint64, mass float64).  Performs one local iteration
               and returns the outgoing boundary contributions of the NEW x plus
               this shard's residual contribution.

  ppr_result   body = empty.  Returns (global_id uint64, score float64) for local nodes.

  shutdown     body = empty.  Stops the server.

DoGet ticket b"csr" streams the shard's CSR record batch(es) straight off the
memory-mapped file -- no copy, no re-encode.

Local iteration (CONTRACT PPR definition, sharded):

    x'_i = d * SUM_{j in N(i) & local}  x_j / degree_global[j]
         + d * incoming_mass[i]
         + (1 - d) * e_S[i]

    incoming_mass[i] = SUM_{j in N(i), j remote} x_j / degree_global[j]

The matvec divides by the GLOBAL degree from nodes.arrow, never the intra-shard
degree -- that is the whole correctness crux of the split.

Wire convention: boundary `mass` is UNDAMPED (x_src / degree_global[src]); the
receiving shard applies the single factor d.  The task brief described the damping
factor on both the send and the receive side, which would square it; d is applied
exactly once, at receive.

Action result framing (both ppr_init and ppr_iterate):
  result[0] = JSON {"shard_id", "residual_sq", "outgoing": [{"dst_shard", "rows", "nbytes"}...]}
  result[1..] = one Arrow IPC stream per "outgoing" entry, same order.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading

import numpy as np
import pyarrow as pa
import pyarrow.flight as flight
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shard_io  # noqa: E402


class ShardServer(flight.FlightServerBase):
    def __init__(self, location: str, shard_dir: str, shard_id: int):
        # NOTE: super().__init__ BINDS AND SERVES immediately -- it must run LAST, after all
        # state is loaded, or a fast client can reach do_action mid-construction. Invisible on
        # fixture-sized shards (ms loads); bites at wikidata scale (tens of seconds).
        self.shard_id = shard_id
        self.shard_dir = shard_dir

        s = shard_io.read_shard(shard_dir)
        self.global_id = s["global_id"].astype(np.uint64)
        self.degree = s["degree"].astype(np.float64)
        self.n = len(self.global_id)
        self.csr_table = s["csr_table"]
        self.csr_indptr_u64 = s["indptr"].astype(np.uint64, copy=False)
        self.csr_indices_u64 = s["indices"].astype(np.uint64, copy=False)

        indptr = s["indptr"].astype(np.int64)
        indices = s["indices"].astype(np.int64)
        self.A = sp.csr_matrix(
            (np.ones(len(indices), dtype=np.float64), indices, indptr),
            shape=(self.n, self.n),
        )

        # 1/degree_global, 0 where degree == 0 (mass leaks, no sink redistribution)
        self.dinv = np.zeros(self.n, dtype=np.float64)
        nz = self.degree > 0
        self.dinv[nz] = 1.0 / self.degree[nz]

        # bridge out-edges grouped by destination shard (contiguous slices)
        b_src = s["bridge_src_local"].astype(np.int64)
        b_shard = s["bridge_dst_shard"].astype(np.int64)
        b_dst = s["bridge_dst_local"].astype(np.uint64)
        order = np.argsort(b_shard, kind="stable")
        self.b_src = b_src[order]
        self.b_dst = b_dst[order]
        b_shard = b_shard[order]
        self.bridge_groups: list[tuple[int, int, int]] = []  # (dst_shard, lo, hi)
        if len(b_shard):
            uniq, starts = np.unique(b_shard, return_index=True)
            ends = np.append(starts[1:], len(b_shard))
            self.bridge_groups = [
                (int(u), int(a), int(b)) for u, a, b in zip(uniq, starts, ends)
            ]

        self.damping = 0.85
        self.e = np.zeros(self.n, dtype=np.float64)
        self.x = np.zeros(self.n, dtype=np.float64)
        self.iteration = 0

        super().__init__(location)  # bind + serve ONLY now that state is complete

    # ------------------------------------------------------------------ #
    def _outgoing(self) -> list[tuple[int, pa.RecordBatch]]:
        """Undamped boundary contributions of the current x, grouped by dst_shard."""
        out = []
        if not self.bridge_groups:
            return out
        contrib = self.x[self.b_src] * self.dinv[self.b_src]
        for dst_shard, lo, hi in self.bridge_groups:
            # Aggregate by destination node BEFORE shipping: per-bridge-EDGE payloads are
            # 10-70M rows/round at wikidata scale and blow both wire time and call deadlines.
            # Summing per dst is semantics-preserving and shrinks payloads to unique boundary
            # nodes. (Scale finding #4 for the writeup.)
            uniq_dst, inverse = np.unique(self.b_dst[lo:hi], return_inverse=True)
            mass = np.bincount(inverse, weights=contrib[lo:hi], minlength=len(uniq_dst))
            out.append(
                (dst_shard, shard_io.boundary_batch(uniq_dst, mass))
            )
        return out

    def _framed(self, residual_sq: float):
        outgoing = self._outgoing()
        payloads = [shard_io.batch_to_bytes(b) for _, b in outgoing]
        header = {
            "shard_id": self.shard_id,
            "iteration": self.iteration,
            "residual_sq": residual_sq,
            "outgoing": [
                {"dst_shard": ds, "rows": b.num_rows, "nbytes": len(p)}
                for (ds, b), p in zip(outgoing, payloads)
            ],
        }
        yield flight.Result(pa.py_buffer(json.dumps(header).encode()))
        for p in payloads:
            yield flight.Result(pa.py_buffer(p))

    # ------------------------------------------------------------------ #
    def do_action(self, context, action):
        kind = action.type
        body = action.body.to_pybytes() if action.body is not None else b""

        if kind == "ppr_init":
            cfg = json.loads(body or b"{}")
            self.damping = float(cfg.get("damping", 0.85))
            sources = np.asarray(cfg.get("sources", []), dtype=np.uint64)
            self.e = np.zeros(self.n, dtype=np.float64)
            if len(sources):
                pos = np.searchsorted(self.global_id, sources)
                pos = np.clip(pos, 0, max(self.n - 1, 0))
                if self.n:
                    hit = self.global_id[pos] == sources
                    self.e[pos[hit]] = 1.0 / len(sources)
            self.x = self.e.copy()  # x_0 = e_S
            self.iteration = 0
            yield from self._framed(0.0)
            return

        if kind == "ppr_iterate":
            incoming = np.zeros(self.n, dtype=np.float64)
            if body:
                batch = shard_io.bytes_to_batch(body)
                if batch.num_rows:
                    dst = batch.column("dst_local").to_numpy(zero_copy_only=False).astype(np.int64)
                    mass = batch.column("mass").to_numpy(zero_copy_only=False)
                    incoming = np.bincount(dst, weights=mass, minlength=self.n).astype(np.float64)
            d = self.damping
            x_new = d * (self.A @ (self.x * self.dinv)) + d * incoming + (1.0 - d) * self.e
            delta = x_new - self.x
            residual_sq = float(np.dot(delta, delta))
            self.x = x_new
            self.iteration += 1
            yield from self._framed(residual_sq)
            return

        if kind == "ppr_result":
            batch = pa.record_batch(
                [pa.array(self.global_id), pa.array(self.x)],
                schema=shard_io.RESULT_SCHEMA,
            )
            yield flight.Result(pa.py_buffer(shard_io.batch_to_bytes(batch)))
            return

        if kind == "shutdown":
            # Must not call self.shutdown() inline: it blocks waiting for in-flight
            # handlers, and this generator *is* one -- instant deadlock.  Defer it.
            yield flight.Result(pa.py_buffer(b'{"ok": true}'))
            threading.Timer(0.1, self.shutdown).start()
            return

        if kind == "ping":
            yield flight.Result(
                pa.py_buffer(
                    json.dumps({"shard_id": self.shard_id, "nodes": self.n}).encode()
                )
            )
            return

        raise flight.FlightServerError(f"unknown action {kind!r}")

    def list_actions(self, context):
        return [
            ("ppr_init", "set sources/damping, x_0 = e_S, return x_0 boundary mass"),
            ("ppr_iterate", "one local iteration from an incoming boundary batch"),
            ("ppr_result", "local (global_id, score) pairs"),
            ("get_csr", "see DoGet ticket b'csr'"),
            ("shutdown", "stop the server"),
            ("ping", "readiness probe"),
        ]

    # ------------------------------------------------------------------ #
    def do_get(self, context, ticket):
        if ticket.ticket == b"csr":
            # Stream the CSR as chunked plain-uint64 batches: the on-disk layout is a single
            # record batch (one giant list per column), and a single batch is a single gRPC
            # frame -- at wikidata scale that overflows HTTP/2 flow-control windows. Production
            # lesson recorded in the writeup: columnar transport wants CHUNKED batches.
            CHUNK = 4_000_000
            indptr = self.csr_indptr_u64
            indices = self.csr_indices_u64
            schema = pa.schema([("kind", pa.uint8()), ("values", pa.large_list(pa.uint64()))])

            def gen():
                for kind, arr in ((0, indptr), (1, indices)):
                    for lo in range(0, len(arr), CHUNK):
                        chunk = arr[lo : lo + CHUNK]
                        yield pa.record_batch(
                            [pa.array([kind], pa.uint8()),
                             pa.array([chunk], pa.large_list(pa.uint64()))],
                            schema=schema)

            return flight.GeneratorStream(schema, gen())
        if ticket.ticket == b"nodes":
            return flight.RecordBatchStream(
                pa.table(
                    [pa.array(self.global_id), pa.array(self.degree.astype(np.uint64))],
                    schema=shard_io.NODES_SCHEMA,
                )
            )
        raise flight.FlightServerError(f"unknown ticket {ticket.ticket!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--shard-id", type=int, default=None)
    args = ap.parse_args()

    shard_id = args.shard_id
    if shard_id is None:
        base = os.path.basename(os.path.normpath(args.shard_dir))
        shard_id = int(base.rsplit("_", 1)[-1])

    location = f"grpc://127.0.0.1:{args.port}"
    server = ShardServer(location, args.shard_dir, shard_id)
    print(f"shard {shard_id} ready on {location} ({server.n} nodes)", flush=True)
    server.serve()


if __name__ == "__main__":
    main()
