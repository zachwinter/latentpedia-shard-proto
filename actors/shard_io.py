"""Shard on-disk format (CONTRACT.md "Lane A output files") + Arrow wire helpers.

This module is the single source of truth for the file layout, so the fixtures
(Lane B) and the real Leiden shards (Lane A) are byte-compatible and swapping one
for the other is a path change only.

Per-shard directory `<root>/shard_{i}/`:

  nodes.arrow      Arrow IPC *file*. Schema:
                     global_id : uint64   (sorted ascending; local index == position)
                     degree    : uint64   (GLOBAL degree in the simple undirected
                                           graph = intra-shard + bridge; used for D^-1)

  local_csr.arrow  Arrow IPC *file*, ONE record batch, ONE row, two list columns:
                     indptr  : list<uint64>   (len local_n + 1)
                     indices : list<uint64>   (LOCAL indices, per-row sorted)
                   CONTRACT allows "two list-typed columns in one record" or "two
                   separate record batches"; we use the former and declare it in
                   shard_meta.json as csr_layout = "single_record_batch_list_columns".

  bridge_out.arrow Arrow IPC *file*. Schema:
                     src_local : uint64
                     dst_shard : int64
                     dst_local : uint64
                   Every undirected bridge edge appears in BOTH endpoint shards.

`<root>/shard_meta.json` carries per-shard counts + global graph stats.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pyarrow as pa

NODES_FILE = "nodes.arrow"
CSR_FILE = "local_csr.arrow"
BRIDGE_FILE = "bridge_out.arrow"
META_FILE = "shard_meta.json"

CSR_LAYOUT = "single_record_batch_list_columns"

NODES_SCHEMA = pa.schema(
    [pa.field("global_id", pa.uint64()), pa.field("degree", pa.uint64())]
)
CSR_SCHEMA = pa.schema(
    [
        pa.field("indptr", pa.list_(pa.uint64())),
        pa.field("indices", pa.list_(pa.uint64())),
    ]
)
BRIDGE_SCHEMA = pa.schema(
    [
        pa.field("src_local", pa.uint64()),
        pa.field("dst_shard", pa.int64()),
        pa.field("dst_local", pa.uint64()),
    ]
)

# Wire schemas (coordinator <-> shard boundary-mass exchange).
BOUNDARY_SCHEMA = pa.schema(
    [pa.field("dst_local", pa.uint64()), pa.field("mass", pa.float64())]
)
RESULT_SCHEMA = pa.schema(
    [pa.field("global_id", pa.uint64()), pa.field("score", pa.float64())]
)


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def _write_batch(path: str, batch: pa.RecordBatch) -> None:
    with pa.OSFile(path, "wb") as sink:
        with pa.ipc.new_file(sink, batch.schema) as writer:
            writer.write_batch(batch)


def write_shard(
    shard_dir: str,
    global_id: np.ndarray,
    degree: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    bridge_src_local: np.ndarray,
    bridge_dst_shard: np.ndarray,
    bridge_dst_local: np.ndarray,
) -> None:
    """Write one shard directory in the CONTRACT format."""
    os.makedirs(shard_dir, exist_ok=True)

    global_id = np.ascontiguousarray(global_id, dtype=np.uint64)
    degree = np.ascontiguousarray(degree, dtype=np.uint64)
    if not np.all(np.diff(global_id.astype(np.int64)) > 0):
        raise ValueError("global_id must be strictly ascending")
    if len(indptr) != len(global_id) + 1:
        raise ValueError("indptr length must be local_n + 1")

    _write_batch(
        os.path.join(shard_dir, NODES_FILE),
        pa.record_batch(
            [pa.array(global_id), pa.array(degree)], schema=NODES_SCHEMA
        ),
    )

    csr_batch = pa.record_batch(
        [
            pa.array([np.ascontiguousarray(indptr, dtype=np.uint64)], type=pa.list_(pa.uint64())),
            pa.array([np.ascontiguousarray(indices, dtype=np.uint64)], type=pa.list_(pa.uint64())),
        ],
        schema=CSR_SCHEMA,
    )
    _write_batch(os.path.join(shard_dir, CSR_FILE), csr_batch)

    _write_batch(
        os.path.join(shard_dir, BRIDGE_FILE),
        pa.record_batch(
            [
                pa.array(np.ascontiguousarray(bridge_src_local, dtype=np.uint64)),
                pa.array(np.ascontiguousarray(bridge_dst_shard, dtype=np.int64)),
                pa.array(np.ascontiguousarray(bridge_dst_local, dtype=np.uint64)),
            ],
            schema=BRIDGE_SCHEMA,
        ),
    )


def write_meta(root: str, meta: dict[str, Any]) -> None:
    with open(os.path.join(root, META_FILE), "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")


def read_meta(root: str) -> dict[str, Any]:
    with open(os.path.join(root, META_FILE)) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# reading (memory-mapped: the CSR buffers are never copied)
# --------------------------------------------------------------------------- #
def _read_table(path: str) -> pa.Table:
    source = pa.memory_map(path, "rb")
    return pa.ipc.open_file(source).read_all()


def read_shard(shard_dir: str) -> dict[str, Any]:
    nodes = _read_table(os.path.join(shard_dir, NODES_FILE))
    csr = _read_table(os.path.join(shard_dir, CSR_FILE))
    bridge = _read_table(os.path.join(shard_dir, BRIDGE_FILE))

    indptr = csr.column("indptr").chunk(0).values.to_numpy(zero_copy_only=True)
    indices = csr.column("indices").chunk(0).values.to_numpy(zero_copy_only=True)

    return {
        "global_id": nodes.column("global_id").to_numpy(zero_copy_only=False),
        "degree": nodes.column("degree").to_numpy(zero_copy_only=False),
        "indptr": indptr,
        "indices": indices,
        "bridge_src_local": bridge.column("src_local").to_numpy(zero_copy_only=False),
        "bridge_dst_shard": bridge.column("dst_shard").to_numpy(zero_copy_only=False),
        "bridge_dst_local": bridge.column("dst_local").to_numpy(zero_copy_only=False),
        "csr_table": csr,
        "nodes_table": nodes,
    }


# --------------------------------------------------------------------------- #
# IPC stream (de)serialization for Flight action bodies
# --------------------------------------------------------------------------- #
def batch_to_bytes(batch: pa.RecordBatch) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


def bytes_to_batch(raw: bytes | pa.Buffer) -> pa.RecordBatch:
    reader = pa.ipc.open_stream(pa.py_buffer(raw) if isinstance(raw, bytes) else raw)
    batches = [b for b in reader]
    if not batches:
        raise ValueError("empty IPC stream")
    if len(batches) == 1:
        return batches[0]
    return pa.Table.from_batches(batches).combine_chunks().to_batches()[0]


def boundary_batch(dst_local: np.ndarray, mass: np.ndarray) -> pa.RecordBatch:
    return pa.record_batch(
        [
            pa.array(np.ascontiguousarray(dst_local, dtype=np.uint64)),
            pa.array(np.ascontiguousarray(mass, dtype=np.float64)),
        ],
        schema=BOUNDARY_SCHEMA,
    )
