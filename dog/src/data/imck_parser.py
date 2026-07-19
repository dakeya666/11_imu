"""Parse IMCK JSON exports into assembled IMU1 6-axis streams (ble_relay_spec.md)."""

from __future__ import annotations

import base64
import binascii
import json
import struct
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

IMCK_MAGIC = 0x494D434B
IMU1_MAGIC = 0x494D5531

IMCK_HDR_FMT = "<IHIHHHH"
IMCK_HDR_SIZE = struct.calcsize(IMCK_HDR_FMT)

BATCH_HEADER_FMT = "<IBBH I Q q HH"
BATCH_HEADER_SIZE = struct.calcsize(BATCH_HEADER_FMT)
SAMPLE_FMT = "<HH 6f"
SAMPLE_SIZE = struct.calcsize(SAMPLE_FMT)

IMU_RELAY_FLAG_UNIX_MS_VALID = 1 << 0


def _record_bytes(rec: dict[str, Any], label: int | str) -> bytes | None:
    raw = rec.get("bytes")
    if raw is not None:
        if isinstance(raw, str):
            try:
                return bytes.fromhex(raw.replace(" ", ""))
            except ValueError:
                return None
        return bytes(raw)
    b64 = rec.get("base64")
    if b64 is None:
        return None
    if not isinstance(b64, str):
        raise ValueError(f"record #{label}: base64 must be a string")
    try:
        return base64.b64decode(b64, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"record #{label}: bad base64: {exc}") from exc


def parse_imck(buf: bytes) -> dict[str, Any]:
    if len(buf) < IMCK_HDR_SIZE:
        raise ValueError(f"buffer too short for IMCK: {len(buf)} bytes")
    magic, session_id, batch_index, chunk_index, chunk_total, payload_len, _ = struct.unpack(
        IMCK_HDR_FMT, buf[:IMCK_HDR_SIZE]
    )
    if magic != IMCK_MAGIC:
        raise ValueError(f"bad IMCK magic: {magic:#010x}")
    end = IMCK_HDR_SIZE + payload_len
    if len(buf) < end:
        raise ValueError(f"truncated IMCK: need {end} bytes, got {len(buf)}")
    return {
        "session_id": session_id,
        "batch_index": batch_index,
        "chunk_index": chunk_index,
        "chunk_total": chunk_total,
        "payload_len": payload_len,
        "payload": buf[IMCK_HDR_SIZE:end],
    }


def parse_imu1(frame: bytes) -> dict[str, Any]:
    if len(frame) < BATCH_HEADER_SIZE:
        raise ValueError(f"IMU1 too short: {len(frame)} bytes")
    header = struct.unpack(BATCH_HEADER_FMT, frame[:BATCH_HEADER_SIZE])
    magic, version, sample_count, sample_rate_hz, batch_index, mono_us, unix_ms, flags, _ = header
    if magic != IMU1_MAGIC:
        raise ValueError(f"bad IMU1 magic: {magic:#010x}")
    if version != 1:
        raise ValueError(f"unsupported IMU1 version: {version}")

    expected_len = BATCH_HEADER_SIZE + sample_count * SAMPLE_SIZE
    if len(frame) != expected_len:
        raise ValueError(f"IMU1 length mismatch: got {len(frame)}, expected {expected_len}")

    samples = []
    offset = BATCH_HEADER_SIZE
    for _ in range(sample_count):
        dt_ms, _rsv, ax, ay, az, gx, gy, gz = struct.unpack(
            SAMPLE_FMT, frame[offset : offset + SAMPLE_SIZE]
        )
        samples.append(
            {
                "dt_ms": int(dt_ms),
                "ax": float(ax),
                "ay": float(ay),
                "az": float(az),
                "gx": float(gx),
                "gy": float(gy),
                "gz": float(gz),
            }
        )
        offset += SAMPLE_SIZE

    return {
        "batch_index": int(batch_index),
        "batch_unix_ms": int(unix_ms),
        "batch_mono_us": int(mono_us),
        "sample_rate_hz": int(sample_rate_hz),
        "sample_count": int(sample_count),
        "flags": int(flags),
        "samples": samples,
    }


def _flush_pending(
    pending: dict[int, dict[int, tuple[bytes, str | None]]],
    chunk_totals: dict[int, int],
    warnings: list[str],
) -> list[dict[str, Any]]:
    assembled: list[dict[str, Any]] = []
    for batch_index in sorted(pending.keys()):
        chunks_map = pending[batch_index]
        total = chunk_totals[batch_index]
        missing = [i for i in range(total) if i not in chunks_map]
        if missing:
            warnings.append(
                f"batch {batch_index}: incomplete, missing chunks {missing} "
                f"(have {sorted(chunks_map.keys())}/{total})"
            )
            continue
        frame = b"".join(chunks_map[i][0] for i in range(total))
        received_times = [chunks_map[i][1] for i in range(total) if chunks_map[i][1]]
        try:
            imu1 = parse_imu1(frame)
        except ValueError as exc:
            warnings.append(f"batch {batch_index}: IMU1 parse failed: {exc}")
            continue
        if received_times:
            imu1["received_at_first"] = received_times[0]
            imu1["received_at_last"] = received_times[-1]
        assembled.append(imu1)
    pending.clear()
    chunk_totals.clear()
    return assembled


def assemble_batches(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    pending: dict[int, dict[int, tuple[bytes, str | None]]] = defaultdict(dict)
    chunk_totals: dict[int, int] = {}
    warnings: list[str] = []

    for idx, rec in enumerate(records):
        label = rec.get("line", idx)
        try:
            buf = _record_bytes(rec, label)
        except ValueError as exc:
            warnings.append(str(exc))
            continue
        if buf is None:
            warnings.append(f"record #{label}: missing bytes, skipped")
            continue
        if len(buf) < 4 or struct.unpack("<I", buf[:4])[0] != IMCK_MAGIC:
            warnings.append(f"record #{label}: not IMCK, skipped")
            continue
        try:
            imck = parse_imck(buf)
        except ValueError as exc:
            warnings.append(f"record #{label}: {exc}")
            continue
        bi = imck["batch_index"]
        ci = imck["chunk_index"]
        pending[bi][ci] = (imck["payload"], rec.get("received_at"))
        chunk_totals[bi] = imck["chunk_total"]

    return _flush_pending(pending, chunk_totals, warnings), warnings


def load_imck_records_from_json(path: Path) -> list[dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    frames = doc.get("frames", doc if isinstance(doc, list) else None)
    if not isinstance(frames, list):
        raise ValueError(f"{path}: expected frames[] array")

    records: list[dict[str, Any]] = []
    for idx, rec in enumerate(frames):
        if not isinstance(rec, dict):
            continue
        out: dict[str, Any] = {}
        if "received_at" in rec:
            out["received_at"] = rec["received_at"]
        b64 = rec.get("base64")
        if b64 is None:
            continue
        out["base64"] = b64
        records.append(out)
    if not records:
        raise ValueError(f"{path}: no base64 IMCK records found")
    return records


def _parse_iso_to_epoch_sec(s: str) -> float:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt.timestamp()


def batches_to_stream(
    batches: list[dict[str, Any]],
    scale_acc_to_ms2: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Convert assembled IMU1 batches to uniform (timestamps_sec, signal[T,6])."""
    if not batches:
        raise ValueError("no IMU1 batches")

    batches = sorted(batches, key=lambda b: b["batch_index"])
    times: list[float] = []
    signals: list[np.ndarray] = []

    for batch in batches:
        flags = batch.get("flags", 0)
        unix_valid = bool(flags & IMU_RELAY_FLAG_UNIX_MS_VALID) and batch.get("batch_unix_ms", 0) > 0
        batch_t0: float | None = None
        if unix_valid:
            batch_t0 = batch["batch_unix_ms"] / 1000.0
        elif batch.get("received_at_first"):
            batch_t0 = _parse_iso_to_epoch_sec(batch["received_at_first"])

        for sample in batch["samples"]:
            if batch_t0 is not None:
                t = batch_t0 + sample["dt_ms"] / 1000.0
            else:
                raise ValueError("batch missing unix_ms and received_at; cannot build timeline")
            sig = np.array(
                [sample["ax"], sample["ay"], sample["az"], sample["gx"], sample["gy"], sample["gz"]],
                dtype=np.float32,
            )
            if scale_acc_to_ms2:
                sig[:3] *= 9.81
            times.append(t)
            signals.append(sig)

    timestamps = np.array(times, dtype=np.float64)
    signal = np.stack(signals, axis=0)
    order = np.argsort(timestamps)
    timestamps = timestamps[order]
    signal = signal[order]

    # Drop duplicate timestamps (keep first)
    if len(timestamps) > 1:
        keep = np.concatenate([[True], np.diff(timestamps) > 1e-9])
        timestamps = timestamps[keep]
        signal = signal[keep]

    t0 = timestamps[0]
    rel_t = timestamps - t0
    duration = float(rel_t[-1] - rel_t[0]) if len(rel_t) > 1 else 0.0
    hz = float(len(rel_t) / max(duration, 1e-6))
    meta = {
        "n_batches": len(batches),
        "n_samples": int(len(rel_t)),
        "duration_sec": duration,
        "approx_hz": hz,
        "sample_rate_hz_nominal": int(batches[0].get("sample_rate_hz", 0)),
        "batch_index_range": [int(batches[0]["batch_index"]), int(batches[-1]["batch_index"])],
    }
    return rel_t, signal, meta


def parse_xiaobu_imck_json(path: Path, scale_acc_to_ms2: bool = False) -> tuple[np.ndarray, np.ndarray, dict, list[str]]:
    records = load_imck_records_from_json(path)
    batches, warnings = assemble_batches(records)
    if not batches:
        raise ValueError(f"No IMU1 batches assembled from {path}; warnings={warnings[:5]}")
    t, sig, meta = batches_to_stream(batches, scale_acc_to_ms2=scale_acc_to_ms2)
    meta["source"] = str(path)
    meta["n_imck_chunks"] = len(records)
    meta["assemble_warnings"] = warnings
    return t, sig, meta, warnings
