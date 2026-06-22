"""rx_tb -- zero-dependency TensorBoard scalar logging (write + read).

This module reads and writes the real TensorBoard event-file format
(TFRecord-framed serialized `Event` protobufs), so:

  * experiment code can log scalars with NO dependency on torch/tensorflow:

        import rx_tb
        w = rx_tb.SummaryWriter(os.environ["RX_TB_DIR"])
        w.add_scalar("loss", 0.5, step=10)
        w.close()

  * the `rx` CLI can read those files back into metric summaries -- and the
    SAME reader also parses event files written by torch's or TF's
    `SummaryWriter`, since the on-disk format is identical;

  * `tensorboard --logdir <dir>` renders them directly.

Only scalar summaries (`simple_value`) are handled -- that is all the
research loop needs. Histograms/images/etc. written by other tools are
skipped gracefully on read.
"""

import os
import struct
import time
import socket


# --- CRC32C (Castagnoli), as TensorBoard masks its record checksums --------

def _make_crc_table():
    poly = 0x82F63B78  # reflected Castagnoli polynomial
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ (poly if (crc & 1) else 0)
        table.append(crc & 0xFFFFFFFF)
    return table


_CRC_TABLE = _make_crc_table()


def _crc32c(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc = (_CRC_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)) & 0xFFFFFFFF
    return crc ^ 0xFFFFFFFF


def _masked_crc(data):
    c = _crc32c(data)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


# --- minimal protobuf encoding ---------------------------------------------

def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint((field << 3) | wire)


def _len_delim(field, payload):
    return _key(field, 2) + _varint(len(payload)) + payload


def _encode_scalar_summary(tag, value):
    # Summary.Value { tag = 1 (string); simple_value = 2 (float32) }
    value_msg = _len_delim(1, tag.encode("utf-8")) + _key(2, 5) + struct.pack("<f", float(value))
    # Summary { repeated Value value = 1 }
    return _len_delim(1, value_msg)


def _encode_event(wall_time, step, summary=None, file_version=None):
    # Event { wall_time = 1 (double); step = 2 (int64); file_version = 3 (string); summary = 5 }
    out = _key(1, 1) + struct.pack("<d", wall_time)
    out += _key(2, 0) + _varint(int(step))
    if file_version is not None:
        out += _len_delim(3, file_version.encode("utf-8"))
    if summary is not None:
        out += _len_delim(5, summary)
    return out


# --- minimal protobuf decoding ---------------------------------------------

def _read_varint(buf, i):
    shift = 0
    result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, i
        shift += 7


def _iter_fields(buf):
    i, n = 0, len(buf)
    while i < n:
        key, i = _read_varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _read_varint(buf, i)
            yield field, wire, v
        elif wire == 1:
            yield field, wire, buf[i:i + 8]
            i += 8
        elif wire == 2:
            ln, i = _read_varint(buf, i)
            yield field, wire, buf[i:i + ln]
            i += ln
        elif wire == 5:
            yield field, wire, buf[i:i + 4]
            i += 4
        else:
            raise ValueError("unsupported wire type %d" % wire)


def _decode_event(payload):
    """Return (wall_time, step, [(tag, value), ...]) for an Event payload."""
    step = 0
    wall = 0.0
    scalars = []
    for field, wire, v in _iter_fields(payload):
        if field == 1 and wire == 1:
            wall = struct.unpack("<d", v)[0]
        elif field == 2 and wire == 0:
            step = v
        elif field == 5 and wire == 2:  # Summary
            for f2, w2, v2 in _iter_fields(v):
                if f2 == 1 and w2 == 2:  # Summary.Value
                    tag = val = None
                    for f3, w3, v3 in _iter_fields(v2):
                        if f3 == 1 and w3 == 2:
                            tag = v3.decode("utf-8", "replace")
                        elif f3 == 2 and w3 == 5:
                            val = struct.unpack("<f", v3)[0]
                    if tag is not None and val is not None:
                        scalars.append((tag, val))
    return wall, step, scalars


# --- public API ------------------------------------------------------------

class SummaryWriter:
    """A tiny, torch-compatible scalar writer.

    The file name and framing match TensorBoard's, so files written here are
    indistinguishable from torch/TF ones to `tensorboard` and to `read_dir`.
    """

    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        wall = time.time()
        fname = "events.out.tfevents.%010d.%s.%d.0" % (int(wall), socket.gethostname(), os.getpid())
        self._path = os.path.join(log_dir, fname)
        self._f = open(self._path, "wb")
        # First record is the conventional version marker.
        self._write(_encode_event(wall, 0, file_version="brain.Event:2"))

    def _write(self, payload):
        header = struct.pack("<Q", len(payload))
        self._f.write(header)
        self._f.write(struct.pack("<I", _masked_crc(header)))
        self._f.write(payload)
        self._f.write(struct.pack("<I", _masked_crc(payload)))
        self._f.flush()

    def add_scalar(self, tag, value, step):
        self._write(_encode_event(time.time(), step, summary=_encode_scalar_summary(tag, value)))

    def close(self):
        if self._f and not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_event_file(path):
    """Yield (tag, step, value, wall_time) for every scalar in one event file."""
    with open(path, "rb") as f:
        data = f.read()
    i, n = 0, len(data)
    out = []
    while i + 12 <= n:
        (ln,) = struct.unpack("<Q", data[i:i + 8])
        i += 8 + 4  # skip length + its crc
        if i + ln + 4 > n:
            break
        payload = data[i:i + ln]
        i += ln + 4  # skip payload + its crc
        try:
            wall, step, scalars = _decode_event(payload)
        except (IndexError, ValueError):
            continue  # tolerate non-scalar / unfamiliar records
        for tag, val in scalars:
            out.append((tag, step, val, wall))
    return out


def _iter_event_files(log_dir):
    for root, _dirs, files in os.walk(log_dir):
        for name in files:
            if "tfevents" in name:
                yield os.path.join(root, name)


def read_dir(log_dir):
    """Read every event file under log_dir → {tag: [(step, value, wall), ...]}."""
    series = {}
    if not os.path.isdir(log_dir):
        return series
    for path in sorted(_iter_event_files(log_dir)):
        for tag, step, val, wall in read_event_file(path):
            series.setdefault(tag, []).append((step, val, wall))
    for tag in series:
        series[tag].sort(key=lambda r: (r[0], r[2]))
    return series


def summarize(log_dir):
    """Reduce a logdir to {tag: {n, min, max, first, last, last_step}}."""
    summary = {}
    for tag, points in read_dir(log_dir).items():
        if not points:
            continue
        values = [v for _s, v, _w in points]
        summary[tag] = {
            "n": len(values),
            "min": min(values),
            "max": max(values),
            "first": values[0],
            "last": values[-1],
            "last_step": points[-1][0],
        }
    return summary
