#!/usr/bin/env python3
"""Convert GPX tracks to FIT activity files (Garmin-oriented skiing profile)."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# Exit codes
EXIT_OK = 0
EXIT_PARSE_ERROR = 2
EXIT_MISSING_DATA = 3
EXIT_ENCODE_ERROR = 4
EXIT_IO_ERROR = 5


# FIT epoch: 1989-12-31T00:00:00Z
FIT_EPOCH = dt.datetime(1989, 12, 31, tzinfo=dt.timezone.utc)


class FitError(RuntimeError):
    """Raised when FIT encoding fails."""


@dataclass
class TrackPoint:
    lat: float
    lon: float
    time_utc: dt.datetime
    ele_m: Optional[float] = None
    hdop: Optional[float] = None
    vdop: Optional[float] = None
    speed_mps_raw: Optional[float] = None
    azimuth_deg: Optional[float] = None
    speed_mps: Optional[float] = None
    distance_m: float = 0.0


@dataclass
class Segment:
    label: str  # "run", "lift", "transition"
    start_idx: int
    end_idx: int


@dataclass
class IntervalFeatures:
    distance_m: float
    dt_s: float
    dz_m: float
    speed_mps: float


@dataclass
class LapSummary:
    start_idx: int
    end_idx: int
    elapsed_s: float
    distance_m: float
    avg_speed_mps: float
    max_speed_mps: float
    ascent_m: float
    descent_m: float


@dataclass
class ConversionSummary:
    platform: str
    points_total: int
    points_kept: int
    points_removed: int
    points_without_time: int
    timestamps_fixed: int
    speed_source: str
    raw_speed_unit: str
    start_time_utc: dt.datetime
    end_time_utc: dt.datetime
    total_elapsed_s: float
    total_distance_m: float
    ascent_m: float
    descent_m: float
    max_speed_kmh: float
    avg_speed_elapsed_kmh: float
    avg_speed_moving_kmh: float
    moving_time_s: float
    speed_smooth_sec: float
    moving_threshold_kmh: float
    run_segments: int
    lift_segments: int
    transition_segments: int
    laps_written: int
    events_written: int
    output_path: str


@dataclass(frozen=True)
class FieldDef:
    num: int
    size: int
    base_type: int


class BaseType:
    ENUM = 0x00
    SINT8 = 0x01
    UINT8 = 0x02
    SINT16 = 0x83
    UINT16 = 0x84
    SINT32 = 0x85
    UINT32 = 0x86
    STRING = 0x07
    FLOAT32 = 0x88
    FLOAT64 = 0x89
    UINT8Z = 0x0A
    UINT16Z = 0x8B
    UINT32Z = 0x8C
    BYTE = 0x0D
    SINT64 = 0x8E
    UINT64 = 0x8F
    UINT64Z = 0x90


INVALID_BY_BASE: Dict[int, int] = {
    BaseType.ENUM: 0xFF,
    BaseType.SINT8: 0x7F,
    BaseType.UINT8: 0xFF,
    BaseType.SINT16: 0x7FFF,
    BaseType.UINT16: 0xFFFF,
    BaseType.SINT32: 0x7FFFFFFF,
    BaseType.UINT32: 0xFFFFFFFF,
    BaseType.UINT8Z: 0x00,
    BaseType.UINT16Z: 0x0000,
    BaseType.UINT32Z: 0x00000000,
    BaseType.BYTE: 0xFF,
}


def crc16_fit(data: bytes, init_crc: int = 0) -> int:
    """Compute FIT CRC16."""
    crc = init_crc & 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


class FitWriter:
    """Minimal FIT binary writer for activity files."""

    def __init__(self, protocol_version: int = 0x10, profile_version: int = 0x21A5):
        self.protocol_version = protocol_version
        self.profile_version = profile_version
        self.data = bytearray()
        self.definitions: Dict[int, Tuple[int, Tuple[FieldDef, ...]]] = {}

    def write_definition(self, local_num: int, global_num: int, fields: Sequence[FieldDef]) -> None:
        if not 0 <= local_num <= 15:
            raise FitError(f"invalid local message number: {local_num}")
        field_tuple = tuple(fields)
        header = 0x40 | local_num
        self.data.append(header)
        self.data.append(0x00)  # reserved
        self.data.append(0x00)  # little-endian architecture
        self.data.extend(struct.pack("<H", global_num))
        self.data.append(len(field_tuple))
        for f in field_tuple:
            self.data.extend(bytes((f.num, f.size, f.base_type)))
        self.definitions[local_num] = (global_num, field_tuple)

    def write_data(self, local_num: int, values: Dict[int, Optional[int]]) -> None:
        if local_num not in self.definitions:
            raise FitError(f"local message {local_num} has no definition")
        _, fields = self.definitions[local_num]
        self.data.append(local_num & 0x0F)
        for f in fields:
            value = values.get(f.num)
            self.data.extend(_encode_field_value(f, value))

    def to_bytes(self) -> bytes:
        data_size = len(self.data)
        header = bytearray()
        header.append(14)  # header size
        header.append(self.protocol_version)
        header.extend(struct.pack("<H", self.profile_version))
        header.extend(struct.pack("<I", data_size))
        header.extend(b".FIT")
        header_crc = crc16_fit(bytes(header))
        header.extend(struct.pack("<H", header_crc))
        file_wo_crc = bytes(header) + bytes(self.data)
        file_crc = crc16_fit(file_wo_crc[14:], init_crc=0)
        return file_wo_crc + struct.pack("<H", file_crc)


def _encode_field_value(field: FieldDef, value: Optional[int]) -> bytes:
    bt = field.base_type
    size = field.size

    if bt == BaseType.STRING:
        if value is None:
            return b"\x00" * size
        if not isinstance(value, (bytes, bytearray)):
            raise FitError("string fields must be bytes")
        raw = bytes(value[: size - 1]) + b"\x00"
        return raw.ljust(size, b"\x00")

    if value is None:
        invalid = INVALID_BY_BASE.get(bt)
        if invalid is None:
            raise FitError(f"unsupported base type for invalid value: {bt:#x}")
        return _pack_numeric(bt, invalid, size)

    return _pack_numeric(bt, value, size)


def _pack_numeric(base_type: int, value: int, size: int) -> bytes:
    _ = size
    if base_type in (BaseType.ENUM, BaseType.UINT8, BaseType.UINT8Z, BaseType.BYTE):
        return struct.pack("<B", value & 0xFF)
    if base_type == BaseType.SINT8:
        return struct.pack("<b", int(value))
    if base_type in (BaseType.UINT16, BaseType.UINT16Z):
        return struct.pack("<H", value & 0xFFFF)
    if base_type == BaseType.SINT16:
        return struct.pack("<h", int(value))
    if base_type in (BaseType.UINT32, BaseType.UINT32Z):
        return struct.pack("<I", value & 0xFFFFFFFF)
    if base_type == BaseType.SINT32:
        return struct.pack("<i", int(value))
    if base_type == BaseType.FLOAT32:
        return struct.pack("<f", float(value))
    if base_type == BaseType.FLOAT64:
        return struct.pack("<d", float(value))
    if base_type in (BaseType.UINT64, BaseType.UINT64Z):
        return struct.pack("<Q", int(value))
    if base_type == BaseType.SINT64:
        return struct.pack("<q", int(value))
    raise FitError(f"unsupported base type: {base_type:#x}")


def parse_gpx(path: Path) -> Tuple[List[TrackPoint], int]:
    """Parse GPX track points and return points plus count of points without time."""
    tree = ET.parse(path)
    root = tree.getroot()
    ns = {
        "gpx": "http://www.topografix.com/GPX/1/1",
        "gte": "http://www.gpstrackeditor.com/xmlschemas/General/1",
    }

    points: List[TrackPoint] = []
    skipped_no_time = 0
    for trkpt in root.findall(".//gpx:trkpt", ns):
        lat_txt = trkpt.get("lat")
        lon_txt = trkpt.get("lon")
        if lat_txt is None or lon_txt is None:
            continue
        try:
            lat = float(lat_txt)
            lon = float(lon_txt)
        except ValueError:
            continue

        time_text = _text_or_none(trkpt.find("gpx:time", ns))
        if not time_text:
            skipped_no_time += 1
            continue
        parsed = dt.datetime.fromisoformat(time_text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        time_utc = parsed.astimezone(dt.timezone.utc)

        point = TrackPoint(lat=lat, lon=lon, time_utc=time_utc)
        point.ele_m = _float_or_none(_text_or_none(trkpt.find("gpx:ele", ns)))
        point.hdop = _float_or_none(_text_or_none(trkpt.find("gpx:hdop", ns)))
        point.vdop = _float_or_none(_text_or_none(trkpt.find("gpx:vdop", ns)))
        gps_ext = trkpt.find("gpx:extensions/gte:gps", ns)
        if gps_ext is not None:
            point.speed_mps_raw = _float_or_none(gps_ext.get("speed"))
            point.azimuth_deg = _float_or_none(gps_ext.get("azimuth"))
        points.append(point)

    return points, skipped_no_time


def preprocess_points(
    points: List[TrackPoint],
    speed_source: str,
    raw_speed_unit: str = "auto",
    max_speed_kmh: float = 50.0,
    speed_smooth_sec: float = 0.0,
    max_jump_speed_mps: float = 95.0,
) -> Tuple[List[TrackPoint], int, int, str]:
    """Fix timestamps, drop anomalous points, and compute distance/speed."""
    if not points:
        return [], 0, 0, "mps"

    points_sorted = sorted(points, key=lambda p: p.time_utc)
    timestamps_fixed = _fix_monotonic_timestamps(points_sorted)

    cleaned: List[TrackPoint] = [points_sorted[0]]
    removed = 0
    for p in points_sorted[1:]:
        if not _is_valid_lat_lon(p.lat, p.lon):
            removed += 1
            continue
        prev = cleaned[-1]
        dt_s = (p.time_utc - prev.time_utc).total_seconds()
        if dt_s <= 0:
            removed += 1
            continue
        d_m = haversine_m(prev.lat, prev.lon, p.lat, p.lon)
        inst_speed = d_m / dt_s
        if d_m > 30 and inst_speed > max_jump_speed_mps:
            removed += 1
            continue
        cleaned.append(p)

    resolved_raw_speed_unit = _resolve_raw_speed_unit(cleaned, raw_speed_unit)
    _compute_distance_and_speed(
        cleaned,
        speed_source=speed_source,
        raw_speed_unit=resolved_raw_speed_unit,
        max_speed_mps=max_speed_kmh / 3.6,
    )
    if speed_smooth_sec > 0:
        _smooth_point_speeds(cleaned, speed_smooth_sec=speed_smooth_sec, max_speed_mps=max_speed_kmh / 3.6)
    return cleaned, timestamps_fixed, removed, resolved_raw_speed_unit


def _compute_distance_and_speed(
    points: List[TrackPoint],
    speed_source: str,
    raw_speed_unit: str,
    max_speed_mps: float,
) -> None:
    if not points:
        return
    points[0].distance_m = 0.0
    first_speed_raw = points[0].speed_mps_raw if points[0].speed_mps_raw is not None else 0.0
    first_speed = _raw_speed_to_mps(first_speed_raw, raw_speed_unit)
    points[0].speed_mps = min(max(0.0, first_speed), max_speed_mps)

    cumulative = 0.0
    for idx in range(1, len(points)):
        prev = points[idx - 1]
        curr = points[idx]
        dt_s = max((curr.time_utc - prev.time_utc).total_seconds(), 0.001)
        step_distance = haversine_m(prev.lat, prev.lon, curr.lat, curr.lon)
        cumulative += step_distance
        curr.distance_m = cumulative

        raw_speed = (
            _raw_speed_to_mps(curr.speed_mps_raw, raw_speed_unit)
            if curr.speed_mps_raw is not None
            else None
        )
        recomputed = step_distance / dt_s
        if recomputed > max_speed_mps:
            recomputed = max_speed_mps
        if raw_speed is not None and raw_speed > max_speed_mps:
            raw_speed = recomputed
        if speed_source == "raw":
            curr.speed_mps = raw_speed if raw_speed is not None else recomputed
        elif speed_source == "recompute":
            curr.speed_mps = recomputed
        else:  # fused
            if raw_speed is None:
                curr.speed_mps = recomputed
            elif raw_speed > 65 and recomputed < 40:
                curr.speed_mps = recomputed
            else:
                curr.speed_mps = raw_speed


def _resolve_raw_speed_unit(points: Sequence[TrackPoint], requested: str) -> str:
    if requested in ("mps", "kmh"):
        return requested
    values = [p.speed_mps_raw for p in points if p.speed_mps_raw is not None and p.speed_mps_raw > 0]
    if not values:
        return "mps"
    values_sorted = sorted(values)
    p95 = values_sorted[int((len(values_sorted) - 1) * 0.95)]
    vmax = values_sorted[-1]
    if vmax > 75.0 or p95 > 45.0:
        return "kmh"
    return "mps"


def _raw_speed_to_mps(raw_speed: Optional[float], raw_speed_unit: str) -> Optional[float]:
    if raw_speed is None:
        return None
    speed = max(0.0, raw_speed)
    if raw_speed_unit == "kmh":
        return speed / 3.6
    return speed


def _smooth_point_speeds(points: Sequence[TrackPoint], speed_smooth_sec: float, max_speed_mps: float) -> None:
    if len(points) < 2 or speed_smooth_sec <= 0:
        return
    half_window = speed_smooth_sec / 2.0
    times = [p.time_utc.timestamp() for p in points]
    values = [max(0.0, p.speed_mps or 0.0) for p in points]
    smoothed: List[float] = [0.0] * len(points)

    left = 0
    right = -1
    window_sum = 0.0
    window_count = 0

    for idx, t_center in enumerate(times):
        while right + 1 < len(points) and times[right + 1] - t_center <= half_window:
            right += 1
            window_sum += values[right]
            window_count += 1
        while left < len(points) and t_center - times[left] > half_window:
            window_sum -= values[left]
            window_count -= 1
            left += 1
        mean_speed = window_sum / window_count if window_count > 0 else values[idx]
        smoothed[idx] = min(max(mean_speed, 0.0), max_speed_mps)

    for idx, point in enumerate(points):
        point.speed_mps = smoothed[idx]


def segment_ski_activity(points: Sequence[TrackPoint]) -> List[Segment]:
    if len(points) < 2:
        return []
    intervals = _build_intervals(points)
    labels = [_classify_interval(iv) for iv in intervals]
    segments = _labels_to_segments(labels)
    return _merge_short_segments(segments, points)


def _build_intervals(points: Sequence[TrackPoint]) -> List[IntervalFeatures]:
    intervals: List[IntervalFeatures] = []
    for idx in range(1, len(points)):
        p0 = points[idx - 1]
        p1 = points[idx]
        dt_s = max((p1.time_utc - p0.time_utc).total_seconds(), 0.001)
        d_m = max(p1.distance_m - p0.distance_m, 0.0)
        dz_m = 0.0
        if p0.ele_m is not None and p1.ele_m is not None:
            dz_m = p1.ele_m - p0.ele_m
        speed = p1.speed_mps if p1.speed_mps is not None else (d_m / dt_s)
        intervals.append(IntervalFeatures(distance_m=d_m, dt_s=dt_s, dz_m=dz_m, speed_mps=speed))
    return intervals


def _classify_interval(iv: IntervalFeatures) -> str:
    vertical_rate = iv.dz_m / iv.dt_s
    if iv.speed_mps < 1.2 and abs(iv.dz_m) < 0.8:
        return "transition"
    if iv.dz_m <= -1.0 and iv.speed_mps >= 3.5:
        return "run"
    if iv.dz_m >= 0.6 and vertical_rate > 0.1 and iv.speed_mps <= 15.0:
        return "lift"
    if iv.speed_mps >= 8.0 and iv.dz_m < 0:
        return "run"
    if iv.dz_m > 0 and iv.speed_mps <= 10.0:
        return "lift"
    return "transition"


def _labels_to_segments(labels: Sequence[str]) -> List[Segment]:
    if not labels:
        return []
    segments: List[Segment] = []
    start = 0
    curr = labels[0]
    for idx in range(1, len(labels)):
        if labels[idx] != curr:
            segments.append(Segment(label=curr, start_idx=start, end_idx=idx))
            start = idx
            curr = labels[idx]
    segments.append(Segment(label=curr, start_idx=start, end_idx=len(labels)))
    return segments


def _merge_short_segments(segments: List[Segment], points: Sequence[TrackPoint]) -> List[Segment]:
    if not segments:
        return segments
    min_duration = {"run": 20.0, "lift": 45.0, "transition": 12.0}
    merged = segments[:]
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for idx, seg in enumerate(merged):
            duration = _segment_duration(points, seg)
            if duration >= min_duration.get(seg.label, 10.0):
                continue
            if idx > 0 and idx < len(merged) - 1:
                left = merged[idx - 1]
                right = merged[idx + 1]
                left_dur = _segment_duration(points, left)
                right_dur = _segment_duration(points, right)
                target_idx = idx - 1 if left_dur >= right_dur else idx + 1
            elif idx > 0:
                target_idx = idx - 1
            else:
                target_idx = idx + 1
            merged = _merge_segment_into_neighbor(merged, idx, target_idx)
            changed = True
            break

    out: List[Segment] = []
    for seg in merged:
        if out and out[-1].label == seg.label and out[-1].end_idx == seg.start_idx:
            out[-1] = Segment(label=out[-1].label, start_idx=out[-1].start_idx, end_idx=seg.end_idx)
        else:
            out.append(seg)
    return out


def _segment_duration(points: Sequence[TrackPoint], seg: Segment) -> float:
    start_pt = points[max(seg.start_idx, 0)]
    end_pt = points[min(seg.end_idx, len(points) - 1)]
    return max((end_pt.time_utc - start_pt.time_utc).total_seconds(), 0.0)


def _merge_segment_into_neighbor(segments: List[Segment], src_idx: int, dst_idx: int) -> List[Segment]:
    out = segments[:]
    src = out[src_idx]
    dst = out[dst_idx]
    if dst_idx < src_idx:
        out[dst_idx] = Segment(label=dst.label, start_idx=dst.start_idx, end_idx=src.end_idx)
        del out[src_idx]
    else:
        out[dst_idx] = Segment(label=dst.label, start_idx=src.start_idx, end_idx=dst.end_idx)
        del out[src_idx]
    return out


def create_run_laps(points: Sequence[TrackPoint], segments: Sequence[Segment]) -> List[LapSummary]:
    laps: List[LapSummary] = []
    for seg in segments:
        if seg.label != "run" or seg.end_idx <= seg.start_idx:
            continue
        laps.append(_summarize_range(points, seg.start_idx, seg.end_idx))
    if not laps and len(points) >= 2:
        laps.append(_summarize_range(points, 0, len(points) - 1))
    return laps


def _summarize_range(points: Sequence[TrackPoint], start_idx: int, end_idx: int) -> LapSummary:
    start = points[start_idx]
    end = points[end_idx]
    elapsed = max((end.time_utc - start.time_utc).total_seconds(), 0.0)
    distance = max(end.distance_m - start.distance_m, 0.0)
    max_speed = 0.0
    ascent = 0.0
    descent = 0.0
    for idx in range(start_idx + 1, end_idx + 1):
        p0 = points[idx - 1]
        p1 = points[idx]
        if p1.speed_mps is not None:
            max_speed = max(max_speed, p1.speed_mps)
        if p0.ele_m is not None and p1.ele_m is not None:
            dz = p1.ele_m - p0.ele_m
            if dz > 0:
                ascent += dz
            else:
                descent += -dz
    avg_speed = distance / elapsed if elapsed > 0 else 0.0
    return LapSummary(
        start_idx=start_idx,
        end_idx=end_idx,
        elapsed_s=elapsed,
        distance_m=distance,
        avg_speed_mps=avg_speed,
        max_speed_mps=max_speed,
        ascent_m=ascent,
        descent_m=descent,
    )


def build_fit(points: Sequence[TrackPoint], segments: Sequence[Segment], laps: Sequence[LapSummary]) -> bytes:
    if len(points) < 2:
        raise FitError("need at least 2 points to build FIT")

    writer = FitWriter()

    file_id_fields = (
        FieldDef(0, 1, BaseType.ENUM),
        FieldDef(1, 2, BaseType.UINT16),
        FieldDef(2, 2, BaseType.UINT16),
        FieldDef(3, 4, BaseType.UINT32Z),
        FieldDef(4, 4, BaseType.UINT32),
    )
    device_fields = (
        FieldDef(253, 4, BaseType.UINT32),
        FieldDef(0, 1, BaseType.UINT8),
        FieldDef(1, 2, BaseType.UINT16),
        FieldDef(2, 2, BaseType.UINT16),
        FieldDef(3, 4, BaseType.UINT32Z),
        FieldDef(5, 2, BaseType.UINT16),
        FieldDef(6, 1, BaseType.UINT8),
    )
    sport_fields = (
        FieldDef(0, 1, BaseType.ENUM),
        FieldDef(1, 1, BaseType.ENUM),
    )
    event_fields = (
        FieldDef(253, 4, BaseType.UINT32),
        FieldDef(0, 1, BaseType.ENUM),
        FieldDef(1, 1, BaseType.ENUM),
    )
    record_fields = (
        FieldDef(253, 4, BaseType.UINT32),
        FieldDef(0, 4, BaseType.SINT32),
        FieldDef(1, 4, BaseType.SINT32),
        FieldDef(2, 2, BaseType.UINT16),
        FieldDef(5, 4, BaseType.UINT32),
        FieldDef(6, 2, BaseType.UINT16),
    )
    lap_fields = (
        FieldDef(253, 4, BaseType.UINT32),
        FieldDef(0, 1, BaseType.ENUM),
        FieldDef(1, 1, BaseType.ENUM),
        FieldDef(2, 4, BaseType.UINT32),
        FieldDef(3, 4, BaseType.SINT32),
        FieldDef(4, 4, BaseType.SINT32),
        FieldDef(5, 4, BaseType.SINT32),
        FieldDef(6, 4, BaseType.SINT32),
        FieldDef(7, 4, BaseType.UINT32),
        FieldDef(8, 4, BaseType.UINT32),
        FieldDef(9, 4, BaseType.UINT32),
        FieldDef(13, 2, BaseType.UINT16),
        FieldDef(14, 2, BaseType.UINT16),
        FieldDef(21, 2, BaseType.UINT16),
        FieldDef(22, 2, BaseType.UINT16),
        FieldDef(25, 1, BaseType.ENUM),
        FieldDef(26, 1, BaseType.ENUM),
    )
    session_fields = (
        FieldDef(253, 4, BaseType.UINT32),
        FieldDef(0, 1, BaseType.ENUM),
        FieldDef(1, 1, BaseType.ENUM),
        FieldDef(2, 4, BaseType.UINT32),
        FieldDef(5, 1, BaseType.ENUM),
        FieldDef(6, 1, BaseType.ENUM),
        FieldDef(7, 4, BaseType.UINT32),
        FieldDef(8, 4, BaseType.UINT32),
        FieldDef(9, 4, BaseType.UINT32),
        FieldDef(18, 2, BaseType.UINT16),
        FieldDef(19, 2, BaseType.UINT16),
        FieldDef(26, 2, BaseType.UINT16),
        FieldDef(27, 2, BaseType.UINT16),
        FieldDef(29, 2, BaseType.UINT16),
    )
    activity_fields = (
        FieldDef(253, 4, BaseType.UINT32),
        FieldDef(0, 4, BaseType.UINT32),
        FieldDef(1, 2, BaseType.UINT16),
        FieldDef(2, 1, BaseType.ENUM),
        FieldDef(3, 1, BaseType.ENUM),
        FieldDef(4, 1, BaseType.ENUM),
    )

    writer.write_definition(local_num=0, global_num=0, fields=file_id_fields)
    writer.write_definition(local_num=1, global_num=23, fields=device_fields)
    writer.write_definition(local_num=2, global_num=12, fields=sport_fields)
    writer.write_definition(local_num=3, global_num=21, fields=event_fields)
    writer.write_definition(local_num=4, global_num=20, fields=record_fields)
    writer.write_definition(local_num=5, global_num=19, fields=lap_fields)
    writer.write_definition(local_num=6, global_num=18, fields=session_fields)
    writer.write_definition(local_num=7, global_num=34, fields=activity_fields)

    start = points[0]
    end = points[-1]
    start_fit_ts = fit_timestamp(start.time_utc)
    end_fit_ts = fit_timestamp(end.time_utc)
    serial = serial_from_points(points)

    writer.write_data(0, {0: 4, 1: 255, 2: 1, 3: serial, 4: start_fit_ts})
    writer.write_data(1, {253: start_fit_ts, 0: 0, 1: 255, 2: 1, 3: serial, 5: 100, 6: 1})
    writer.write_data(2, {0: 13, 1: 0})  # alpine_skiing
    writer.write_data(3, {253: start_fit_ts, 0: 0, 1: 0})  # timer start

    for p in points:
        writer.write_data(
            4,
            {
                253: fit_timestamp(p.time_utc),
                0: semicircles_from_degrees(p.lat),
                1: semicircles_from_degrees(p.lon),
                2: fit_altitude(p.ele_m),
                5: fit_distance(p.distance_m),
                6: fit_speed(p.speed_mps),
            },
        )

    for seg in segments[1:]:
        boundary_point = points[seg.start_idx]
        writer.write_data(3, {253: fit_timestamp(boundary_point.time_utc), 0: 0, 1: 3})  # timer marker

    for lap in laps:
        p0 = points[lap.start_idx]
        p1 = points[lap.end_idx]
        writer.write_data(
            5,
            {
                253: fit_timestamp(p1.time_utc),
                0: 9,
                1: 1,
                2: fit_timestamp(p0.time_utc),
                3: semicircles_from_degrees(p0.lat),
                4: semicircles_from_degrees(p0.lon),
                5: semicircles_from_degrees(p1.lat),
                6: semicircles_from_degrees(p1.lon),
                7: fit_duration_ms(lap.elapsed_s),
                8: fit_duration_ms(lap.elapsed_s),
                9: fit_distance(lap.distance_m),
                13: fit_speed(lap.avg_speed_mps),
                14: fit_speed(lap.max_speed_mps),
                21: fit_elevation_gain(lap.ascent_m),
                22: fit_elevation_gain(lap.descent_m),
                25: 13,
                26: 0,
            },
        )

    total_elapsed = max((end.time_utc - start.time_utc).total_seconds(), 0.0)
    total_distance = max(end.distance_m - start.distance_m, 0.0)
    total_ascent, total_descent = compute_total_climb(points)
    avg_speed = total_distance / total_elapsed if total_elapsed > 0 else 0.0
    max_speed = max((p.speed_mps or 0.0) for p in points)

    writer.write_data(
        6,
        {
            253: end_fit_ts,
            0: 8,
            1: 1,
            2: start_fit_ts,
            5: 13,
            6: 0,
            7: fit_duration_ms(total_elapsed),
            8: fit_duration_ms(total_elapsed),
            9: fit_distance(total_distance),
            18: fit_speed(avg_speed),
            19: fit_speed(max_speed),
            26: fit_elevation_gain(total_ascent),
            27: fit_elevation_gain(total_descent),
            29: len(laps),
        },
    )
    writer.write_data(
        7,
        {
            253: end_fit_ts,
            0: fit_duration_ms(total_elapsed),
            1: 1,
            2: 0,
            3: 26,
            4: 1,
        },
    )
    writer.write_data(3, {253: end_fit_ts, 0: 0, 1: 1})  # timer stop

    return writer.to_bytes()


def summarize(
    platform: str,
    points_total: int,
    points_without_time: int,
    points: Sequence[TrackPoint],
    segments: Sequence[Segment],
    laps: Sequence[LapSummary],
    speed_source: str,
    raw_speed_unit: str,
    speed_smooth_sec: float,
    moving_threshold_kmh: float,
    timestamps_fixed: int,
    points_removed: int,
    output_path: Path,
) -> ConversionSummary:
    total_ascent, total_descent = compute_total_climb(points)
    start_time = points[0].time_utc
    end_time = points[-1].time_utc
    elapsed = max((end_time - start_time).total_seconds(), 0.0)
    run_count = sum(1 for s in segments if s.label == "run")
    lift_count = sum(1 for s in segments if s.label == "lift")
    transition_count = sum(1 for s in segments if s.label == "transition")
    max_speed_kmh = max((p.speed_mps or 0.0) * 3.6 for p in points)
    avg_speed_elapsed_kmh = (points[-1].distance_m / elapsed) * 3.6 if elapsed > 0 else 0.0
    avg_speed_moving_kmh, moving_time_s = compute_moving_average_speed(points, moving_threshold_kmh)
    return ConversionSummary(
        platform=platform,
        points_total=points_total,
        points_kept=len(points),
        points_removed=points_removed,
        points_without_time=points_without_time,
        timestamps_fixed=timestamps_fixed,
        speed_source=speed_source,
        raw_speed_unit=raw_speed_unit,
        start_time_utc=start_time,
        end_time_utc=end_time,
        total_elapsed_s=elapsed,
        total_distance_m=points[-1].distance_m if points else 0.0,
        ascent_m=total_ascent,
        descent_m=total_descent,
        max_speed_kmh=max_speed_kmh,
        avg_speed_elapsed_kmh=avg_speed_elapsed_kmh,
        avg_speed_moving_kmh=avg_speed_moving_kmh,
        moving_time_s=moving_time_s,
        speed_smooth_sec=speed_smooth_sec,
        moving_threshold_kmh=moving_threshold_kmh,
        run_segments=run_count,
        lift_segments=lift_count,
        transition_segments=transition_count,
        laps_written=len(laps),
        events_written=2 + len(laps) + max(0, len(segments) - 1),
        output_path=str(output_path),
    )


def convert_gpx_to_fit(
    input_path: Path,
    output_path: Path,
    platform: str = "garmin",
    speed_source: str = "raw",
    raw_speed_unit: str = "auto",
    max_speed_kmh: float = 50.0,
    speed_smooth_sec: float = 0.0,
    moving_threshold_kmh: float = 1.0,
) -> ConversionSummary:
    parsed_points, skipped_no_time = parse_gpx(input_path)
    points_total = len(parsed_points) + skipped_no_time
    if len(parsed_points) < 2:
        raise FitError("GPX has fewer than 2 timed track points")

    points, timestamps_fixed, points_removed, resolved_raw_speed_unit = preprocess_points(
        parsed_points,
        speed_source=speed_source,
        raw_speed_unit=raw_speed_unit,
        max_speed_kmh=max_speed_kmh,
        speed_smooth_sec=speed_smooth_sec,
    )
    if len(points) < 2:
        raise FitError("not enough valid points after filtering")

    segments = segment_ski_activity(points)
    laps = create_run_laps(points, segments)
    fit_bytes = build_fit(points, segments, laps)
    output_path.write_bytes(fit_bytes)

    return summarize(
        points_total=points_total,
        platform=platform,
        points_without_time=skipped_no_time,
        points=points,
        segments=segments,
        laps=laps,
        speed_source=speed_source,
        raw_speed_unit=resolved_raw_speed_unit,
        speed_smooth_sec=speed_smooth_sec,
        moving_threshold_kmh=moving_threshold_kmh,
        timestamps_fixed=timestamps_fixed,
        points_removed=points_removed,
        output_path=output_path,
    )


def print_summary(summary: ConversionSummary) -> None:
    print(
        json.dumps(
            {
                "status": "ok",
                "output": summary.output_path,
                "platform": summary.platform,
                "points_total": summary.points_total,
                "points_kept": summary.points_kept,
                "points_removed": summary.points_removed,
                "points_without_time": summary.points_without_time,
                "timestamps_fixed": summary.timestamps_fixed,
                "speed_source": summary.speed_source,
                "raw_speed_unit": summary.raw_speed_unit,
                "start_time_utc": summary.start_time_utc.isoformat(),
                "end_time_utc": summary.end_time_utc.isoformat(),
                "elapsed_s": round(summary.total_elapsed_s, 3),
                "distance_km": round(summary.total_distance_m / 1000.0, 3),
                "ascent_m": round(summary.ascent_m, 1),
                "descent_m": round(summary.descent_m, 1),
                "max_speed_kmh": round(summary.max_speed_kmh, 3),
                "avg_speed_elapsed_kmh": round(summary.avg_speed_elapsed_kmh, 3),
                "avg_speed_moving_kmh": round(summary.avg_speed_moving_kmh, 3),
                "moving_time_h": round(summary.moving_time_s / 3600.0, 3),
                "speed_smooth_sec": round(summary.speed_smooth_sec, 3),
                "moving_threshold_kmh": round(summary.moving_threshold_kmh, 3),
                "segments": {
                    "run": summary.run_segments,
                    "lift": summary.lift_segments,
                    "transition": summary.transition_segments,
                },
                "laps_written": summary.laps_written,
                "events_written": summary.events_written,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def fit_timestamp(ts_utc: dt.datetime) -> int:
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=dt.timezone.utc)
    delta = ts_utc.astimezone(dt.timezone.utc) - FIT_EPOCH
    return int(delta.total_seconds())


def fit_duration_ms(seconds: float) -> int:
    return max(0, int(round(seconds * 1000.0)))


def fit_distance(distance_m: Optional[float]) -> int:
    if distance_m is None:
        return 0
    return max(0, int(round(distance_m * 100.0)))


def fit_speed(speed_mps: Optional[float]) -> int:
    if speed_mps is None:
        return 0
    return max(0, int(round(speed_mps * 1000.0)))


def fit_altitude(ele_m: Optional[float]) -> int:
    if ele_m is None:
        return 0xFFFF
    raw = int(round((ele_m + 500.0) * 5.0))
    return min(max(raw, 0), 0xFFFE)


def fit_elevation_gain(elevation_m: Optional[float]) -> int:
    if elevation_m is None:
        return 0
    return min(max(int(round(elevation_m)), 0), 0xFFFE)


def semicircles_from_degrees(degrees: float) -> int:
    return int(round(degrees * (2**31) / 180.0))


def serial_from_points(points: Sequence[TrackPoint]) -> int:
    sample = (
        f"{points[0].time_utc.isoformat()}:"
        f"{points[-1].time_utc.isoformat()}:"
        f"{len(points)}"
    ).encode("utf-8")
    digest = hashlib.sha1(sample).digest()
    return int.from_bytes(digest[:4], "little")


def compute_total_climb(points: Sequence[TrackPoint]) -> Tuple[float, float]:
    ascent = 0.0
    descent = 0.0
    for idx in range(1, len(points)):
        p0 = points[idx - 1]
        p1 = points[idx]
        if p0.ele_m is None or p1.ele_m is None:
            continue
        dz = p1.ele_m - p0.ele_m
        if dz > 0:
            ascent += dz
        else:
            descent += -dz
    return ascent, descent


def compute_moving_average_speed(points: Sequence[TrackPoint], moving_threshold_kmh: float) -> Tuple[float, float]:
    if len(points) < 2:
        return 0.0, 0.0
    moving_distance_m = 0.0
    moving_time_s = 0.0
    threshold_mps = moving_threshold_kmh / 3.6
    for idx in range(1, len(points)):
        prev = points[idx - 1]
        curr = points[idx]
        dt_s = (curr.time_utc - prev.time_utc).total_seconds()
        if dt_s <= 0:
            continue
        speed_mps = curr.speed_mps or 0.0
        if speed_mps < threshold_mps:
            continue
        step_dist = max(curr.distance_m - prev.distance_m, 0.0)
        moving_distance_m += step_dist
        moving_time_s += dt_s
    if moving_time_s <= 0:
        return 0.0, 0.0
    return (moving_distance_m / moving_time_s) * 3.6, moving_time_s


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = lat2_r - lat1_r
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return radius * c


def _fix_monotonic_timestamps(points: Sequence[TrackPoint]) -> int:
    fixed = 0
    for idx in range(1, len(points)):
        if points[idx].time_utc <= points[idx - 1].time_utc:
            points[idx].time_utc = points[idx - 1].time_utc + dt.timedelta(milliseconds=1)
            fixed += 1
    return fixed


def _is_valid_lat_lon(lat: float, lon: float) -> bool:
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def _text_or_none(node: Optional[ET.Element]) -> Optional[str]:
    if node is None or node.text is None:
        return None
    text = node.text.strip()
    return text if text else None


def _float_or_none(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def resolve_processing_options(
    platform: str,
    speed_source: Optional[str],
    raw_speed_unit: Optional[str],
    max_speed_kmh: Optional[float],
    speed_smooth_sec: Optional[float],
    moving_threshold_kmh: Optional[float],
) -> Tuple[str, str, float, float, float]:
    if platform == "strava":
        default_speed_source = "recompute"
        default_raw_unit = "auto"
        default_max_speed_kmh = 55.0
        default_smooth_sec = 5.0
        default_moving_threshold_kmh = 2.6
    else:
        default_speed_source = "raw"
        default_raw_unit = "auto"
        default_max_speed_kmh = 50.0
        default_smooth_sec = 0.0
        default_moving_threshold_kmh = 1.0

    return (
        speed_source if speed_source is not None else default_speed_source,
        raw_speed_unit if raw_speed_unit is not None else default_raw_unit,
        max_speed_kmh if max_speed_kmh is not None else default_max_speed_kmh,
        speed_smooth_sec if speed_smooth_sec is not None else default_smooth_sec,
        moving_threshold_kmh if moving_threshold_kmh is not None else default_moving_threshold_kmh,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert GPX to FIT with ski-oriented segmentation.")
    parser.add_argument("--input", required=True, type=Path, help="Path to GPX input file.")
    parser.add_argument("--output", required=True, type=Path, help="Path to FIT output file.")
    parser.add_argument("--sport", default="skiing", choices=["skiing"], help="Activity sport type.")
    parser.add_argument("--platform", default="garmin", choices=["garmin", "strava"], help="Target platform preset.")
    parser.add_argument(
        "--speed-source",
        default=None,
        choices=["raw", "recompute", "fused"],
        help="Speed source: raw GPX speed, recomputed, or fused.",
    )
    parser.add_argument(
        "--raw-speed-unit",
        default=None,
        choices=["auto", "mps", "kmh"],
        help="Unit of GPX extension speed values. auto infers from distribution.",
    )
    parser.add_argument(
        "--max-speed-kmh",
        default=None,
        type=float,
        help="Maximum speed cap (km/h) used to suppress raw speed spikes.",
    )
    parser.add_argument(
        "--speed-smooth-sec",
        default=None,
        type=float,
        help="Centered smoothing window in seconds for speed post-processing.",
    )
    parser.add_argument(
        "--moving-threshold-kmh",
        default=None,
        type=float,
        help="Threshold used for moving-speed statistics in summary output.",
    )
    parser.add_argument(
        "--tz-mode",
        default="preserve_offset",
        choices=["preserve_offset"],
        help="Timezone handling mode. preserve_offset converts GPX timestamps to UTC while preserving instant.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if not args.input.exists():
            print(
                json.dumps(
                    {"status": "error", "code": "INPUT_NOT_FOUND", "path": str(args.input)},
                    ensure_ascii=False,
                )
            )
            return EXIT_IO_ERROR

        speed_source, raw_speed_unit, max_speed_kmh, speed_smooth_sec, moving_threshold_kmh = resolve_processing_options(
            platform=args.platform,
            speed_source=args.speed_source,
            raw_speed_unit=args.raw_speed_unit,
            max_speed_kmh=args.max_speed_kmh,
            speed_smooth_sec=args.speed_smooth_sec,
            moving_threshold_kmh=args.moving_threshold_kmh,
        )

        summary = convert_gpx_to_fit(
            args.input,
            args.output,
            platform=args.platform,
            speed_source=speed_source,
            raw_speed_unit=raw_speed_unit,
            max_speed_kmh=max_speed_kmh,
            speed_smooth_sec=speed_smooth_sec,
            moving_threshold_kmh=moving_threshold_kmh,
        )
        print_summary(summary)
        return EXIT_OK
    except ET.ParseError as exc:
        print(json.dumps({"status": "error", "code": "PARSE_GPX_FAILED", "detail": str(exc)}, ensure_ascii=False))
        return EXIT_PARSE_ERROR
    except FitError as exc:
        print(json.dumps({"status": "error", "code": "ENCODE_FAILED", "detail": str(exc)}, ensure_ascii=False))
        return EXIT_ENCODE_ERROR
    except OSError as exc:
        print(json.dumps({"status": "error", "code": "IO_FAILED", "detail": str(exc)}, ensure_ascii=False))
        return EXIT_IO_ERROR
    except Exception as exc:  # pragma: no cover
        print(json.dumps({"status": "error", "code": "UNKNOWN", "detail": str(exc)}, ensure_ascii=False))
        return EXIT_ENCODE_ERROR


if __name__ == "__main__":
    sys.exit(main())
