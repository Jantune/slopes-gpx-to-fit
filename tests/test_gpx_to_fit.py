import datetime as dt
import tempfile
import unittest
from pathlib import Path

from gpx_to_fit import (
    TrackPoint,
    convert_gpx_to_fit,
    crc16_fit,
    parse_gpx,
    preprocess_points,
    segment_ski_activity,
)


SAMPLE_GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx xmlns="http://www.topografix.com/GPX/1/1"
     xmlns:gte="http://www.gpstrackeditor.com/xmlschemas/General/1"
     version="1.1"
     creator="unit-test">
  <trk>
    <name>sample</name>
    <trkseg>
      <trkpt lat="40.0000" lon="115.0000">
        <ele>2000.0</ele>
        <time>2026-02-25T08:00:00+08:00</time>
        <extensions><gte:gps speed="1.0" azimuth="0.0"/></extensions>
      </trkpt>
      <trkpt lat="40.0001" lon="115.0001">
        <ele>2002.0</ele>
        <time>2026-02-25T08:00:05+08:00</time>
        <extensions><gte:gps speed="2.0" azimuth="30.0"/></extensions>
      </trkpt>
      <trkpt lat="40.0002" lon="115.0002">
        <ele>1995.0</ele>
        <time>2026-02-25T08:00:10+08:00</time>
        <extensions><gte:gps speed="8.0" azimuth="60.0"/></extensions>
      </trkpt>
    </trkseg>
  </trk>
</gpx>
"""


def _write_temp_gpx(content: str) -> Path:
    handle = tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False, encoding="utf-8")
    handle.write(content)
    handle.flush()
    handle.close()
    return Path(handle.name)


class TestGpxToFit(unittest.TestCase):
    def test_parse_gpx_extracts_extensions(self) -> None:
        gpx_path = _write_temp_gpx(SAMPLE_GPX)
        points, skipped = parse_gpx(gpx_path)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(points), 3)
        self.assertAlmostEqual(points[1].speed_mps_raw, 2.0)
        self.assertAlmostEqual(points[2].azimuth_deg, 60.0)
        self.assertEqual(points[0].time_utc.tzinfo, dt.timezone.utc)

    def test_segmentation_contains_lift_and_run(self) -> None:
        base = dt.datetime(2026, 2, 25, 0, 0, 0, tzinfo=dt.timezone.utc)
        pts = []
        lat = 40.0
        lon = 115.0
        ele = 1800.0
        for i in range(30):
            p = TrackPoint(
                lat=lat + i * 0.00003,
                lon=lon + i * 0.00003,
                ele_m=ele + i * 1.6,
                time_utc=base + dt.timedelta(seconds=5 * i),
                speed_mps_raw=3.0,
            )
            pts.append(p)
        for i in range(30, 80):
            p = TrackPoint(
                lat=lat + i * 0.00004,
                lon=lon + i * 0.00005,
                ele_m=(ele + 30 * 1.6) - (i - 30) * 2.2,
                time_utc=base + dt.timedelta(seconds=5 * i),
                speed_mps_raw=12.0,
            )
            pts.append(p)

        clean, _, _, _ = preprocess_points(pts, speed_source="raw")
        segments = segment_ski_activity(clean)
        labels = {s.label for s in segments}
        self.assertIn("lift", labels)
        self.assertIn("run", labels)

    def test_end_to_end_fit_has_valid_header_and_crc(self) -> None:
        gpx_path = _write_temp_gpx(SAMPLE_GPX)
        out_fit = Path(tempfile.NamedTemporaryFile(suffix=".fit", delete=False).name)
        summary = convert_gpx_to_fit(gpx_path, out_fit, speed_source="raw")

        self.assertTrue(out_fit.exists())
        self.assertGreater(summary.points_kept, 1)

        raw = out_fit.read_bytes()
        self.assertGreater(len(raw), 20)
        self.assertEqual(raw[0], 14)
        self.assertEqual(raw[8:12], b".FIT")

        header_crc = int.from_bytes(raw[12:14], "little")
        self.assertEqual(header_crc, crc16_fit(raw[:12]))

        data_size = int.from_bytes(raw[4:8], "little")
        self.assertEqual(data_size, len(raw) - 14 - 2)

        data_crc = int.from_bytes(raw[-2:], "little")
        self.assertEqual(data_crc, crc16_fit(raw[14:-2]))


if __name__ == "__main__":
    unittest.main()
