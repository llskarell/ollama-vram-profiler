import csv
import tempfile
import unittest
from pathlib import Path

from vram_profiler.reporter import recommend, summarize, to_markdown, write_reports
from vram_profiler.schemas import Record


def rec(ctx=2048, **kw):
    base = dict(model="m", flash_attention=True, kv_cache_type="q8_0", num_ctx=ctx,
                prompt="p.txt", applied_flash="on", applied_kv="q8_0")
    return Record(**{**base, **kw})


class ReporterTest(unittest.TestCase):
    def test_cold_and_warm_are_separated(self):
        row = summarize([
            rec(ttft_s=5.0, tokens_per_s=10.0, peak_vram_mb=100),
            rec(phase="warm", ttft_s=1.0, tokens_per_s=20.0, peak_vram_mb=120),
            rec(phase="warm", ttft_s=2.0, tokens_per_s=30.0, peak_vram_mb=110),
        ])[0]
        self.assertEqual(
            (row["cold_ttft_s"], row["warm_ttft_s"], row["tokens_per_s"], row["peak_vram_mb"]),
            (5.0, 1.5, 25.0, 120))

    def test_recommend_excludes_failed_and_unapplied(self):
        rows = summarize([
            rec(2048), rec(4096), rec(4096, phase="warm", status="oom"),
            rec(8192, status="cpu_offload"), rec(16384, applied_kv="f16"),
        ])
        self.assertEqual([r["num_ctx"] for r in recommend(rows)], [2048])

    def test_unknown_is_not_reported_as_verified(self):
        self.assertEqual(summarize([rec(applied_kv="unknown")])[0]["verified"], "unknown")

    def test_empty_values_and_pipes(self):
        text = to_markdown([rec(status="error", error="a|b\nc")])
        self.assertIn("a\\|b c", text)
        self.assertIn("ok인 케이스가 없습니다", text)

    def test_write_files(self):
        with tempfile.TemporaryDirectory() as d:
            write_reports(Path(d), [rec(), rec(phase="warm")])
            with open(Path(d) / "metrics.csv", encoding="utf-8-sig", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            self.assertTrue((Path(d) / "summary.md").exists())


if __name__ == "__main__":
    unittest.main()
