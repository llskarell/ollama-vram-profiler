"""CSV와 Markdown 리포트."""
from __future__ import annotations

import csv
import json
from dataclasses import fields
from pathlib import Path
from statistics import median

from .schemas import Record

# 뒤로 갈수록 나쁜 상태
SEVERITY = ["ok", "cpu_offload", "ctx_clamped", "truncated", "timeout", "error", "oom", "skipped"]


def load_records(path: Path) -> list[Record]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Record(**json.loads(line)) for line in lines if line.strip()]


def _median(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def summarize(records: list[Record]) -> list[dict]:
    groups: dict[tuple, list[Record]] = {}
    for r in records:
        groups.setdefault(
            (r.model, r.prompt, r.num_ctx, r.flash_attention, r.kv_cache_type), []).append(r)
    rows = []
    for (model, prompt, ctx, flash, kv), rs in groups.items():
        cold = [r for r in rs if r.phase == "cold"]
        warm = [r for r in rs if r.phase == "warm"]
        status = max((r.status for r in rs), key=SEVERITY.index)
        peaks = [r.peak_vram_mb for r in rs if r.peak_vram_mb is not None]
        if status == "skipped":
            verified = None
        else:
            last = rs[-1]
            flash_want = "on" if flash else "off"
            if last.applied_flash == "unknown" or last.applied_kv == "unknown":
                verified = "unknown"
            elif (last.applied_flash, last.applied_kv) == (flash_want, kv):
                verified = "yes"
            else:
                verified = f"NO (fa={last.applied_flash}, kv={last.applied_kv})"
        rows.append({
            "model": model, "prompt": prompt, "num_ctx": ctx,
            "flash_attention": flash, "kv_cache_type": kv,
            "status": status, "verified": verified,
            "runs": 0 if status == "skipped" else len(rs),
            "peak_vram_mb": max(peaks) if peaks else None,
            "baseline_vram_mb": rs[0].baseline_vram_mb,
            "cold_ttft_s": _median(r.ttft_s for r in cold),
            "warm_ttft_s": _median(r.ttft_s for r in warm),
            # 웜 런이 있으면 웜 런만 사용
            "tokens_per_s": _median(r.tokens_per_s for r in (warm or cold)),
        })
    return rows


def recommend(rows: list[dict]) -> list[dict]:
    """모델·프롬프트별로 ok인 케이스 중 num_ctx가 가장 크고, 같으면 tokens/s가 높은 것.

    요청한 설정이 적용되지 않은(NO) 케이스는 제외한다.
    """
    best: dict[tuple, dict] = {}
    score = lambda r: (r["num_ctx"], r["tokens_per_s"] or 0)
    for r in rows:
        if r["status"] != "ok" or str(r["verified"]).startswith("NO"):
            continue
        key = (r["model"], r["prompt"])
        if key not in best or score(r) > score(best[key]):
            best[key] = r
    return list(best.values())


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(rows: list[dict], columns: list[str]) -> list[str]:
    return ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns),
            *("| " + " | ".join(_fmt(r[c]) for c in columns) + " |" for r in rows)]


def to_markdown(records: list[Record], meta: dict | None = None) -> str:
    rows = summarize(records)
    meta = meta or {}
    gpu = meta.get("gpu") or {}
    columns = ["model", "prompt", "num_ctx", "flash_attention", "kv_cache_type", "status",
               "verified", "peak_vram_mb", "cold_ttft_s", "warm_ttft_s", "tokens_per_s"]
    out = ["# VRAM 프로파일 결과", "",
           f"- Ollama: {_fmt(meta.get('ollama_version'))}",
           f"- GPU: {_fmt(gpu.get('gpu'))} (driver {_fmt(gpu.get('driver'))})",
           f"- OS: {_fmt(meta.get('os'))}", "", "## 비교표", "",
           *_table([r for r in rows if r["status"] != "skipped"], columns),
           "", "## 권장 설정", ""]
    best = recommend(rows)
    if best:
        out += _table(best, ["model", "prompt", "num_ctx", "flash_attention",
                             "kv_cache_type", "verified", "peak_vram_mb", "tokens_per_s"])
        out += ["", "q8_0·q4_0은 출력 품질에 영향을 줄 수 있습니다. 품질은 측정하지 않습니다.",
                "verified가 unknown이면 서버 로그에서 적용 여부를 확인하세요."]
    else:
        out.append("모든 실행이 ok인 케이스가 없습니다.")
    errors = sorted({(r.status, r.error) for r in records if r.error})
    if errors:
        out += ["", "## 실패·건너뜀 사유", ""]
        out += [f"- {s}: {_fmt(e)[:300]}" for s, e in errors]
    return "\n".join(out) + "\n"


def write_reports(out_dir: Path, records: list[Record], meta: dict | None = None) -> None:
    out_dir = Path(out_dir)
    # utf-8-sig: Windows Excel에서 한글이 깨지지 않게
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[x.name for x in fields(Record)])
        writer.writeheader()
        writer.writerows(r.to_dict() for r in records)
    (out_dir / "summary.md").write_text(to_markdown(records, meta), encoding="utf-8")
