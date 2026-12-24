"""명령행 진입점."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .reporter import load_records, write_reports
from .runner import run_matrix
from .schemas import load_config, validate


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vram-profiler", description="Ollama VRAM 프로파일러")
    p.add_argument("-c", "--config", default="configs/default.yaml")
    p.add_argument("-o", "--output", default="results")
    p.add_argument("--model", action="append", help="설정의 models 대신 사용 (반복 가능)")
    p.add_argument("--num-ctx", type=int, nargs="+")
    p.add_argument("--dry-run", action="store_true", help="실행 예정 매트릭스만 출력")
    p.add_argument("--sample", action="store_true", help="첫 모델·최소 ctx·첫 프롬프트 1건만")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        cfg.models = args.model or cfg.models
        cfg.num_ctx = args.num_ctx or cfg.num_ctx
        if args.sample:
            cfg.models, cfg.prompts = cfg.models[:1], cfg.prompts[:1]
            cfg.num_ctx = [min(cfg.num_ctx)]
            cfg.flash_attention, cfg.kv_cache_type = [False], ["f16"]
        validate(cfg)
        cases = cfg.cases()
        if args.dry_run:
            for i, c in enumerate(cases, 1):
                note = f"  [건너뜀: {c.skip_reason}]" if c.skip_reason else ""
                print(f"{i:3d}. {c.model} fa={c.flash_attention} kv={c.kv_cache_type} "
                      f"ctx={c.num_ctx} prompt={Path(c.prompt).name}{note}")
            active = sum(not c.skip_reason for c in cases)
            print(f"실행 {active}건 x {cfg.run.warm_runs + 1}회, 건너뜀 {len(cases) - active}건")
            return 0
        out_dir = Path(args.output) / datetime.now().strftime("%Y%m%d-%H%M%S")
        interrupted = False
        try:
            run_matrix(cfg, out_dir)
        except KeyboardInterrupt:
            interrupted = True
            print("중단됨. 지금까지의 결과를 저장합니다.", file=sys.stderr)
        records = load_records(out_dir / "raw.jsonl")
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        write_reports(out_dir, records, meta)
        print(f"리포트: {out_dir / 'summary.md'}")
        if interrupted:
            return 130
        # 실행에 성공한 케이스가 하나도 없으면 실패
        return 0 if any(r.status not in ("oom", "timeout", "error", "skipped")
                        for r in records) else 1
    except (OSError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
