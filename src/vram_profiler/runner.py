"""매트릭스 실행."""
from __future__ import annotations

import hashlib
import http.client
import json
import platform
import re
import time
import uuid
from itertools import groupby
from pathlib import Path

from .monitor import Sampler, detect_backend
from .schemas import Case, Config, Record
from .server import ManagedServer, OllamaError, parse_applied

OOM = re.compile(
    r"out of memory|unable to allocate|failed to allocate|requires more system memory"
    r"|cudamalloc failed", re.IGNORECASE)
FAILED = ("oom", "timeout", "error")


def classify_error(message: str) -> str:
    return "oom" if OOM.search(message) else "error"


def _record(case: Case, **kw) -> Record:
    return Record(case.model, case.flash_attention, case.kv_cache_type,
                  case.num_ctx, Path(case.prompt).name, **kw)


def run_once(cfg: Config, case: Case, server: ManagedServer, backend,
             prompt: str, phase: str) -> Record:
    rec = _record(case, phase=phase)
    opts = cfg.run
    body = {
        "model": case.model,
        # 앞부분을 매번 바꿔 프롬프트 캐시가 웜 런 결과를 부풀리지 않게 한다.
        "prompt": f"[{uuid.uuid4().hex[:8]}]\n{prompt}",
        "stream": True,
        "keep_alive": "10m",
        "options": {"num_ctx": case.num_ctx, "num_predict": opts.num_predict,
                    "seed": opts.seed, "temperature": opts.temperature},
    }
    offset = server.log_size()
    sampler = Sampler(backend, cfg.gpu.interval_ms / 1000)
    start = time.monotonic()
    final: dict = {}
    try:
        with sampler:
            for chunk in server.client.generate(body, opts.timeout_s):
                if rec.ttft_s is None and (chunk.get("response") or chunk.get("thinking")):
                    rec.ttft_s = time.monotonic() - start
                if chunk.get("done"):
                    final = chunk
        if not final:
            raise OllamaError("완료 응답 없이 스트림이 끝남")
    except TimeoutError as e:
        rec.status, rec.error = "timeout", str(e) or "응답 시간 초과"
    except (OllamaError, OSError, ValueError, http.client.HTTPException) as e:
        rec.error = str(e)
        rec.status = classify_error(rec.error + server.log_since(offset))
    rec.total_s = time.monotonic() - start
    rec.peak_vram_mb = sampler.peak("memory_mb")
    rec.peak_util_pct = sampler.peak("util_pct")
    rec.peak_temp_c = sampler.peak("temp_c")
    if rec.status in FAILED:
        return rec

    rec.load_s = final.get("load_duration", 0) / 1e9
    rec.output_tokens = final.get("eval_count")
    rec.prompt_tokens = final.get("prompt_eval_count")
    if final.get("eval_duration"):
        rec.tokens_per_s = final.get("eval_count", 0) / (final["eval_duration"] / 1e9)

    loaded_ctx = None
    try:
        for m in server.client.get("/api/ps").get("models", []):
            if case.model in (m.get("name"), m.get("model"),
                              (m.get("name") or "").removesuffix(":latest")):
                if m.get("size"):
                    rec.gpu_fraction = m.get("size_vram", 0) / m["size"]
                loaded_ctx = m.get("context_length")
    except (OllamaError, OSError, ValueError) as e:
        rec.error = f"/api/ps 조회 실패: {e}"

    log = server.log_since(offset)
    if loaded_ctx and loaded_ctx != case.num_ctx:
        rec.status, rec.error = "ctx_clamped", f"실제 context_length={loaded_ctx}"
    elif "truncating input prompt" in log:
        rec.status = "truncated"
    elif rec.gpu_fraction is not None and rec.gpu_fraction < 0.999:
        rec.status = "cpu_offload"
    return rec


def run_case(cfg: Config, case: Case, server: ManagedServer, backend, prompt: str, emit) -> bool:
    """콜드 1회 + 웜 N회. 서버를 다시 띄워야 하는 실패면 False."""
    if cfg.run.unload:
        server.client.unload(case.model)
        time.sleep(cfg.run.cooldown_s)
    before = backend.sample()
    baseline = before.memory_mb if before else None
    log_start = server.log_size()
    for i in range(cfg.run.warm_runs + 1):
        rec = run_once(cfg, case, server, backend, prompt, "warm" if i else "cold")
        # 로드 로그는 콜드 런에만 남을 수 있어 케이스 시작부터 읽는다.
        rec.applied_flash, rec.applied_kv = parse_applied(server.log_since(log_start))
        rec.baseline_vram_mb = baseline
        emit(rec)
        if rec.status in FAILED:
            return False
    return True


def run_matrix(cfg: Config, out_dir: Path, progress=print) -> list[Record]:
    prompts = {p: Path(p).read_text(encoding="utf-8") for p in cfg.prompts}
    out_dir.mkdir(parents=True, exist_ok=False)
    backend = detect_backend(cfg.gpu.index)
    meta = {
        "os": platform.platform(), "python": platform.python_version(),
        "gpu": backend.info(), "ollama_version": None,
        "config": {"models": cfg.models, "num_ctx": cfg.num_ctx,
                   "flash_attention": cfg.flash_attention,
                   "kv_cache_type": cfg.kv_cache_type, "run": vars(cfg.run)},
        "prompt_sha256": {Path(p).name: hashlib.sha256(t.encode()).hexdigest()
                          for p, t in prompts.items()},
    }
    records: list[Record] = []
    meta_path = out_dir / "meta.json"

    with open(out_dir / "raw.jsonl", "w", encoding="utf-8") as raw:
        def emit(rec: Record) -> None:
            records.append(rec)
            raw.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            raw.flush()
            progress(f"  {rec.model} fa={rec.flash_attention} kv={rec.kv_cache_type} "
                     f"ctx={rec.num_ctx} {rec.prompt} {rec.phase}: {rec.status}")

        try:
            key = lambda c: (c.flash_attention, c.kv_cache_type)
            for (flash, kv), group in groupby(cfg.cases(), key):
                server = None
                try:
                    for case in group:
                        if case.skip_reason:
                            emit(_record(case, status="skipped", error=case.skip_reason))
                            continue
                        try:
                            if server is None:
                                server = ManagedServer(
                                    cfg.server, flash, kv,
                                    out_dir / f"server_fa{int(flash)}_{kv}.log", cfg.gpu.index)
                                server.start()
                                meta["ollama_version"] = server.client.get("/api/version").get("version")
                            healthy = run_case(cfg, case, server, backend,
                                               prompts[case.prompt], emit)
                        except (OllamaError, OSError, ValueError) as e:
                            emit(_record(case, status=classify_error(str(e)), error=str(e)))
                            healthy = False
                        if not healthy and server:
                            server.stop()  # 다음 케이스는 깨끗한 서버에서
                            server = None
                            time.sleep(cfg.run.cooldown_s)
                finally:
                    if server:
                        server.stop()
        finally:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return records
