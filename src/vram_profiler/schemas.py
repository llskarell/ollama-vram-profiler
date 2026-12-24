"""설정과 결과의 데이터 구조."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from itertools import product
from pathlib import Path

import yaml

KV_TYPES = ("f16", "q8_0", "q4_0")


@dataclass
class RunOptions:
    warm_runs: int = 2
    num_predict: int = 128
    seed: int = 42
    temperature: float = 0.0
    timeout_s: float = 300.0
    cooldown_s: float = 3.0
    unload: bool = True


@dataclass
class ServerOptions:
    binary: str = "ollama"
    host: str = "127.0.0.1"
    port: int = 11500
    models_dir: str | None = None
    startup_timeout_s: float = 60.0


@dataclass
class GpuOptions:
    index: int = 0
    interval_ms: int = 200


@dataclass(frozen=True)
class Case:
    model: str
    flash_attention: bool
    kv_cache_type: str
    num_ctx: int
    prompt: str

    @property
    def skip_reason(self) -> str:
        if self.kv_cache_type != "f16" and not self.flash_attention:
            return "KV 캐시 양자화에는 Flash Attention이 필요"
        return ""


@dataclass
class Config:
    models: list[str]
    num_ctx: list[int]
    flash_attention: list[bool]
    kv_cache_type: list[str]
    prompts: list[str]
    run: RunOptions = field(default_factory=RunOptions)
    server: ServerOptions = field(default_factory=ServerOptions)
    gpu: GpuOptions = field(default_factory=GpuOptions)

    def cases(self) -> list[Case]:
        """서버 설정(FA, KV)이 같은 케이스가 연속하도록 정렬해 재시작을 줄인다."""
        return [
            Case(m, fa, kv, ctx, p)
            for fa, kv, m, ctx, p in product(
                self.flash_attention, self.kv_cache_type, self.models,
                sorted(self.num_ctx), self.prompts,
            )
        ]


def _section(cls, data: dict | None):
    data = data or {}
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"{cls.__name__}: 알 수 없는 설정 키 {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> Config:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    matrix = data.get("matrix") or {}
    cfg = Config(
        models=data.get("models") or [],
        num_ctx=matrix.get("num_ctx") or [],
        flash_attention=matrix.get("flash_attention", [False]),
        kv_cache_type=matrix.get("kv_cache_type", ["f16"]),
        prompts=data.get("prompts") or [],
        run=_section(RunOptions, data.get("run")),
        server=_section(ServerOptions, data.get("server")),
        gpu=_section(GpuOptions, data.get("gpu")),
    )
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    for name in ("models", "num_ctx", "flash_attention", "kv_cache_type", "prompts"):
        values = getattr(cfg, name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name}: 비어 있지 않은 목록이어야 합니다")
    if any(not isinstance(v, int) or v <= 0 for v in cfg.num_ctx):
        raise ValueError("num_ctx는 양의 정수여야 합니다")
    if any(not isinstance(v, bool) for v in cfg.flash_attention):
        raise ValueError("flash_attention은 true/false여야 합니다")
    if set(cfg.kv_cache_type) - set(KV_TYPES):
        raise ValueError(f"kv_cache_type은 {KV_TYPES} 중에서 고르세요")
    if cfg.run.warm_runs < 0 or cfg.run.timeout_s <= 0 or cfg.gpu.interval_ms <= 0:
        raise ValueError("warm_runs >= 0, timeout_s > 0, interval_ms > 0 이어야 합니다")


@dataclass
class Record:
    model: str
    flash_attention: bool
    kv_cache_type: str
    num_ctx: int
    prompt: str
    phase: str = "cold"          # cold | warm
    status: str = "ok"           # ok | cpu_offload | ctx_clamped | truncated | oom | timeout | error | skipped
    error: str = ""
    ttft_s: float | None = None
    total_s: float | None = None
    load_s: float | None = None
    tokens_per_s: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    baseline_vram_mb: float | None = None
    peak_vram_mb: float | None = None
    peak_util_pct: float | None = None
    peak_temp_c: float | None = None
    gpu_fraction: float | None = None   # /api/ps size_vram / size
    applied_flash: str = "unknown"      # 서버 로그에서 확인한 값
    applied_kv: str = "unknown"

    def to_dict(self) -> dict:
        return asdict(self)
