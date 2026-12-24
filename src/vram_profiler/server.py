"""전용 ollama serve 프로세스와 HTTP 클라이언트."""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .schemas import ServerOptions

# 로컬 요청이 HTTP_PROXY를 타지 않게 한다.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str):
        self.base_url = base_url

    def _open(self, path: str, body: dict | None, timeout: float):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            self.base_url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            return _OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise OllamaError(f"HTTP {e.code}: {e.read().decode(errors='replace')}") from e

    def get(self, path: str, timeout: float = 10) -> dict:
        with self._open(path, None, timeout) as res:
            return json.load(res)

    def generate(self, body: dict, timeout: float):
        """스트림 조각을 차례로 반환. 전체 시간이 timeout을 넘으면 TimeoutError."""
        deadline = time.monotonic() + timeout
        with self._open("/api/generate", body, timeout) as res:
            for line in res:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{timeout}초 초과")
                chunk = json.loads(line)
                if "error" in chunk:
                    raise OllamaError(chunk["error"])
                yield chunk

    def unload(self, model: str) -> None:
        with self._open("/api/generate", {"model": model, "keep_alive": 0}, 60) as res:
            res.read()


def parse_applied(log: str) -> tuple[str, str]:
    """로그에서 실제 적용된 (flash attention, KV 타입)을 추정. 근거가 없으면 unknown.

    'server config' 줄의 환경변수는 요청값일 뿐이므로 근거로 쓰지 않는다.
    로그 형식은 Ollama 버전마다 달라질 수 있다.
    """
    flash = "unknown"
    found = re.findall(
        r"(?:flash_attn\s*[=:]\s*|--flash-attn\s+)(\w+)|((?:en|dis)abling flash attention)",
        log, re.IGNORECASE)
    if found:
        value, phrase = found[-1]
        value = (value or phrase.split()[0]).lower()
        if value in ("1", "on", "true", "enabled", "enabling"):
            flash = "on"
        elif value in ("0", "off", "false", "disabled", "disabling"):
            flash = "off"
    kv = re.findall(
        r"(?:type_k\s*=\s*'?|--cache-type-k\s+|\bK \()(f16|q8_0|q4_0)", log)
    return flash, kv[-1] if kv else "unknown"


class ManagedServer:
    def __init__(self, opts: ServerOptions, flash: bool, kv: str, log_path: Path, gpu_index: int):
        self.opts, self.flash, self.kv = opts, flash, kv
        self.log_path, self.gpu_index = log_path, gpu_index
        self.client = Client(f"http://{opts.host}:{opts.port}")
        self.proc: subprocess.Popen | None = None

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update({
            "OLLAMA_HOST": f"{self.opts.host}:{self.opts.port}",
            "OLLAMA_FLASH_ATTENTION": "1" if self.flash else "0",
            "OLLAMA_KV_CACHE_TYPE": self.kv,
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self.gpu_index),
        })
        if self.opts.models_dir:
            env["OLLAMA_MODELS"] = self.opts.models_dir
        return env

    def start(self) -> None:
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex((self.opts.host, self.opts.port)) == 0:
                raise OllamaError(f"포트 {self.opts.port}가 이미 사용 중입니다")
        kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                  if os.name == "nt" else {"start_new_session": True})
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(
                [self.opts.binary, "serve"], env=self.env(), stdout=log,
                stderr=subprocess.STDOUT, **kwargs)
        deadline = time.monotonic() + self.opts.startup_timeout_s
        while time.monotonic() < deadline and self.proc.poll() is None:
            try:
                self.client.get("/api/version", timeout=2)
                return
            except (OSError, OllamaError):
                time.sleep(0.3)
        self.stop()
        raise OllamaError(f"ollama serve 시작 실패. 로그: {self.log_path}")

    def stop(self) -> None:
        """모델 러너 자식 프로세스까지 종료한다."""
        if not self.proc:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                           capture_output=True)
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)  # 남은 러너 정리
            except ProcessLookupError:
                pass
        self.proc.wait()
        self.proc = None

    def log_size(self) -> int:
        return self.log_path.stat().st_size if self.log_path.exists() else 0

    def log_since(self, offset: int) -> str:
        with open(self.log_path, "rb") as f:
            f.seek(offset)
            return f.read().decode(errors="replace")
