# ollama-vram-profiler

Ollama의 `num_ctx`, KV 캐시 타입, Flash Attention 조합별로 VRAM 피크, TTFT, tokens/s, 실패 여부를 측정해
CSV와 Markdown 리포트를 만드는 CLI입니다.

## 동작 방식

`OLLAMA_FLASH_ATTENTION`과 `OLLAMA_KV_CACHE_TYPE`은 요청 옵션이 아니라 **서버 환경변수**입니다.
그래서 조합마다 전용 `ollama serve`를 별도 포트(기본 11500)에 띄우고, `num_ctx`만 요청마다 바꿉니다.

케이스마다: 모델 언로드 → 쿨다운 → 기준 VRAM 기록 → 콜드 1회 + 웜 N회

## 설치와 실행

필요: Python 3.11+, Ollama, (VRAM 측정 시) `nvidia-smi`

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
ollama pull llama3.2:3b

vram-profiler --dry-run          # 실행 예정 매트릭스
vram-profiler --sample           # 1개 케이스만 시험
vram-profiler                    # 전체 실행
vram-profiler --model qwen2.5:7b --num-ctx 4096 8192

python -m unittest discover -s tests
```

벤치마크 중에는 기존 Ollama에 올라간 모델을 내리고(`ollama stop <모델>`), GPU를 쓰는 다른 프로그램을 닫으세요.

**"model not found"가 나오면** 전용 서버가 다른 모델 폴더를 보고 있는 것입니다. `server.models_dir`을 지정하세요.
Linux 서비스로 설치한 경우 보통 `/usr/share/ollama/.ollama/models`이며 읽기 권한이 필요할 수 있습니다.

## 결과물

`results/<run_id>/`

| 파일 | 내용 |
|---|---|
| `summary.md` | 비교표, 권장 설정, 실패 사유 |
| `metrics.csv` | 실행 1건당 1행 |
| `raw.jsonl` | 실행 직후 기록 (중단해도 남음) |
| `meta.json` | OS, GPU, 드라이버, Ollama 버전, 설정, 프롬프트 해시 |
| `server_*.log` | 서버 로그 (공유하기 전에 경로 등 개인정보를 확인하세요) |

### 출력 예시 (형식 설명용 가상 값, 실측 아님)

| num_ctx | flash_attention | kv_cache_type | status | verified | peak_vram_mb | warm_ttft_s | tokens_per_s |
|---|---|---|---|---|---|---|---|
| 4096 | on | q8_0 | ok | yes | 3400.00 | 0.30 | 42.00 |
| 8192 | off | f16 | cpu_offload | yes | 3900.00 | 0.80 | 15.00 |

### 상태와 verified

- `ok`: 정상
- `cpu_offload`: 모델 일부가 CPU에 올라감
- `ctx_clamped`: 요청한 `num_ctx`와 실제 값이 다름
- `truncated`: 로그에 프롬프트 잘림이 기록됨
- `oom` / `timeout` / `error`: 실패. 서버를 다시 띄우고 다음 케이스를 진행
- `verified`: 서버 로그에서 FA·KV 적용을 확인한 결과. `unknown`은 근거를 못 찾은 것이고, `NO`는 요청과 다른 것

권장 설정은 `ok`이면서 `NO`가 아닌 케이스 중 가장 큰 `num_ctx`, 같으면 가장 빠른 것입니다.
`--sample`은 FA off / f16으로 실행합니다.

## 한계점

- **VRAM 피크:** 200ms 간격 폴링이라 짧은 순간 피크를 놓칠 수 있습니다. GPU 전체 사용량이므로 다른 프로세스가 섞입니다.
- **TTFT:** HTTP 요청부터 첫 텍스트 조각까지의 근사치입니다. 콜드 값에는 모델 로드 시간이 포함됩니다.
- **콜드 스타트:** 모델만 다시 로드합니다. OS 파일 캐시는 비우지 않습니다.
- **버전 의존성:** 적용 여부 판정은 로그 문구에 의존하므로 Ollama 버전에 따라 `unknown`이 될 수 있습니다.
  모델과 엔진에 따라 FA·KV 설정이 무시될 수 있고, 구버전은 `context_length`를 알려주지 않습니다.
- **GPU:** NVIDIA 단일 GPU만 지원합니다. NVML 직접 호출은 아직 없고, `nvidia-smi`가 없으면 VRAM 없이 측정합니다.
- **품질:** 양자화에 따른 출력 품질 변화는 측정하지 않습니다.

## 라이선스

MIT
