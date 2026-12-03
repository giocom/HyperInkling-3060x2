# HyperInkling (RTX 3060 12GB × 2 / TP=2 최적화 버전)

원본 [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling)(단일 RTX 3090/3090 Ti 24GB 기준) 프로젝트를 **RTX 3060 12GB × 2 (총 24GB VRAM, sm86, Tensor Parallel=2)** 서버 환경에 맞게 수정·최적화한 저장소입니다.

---

## 1. 검증된 서버 환경

| 항목 | 사양 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 12GB × 2 (`sm86`, 각 12,288 MiB) |
| GPU 토폴로지 | `PIX` (단일 PCIe 브리지), `nvidia-smi topo -p2p r` → **`OK`** |
| CPU / RAM | Intel Core i9-10920X (12C) / 125 GiB RAM |
| Docker 이미지 | `ghcr.io/pento95/hyperinkling:0.1.8` |
| 기본 모델 | `Inkling-2-Mini-W4A16-g128-gptq` (`inkling-2-mini`) |
| 드래프터 모델 | `Inkling-2-Mini-DFlash2` (`SPEC=dflash2`) |

---

## 2. 원본 대비 주요 변경 사항

### 1) `docker-compose.yml`
- **멀티 GPU 할당**: `deploy.resources.reservations.devices.count`를 `1` → `${GPU_COUNT:-2}`로 변경
- **`.env` 모델 경로/이름 연동**: `MODEL_PATH`, `MODEL_NAME` 환경변수를 `prepare` 및 `hyperinkling` 서비스에 연결
- **로컬 `start.sh` 마운트**: `./start.sh:/app/start.sh:ro`를 마운트해 이미지 재빌드 없이 런처 수정 사항 즉시 반영
- **타임존(KST) 설정**: `TZ: Asia/Seoul` 및 `/etc/localtime:/etc/localtime:ro` 추가

### 2) `start.sh`
- **`TP_SIZE` 지원**: `TP_SIZE > 1`일 때 `--tensor-parallel-size "$TP_SIZE"` 자동 전달
- **TP=2 임베딩 안전 처리**: `TP_SIZE > 1`일 때 `HYPERINKLING_EMBED_W8=0`, `HYPERINKLING_EMBED_UVA=0`을 기본값으로 적용 (`VocabParallelEmbedding` TP 샤딩 호환)
- **`MODEL_PATH` / `MODEL_NAME` 지원**: `.env`에서 `MODEL_PATH`, `MODEL_NAME` 지정 시 각각 `MODEL`, `SERVED_NAME`으로 매핑
- **`VISION_OFFLOAD` 별칭 지원**: `HYPERINKLING_VISION_HOST`가 미지정일 때 `VISION_OFFLOAD` 값을 fallback으로 인식
- **멀티모달 제한 병합 수정**: `--limit-mm-per-prompt '{"image":...}'`를 `--limit-mm-per-prompt.image '{"count":...}'` 형태로 변경하여 `EXTRA_ARGS`의 `--limit-mm-per-prompt.video 4`와 충돌 없이 병합되도록 수정

### 3) `.env.3060x2.example` (권장 설정)
- **NCCL P2P 최적화**: `nvidia-smi topo -m` (`PIX`) 및 `nvidia-smi topo -p2p r` (`OK`) 확인 결과를 바탕으로 `NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=PIX`, `NCCL_IB_DISABLE=1` 적용
- **비전 호스트 RAM 오프로드**: `HYPERINKLING_VISION_HOST=1`로 비전 타워 가중치(~0.6 GiB/GPU)를 호스트 RAM에 상주시켜 KV 캐시 공간 확보
- **스펙 디코딩 + 툴콜 안정화**: OpenCode 등 툴콜 사용 시 `dflash2` 다중 토큰 검증과 xgrammar `StructuralTag` 충돌(`grammar rejected tokens [92, 92, 0]`)을 방지하기 위해 `HYPERINKLING_TOOL_GRAMMAR=0` 적용 (`--tool-call-parser inkling`은 그대로 유지)

---

## 3. 빠른 시작

### 1) 저장소 클론 및 `.env` 준비
```bash
git clone https://github.com/giocom/HyperInkling-3060x2.git
cd HyperInkling-3060x2
cp .env.3060x2.example .env
```

### 2) GPU P2P 지원 여부 확인 (권장)
```bash
nvidia-smi topo -m
nvidia-smi topo -p2p r
```
- GPU 간 `OK`가 출력되면 기본값(`NCCL_P2P_DISABLE=0`)을 그대로 사용합니다.
- `CNS` / `NS` 등으로 P2P가 불가한 보드라면 `.env`에서 `NCCL_P2P_DISABLE=1`로 변경하세요.

### 3) 모델 다운로드 및 서버 기동
```bash
docker compose up -d
docker compose logs -f hyperinkling
```
- 첫 실행 시 `prepare` 컨테이너가 `./models/Inkling-2-Mini-W4A16-g128-gptq`와 `./models/Inkling-2-Mini-DFlash2`를 자동 확인·다운로드합니다.
- API 엔드포인트: `http://<서버IP>:8080/v1`
- 상태 대시보드: `http://<서버IP>:8082`

---

## 4. 주요 `.env` 설정 요약

```env
# 모델 경로 및 서빙 이름
MODEL_PATH=/app/models/Inkling-2-Mini-W4A16-g128-gptq
MODEL_NAME=inkling-2-mini

# 멀티 GPU / NCCL (PIX + P2P OK 기준)
GPU_COUNT=2
TP_SIZE=2
NCCL_P2P_DISABLE=0
NCCL_P2P_LEVEL=PIX
NCCL_IB_DISABLE=1

# 서빙 / 컨텍스트 / 속도
MAX_SEQS=4
MAX_LEN=142464
SPEC=dflash2
NBT=1024
ASYNC=1
GPU_UTIL=0.98
KEEP_FREE_GB=1.5

# 비전 (필수, 호스트 RAM 오프로드)
IMAGES=50
HYPERINKLING_VISION_HOST=1
IMAGE_MAX_W=1040
IMAGE_MAX_H=1560

# 추가 인자 및 툴콜 안정화
EXTRA_ARGS="--limit-mm-per-prompt.video 4 --uvicorn-log-level warning"
HYPERINKLING_TOOL_GRAMMAR=0
```

---

## 5. 스펙 디코딩 모드별 실측 비교 (RTX 3060 12GB × 2, `MAX_SEQS=4`, `NBT=1024`)

| 모드 (`SPEC`) | GPU당 가중치 | GPU당 가용 KV 캐시 | 최대 컨텍스트 (`MAX_LEN`) | 특징 |
|---|---:|---:|---:|---|
| **`dflash2` (기본 권장)** | 7.62 GiB | 1.45 GiB | **142,464** (풀 142,511) | 디코드 속도 최상 (4동시 피크 ~243 tok/s) |
| `dspark` | 7.20 GiB | 1.86 GiB | **170,112** (풀 170,162) | 내장 W4 드래프터, 컨텍스트 +27.6k 확보 |
| `off` | ~6.70 GiB | 2.37+ GiB | **262,144+** | 드래프터 미사용 시 256K 컨텍스트 확보 가능 |

---

## 6. 트러블슈팅 메모

### OpenCode 등 툴콜 시 500 에러 (`grammar rejected tokens [92, 92, 0]`)
- **원인**: `HYPERINKLING_TOOL_GRAMMAR=1`(xgrammar `StructuralTag`)과 `SPEC=dflash2` 다중 토큰 검증이 결합될 때, JSON 툴콜이 `}}`로 닫히는 경계에서 스펙 토큰 비트마스크가 어긋나 토큰 `0`이 생성되어 요청이 중단됩니다.
- **해결**: `.env`에 `HYPERINKLING_TOOL_GRAMMAR=0`을 설정하면 해결되며, `--tool-call-parser inkling`을 통한 중첩 JSON 툴콜 파싱은 정상 동작합니다.

### `EXTRA_ARGS`에 `--limit-mm-per-prompt.video 4` 추가 시 이미지 제한이 덮어씌워지는 현상
- **원인**: vLLM CLI 파서에서 `--limit-mm-per-prompt '{"image":...}'` 뒤에 점 표기(`--limit-mm-per-prompt.video 4`)가 오면 기존 딕셔너리를 덮어씁니다.
- **해결**: `start.sh`에서 `--limit-mm-per-prompt.image`로 통일해 `{'image': {'count': 50, 'width': 1040, 'height': 1560}, 'video': 4}`로 정상 병합되도록 수정했습니다.
