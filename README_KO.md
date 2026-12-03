# HyperInkling (RTX 3060 12GB 횞 2 / TP=2 理쒖쟻??踰꾩쟾)

?먮낯 [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling)(?⑥씪 RTX 3090/3090 Ti 24GB 湲곗?) ?꾨줈?앺듃瑜?**RTX 3060 12GB 횞 2 (珥?24GB VRAM, sm86, Tensor Parallel=2)** ?쒕쾭 ?섍꼍??留욊쾶 ?섏젙쨌理쒖쟻?뷀븳 ??μ냼?낅땲??

---

## 1. 寃利앸맂 ?쒕쾭 ?섍꼍

| ??ぉ | ?ъ뼇 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 12GB 횞 2 (`sm86`, 媛?12,288 MiB) |
| GPU ?좏뤃濡쒖? | `PIX` (?⑥씪 PCIe 釉뚮━吏), `nvidia-smi topo -p2p r` ??**`OK`** |
| CPU / RAM | Intel Core i9-10920X (12C) / 125 GiB RAM |
| Docker ?대?吏 | `ghcr.io/pento95/hyperinkling:0.1.8` |
| 湲곕낯 紐⑤뜽 | `Inkling-2-Mini-W4A16-g128-gptq` (`inkling-2-mini`) |
| ?쒕옒?꾪꽣 紐⑤뜽 | `Inkling-2-Mini-DFlash2` (`SPEC=dflash2`) |

---

## 2. ?먮낯 ?鍮?二쇱슂 蹂寃??ы빆

### 1) `docker-compose.yml`
- **硫??GPU ?좊떦**: `deploy.resources.reservations.devices.count`瑜?`1` ??`${GPU_COUNT:-2}`濡?蹂寃?- **`.env` 紐⑤뜽 寃쎈줈/?대쫫 ?곕룞**: `MODEL_PATH`, `MODEL_NAME` ?섍꼍蹂?섎? `prepare` 諛?`hyperinkling` ?쒕퉬?ㅼ뿉 ?곌껐
- **濡쒖뺄 `start.sh` 留덉슫??*: `./start.sh:/app/start.sh:ro`瑜?留덉슫?명빐 ?대?吏 ?щ퉴???놁씠 ?곗쿂 ?섏젙 ?ы빆 利됱떆 諛섏쁺
- **??꾩〈(KST) ?ㅼ젙**: `TZ: Asia/Seoul` 諛?`/etc/localtime:/etc/localtime:ro` 異붽?

### 2) `start.sh`
- **`TP_SIZE` 吏??*: `TP_SIZE > 1`????`--tensor-parallel-size "$TP_SIZE"` ?먮룞 ?꾨떖
- **TP=2 ?꾨쿋???덉쟾 泥섎━**: `TP_SIZE > 1`????`HYPERINKLING_EMBED_W8=0`, `HYPERINKLING_EMBED_UVA=0`??湲곕낯媛믪쑝濡??곸슜 (`VocabParallelEmbedding` TP ?ㅻ뵫 ?명솚)
- **`MODEL_PATH` / `MODEL_NAME` 吏??*: `.env`?먯꽌 `MODEL_PATH`, `MODEL_NAME` 吏????媛곴컖 `MODEL`, `SERVED_NAME`?쇰줈 留ㅽ븨
- **`VISION_OFFLOAD` 蹂꾩묶 吏??*: `HYPERINKLING_VISION_HOST`媛 誘몄??뺤씪 ??`VISION_OFFLOAD` 媛믪쓣 fallback?쇰줈 ?몄떇
- **硫?곕え???쒗븳 蹂묓빀 ?섏젙**: `--limit-mm-per-prompt '{"image":...}'`瑜?`--limit-mm-per-prompt.image '{"count":...}'` ?뺥깭濡?蹂寃쏀븯??`EXTRA_ARGS`??`--limit-mm-per-prompt.video 4`? 異⑸룎 ?놁씠 蹂묓빀?섎룄濡??섏젙

### 3) `.env.3060x2.example` (沅뚯옣 ?ㅼ젙)
- **NCCL P2P 理쒖쟻??*: `nvidia-smi topo -m` (`PIX`) 諛?`nvidia-smi topo -p2p r` (`OK`) ?뺤씤 寃곌낵瑜?諛뷀깢?쇰줈 `NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=PIX`, `NCCL_IB_DISABLE=1` ?곸슜
- **鍮꾩쟾 ?몄뒪??RAM ?ㅽ봽濡쒕뱶**: `HYPERINKLING_VISION_HOST=1`濡?鍮꾩쟾 ???媛以묒튂(~0.6 GiB/GPU)瑜??몄뒪??RAM???곸＜?쒖폒 KV 罹먯떆 怨듦컙 ?뺣낫
- **?ㅽ럺 ?붿퐫??+ ?댁퐳 ?덉젙??*: OpenCode ???댁퐳 ?ъ슜 ??`dflash2` ?ㅼ쨷 ?좏겙 寃利앷낵 xgrammar `StructuralTag` 異⑸룎(`grammar rejected tokens [92, 92, 0]`)??諛⑹??섍린 ?꾪빐 `HYPERINKLING_TOOL_GRAMMAR=0` ?곸슜 (`--tool-call-parser inkling`? 洹몃?濡??좎?)

---

## 3. 鍮좊Ⅸ ?쒖옉

### 1) ??μ냼 ?대줎 諛?`.env` 以鍮?```bash
git clone https://github.com/giocom/HyperInkling-3060x2.git
cd HyperInkling-3060x2
cp .env.3060x2.example .env
```

### 2) GPU P2P 吏???щ? ?뺤씤 (沅뚯옣)
```bash
nvidia-smi topo -m
nvidia-smi topo -p2p r
```
- GPU 媛?`OK`媛 異쒕젰?섎㈃ 湲곕낯媛?`NCCL_P2P_DISABLE=0`)??洹몃?濡??ъ슜?⑸땲??
- `CNS` / `NS` ?깆쑝濡?P2P媛 遺덇???蹂대뱶?쇰㈃ `.env`?먯꽌 `NCCL_P2P_DISABLE=1`濡?蹂寃쏀븯?몄슂.

### 3) 紐⑤뜽 ?ㅼ슫濡쒕뱶 諛??쒕쾭 湲곕룞
```bash
docker compose up -d
docker compose logs -f hyperinkling
```
- 泥??ㅽ뻾 ??`prepare` 而⑦뀒?대꼫媛 `./models/Inkling-2-Mini-W4A16-g128-gptq`? `./models/Inkling-2-Mini-DFlash2`瑜??먮룞 ?뺤씤쨌?ㅼ슫濡쒕뱶?⑸땲??
- API ?붾뱶?ъ씤?? `http://<?쒕쾭IP>:8080/v1`
- ?곹깭 ??쒕낫?? `http://<?쒕쾭IP>:8082`

---

## 4. 二쇱슂 `.env` ?ㅼ젙 ?붿빟

```env
# 紐⑤뜽 寃쎈줈 諛??쒕튃 ?대쫫
MODEL_PATH=/app/models/Inkling-2-Mini-W4A16-g128-gptq
MODEL_NAME=inkling-2-mini

# 硫??GPU / NCCL (PIX + P2P OK 湲곗?)
GPU_COUNT=2
TP_SIZE=2
NCCL_P2P_DISABLE=0
NCCL_P2P_LEVEL=PIX
NCCL_IB_DISABLE=1

# ?쒕튃 / 而⑦뀓?ㅽ듃 / ?띾룄
MAX_SEQS=4
MAX_LEN=142464
SPEC=dflash2
NBT=1024
ASYNC=1
GPU_UTIL=0.98
KEEP_FREE_GB=1.5

# 鍮꾩쟾 (?꾩닔, ?몄뒪??RAM ?ㅽ봽濡쒕뱶)
IMAGES=50
HYPERINKLING_VISION_HOST=1
IMAGE_MAX_W=1040
IMAGE_MAX_H=1560

# 異붽? ?몄옄 諛??댁퐳 ?덉젙??EXTRA_ARGS="--limit-mm-per-prompt.video 4 --uvicorn-log-level warning"
HYPERINKLING_TOOL_GRAMMAR=0
```

---

## 5. ?ㅽ럺 ?붿퐫??紐⑤뱶蹂??ㅼ륫 鍮꾧탳 (RTX 3060 12GB 횞 2, `MAX_SEQS=4`, `NBT=1024`)

| 紐⑤뱶 (`SPEC`) | GPU??媛以묒튂 | GPU??媛??KV 罹먯떆 | 理쒕? 而⑦뀓?ㅽ듃 (`MAX_LEN`) | ?뱀쭠 |
|---|---:|---:|---:|---|
| **`dflash2` (湲곕낯 沅뚯옣)** | 7.62 GiB | 1.45 GiB | **142,464** (? 142,511) | ?붿퐫???띾룄 理쒖긽 (4?숈떆 ?쇳겕 ~243 tok/s) |
| `dspark` | 7.20 GiB | 1.86 GiB | **170,112** (? 170,162) | ?댁옣 W4 ?쒕옒?꾪꽣, 而⑦뀓?ㅽ듃 +27.6k ?뺣낫 |
| `off` | ~6.70 GiB | 2.37+ GiB | **262,144+** | ?쒕옒?꾪꽣 誘몄궗????256K 而⑦뀓?ㅽ듃 ?뺣낫 媛??|

---

## 6. ?몃윭釉붿뒋??硫붾え

### OpenCode ???댁퐳 ??500 ?먮윭 (`grammar rejected tokens [92, 92, 0]`)
- **?먯씤**: `HYPERINKLING_TOOL_GRAMMAR=1`(xgrammar `StructuralTag`)怨?`SPEC=dflash2` ?ㅼ쨷 ?좏겙 寃利앹씠 寃고빀???? JSON ?댁퐳??`}}`濡??ロ엳??寃쎄퀎?먯꽌 ?ㅽ럺 ?좏겙 鍮꾪듃留덉뒪?ш? ?닿툔???좏겙 `0`???앹꽦?섏뼱 ?붿껌??以묐떒?⑸땲??
- **?닿껐**: `.env`??`HYPERINKLING_TOOL_GRAMMAR=0`???ㅼ젙?섎㈃ ?닿껐?섎ŉ, `--tool-call-parser inkling`???듯븳 以묒꺽 JSON ?댁퐳 ?뚯떛? ?뺤긽 ?숈옉?⑸땲??

### `EXTRA_ARGS`??`--limit-mm-per-prompt.video 4` 異붽? ???대?吏 ?쒗븳????뼱?뚯썙吏???꾩긽
- **?먯씤**: vLLM CLI ?뚯꽌?먯꽌 `--limit-mm-per-prompt '{"image":...}'` ?ㅼ뿉 ???쒓린(`--limit-mm-per-prompt.video 4`)媛 ?ㅻ㈃ 湲곗〈 ?뺤뀛?덈━瑜???뼱?곷땲??
- **?닿껐**: `start.sh`?먯꽌 `--limit-mm-per-prompt.image`濡??듭씪??`{'image': {'count': 50, 'width': 1040, 'height': 1560}, 'video': 4}`濡??뺤긽 蹂묓빀?섎룄濡??섏젙?덉뒿?덈떎.
