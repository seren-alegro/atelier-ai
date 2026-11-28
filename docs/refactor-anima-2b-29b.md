# Anima 2B / 2.9B 전용 파이프라인 전환 실행 명세서 (v2.1)

> v1(2026-11-28) 대비 변경: "미확인 사항" 3건을 공개 레퍼런스 대조로 **확정**. 코드 검수에서 발견된 실버그(D1~D10) 수정을 티켓에 통합. D2(문법 손상 의심)는 로컬 `ast.parse` + 육안 확인으로 **정상 판정, 기각**.

## 1. 배경 및 목표

- **현황**: `anima38.py`에 Anima 3.8B(52블록 DiT + Qwen3.5 4B + v2 커넥터) 클린룸 추정 구현체가 있으나, 연산 순서 미공개로 정상 추론 불가. 추가 검수에서 **2B 경로에도 체크포인트 비호환 결함 다수 확인**(§2).
- **결정**: Anima 3.8B 지원 공식 중단. 아키텍처가 호환되는 Anima Base(2B, 28블록) / Anima 2.9B(40블록) 단일 파이프라인에 집중.
- **목표**:
  - 미작동 3.8B 데드 코드·팩(Pack) 경로 일괄 제거
  - `generate.py` ↔ `anima.py` 라우팅 통일
  - **레퍼런스로 확정된 데이터플로우(§3) 기준 forward 완성** — 기존 VAE·스케줄러 골격은 유지하되 결함 수정
  - 보안·동시성 방어 및 CI 테스트 게이트 신설

## 2. 검수 확정 결함 목록 (수정 대상)

| # | 위치 | 결함 | 심각도 | 상태 |
|---|---|---|---|---|
| D1 | patchify / `_unpatchify` | 토큰 레이아웃이 레퍼런스 `(c r m n)` channel-major와 불일치. **자체 왕복이 성립해도 체크포인트 가중치와 비호환** → forward·unpatchify 양쪽을 통일 수정 | 치명 | 수정 필요 |
| ~~D2~~ | ~~`AnimaDiT.forward`~~ | ~~문법 손상 의심~~ — 로컬 `ast.parse` 통과, `t_embedder[1](temb)` / `final_layer["adaln_modulation"](temb)` 정상 확인. 추출 도구 아티팩트였음 | — | **기각** |
| D3 | `encode_prompt` | llm_adapter에 Qwen hidden 직결 + `embed`/`norm`/`out_proj` 무시. 정답은 **T5 ids 쿼리 + Qwen hidden cross-attn** 경로(§3.2) | 치명 | 수정 필요 |
| D4 | 블록 adaLN | ① 경로별 adaln MLP 입력이 chunk된 `t_sa/t_xa/t_mlp` — 정답은 **emb 원본** 입력 후 출력에 공유 `adaln_lora` 가산 후 chunk(§3.3). ② `t_embedding_norm` 적용 위치 확인 필요(Ticket 0-3) | 치명 | 수정 필요 |
| D5 | `txt2img` CFG | `cond_in.expand(batch,…)`는 CFG 시 batch=2 전제. batch≠2에서 붕괴 또는 프롬프트 오염 → `repeat_interleave` 확장 | 높음 | 수정 필요 |
| D6 | SelfAttention | 3D RoPE 미적용(pos_embedder 버퍼 방치) | 높음 | 수정 필요 |
| D7 | `_load_vae`(2B) | 기본 config + `strict=False` → 키 불일치 시 랜덤 가중치 silent 로드 | 높음 | 수정 필요 |
| D8 | `_detect_layers` | 감지 실패 시 28 폴백 → 2.9B 가중치 silent drop | 중간 | 수정 필요 |
| D9 | `train.py` | `_train_lock` 선언만 되고 미사용, `output_name` 경로 탈출 가능 | 중간 | 수정 필요 |
| D10 | tiny 테스트 | hidden=64인데 어댑터 1024·x_embedder 68 등 하드코딩 → 실제 경로 미검증 | 중간 | 수정 필요 |

## 3. 확정 기술 결정 (Architecture Decisions)

> 근거: ComfyUI `comfy/ldm/anima/model.py`, `comfy/ldm/cosmos/predict2.py`(NVIDIA Cosmos-Predict2 기반, Apache-2.0), `comfy/ldm/cosmos/position_embedding.py`, kohya-ss/sd-scripts `docs/anima_train_network.md`.
> **연산 순서가 공개 레퍼런스로 확정됐으므로 v1의 "클린룸 추정" 전제는 폐기.** 수식·구조 기술 기반으로 재구현하되 출처·라이선스 고지(NOTICE)를 추가한다.

| 항목 | 확정 결정 | 근거 요약 |
|---|---|---|
| 텍스트 조건 | T5 토크나이저(`google/t5-v1_1-xxl` 어휘) ids → `llm_adapter.embed` 쿼리, Qwen3-0.6B hidden을 cross-attn context로 (§3.2) | ComfyUI LLMAdapter.forward, sd-scripts T5 토크나이저 번들 |
| x_embedder 입력 | **68 = (16 latent + 1 padding mask) × T_patch 1 × 2 × 2**, 레이아웃 `(c r m n)` | Cosmos PatchEmbed Rearrange 정의 |
| adaLN 분배 | emb = norm(sinusoidal); lora = t_embedder[1](emb); 각 경로 `(adaln_mlp(emb) + lora).chunk(3)` (§3.3) | Cosmos Block.forward |
| 3D RoPE | head_dim 128 → **t:44 / h:42 / w:42**, `[cos,-sin,sin,cos]` 2×2 행렬 쌍 방식, self-attn에만 적용 (§3.4) | VideoRopePosition3DEmb — 버퍼 [21]/[22]와 정합 확인 |
| VAE | AutoencoderKLQwenImage, **16ch · 8× 다운스케일 · config `dim=96, z_dim=16` 명시 로드** (§3.5) | sd-scripts 문서 명시 |
| 샘플러 | Rectified Flow 모델. 기존 samplers.py 전체 유지 + 초기 추천값만 자동 세팅(Euler + sgm_uniform, CFG 4.0, 30스텝) | sd-scripts(RF 학습 명시) + 기존 실측 |
| 모듈 정리 | 하위 호환 심 없이 일괄 치환 (v1 유지) | — |

### 3.1 파이프라인 구조
- `Anima2BPipeline` → `AnimaPipeline` 승격. 블록 수 자동 감지: **28=2B, 40=2.9B, 그 외/감지 실패는 RuntimeError** (D8).
- 구성: Qwen3-0.6B TE + T5 토크나이저 + llm_adapter(DiT 내장) + DiT + Qwen-Image VAE. v2 커넥터 없음.

### 3.2 텍스트 조건 경로 (D3)
```
프롬프트 ─┬─ Qwen3-0.6B TE → last_hidden_state (B,S,1024)      [context]
          └─ T5 tokenizer → ids (B,L≤512)                      [query 소스]

llm_adapter:
  x = embed(t5_ids)                            # [32128,1024]
  for blk in blocks(6):
    x = x + self_attn(RMSNorm(x))              # 양방향, 1D RoPE(q,k)
    x = x + cross_attn(RMSNorm(x), ctx=Qwen hidden)  # 1D RoPE(q,k 각각)
    x = x + mlp(RMSNorm(x))                    # Linear→GELU→Linear (SiLU 아님)
  cond = RMSNorm(out_proj(x))                  # norm은 out_proj 뒤
cond 길이 <512 → 512로 zero-pad
```
- 어댑터 attention: 16 heads × 64 dim, 1D RoPE theta=10000, 표준 rotate_half 방식(DiT의 3D와 다름).
- 네거티브 프롬프트도 동일 경로. CFG는 §3.6.
- **토크나이저 2개 내장 필수**: `backend/atelier/resources/qwen3_06b_tokenizer/` + `resources/t5_tokenizer/`(tokenizer 파일만, T5 모델 가중치 불필요). HF 온라인 폴백 제거 — 없으면 한국어 안내 에러. 오프라인 100% 로드 보장.

### 3.3 DiT 시간 조건 (D4)
```
emb        = t_embedding_norm(sinusoidal(t))   # norm은 sinusoidal 직후
adaln_lora = t_embedder[1](emb)                # (B,6144) — 사전 chunk 금지
각 경로:  (adaln_modulation_x(emb) + adaln_lora).chunk(3) → shift/scale/gate
final:    (final_adaln(emb) + adaln_lora[..., :2*H]).chunk(2) → shift/scale
modulate: LayerNorm(affine 없음) * (1+scale) + shift
```
- sinusoidal: cos 먼저, exponent 분모 `half_dim`(half−1 아님). 잔여 수치 오차는 §5-4 비교로 검증.
- Ticket 0-3에서 현재 코드의 norm 적용 위치를 트레이싱해 D4 수정 범위 확정.

### 3.4 패치화·RoPE (D1·D6)
- patchify: `b c (t r) (h m) (w n) → b t h w (c r m n)`, r=1, m=n=2. padding mask 채널은 이미지 생성 시 0 concat.
- unpatchify: 동일 레이아웃 역변환 `(p1 p2 t C)` — **양쪽 channel-major 통일**.
- 3D RoPE: freq = `1/10000^(arange(0,dim,2)/dim)`, 격자 (T=1, H=gh, W=gw), 축 순서 t→h→w concat, `[cos,-sin,sin,cos]` 스택 → (L,64,2,2). pos_embedder 버퍼(`dim_spatial_range[21]`, `dim_temporal_range[22]`, `seq[256]`)는 체크포인트 값 로드해 freq 계산에 사용. **self-attn에만 적용, cross-attn 미적용.**

### 3.5 VAE (D7)
- `AutoencoderKLQwenImage` 유지. **config 명시(z_dim=16 등) + 키 매핑 후 로드, missing/unexpected 리포트 필수화.** 핵심 키 누락 시 경고가 아닌 로드 실패(RuntimeError→503).
- latents 정규화: `latents_mean/std`(per-channel) 또는 `scaling_factor`를 체크포인트/config에서 실측 적용. **0.18215 폴백 삭제.**
- 4D↔5D: decode 전 T=1 축 부여(`unsqueeze(2)`) 후 결과 squeeze — diffusers 버전별 동작은 스모크로 확정.
- 검증 순서: **VAE 단독 encode(실사진)→decode 왕복을 DiT 검증보다 먼저** 수행(오차 원인 분리).

### 3.6 생성 루프
- CFG 배치 확장(D5): `cond_in = torch.cat([neg,pos])` 후 `repeat_interleave(batch, dim=0)` — `[neg×B, pos×B]`가 `lat_in=[latents,latents]`와 짝 정합(수치 확인 완료).
- Rectified Flow 호환: 스케줄러 sigma 정의가 flow-matching과 맞는지 스모크 확인 항목으로 명시.

## 4. 파일별 변경 명세 (티켓 분해)

### Ticket 0. 선행 검증 (반나절)
- ~~`ast.parse` 문법 검사~~ → **완료**(D2 기각).
- D1 **골든 벡터 테스트 작성, red 상태로 선행 커밋**:
  - 입력: 2×2 latent, 4ch, 채널 c 값 = `(c+1)*1000` + 픽셀 오프셋 0..3, p=2
  - 첫 토큰 기대값(channel-major): `[1000,1001,1002,1003, 2000,2001,2002,2003, 3000,3001,3002,3003, 4000,4001,4002,4003]`
  - 현행 (p,p,C) 레이아웃은 `[1000,2000,3000,4000, 1001,…]` → 즉시 불일치 검출
  - 주의: **왕복 항등 테스트만으론 부족**(양쪽이 같은 잘못된 레이아웃이면 통과됨). 골든 벡터가 주 검사, 왕복은 보조.
- forward 트레이싱: 각 `adaln_modulation_*` 입력 텐서 출처(emb vs chunk) + `t_embedding_norm` 적용 위치 확인 → D4 수정 범위 확정.

### Ticket 1. `anima38.py` → `anima.py` 개편 + 3.8B 제거
- 대상: `backend/atelier/engine/anima38.py` → `anima.py`
- 삭제: `Anima38Pipeline`, `build_connector_v2`, `load_qwen35_te`, `dequantize_fp8_state_dict`, `looks_like_pack_dir`, `is_anima38_pack_dir`, `pack_status`, `REMAP_ADAPTER_TO_MODULE`, `_fallback_te_path` 중 팩 전용 경로.
- **`build_anima_dit` 내 `self.anima_v2_connector = build_connector_v2(cfg)` 라인 동시 제거** (v1 누락분 — 빠지면 Ticket 1 직후 NameError).
- `AnimaPipeline` 승격(§3.1), 출력 접두사 `anima-txt2img` 통일.
- 토크나이저 2개 리소스 내장 + `_find_tokenizer` 오프라인 안전화(§3.2).

### Ticket 2. forward 완성 (D1·D3·D4·D6) — 성패를 가르는 티켓
- §3.2~3.4 전체 구현. **하드코딩 제거**(D10): 68/64/1024 등을 cfg 파생값으로 — tiny config가 어댑터 포함 전 경로를 실제로 타도록.
- acceptance test (전부 CPU 실행 가능):
  1. patchify 골든 벡터(Ticket 0의 red → green)
  2. unpatchify 골든 역변환 + 왕복 항등(보조)
  3. adaLN: 고정 입력/가중치에서 `(adaln_mlp(emb)+lora).chunk(3)` 골든 값 대조 — 두 분배 방식 출력이 수치적으로 다름 확인済み
  4. RoPE: 버퍼 [21]/[22] ↔ 주파수 테이블 정합, self-attn만 적용 확인
  5. 어댑터: T5 ids 입력 경로 + `norm(out_proj(x))` 순서 + GELU 활성함수 확인
  6. CFG: batch 1/2/4에서 cond-latent 짝 정합

### Ticket 3. 라우터·테스트·스크립트 일괄 치환
- 대상: `api/routes/generate.py`, `models.py`, `downloads.py`, `tests/test_anima38.py`→`test_anima.py`, `scripts/smoke_anima38.py`→`smoke_anima.py`
- `generate.py`: `configure()`/`get_pipeline()` 모두 `anima.is_anima_dit_file()` → `AnimaPipeline` 단일 분기.
- `models.py`: `_scan` 팩 분기·`set_active`의 `anima38pack` kind 제거, 단일 DiT 감지(`type:"anima"`).
- `downloads.py`: KINDS에서 `"pack"` 제거, `/api/pack-missing` 삭제.
- `_detect_layers`: 28/40 외 RuntimeError(D8).
- `smoke_anima.py`: 2B/2.9B 인자 지원 + VAE 키 리포트 출력 단계 추가.

### Ticket 4. 프론트엔드 정리 + 초기 추천값
- "Anima 3.8B 팩" 문구·`kind="pack"` 옵션·배지 제거, "Anima (2B / 2.9B)" 통일.
- Anima 선택 시 초기 추천값 자동 세팅: `sampler="euler", scheduler="sgm_uniform", cfg_scale=4.0, steps=30` (선택지 자체는 유지).
- LoRA 미지원 안내를 콘솔 print → **API 응답 메타/토스트**로 노출.

### Ticket 5. 보안·동시성 (D9·D5)
- `train.py`: `output_name = os.path.basename(...)` + 빈 값/`.`/`..` 거부(422). `_train_lock.acquire(blocking=False)` 실패 시 409.
- `generate.py`: 추론 구간 `threading.Lock`(또는 단일 워커 큐). **모델 전환(`set_active`)과 진행 중 생성 레이스도 동일 락으로 방어.**
- CFG `repeat_interleave` 확장(§3.6).

### Ticket 6. CI 테스트 게이트 신설
- `.github/workflows/test.yml`: push/PR 트리거, CPU torch로 `uv run pytest tests/ -q` + `npm test && npm run build`.
- `release.yml` build job에 test 선행 dependency 추가 — "270 passed"를 로컬 수동에서 게이트로 승격.

## 5. 검증 계획
1. **CPU 단위**: §Ticket 2 acceptance 전체 (GPU 불필요).
2. **VAE 단독**: 실사진 encode→decode 왕복 (DiT와 오차 분리, D7 검증).
3. **GPU 실측**: 2B 512px·4스텝 스모크 → 2B/2.9B 각 1024px·30스텝 품질 확인, batch 2/4 CFG 정합 확인.
4. **교차 검증**: ComfyUI에서 동일 체크포인트·동일 시드 생성 결과와 구조적 유사성 비교(sinusoidal 분모 등 잔여 수치 오차 최종 sanity).

## 6. 리스크 / 미결
- sinusoidal 분모(half vs half−1), fps modulation 미세 차이 → §5-4로 해소.
- T5 토크나이저 번들 용량(수 MB)·라이선스(Apache-2.0) NOTICE 표기.
- 2.9B는 커뮤니티 파생으로 정규 테스트 대상이 아님(sd-scripts 명시) — 스모크 자체 운영.
- `t_embedding_norm` 위치가 Ticket 0-3에서 MLP 후로 확인되면 D4 범위 확대.

## 7. 작업 체크리스트
- [ ] Ticket 0: D1 골든 테스트 red 커밋 + adaLN 입력 트레이싱 (ast 검사는 완료)
- [ ] Ticket 1: anima.py 개편·3.8B 제거 (connector 생성 라인 포함)
- [ ] Ticket 2: forward 완성 + acceptance 6종 green
- [ ] Ticket 3: 라우터·테스트·스크립트 치환
- [ ] Ticket 4: 프론트 정리 + 추천값 세팅
- [ ] Ticket 5: 경로 검증 + 실행 락 + CFG 수정
- [ ] Ticket 6: CI 게이트
- [ ] §5 검증 1~4 통과
