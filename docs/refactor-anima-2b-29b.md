# Anima 2B / 2.9B 전용 파이프라인 전환 실행 명세서 (v2.2)

> **개정 이력**
> - v1(2026-11-28): 3.8B 중단 결정 + 티켓 초안
> - v2.1: "미확인 사항" 3건을 공개 레퍼런스 대조로 확정. 코드 검수 결함(D1~D10) 통합. D2(문법 손상 의심)는 로컬 `ast.parse` + 육안 확인으로 기각.
> - **v2.2: D11(σ 곡선 공급원 누락) 신설. ComfyUI 종단 간 실측(전 샘플러 정상 생성 확인)과 정합하도록 샘플러 정책 확정 — 종류 제한 없음, flow σ 곡선 주입만 필요. §3.2에 t5xxl_weights·pad 마스킹 보강, §3.5에 Wan21식 정규화 힌트 반영.**

## 1. 배경 및 목표

- **현황**: `anima38.py`에 Anima 3.8B(52블록 DiT + Qwen3.5 4B + v2 커넥터) 클린룸 추정 구현체가 있으나 연산 순서 미공개로 정상 추론 불가. 추가 검수에서 **2B 경로에도 체크포인트 비호환 결함 다수 확인**(§2).
- **결정**: Anima 3.8B 지원 공식 중단. 아키텍처 호환인 Anima Base(2B, 28블록) / Anima 2.9B(40블록) 단일 파이프라인 집중.
- **목표**:
  - 미작동 3.8B 데드 코드·팩(Pack) 경로 일괄 제거
  - `generate.py` ↔ `anima.py` 라우팅 통일
  - 레퍼런스로 확정된 데이터플로우(§3) 기준 forward 완성
  - **ComfyUI에서 실측 검증된 생성 조건(flow σ 곡선 + 전 샘플러)을 atelier 커스텀 루프에 이식**
  - 보안·동시성 방어 및 CI 테스트 게이트 신설

## 2. 검수 확정 결함 목록

| # | 위치 | 결함 | 심각도 |
|---|---|---|---|
| D1 | patchify / `_unpatchify` | 토큰 레이아웃이 레퍼런스 `(c r m n)` channel-major와 불일치. 자체 왕복이 성립해도 체크포인트 가중치와 비호환 → **양쪽 통일 수정** | 치명 |
| ~~D2~~ | ~~forward 문법~~ | 로컬 확인 결과 정상(`t_embedder[1](temb)` 등). 추출 도구 아티팩트 — **기각** | — |
| D3 | `encode_prompt` | llm_adapter에 Qwen hidden 직결 + `embed`/`norm`/`out_proj` 무시. 정답은 **T5 ids 쿼리 + Qwen hidden cross-attn**(§3.2) | 치명 |
| D4 | 블록 adaLN | 경로별 adaln MLP 입력이 chunk된 `t_sa/t_xa/t_mlp` — 정답은 **emb 원본 입력 후 출력에 공유 adaln_lora 가산再 chunk**(§3.3). `t_embedding_norm` 위치는 Ticket 0에서 트레이싱 확정 | 치명 |
| D5 | `txt2img` CFG | `cond_in.expand(batch,…)`는 batch=2 전제. batch≠2에서 붕괴/오염 → `repeat_interleave` | 높음 |
| D6 | SelfAttention | 3D RoPE 미적용(pos_embedder 버퍼 방치) | 높음 |
| D7 | `_load_vae`(2B) | 기본 config + `strict=False` → 키 불일치 시 랜덤 가중치 silent 로드 | 높음 |
| D8 | `_detect_layers` | 감지 실패 시 28 폴백 → 2.9B 가중치 silent drop | 중간 |
| D9 | `train.py` | `_train_lock` 미사용, `output_name` 경로 탈출 가능 | 중간 |
| D10 | tiny 테스트 | 어댑터 1024·x_embedder 68 등 하드코딩 → tiny config가 실제 경로를 못 탐 | 중간 |
| **D11** | `txt2img` 스케줄러 | **σ 곡선 공급원 누락.** ComfyUI는 모델(FLOW)이 σ∈[0,1] 곡선을 공급하지만, atelier는 스케줄러 기본 config가 공급 → EDM σ(최대 ~157)로 학습 분포 밖. **샘플러 종류 문제가 아님**(§3.6) | 치명 |

## 3. 확정 기술 결정 (Architecture Decisions)

> 근거: ComfyUI `comfy/ldm/anima/model.py`, `comfy/ldm/cosmos/predict2.py`(NVIDIA Cosmos-Predict2, Apache-2.0), `position_embedding.py`, `model_sampling.py`(CONST + ModelSamplingDiscreteFlow), kohya sd-scripts Anima 문서, Forge 통합 사례 문서. 그리고 **본 프로젝트의 ComfyUI 종단 간 실측**(전 샘플러 정상 생성).
> 수식·구조 기술 기반 재구현 + 출처·라이선스 고지(NOTICE). "클린룸 추정" 전제 폐기(v2.1 유지).

| 항목 | 확정 결정 | 근거 |
|---|---|---|
| 텍스트 조건 | T5 토크나이저 ids → `llm_adapter.embed` 쿼리, Qwen3-0.6B hidden을 cross-attn context (§3.2) | ComfyUI LLMAdapter.forward, sd-scripts |
| x_embedder | **68 = (16 latent + 1 padding mask) × 1 × 2 × 2**, 레이아웃 `(c r m n)` | Cosmos PatchEmbed |
| adaLN | emb = norm(sinusoidal); lora = t_embedder[1](emb); 각 경로 `(adaln_mlp(emb)+lora).chunk(3)` (§3.3) | Cosmos Block.forward |
| 3D RoPE | head_dim 128 → **t:44 / h:42 / w:42**, `[cos,-sin,sin,cos]` 행렬 쌍, self-attn만 (§3.4) | VideoRopePosition3DEmb — 버퍼 [21]/[22] 정합 |
| VAE | AutoencoderKLQwenImage, 16ch·8×, config 명시 로드 (§3.5) | sd-scripts `dim=96, z_dim=16` |
| **샘플러** | **전체 지원 유지 + 초기 추천값 세팅(v1 복원). 단 Anima 경로는 flow native σ(shift=3.0) 위에서 구동**(§3.6) | ComfyUI 실측 + 동치 증명 |
| 모듈 정리 | 심 없이 일괄 치환 | v1 유지 |

### 3.1 파이프라인 구조
- `Anima2BPipeline` → `AnimaPipeline` 승격. 블록 자동 감지: **28=2B, 40=2.9B, 그 외/실패는 RuntimeError**(D8).
- 구성: Qwen3-0.6B TE + T5 토크나이저 + llm_adapter(DiT 내장) + DiT + Qwen-Image VAE.

### 3.2 텍스트 조건 경로 (D3)
```
프롬프트 ─┬─ Qwen3 tokenizer(pad=151643) → Qwen3-0.6B TE
          │    → last_hidden_state (B,S,1024)                [context]
          │    ※ pad 이후 위치 attention mask zeroing 처리 필수
          └─ T5 tokenizer(google/t5-v1_1-xxl 어휘)
               → t5_ids (B,L≤512), t5_weights(emphasis 배율)  [query 소스]

llm_adapter:
  x = embed(t5_ids)                            # [32128,1024]
  for blk in blocks(6):
    x = x + self_attn(RMSNorm(x))              # 양방향, 1D RoPE(q,k)
    x = x + cross_attn(RMSNorm(x), ctx=Qwen hidden)  # 1D RoPE(q,k 각각)
    x = x + mlp(RMSNorm(x))                    # Linear→GELU→Linear (SiLU 아님)
  cond = RMSNorm(out_proj(x))                  # norm은 out_proj 뒤
  cond = cond * t5_weights                     # 토큰별 emphasis 적용 (B,1,L,1)
cond 길이 <512 → 512로 zero-pad
```
- 어댑터 attention: 16 heads × 64 dim, 1D RoPE theta=10000, 표준 rotate_half(DiT 3D와 별개).
- 네거티브 프롬프트 동일 경로. T5는 **토크나이저만** 사용(인코더 forward 없음).
- **토크나이저 2개 리소스 내장**: `resources/qwen3_06b_tokenizer/` + `resources/t5_tokenizer/`. HF 온라인 폴백 제거, 없으면 한국어 에러. 오프라인 100% 로드.

### 3.3 DiT 시간 조건 (D4)
```
emb        = t_embedding_norm(sinusoidal(t))   # norm은 sinusoidal 직후
adaln_lora = t_embedder[1](emb)                # (B,6144) — 사전 chunk 금지
각 경로:  (adaln_modulation_x(emb) + adaln_lora).chunk(3) → shift/scale/gate
final:    (final_adaln(emb) + adaln_lora[..., :2*H]).chunk(2)
modulate: LayerNorm(affine 없음) * (1+scale) + shift
```
- sinusoidal: cos 먼저, 분모 `half_dim`. 잔여 수치 오차는 §5-4 교차검증으로.
- **t는 σ×1000** (§3.6에서 공급).

### 3.4 패치화·RoPE (D1·D6)
- patchify: `b c (t r) (h m) (w n) → b t h w (c r m n)`, r=1, m=n=2. padding mask 채널은 이미지 생성 시 0 concat.
- unpatchify: 동일 레이아웃 역변환 — **양쪽 channel-major 통일**.
- 3D RoPE: freq = `1/10000^(arange(0,dim,2)/dim)`, 격자 (T=1,H=gh,W=gw), 축 순서 t→h→w, `[cos,-sin,sin,cos]` 스택 → (L,64,2,2). pos_embedder 버퍼는 체크포인트 값 로드해 freq 계산에 사용. **self-attn만, cross-attn 미적용.**

### 3.5 VAE (D7)
- `AutoencoderKLQwenImage` 유지. **config 명시(z_dim=16 등) + 키 매핑 후 로드, missing/unexpected 리포트 필수**. 핵심 키 누락 시 로드 실패(RuntimeError→503).
- latents 정규화: **Wan21식 per-channel `latents_mean/std` 우선 확인**(Forge가 Anima VAE를 Wan 스타일로 처리하는 것과 정합), 값을 체크포인트/config에서 추출. **0.18215 폴백 삭제.**
- 4D↔5D: decode 전 T=1 축 부여 후 squeeze — diffusers 버전별 동작 스모크 확정.
- 검증 순서: **VAE 단독 encode→decode 왕복을 DiT보다 먼저**(오차 분리).

### 3.6 생성 루프·스케줄러 (D5·D11) — v2.2 핵심 개정

**원칙: ComfyUI 실측 조건의 이식.** ComfyUI에서 전 샘플러가 정상이었던 것은 FLOW 모델이 σ∈[0,1] 곡선을 공급했기 때문. 수학적으로 σ∈[0,1] + 입력 스케일링 없음이면 1차 결정론 step은 EPS/flow 관점이 동치(`x_next = x + (σ_next−σ)·out`, 항등식 확인 완료). 따라서 **샘플러 종류를 제한할 필요 없고, 곡선 공급원만 이식하면 된다.**

```
AnimaPipeline.txt2img:
  1) flow_native = FlowMatchEulerDiscreteScheduler(shift=3.0)
                   .set_timesteps(steps).sigmas          # σ∈[0,1], 내림차순
  2) noise_schedule ≠ auto면:
       sigmas = make_noise_sigmas(schedule, flow_native, steps)   # 기존 함수 재사용
     아니면 sigmas = flow_native
  3) scheduler = build_scheduler(sampler_name)
     scheduler.set_timesteps(sigmas=sigmas)              # 미지원 클래스는 래퍼 폴백
     timesteps = σ × 1000                                # 학습 범위 [0,1000] 보장
  4) 일반 루프: latents → dit(latents, t, cond) → scheduler.step
```
- 수치 확인 완료: sgm_uniform on flow(8스텝) = `[1.0, 0.9545, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3, 0.0]`, karras on flow = `[1.0, 0.8523, ..., 0.3, 0.0]` — 9종 전부 [0,1] 내 성립.
- `build_scheduler(name, base_config=flow_cfg)` 주입안은 **폐기**: `from_config`는 클래스 고유 필드만 계승하고 σ 계산식은 클래스마다 달라 무효. native 갈아끼우기가 정답.
- 초기 추천값: `sampler="euler", scheduler="sgm_uniform", cfg_scale=4.0, steps=30` 유지 가능(flow_euler도 동일 곡선이라 무방). 선택지 전체 유지.
- CFG(D5): `cond_in = cat([neg,pos])` 후 `repeat_interleave(batch, dim=0)` — `[neg×B, pos×B]`가 `lat_in=[latents,latents]`와 짝 정합(확인 완료).
- ancestral/SDE 계열은 확률성 주입이 있어 flow 대비 품질/재현성 차이가 날 수 있음 — 차단하지 않되 note에 명시(기존 `approximate` 고지 관례 활용).

## 4. 티켓 분해

### Ticket 0. 선행 검증 (반나절)
- ~~ast.parse~~ 완료(D2 기각).
- **D1 골든 벡터 테스트 red 선행 커밋**: 2×2 latent·4ch, 채널 c 값 `(c+1)*1000`+픽셀오프셋, p=2 → 첫 토큰 기대값 `[1000,1001,1002,1003, 2000,...,4003]`. 현행 (p,p,C)는 `[1000,2000,3000,4000,...]`로 즉시 검출. **왕복 항등만으론 부족**(양쪽 같은 오류면 통과) — 골든이 주 검사.
- forward 트레이싱: adaln 입력 출처(emb vs chunk) + `t_embedding_norm` 위치 → D4 범위 확정.

### Ticket 1. `anima38.py` → `anima.py` + 3.8B 제거
- 삭제: `Anima38Pipeline`, `build_connector_v2`, `load_qwen35_te`, `dequantize_fp8_state_dict`, 팩 함수 전부, `REMAP_ADAPTER_TO_MODULE`.
- **`build_anima_dit` 내 `self.anima_v2_connector = build_connector_v2(cfg)` 라인 동시 제거**(v1 누락분).
- `AnimaPipeline` 승격, 출력 접두사 `anima-txt2img`, 토크나이저 2개 내장(§3.2).

### Ticket 2. forward 완성 + 스케줄러 이식 (D1·D3·D4·D6·D11) — 성패 티켓
- §3.2~3.4, §3.6 구현. 하드코딩 제거(D10): 68/64/1024를 cfg 파생값으로.
- **acceptance test 7종 (전부 CPU 가능)**:
  1. patchify 골든 벡터(Ticket 0 red→green)
  2. unpatchify 골든 역변환 + 왕복 항등(보조)
  3. adaLN 골든: 고정 입력(seed=0, D=8)에서 `(adaln_mlp(emb)+lora).chunk(3)` shift 앞 3값 `[-3.121258, -0.701531, -4.245319]` 대조
  4. RoPE: 버퍼 [21]/[22] ↔ 주파수 테이블 정합, self-attn만 적용
  5. 어댑터: T5 ids 경로 + `norm(out_proj(x))` 순서 + GELU + t5_weights 곱셈
  6. CFG: batch 1/2/4 cond-latent 짝 정합
  7. **σ 범위: 전 샘플러×스케줄러 조합에서 첫 σ≤1.0, max(timesteps)≤1000, 단조감소 assert**

### Ticket 3. 라우터·테스트·스크립트 치환
- `generate.py`: `configure()`/`get_pipeline()` 모두 `anima.is_anima_dit_file()` → `AnimaPipeline` 단일 분기.
- `models.py`: `_scan` 팩 분기·`anima38pack` kind 제거, 단일 DiT 감지(`type:"anima"`).
- `downloads.py`: `"pack"` KIND·`/api/pack-missing` 삭제.
- `test_anima38.py`→`test_anima.py`, `smoke_anima38.py`→`smoke_anima.py`(2B/2.9B 인자 + VAE 키 리포트 단계).
- `_detect_layers`: 28/40 외 RuntimeError(D8).

### Ticket 4. 프론트엔드 정리 + 추천값
- 3.8B 팩 문구·`kind="pack"`·배지 제거, "Anima (2B / 2.9B)" 통일.
- Anima 선택 시 초기 추천값 세팅(§3.6). 선택지 전체 유지.
- LoRA 미지원 안내: 콘솔 print → API 응답 메타/토스트.

### Ticket 5. 보안·동시성 (D9·D5)
- `train.py`: `output_name = os.path.basename(...)` + 빈 값/`.`/`..` 거부(422), `_train_lock.acquire(blocking=False)` 실패 시 409.
- `generate.py`: 추론 구간 Lock(또는 단일 워커 큐). **모델 전환×진행 중 생성 레이스도 동일 락**.
- CFG `repeat_interleave`(§3.6).

### Ticket 6. CI 게이트
- `.github/workflows/test.yml`: push/PR 트리거, CPU torch `pytest -q` + `npm test && npm run build`.
- `release.yml` build에 test 선행 dependency.
- **GPU 스모크는 CI 불가하므로 릴리즈 체크리스트에 수동 단계로 박제**(§5-3). "단위 테스트 통과 ≠ 추론 검증" 재발 방지.

## 5. 검증 계획
1. **CPU 단위**: acceptance 7종 전체.
2. **VAE 단독**: 실사진 encode→decode 왕복(D7, 오차 분리).
3. **GPU 실측**: 2B 512px·4스텝 스모크 → 2B/2.9B 1024px·30스텝, batch 2/4 CFG 확인.
4. **ComfyUI 재현 비교**: 동일 체크포인트·시드·샘플러로 **이미 실측 성공한 ComfyUI 결과와 직접 비교** — 본 프로젝트 최강 오라클. sinusoidal 분모 등 잔여 수치 오차 여기서 해소.

## 6. 리스크 / 미결
- sinusoidal 분모(half vs half−1), fps modulation 미세 차이 → §5-4.
- Comfy `supported_models.py`의 `class Anima` 원문(shift/multiplier) 직접 인용 미완 — repo의 flow_euler 노트(shift 3.0) + Forge 문서 + FLOW 로그 3중 교차 근거로 신뢰, 원문 대조는 착수 시 확인.
- T5 토크나이저 번들 용량·Apache-2.0 NOTICE 표기.
- 2.9B는 커뮤니티 파생(정규 테스트 대상 아님) — 스모크 자체 운영.
- `t_embedding_norm` 위치가 Ticket 0에서 MLP 후로 확인되면 D4 범위 확대.

## 7. 작업 체크리스트

> 진행 상태: 2026-11-29 기준 실측 반영.

- [x] Ticket 0: D1 골든 테스트 + adaLN 트레이싱 (골든 green까지 완료, `t_embedding_norm`은 sinusoidal 직후로 확정)
- [x] Ticket 1: anima.py 개편·3.8B 제거 (connector 생성 라인 포함, 원격 푸시·구 파일 삭제 완료)
  - [ ] 토크나이저 내장: T5 번들 커밋·푸시 완료(spiece.model은 바이너리라 원격 제외, tokenizer.json으로 로드 가능), Qwen3-0.6B 번들은 로컬 준비 완료(미커밋)
- [ ] Ticket 2: forward 완성 + 스케줄러 이식 + acceptance 7종 green
  - [x] forward 완성 (D1·D3·D4·D6·D10) + acceptance 1~6번 green
  - [x] 스케줄러 이식 (D11, §3.6): flow native σ 주입 — `build_flow_scheduler`로 구현 (UniPC는 `use_flow_sigmas=True` 재생성, 그 외는 래퍼 폴백식 직접 대입 + timesteps=σ×1000). 커밋·푸시 완료
  - [x] acceptance 7번: σ 범위 전 조합 assert — 32샘플러×10스케줄=320조합 중 310개 통과, lms 10개는 scipy 부재로 skip (환경 문제)
  - [ ] §3.2 보강분: Qwen pad 이후 attention mask zeroing은 구현 완료(로컬, 미커밋). `cond * t5_weights`(emphasis) 곱셈은 잔여 — 앱 전체에 emphasis 구문 파서가 없어(plain 문자열만 존재) 파서 도입 여부·방식 결정 필요
- [x] Ticket 3: 라우터·테스트·스크립트 치환
- [x] Ticket 4: 프론트 정리 + 추천값 (LoRA 안내는 job `notices` 메타 + 화면 표시)
- [x] Ticket 5: 경로 검증 + 실행 락 + CFG 수정
- [x] Ticket 6: CI 게이트 (test.yml 신설·release 게이트, 워크플로 파일은 웹 UI 업로드로 반영·SHA 검증 완료)
  - [x] GPU 스모크 수동 체크리스트 박제 — `docs/gpu-smoke-checklist.md` (실행 자체는 §5-3으로 잔여)
- [ ] §5 검증 1~4 통과 (특히 4: ComfyUI 재현 비교)
  - [x] 1. CPU 단위: acceptance 7종 전체 green (357 passed, lms만 scipy 부재로 skip)
  - [ ] 2. VAE 단독 왕복
  - [ ] 3. GPU 실측 스모크
  - [ ] 4. ComfyUI 재현 비교 (pos_embedder 버퍼 해석 확정 포함)
