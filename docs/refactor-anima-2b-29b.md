# Anima 2B / 2.9B 전용 파이프라인 전환 실행 명세서 (v2 초안)

## 1. 배경 및 목표

- 현황: `anima38.py`에 3.8B 클린룸 추정 구현체가 있으나 연산 순서 미공개로 정상 추론 불가. **추가 검수에서 2B 경로에도 치명적 결함 확인**(§2 참조).
- 결정: 3.8B 지원 공식 중단. Anima Base(2B, 28블록) / 2.9B(40블록) 단일 파이프라인 집중.
- 목표:
  - 3.8B 데드 코드·팩 경로 일괄 제거
  - **레퍼런스 대조로 확정된 데이터플로우(§3) 기준으로 forward 완성** — 더 이상 "추정" 아님
  - 라우팅 통일, 보안·동시성 방어, CI 테스트 게이트 신설

## 2. 검수에서 확인된 기존 결함 (수정 대상 목록)

| # | 위치 | 결함 | 심각도 |
|---|---|---|---|
| D1 | `_unpatchify` | patchify는 (C,p,p) 레이아웃인데 (p,p,C)로 복원 → 채널 뒤섞임. 수치 왕복 검증으로 불일치 확인 | 치명 |
| D2 | `AnimaDiT.forward` | temb 계산 후 미사용, final_layer 호출부 문법 손상 의심 (로컬 `ast.parse`로 확인 필요) | 치명 |
| D3 | `encode_prompt` | llm_adapter에 Qwen hidden 직결 + embed/norm/out_proj 무시. 정답은 T5 ids 쿼리 경로 (§3.2) | 치명 |
| D4 | 블록 adaLN | 6144 사전 chunk 방식. 정답은 각 MLP 출력 + t_emb 후 chunk (§3.3) | 치명 |
| D5 | `txt2img` CFG | `cond_in.expand(batch,…)` — CFG 시 batch=2 전제라 batch_size≠2에서 붕괴/오염 | 높음 |
| D6 | SelfAttention | RoPE 미적용 (pos_embedder 버퍼 방치) | 높음 |
| D7 | `_load_vae`(2B) | 기본 config + strict=False → 키 불일치 시 랜덤 가중치 silent 로드 | 높음 |
| D8 | `_detect_layers` | 감지 실패 시 28 폴백 → 2.9B 가중치 silent drop | 중간 |
| D9 | `train.py` | `_train_lock` 미사용, `output_name` 경로 탈출 가능 | 중간 |
| D10 | tiny 테스트 | hidden=64인데 어댑터 1024 고정 등 하드코딩 → 실제 경로 미검증 | 중간 |

## 3. 확정 기술 결정 (레퍼런스 대조 완료)

> 근거: ComfyUI `comfy/ldm/anima/model.py` + `comfy/ldm/cosmos/predict2.py`(NVIDIA Cosmos-Predict2, Apache-2.0) [[19]], kohya sd-scripts Anima 문서 [[4]]. **연산 순서는 공개 레퍼런스로 확정됐으므로 "클린룸 추정" 문구는 폐기하고, 수식·구조 기술 기반으로 재구현하되 라이선스 고지(NOTICE)를 추가한다.**

### 3.1 모듈/참조 정리
- 하위 호환 심 없이 일괄 치환 (기존 결정 유지)
- `Anima2BPipeline` → `AnimaPipeline` 승격, 블록 수 자동 감지 (28=2B, 40=2.9B, **그 외/감지 실패는 에러**)

### 3.2 텍스트 조건 경로 (D3 수정 — 최대 변경점)
```
프롬프트 ─┬─ Qwen3-0.6B TE → last_hidden_state (B,S,1024)   [context]
          └─ T5 tokenizer(google/t5-v1_1-xxl 어휘) → ids (B,L≤512)
llm_adapter:
  x = embed(t5_ids)                          # [32128,1024]
  for blk in blocks(6):
    x = x + self_attn(RMSNorm(x), 1D RoPE)   # 양방향
    x = x + cross_attn(RMSNorm(x), context=Qwen hidden, q/k 각각 1D RoPE)
    x = x + mlp(RMSNorm(x))                  # Linear→GELU→Linear (SiLU 아님!)
  cond = RMSNorm(out_proj(x))                # norm이 out_proj 뒤
cond 길이 <512면 512로 zero-pad
```
- 어댑터 attention: 16 heads × 64 dim, 1D RoPE(theta=10000, 표준 rotate_half)
- **토크나이저 2개 내장 필수**: `resources/qwen3_06b_tokenizer/` + `resources/t5_tokenizer/`(tokenizer 파일만, 모델 가중치 불필요). 오프라인 100% 로드. HF 온라인 폴백 제거.

### 3.3 DiT 시간 조건 (D4 수정)
```
emb = t_embedding_norm(sinusoidal(t))        # norm은 sinusoidal에 적용
adaln_lora = t_embedder[1](emb)              # (B,6144), chunk하지 않음
각 경로별: (adaln_mlp_x(emb) + adaln_lora).chunk(3) → shift/scale/gate
final_layer: (adaln(emb) + adaln_lora[..., :4096]).chunk(2)
```
- sinusoidal: cos 먼저, 분모 `half_dim` (half-1 아님 — 실측 대조 필요 항목으로 남김)

### 3.4 x_embedder 68차원 (확정)
- `(16 latent ch + 1 padding mask) × temporal_patch 1 × 2 × 2 = 68`
- padding mask는 이미지 생성 시 0 텐서 concat. Rearrange 순서 `b c (t r) (h m) (w n) → b t h w (c r m n)` 준수
- unpatchify도 같은 레이아웃 역변환: `(p1 p2 t C)` 순서 (D1 수정)

### 3.5 3D RoPE (D6 수정)
- head_dim 128 → **t:44 / h:42 / w:42**, freq = `1/10000^(arange(0,dim,2)/dim)`
- 격자 (T=1, H=gh, W=gw), emb = `[cos,-sin,sin,cos]` 스택 → (L, 64, 2, 2) 행렬 쌍 방식, **self-attn에만 적용** (cross-attn엔 미적용)
- pos_embedder 버퍼는 체크포인트 값 그대로 로드해 freq 계산에 사용

### 3.6 VAE (D7 수정)
- `AutoencoderKLQwenImage` 유지, **config 명시(`z_dim=16` 등) + 키 매핑 후 로드, missing/unexpected 리포트 필수화**. unexpected 다수면 경고가 아니라 로드 실패 처리
- latents scaling: `latents_mean/std`(per-channel) 또는 `scaling_factor`를 **체크포인트/config에서 실측**해 적용 (0.18215 폴백 삭제)
- 4D↔5D: decode 전 `unsqueeze(2)`로 T=1 부여 후 결과 squeeze — diffusers 버전별 동작 스모크로 확정
- 압축률 8×, 16ch 유지 확인됨 [[4]]

### 3.7 샘플러
- Rectified Flow 모델임을 명시 [[4]]. 기존 samplers.py 전체 유지 + 초기 추천값(Euler + sgm_uniform, CFG 4.0, 30스텝) 자동 세팅 (기존 결정 유지)
- 단, 스케줄러가 flow-matching sigma 정의와 호환되는지 스모크에서 확인하는 항목 추가

## 4. 티켓 분해

### Ticket 0. 긴급 검증 (선행, 반나절)
- 로컬에서 `ast.parse(anima38.py)` — D2 문법 손상 여부 확정
- 패치 전후 CPU tiny 왕복 테스트 스캐폴드 작성 (D1 재현 테스트 먼저 red으로 커밋)

### Ticket 1. anima38.py → anima.py 개편 + 3.8B 제거
- 삭제: `Anima38Pipeline`, `build_connector_v2`, `load_qwen35_te`, `dequantize_fp8_state_dict`, 팩 함수 전부, `REMAP_ADAPTER_TO_MODULE`
- **`build_anima_dit` 내 `self.anima_v2_connector = build_connector_v2(cfg)` 라인 동시 제거** (v1 명세서 누락분 — 이거 빠지면 Ticket 1 직후 NameError)
- llm_adapter에서 v2 의존 없는 구조로 재정의 (§3.2)
- 파일명 접두사 `anima-txt2img` 통일, 토크나이저 내장 (§3.2)

### Ticket 2. forward 완성 (D1·D3·D4·D6)
- §3.2~3.5 전체 구현. 항목별 acceptance test:
  - patchify↔unpatchify 항등 왕복 (랜덤 텐서, 채널 우선 레이아웃)
  - adaLN: emb+adaln_lora 합산 후 chunk 검증
  - RoPE: 버퍼 shape [21]/[22]와 주파수 테이블 일치, self-attn만 적용 확인
  - 어댑터: T5 ids 입력 경로 + norm(out_proj(x)) 순서 검증
- **하드코딩 제거**: 68/64/1024 등을 cfg 파생값으로 (D10 — tiny config가 전 경로를 실제로 타도록)

### Ticket 3. 라우터·테스트·스크립트 일괄 치환
- v1과 동일 + `models.py`의 `_scan` 팩 분기 제거, `set_active`의 kind 필터에서 `anima38pack` 제거
- `_detect_layers`: 28/40 외에는 RuntimeError (D8)
- `smoke_anima.py`: 2B/2.9B 인자, VAE 키 리포트 출력 단계 추가

### Ticket 4. 프론트엔드 정리 + 초기 추천값
- v1과 동일. 추가: LoRA 미지원 안내를 콘솔 print가 아닌 **API 응답 메타/토스트**로 노출

### Ticket 5. 보안·동시성 (D9)
- `train.py`: `output_name = os.path.basename(...)` + 빈 값/`.`/`..` 거부, `_train_lock.acquire(blocking=False)` 실패 시 409
- `generate.py`: 추론 구간 `threading.Lock` (또는 단일 워커 큐). **모델 전환과 진행 중 생성 레이스도 같은 락으로 방어**
- CFG 배치: `repeat_interleave` 기반 neg/pos 확장 (D5)

### Ticket 6. CI 테스트 게이트 신설 (신규)
- `.github/workflows/test.yml`: push/PR 트리거, CPU torch로 `pytest -q` + `npm test && npm run build`
- release.yml의 build job에 test 선행 dependency 추가

## 5. 검증 계획
1. CPU: 왕복/키매핑/어댑터 경로 단위 테스트 (GPU 불필요)
2. GPU 실측: 2B 512px 4스텝 스모크 → **VAE encode(실사진)→decode 왕복으로 VAE 단독 검증 먼저** (DiT 오차와 VAE 오차 분리)
3. 2B/2.9B 각 1024px 30스텝 품질 확인, batch 2/4 CFG 정합성 확인
4. ComfyUI 동일 체크포인트·동일 시드 출력과 구조적 유사성 비교 (최종 sanity)

## 6. 리스크 / 미결
- sinusoidal 분모(half vs half-1), fps modulation 등 미세 수치는 레퍼런스 대조로도 잔여 오차 가능 → 3번 비교로 잡는다
- T5 토크나이저 번들 용량(~수 MB)과 라이선스(Apache-2.0) 표기
- 2.9B는 커뮤니티 파생이라 정규 테스트 대상이 아니라는 점 명시 [[4]]

---

v1 대비 핵심 차이 요약: **"추정" 3건(68ch·temb 분배·어댑터 플로우)을 공개 레퍼런스로 확정**했고, 특히 어댑터가 T5 토큰 쿼리 구조라는 건 v1 명세서에 없던 최대 수정사항이야. Ticket 0/6이 신규고, Ticket 2가 사실상 프로젝트 성패를 가르는 티켓이 됐어.
