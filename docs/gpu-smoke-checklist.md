# Anima GPU 실측 스모크 체크리스트

> 근거: 실행 명세서 v2.2 §5 검증 계획 2~4 + Ticket 6 (GPU 스모크는 CI 불가 → 수동 단계로 박제).
> "단위 테스트 통과 ≠ 추론 검증" — 릴리즈 전 이 체크리스트를 전부 통과해야 한다.
> 실행 환경: RunPod 등 24GB+ GPU. **포드가 도는 동안 10분 간격으로 상태 확인**하고, 끝나면 반드시 종료(과금 중지)까지 확인할 것.

## 0. 사전 준비

- [ ] 포드 사양·시간당 가격을 확인하고 시작 승인을 받았다
- [ ] 모델 파일 배치 (모델 폴더에 함께 둘 것)
  - [ ] Anima DiT 단일 파일 (2B 또는 2.9B `.safetensors`)
  - [ ] Qwen3-0.6B TE 파일
  - [ ] VAE: `qwen_image_vae.safetensors` (Qwen Image VAE)
- [ ] 저장소 최신 상태로 클론/동기화, `backend/.venv` 준비

## 1. VAE 단독 왕복 (§5-2, DiT보다 먼저 — 오차 분리)

- [ ] 실사진 1장으로 encode → decode 왕복 실행
- [ ] 왕복 결과가 원본과 육안으로 동등 (색 깨짐·격자 무늬 없음)
- [ ] 로드 시 missing/unexpected 키 리포트 확인 — 핵심 키 누락이면 중단하고 원인부터

```bash
cd backend && .venv/bin/python - <<'EOF'
# AnimaPipeline 로드 후 내장 VAE만으로 왕복 (경로는 환경에 맞게)
from PIL import Image
import torch
from atelier.engine.anima import AnimaPipeline
pipe = AnimaPipeline(device="cuda")
pipe.load("<모델 폴더>")  # 실제 로드 인자는 현행 시그니처에 맞출 것
img = Image.open("<실사진>").convert("RGB")
# encode→decode 왕복은 _vae 인터페이스로 수행하고 결과를 저장해 육안 확인
EOF
```

## 2. 스모크 생성 (§5-3)

`scripts/smoke_anima.py`는 단계별 진단(1 GPU → 2 DiT 판정·블록 수 → 3 파이프라인 로드 → 4 생성)을 출력한다. 실패하면 **출력 전체를 그대로 회수**할 것.

- [ ] 2B 512px · 4스텝 스모크
  ```bash
  backend/.venv/bin/python scripts/smoke_anima.py /path/to/anima_2b.safetensors
  ```
- [ ] 2B 1024px · 30스텝 (euler / sgm_uniform / CFG 4.5)
- [ ] 2B batch 2 / batch 4 CFG 정합 (이미지 깨짐·프롬프트 오염 없음)
- [ ] 2.9B 동일 세트 (512 스모크 → 1024 · 30스텝 → batch 2/4)
- [ ] 샘플러 몇 종 교차 확인 (er_sde, dpmpp_2m_sde_gpu, res_multistep, uni_pc — D11 flow σ 주입 후에도 정상인지)

## 3. ComfyUI 재현 비교 (§5-4, 최강 오라클)

동일 체크포인트·시드·프롬프트·샘플러 조건으로 ComfyUI 실측 성공 이미지와 직접 비교한다.

- [ ] 비교 세트 고정: 체크포인트 / 시드 / 프롬프트 / 샘플러 / 스케줄러 / CFG / 스텝
- [ ] atelier 출력과 ComfyUI 출력의 구도·색감이 일치 (픽셀 단위 일치는 스케줄러 구현 차로 기대하지 않음)
- [ ] **pos_embedder 버퍼 해석 확정**: 현행 구현은 버퍼를 "지수 분수 테이블"로 가정 — 비교 결과가 어긋나면 버퍼=freq 자체 가설로 교체해 재비교
- [ ] 잔여 수치 오차(sinusoidal 분모 half vs half−1 등)가 남으면 여기서 해소하고 명세서 §6에 기록

## 4. 종료 처리

- [ ] 결과 이미지와 스모크 출력 로그를 VM으로 회수 (rsync `--partial --append-verify`)
- [ ] 포드 종료 + 과금 중지 확인
- [ ] 결과를 명세서 v2.2 §7 체크리스트와 이 문서에 반영 (통과/실패 + 날짜)

## 판정 기록

| 날짜 | 대상 | 단계 | 결과 | 비고 |
|---|---|---|---|---|
| | 2B | VAE 왕복 | | |
| | 2B | 스모크 512/1024 | | |
| | 2.9B | 스모크 512/1024 | | |
| | 공통 | ComfyUI 비교 | | |
