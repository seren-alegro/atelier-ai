# Anima 2B / 2.9B 전용 파이프라인 전환 실행 명세서

## 1. 배경 및 목표
 * 현황: anima38.py에 Anima 3.8B(52블록 DiT + Qwen3.5 4B + v2_connector)의 클린룸 추정 구현체가 포함되어 있으나, 공식 데이터플로우 및 연산 순서 미공개로 인해 정상 추론이 불가능한 상태입니다.
 * 결정: Anima 3.8B 지원을 공식 중단하고, 아키텍처가 100% 호환되는 Anima Base(2B, 28블록) 및 Anima 2.9B(40블록) 단일 파이프라인으로 집중합니다.
 * 목표:
   * 미작동하는 3.8B 관련 데드 코드 및 팩(Pack) 관련 경로 일괄 제거
   * generate.py와 anima.py 간 파이프라인 라우팅 불일치 해소
   * 3D RoPE 및 패딩 채널 보완을 통한 2B/2.9B 추론 완성 (기존 VAE·스케줄러 구현체는 그대로 유지)

## 2. 확정 기술 결정 (Architecture Decisions)
| 항목 | 확정 결정 (구현 기준) | 근거 |
|---|---|---|
| VAE | AutoencoderKLQwenImage 유지 (4D 텐서 그대로 사용) | 실제 체크포인트가 qwen_image_vae.safetensors이며 현재 _decode() 코드가 이미 4D로 정상 동작함 |
| DiT 구현 방식 | 자체 AnimaDiT 유지 + 3D RoPE 및 패딩 채널 보완 | 이미 AnimaDiT 키 매핑과 llm_adapter 가중치 로드가 검증되어 있으므로 외부 변환기 의존 없이 forward()만 완성 |
| 샘플러 / 스케줄러 | 기존 samplers.py 전체 지원 유지 + UI 초기 추천값만 자동 세팅 | 실측 테스트에서 기존 _NoiseScheduleWrapper 기반 스케줄러들이 정상 작동하므로 기능을 제한하지 않고 초기값(Euler + sgm_uniform, CFG 4.0, Steps 30)만 권장 세팅 |
| 모듈/참조 정리 | 하위 호환 심(Shim) 없이 전체 일괄 치환 | 테스트, 스모크 스크립트, 라우터, 프론트엔드 UI 표기까지 한 PR에서 3.8B 흔적을 완전히 제거 |

## 3. 파일별 변경 명세 (티켓 분해 기준)

### Ticket 1. anima38.py → anima.py 전면 개편 및 3.8B 제거
 * 대상 파일: backend/atelier/engine/anima38.py → backend/atelier/engine/anima.py
 * 작업 내용:
   * 3.8B 전용 코드 일괄 삭제: Anima38Pipeline, build_connector_v2, load_qwen35_te, dequantize_fp8_state_dict, looks_like_pack_dir, is_anima38_pack_dir, pack_status, REMAP_ADAPTER_TO_MODULE.
   * Anima2BPipeline을 AnimaPipeline으로 승격 (내부 _detect_layers()가 28블록=2B, 40블록=2.9B를 자동 감지하므로 단일 클래스로 양쪽 모두 커버).
   * 출력 파일명 접두사 통일: "anima2b-txt2img" → "anima-txt2img".
   * _find_tokenizer() 오프라인 안전화: 로컬 디렉토리(qwen3_06b_tokenizer)가 없을 때 허깅페이스 온라인 다운로드 대신 명확한 한국어 안내 에러를 띄우거나, backend/atelier/resources/qwen3_06b_tokenizer/에 토크나이저 파일(tokenizer.json, tokenizer_config.json)을 내장해 인터넷 없이도 100% 로드되도록 고정.

### Ticket 2. 자체 AnimaDiT 3D RoPE 및 입력 패딩 채널 구현
 * 대상 파일: backend/atelier/engine/anima.py (build_anima_dit)
 * 작업 내용:
   * 3D RoPE 적용: pos_embedder 버퍼(dim_spatial_range [21], dim_temporal_range [22], seq [256])를 활용해 (T=1, H=gh, W=gw) 격자 좌표 기반 3D 주파수 테이블을 생성하고, SelfAttention의 q, k에 회전 임베딩(RoPE)을 적용.
   * x_embedder 68차원 입력 구성 확정: 패치화된 64채널(16ch × 2 × 2) 뒤에 스펙에 맞는 4채널 조건(프레임 인덱스/패딩 마스크)을 채워 Linear(68, 2048)에 전달.

### Ticket 3. 백엔드 라우터 및 전체 참조 일괄 치환
 * 대상 파일:
   * backend/atelier/api/routes/generate.py
   * backend/atelier/api/routes/models.py
   * backend/atelier/api/routes/downloads.py
   * backend/tests/test_anima38.py → backend/tests/test_anima.py
   * scripts/smoke_anima38.py → scripts/smoke_anima.py
 * 작업 내용:
   * generate.py: configure()와 get_pipeline() 양쪽 모두 is_anima38_pack_dir 분기를 삭제하고 anima.is_anima_dit_file(model_path) → AnimaPipeline 로드로 통일.
   * models.py: 3.8B 팩 디렉토리 스캔 래퍼(is_anima38_pack_dir, looks_like_pack_dir 호출부) 제거 및 단일 .safetensors DiT 파일 감지(type: "anima")로 정리.
   * downloads.py: KINDS에서 "pack" 제거, /api/pack-missing/{pack_name} 엔드포인트 삭제.
   * tests/ 및 scripts/: test_anima38.py와 smoke_anima38.py를 anima.py 및 28블록(2B)/40블록(2.9B) 테스트 케이스로 갱신.

### Ticket 4. 프론트엔드 UI 및 Anima 초기 추천값 세팅
 * 대상 파일: frontend/src/... (모델 탭, 다운로드 모달, 설정 패널) 및 backend/atelier/settings.py
 * 작업 내용:
   * 프론트엔드에서 "Anima 3.8B 팩" 관련 안내 문구, 팩 전용 다운로드 옵션(kind="pack"), 배지 표기를 제거하고 "Anima (2B / 2.9B)" 단일 표기로 통일.
   * 기존 샘플러/스케줄러 선택지는 그대로 유지하되, Anima 체크포인트 선택 시 초기 추천값만 자동 세팅 (sampler="euler", scheduler="sgm_uniform", cfg_scale=4.0, steps=30).

### Ticket 5. 부수 보안 및 동시성 방어 (선별 반영)
 * 대상 파일: backend/atelier/api/routes/train.py, generate.py
 * 작업 내용:
   * train.py: output_name에 os.path.basename() 검증을 적용해 경로 탈출 차단 + _train_lock 활성화로 중복 학습 실행 방지.
   * generate.py: 추론 실행 구간에 threading.Lock을 적용해 연속 클릭 시 GPU VRAM OOM 방지.

## 4. 작업 체크리스트
 * [ ] anima38.py → anima.py 리팩토링 및 3.8B 코드 삭제 (Ticket 1)
 * [ ] AnimaDiT 3D RoPE 및 68차원 입력 패딩 처리 구현 (Ticket 2)
 * [ ] generate.py, models.py, downloads.py, tests/, scripts/ 참조 일괄 치환 (Ticket 3)
 * [ ] 프론트엔드 3.8B 표기 제거 및 Anima 선택 시 초기 추천값 세팅 (Ticket 4)
 * [ ] train.py 경로 검증 및 generate.py/train.py 실행 락 적용 (Ticket 5)
 * [ ] pytest tests/ -q 통과 및 2B/2.9B 실측 이미지 생성 검증
