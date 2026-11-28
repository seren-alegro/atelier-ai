# Anima 2B / 2.9B 전용 경량화 및 파이프라인 정비 제안서

## 1. 배경 및 목표
 * 현황: anima38.py에 Anima 3.8B(52블록 DiT + Qwen3.5 4B + v2_connector)의 클린룸 추정 구현체가 포함되어 있으나, 공식 데이터플로우 및 연산 순서 미공개로 인해 정상 추론이 불가능한 상태입니다.
 * 결정: Anima 3.8B 지원을 공식 중단하고, 아키텍처가 100% 호환되는 Anima Base(2B, 28블록) 및 Anima 2.9B(40블록) 단일 파이프라인으로 집중합니다.
 * 목표:
   * 미작동하는 3.8B 관련 데드 코드 제거로 코드베이스 단순화
   * generate.py와 anima.py 간 파이프라인 라우팅 불일치 해소
   * 3D RoPE, Wan VAE 5D 텐서, Flow Matching 기본값 보완을 통한 2B/2.9B 정상 추론 보장

## 2. 아키텍처 호환성 요약 (Anima 2B vs 2.9B)
| 구성 요소 | Anima Base (2B) | Anima 2.9B | 호환 여부 |
|---|---|---|---|
| DiT 백본 | Cosmos-Predict2 (28블록) | Cosmos-Predict2 (40블록, 인터리빙 확장) | 동일 구조 (블록 수만 가변) |
| 텍스트 인코더 | Qwen3-0.6B (hidden_size=1024) | Qwen3-0.6B (hidden_size=1024) | 100% 동일 |
| 어댑터 | 내장 llm_adapter (6블록) | 내장 llm_adapter (6블록) | 100% 동일 |
| VAE | Wan VAE (AutoencoderKLWan, 16ch) | Wan VAE (AutoencoderKLWan, 16ch) | 100% 동일 |
| v2 커넥터 | 미사용 | 미사용 | 제거 대상 |

## 3. 단계별 수정 계획

### Step 1. 모듈 재편 및 데드 코드 제거
 * backend/atelier/engine/anima38.py를 backend/atelier/engine/anima.py로 이름을 변경합니다.
 * 제거 대상:
   * Anima38Pipeline 클래스 및 looks_like_pack_dir(), is_anima38_pack_dir(), pack_status() 등 멀티파일 팩 탐색 로직
   * build_connector_v2(), REMAP_ADAPTER_TO_MODULE, remap_adapter_keys()
   * load_qwen35_te(), dequantize_fp8_state_dict(), _has_fp8_tensors()
 * 유지 및 고도화 대상:
   * AnimaPipeline (기존 Anima2BPipeline 승격)
   * is_anima_dit_file(), _detect_layers() (28층 / 40층 자동 판별)

### Step 2. 라우팅 일관성 수정 (generate.py & models.py)
 * 문제점: generate.py의 configure()에는 is_anima_dit_file() 분기가 존재하나, 서버 재시작 후 저장된 활성 모델을 불러오는 get_pipeline()에는 해당 분기가 누락되어 일반 SDXL Pipeline으로 잘못 로드됩니다.
 * 조치:
   * generate.py의 get_pipeline()에서 is_anima38_pack_dir 분기를 제거하고 anima.is_anima_dit_file(model_path) 분기를 추가하여 AnimaPipeline을 반환하도록 통일합니다.
   * downloads.py의 /api/pack-missing/{pack_name} 엔드포인트를 정리하거나 제거합니다.

### Step 3. 추론 엔진 핵심 결함 수정 (anima.py)
 * 3D RoPE 및 패딩 채널 반영 (또는 CosmosTransformer3DModel 전환)
   * 현재 AnimaDiT.forward()는 pos_embedder 버퍼(dim_spatial_range, dim_temporal_range)를 연산에 사용하지 않아 공간 위치 인코딩이 누락되어 있습니다.
   * 권장안: diffusers 내장 CosmosTransformer3DModel에 Cosmos 2.0 키 매핑을 적용해 로드하거나, 자체 AnimaDiT 유지 시 x_embedder 입력 68채널 중 패딩 마스크 4채널과 3D RoPE 회전 행렬 연산을 추가합니다.
 * Wan VAE 5D 텐서 차원(T=1) 보정
   * AutoencoderKLWan은 비디오 잠재 표현 형식 (B, 16, T, H, W)를 기대하므로 _decode()에서 latents.unsqueeze(2)로 프레임 차원을 추가한 뒤 디코딩하고 squeeze(2)로 복원합니다.
 * 토크나이저 오프라인 폴백 강화
   * AnimaPipeline._find_tokenizer()에서 로컬 디렉토리가 없을 때 AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")를 호출하는데, 인터넷이 차단된 로컬 환경에서도 동작하도록 패키징 리소스에 토크나이저 JSON을 내장합니다.

### Step 4. Anima 전용 기본 파라미터 프리셋 적용 (settings.py / presets.py)
 * Flow Matching 모델 특성상 기존 SDXL 기본값(CFG 7.5) 사용 시 이미지 과포화가 발생합니다.
 * Anima 체크포인트 감지 시 UI 추천값 및 기본값을 아래 스펙으로 안내합니다:
   * CFG Scale: 4.0 (권장 범위 3.5 ~ 5.0)
   * Steps: 30 (권장 범위 28 ~ 50)
   * Scheduler: sgm_uniform 또는 beta (Flow Shift 적용)
   * 해상도: 1024x1024 (또는 1MP 버킷 비율)

## 4. 부수 보안 및 안정성 개선 (권장)
 * train.py 경로 조작 차단: TrainRequest.output_name 저장 시 os.path.basename() 검증을 추가해 models/lora/ 외부 경로 쓰기를 방지합니다.
 * 동시 실행 락 적용: generate.py 추론 실행부 및 train.py 학습 실행부에 threading.Lock을 적용해 중복 클릭 시 GPU VRAM OOM을 예방합니다.

## 5. 작업 체크리스트
 * [ ] anima38.py → anima.py 리팩토링 및 3.8B 코드 삭제
 * [ ] generate.py get_pipeline() 내 AnimaPipeline 분기 동기화
 * [ ] AnimaPipeline 3D RoPE(또는 CosmosTransformer3DModel) 및 Wan VAE 5D 텐서 적용
 * [ ] downloads.py 및 models.py 내 3.8B 팩 관련 엔드포인트·UI 상태 정리
 * [ ] pytest tests/ -q 기존 테스트 통과 및 2B/2.9B 실측 생성 테스트
