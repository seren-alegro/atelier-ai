#!/usr/bin/env python3
"""Anima 2B / 2.9B 단일 파일 GPU 실측 스모크 테스트.

GPU 머신에서 실행:
    backend/.venv/bin/python scripts/smoke_anima.py /path/to/anima_2b.safetensors
    backend/.venv/bin/python scripts/smoke_anima.py /path/to/anima_29b.safetensors

단계별로 진단 정보를 출력하므로, 실패 시 출력 전체를 그대로 전달하면
원인 파악이 가능하다.
"""

import argparse
import os
import sys
import traceback

# repo root 기준 backend/ 를 sys.path에 (scripts/에서 실행 가정)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "backend"))


def stage(title):
    print(f"\n===== [단계] {title} =====", flush=True)


def ok(msg):
    print(f"  [OK] {msg}", flush=True)


def warn(msg):
    print(f"  [경고] {msg}", flush=True)


def fail(msg):
    print(f"  [실패] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Anima 2B/2.9B 실측 스모크 테스트")
    ap.add_argument("model_path", help="Anima DiT 단일 .safetensors 파일")
    ap.add_argument("--steps", type=int, default=4, help="스모크 생성 스텝 수 (기본 4)")
    ap.add_argument("--size", type=int, default=512, help="스모크 생성 해상도 (기본 512)")
    ap.add_argument("--out", default=None, help="출력 디렉토리 (기본 <모델 폴더>/smoke_out)")
    args = ap.parse_args()

    model_path = os.path.abspath(args.model_path)
    out_dir = args.out or os.path.join(os.path.dirname(model_path), "smoke_out")

    # -- 단계 1: GPU -----------------------------------------------------
    stage("1. GPU 확인")
    try:
        import torch

        if not torch.cuda.is_available():
            fail("CUDA 사용 불가 — Anima는 GPU 필수예요.")
            return 1
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total_gb = props.total_memory / (1024 ** 3)
            ok(f"GPU{i}: {props.name} / VRAM {total_gb:.1f}GB")
            if total_gb < 10:
                warn("VRAM 10GB 미만 — 2B/2.9B 전체 로드가 빠듯할 수 있어요.")
    except Exception:
        fail("torch 로드 실패")
        print(traceback.format_exc())
        return 1

    # -- 단계 2: 모델 파일 확인 -------------------------------------------
    stage("2. 모델 파일 확인 (DiT 판정 + 블록 수)")
    try:
        from atelier.engine.anima import AnimaPipeline, is_anima_dit_file

        if not os.path.isfile(model_path):
            fail(f"파일이 없어요: {model_path}")
            return 1
        if not is_anima_dit_file(model_path):
            fail("Anima DiT 파일이 아니에요 (net.blocks.* 키 없음).")
            return 1
        ok("Anima DiT 단일 파일로 판정됨")
        probe = AnimaPipeline.__new__(AnimaPipeline)
        n = probe._detect_layers(model_path)
        ok(f"블록 수: {n} ({'2B' if n == 28 else '2.9B'})")
    except Exception as e:
        fail(f"모델 파일 확인 실패: {e}")
        print(traceback.format_exc())
        return 1

    # -- 단계 3: 파이프라인 로드 -------------------------------------------
    stage("3. 파이프라인 로드 (DiT/TE/토크나이저/VAE)")
    try:
        from atelier.engine.anima import AnimaPipeline

        pipe = AnimaPipeline(model_path, output_dir=out_dir)
        pipe.load()
        ok(f"로드 완료 (device={pipe.device}, dtype={pipe.torch_dtype})")
        ok("VAE 키 불일치가 있으면 로드 중 [atelier] VAE 로드 키 불일치 "
           "경고가 위에 출력돼요 — 없으면 정상 매칭이에요.")
    except Exception as e:
        fail(f"로드 실패: {e}")
        print(traceback.format_exc())
        return 1

    # -- 단계 4: 스모크 생성 -----------------------------------------------
    stage(f"4. 스모크 생성 ({args.size}x{args.size}, {args.steps}스텝)")
    try:
        paths = pipe.txt2img({
            "prompt": "1girl, white hair, smile, upper body",
            "negative_prompt": "lowres, blurry",
            "height": args.size,
            "width": args.size,
            "steps": args.steps,
            "cfg_scale": 4.0,
            "seed": 42,
            "batch_size": 1,
            "sampler": "euler_ancestral",
        })
        for p in paths:
            ok(f"생성됨: {p}")
    except Exception as e:
        fail(f"생성 실패: {e}")
        print(traceback.format_exc())
        return 1

    print("\n===== 실측 스모크 테스트 완료 =====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
