"""Anima 2B / 2.9B 전용 파이프라인 테스트.

실제 가중치 파일이 없으므로 모킹 기반. torch는 CPU tiny 텐서로 사용.
"""

import os
import subprocess
import sys

import pytest
from fastapi import HTTPException

from atelier.api.routes import generate as gen
from atelier.engine import anima


# -- 모듈 import 규약 ---------------------------------------------------------

def test_import_without_torch():
    """모듈 import 시 torch/transformers를 끌어오지 않는다 (pipeline.py 패턴)."""
    code = (
        "import sys;"
        "import atelier.engine.anima;"
        "assert 'torch' not in sys.modules, 'torch가 import됨';"
        "assert 'transformers' not in sys.modules, 'transformers가 import됨';"
        "print('ok')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout


# -- tiny forward -------------------------------------------------------------

def _tiny_cfg():
    return anima.AnimaDiTConfig(
        num_layers=2, hidden_size=64, mlp_dim=128,
        num_heads=2, head_dim=32,
        cond_dim=32, patch_size=2, in_channels=4,
        te06_hidden=32,
    )


def test_dit_forward_tiny():
    torch = pytest.importorskip("torch")
    dit = anima.build_anima_dit(_tiny_cfg())
    x = torch.randn(1, 4, 8, 8)
    t = torch.tensor([10])
    cond = torch.randn(1, 5, 32)
    h, (b, gh, gw) = dit(x, t, cond)
    # 출력 마지막 차원 = in_channels(4)×p² = 16 (cfg 파생, D10)
    assert h.shape == (1, 16, 16)  # 8x8, patch 2 → 16 토큰
    assert (b, gh, gw) == (1, 4, 4)
    # cond 없이도 동작
    h2, _ = dit(x, t, None)
    assert h2.shape == (1, 16, 16)


def test_unpatchify_golden_channel_major():
    """골든 벡터: 토큰은 channel-major (C,p,p) 레이아웃이어야 한다.

    2x2 latent, 채널 c 값 = (c+1)*1000 + 픽셀 오프셋 0..3.
    (p,p,C) 레이아웃으로 복원하면 [1000,2000,3000,4000,1001,...]로
    섞여 즉시 불일치가 검출된다 (D1 회귀 테스트).
    """
    torch = pytest.importorskip("torch")
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    pipe._config = anima.AnimaDiTConfig()
    x = torch.zeros(1, 16, 2, 2)
    for c in range(16):
        x[0, c] = (c + 1) * 1000 + torch.arange(4).reshape(2, 2)
    # channel-major 토큰: 채널별로 4픽셀이 묶인다
    token = torch.cat([(x[0, c].reshape(-1)) for c in range(16)])
    out = pipe._unpatchify(token.reshape(1, 1, 64), 2, 2)
    assert torch.equal(out, x)


def test_dit_block_key_roundtrip(tmp_path):
    """DiT 블록 내부 키(구현체 정의)는 저장→로드 라운드트립이 된다."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    dit = anima.build_anima_dit(_tiny_cfg())
    sd = dit.state_dict()
    subset = {k: v for k, v in sd.items() if k.startswith("blocks.0.")}
    assert "blocks.0.self_attn.q_proj.weight" in subset  # 실측 [2048,2048]
    assert "blocks.0.self_attn.output_proj.weight" in subset
    assert "blocks.0.cross_attn.k_proj.weight" in subset
    assert "blocks.0.mlp.layer1.weight" in subset
    assert "blocks.0.adaln_modulation_self_attn.1.weight" in subset
    p = tmp_path / "dit.safetensors"
    save_file(subset, str(p))
    dit2 = anima.build_anima_dit(_tiny_cfg())
    state = anima.load_safetensors_mapped(str(p))
    rep = anima.apply_state_dict(dit2, state)
    assert rep["unexpected"] == []
    for k in subset:
        assert k not in rep["missing"]


# -- Ticket 2 acceptance -------------------------------------------------------

def _cfg_head128():
    """head_dim=128 유지한 경량 cfg (RoPE 축 분배 44/42/42 검증용)."""
    return anima.AnimaDiTConfig(
        num_layers=1, hidden_size=256, mlp_dim=128,
        num_heads=2, head_dim=128,
        cond_dim=64, patch_size=2, in_channels=4,
        te06_hidden=32,
    )


def _adapter_tiny_cfg():
    """어댑터까지 tiny로 줄인 cfg (D10: 전 경로를 tiny로 실행)."""
    return anima.AnimaDiTConfig(
        num_layers=1, hidden_size=64, mlp_dim=128,
        num_heads=2, head_dim=32,
        cond_dim=32, patch_size=2, in_channels=4,
        te06_hidden=32,
        adapter_dim=32, adapter_layers=2, adapter_heads=2,
        adapter_head_dim=16, adapter_mlp_dim=64, adapter_vocab=128,
    )


def test_patchify_golden_channel_major():
    """Acceptance 1: patchify 골든 벡터 (Ticket 0).

    2x2 latent, 4ch, 채널 c 값 = (c+1)*1000 + 픽셀 오프셋 0..3.
    첫 토큰은 channel-major로 채널별 4픽셀이 묶여야 하고,
    마지막 4자리는 padding mask(0) 채널이다.
    """
    torch = pytest.importorskip("torch")
    dit = anima.build_anima_dit(_tiny_cfg())
    x = torch.zeros(1, 4, 2, 2)
    for c in range(4):
        x[0, c] = (c + 1) * 1000 + torch.arange(4).reshape(2, 2)
    tok, gh, gw = dit.patchify(x)
    assert (gh, gw) == (1, 1)
    assert tok.shape == (1, 1, 20)  # (4ch+mask)×2×2
    assert tok[0, 0, :16].tolist() == [
        1000, 1001, 1002, 1003, 2000, 2001, 2002, 2003,
        3000, 3001, 3002, 3003, 4000, 4001, 4002, 4003]
    assert tok[0, 0, 16:].tolist() == [0, 0, 0, 0]


def test_patchify_unpatchify_roundtrip():
    """Acceptance 2(보조): patchify(마스크 제외) ↔ unpatchify 왕복 항등."""
    torch = pytest.importorskip("torch")
    cfg = _tiny_cfg()
    dit = anima.build_anima_dit(cfg)
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    pipe._config = cfg
    x = torch.randn(2, 4, 6, 8)
    tok, gh, gw = dit.patchify(x)
    back = pipe._unpatchify(tok[..., :cfg.patch_dim], 6, 8)
    assert torch.equal(back, x)


def test_adaln_distribution_matches_spec_formula():
    """Acceptance 3: (adaln_mlp(emb) + adaln_lora).chunk(3) 골든 대조 (D4).

    고정 시드로 블록 가중치를 고정하고, 명세식과 일치하는지 +
    구 방식(chunk 후 MLP 입력)과는 갈리는지 확인한다.
    """
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    dit = anima.build_anima_dit(_tiny_cfg())
    blk = dit.blocks[0]
    emb = torch.randn(2, 64)
    lora = torch.randn(2, 3 * 64)
    params = blk.adaln_params(emb, lora)
    for name, mlp in (("self_attn", blk.adaln_modulation_self_attn),
                      ("cross_attn", blk.adaln_modulation_cross_attn),
                      ("mlp", blk.adaln_modulation_mlp)):
        exp = (mlp(emb) + lora).chunk(3, dim=-1)
        got = params[name]
        for e, g in zip(exp, got):
            assert torch.allclose(e, g)
        # 구 방식: lora를 chunk한 조각을 MLP 입력으로 — 결과가 달라야 한다
        wrong_shift = mlp(lora.chunk(3, dim=-1)[0]).chunk(3, dim=-1)[0]
        assert not torch.allclose(wrong_shift, exp[0])
    # final_layer: (adaln(emb) + lora[..., :2H]).chunk(2)
    shift, scale = dit.final_params(emb, lora)
    exp_shift, exp_scale = (
        dit.final_layer["adaln_modulation"](emb) + lora[..., :128]
    ).chunk(2, dim=-1)
    assert torch.allclose(shift, exp_shift)
    assert torch.allclose(scale, exp_scale)


def test_rope_matrix_structure_and_buffers():
    """Acceptance 4: RoPE 테이블이 버퍼 [21]/[22]와 정합하고 회전 행렬이다."""
    torch = pytest.importorskip("torch")
    dit = anima.build_anima_dit(_cfg_head128())
    rot = dit.rope_matrix(2, 3)
    # (L=6, 64쌍, 2, 2): t 22쌍 + h 21쌍 + w 21쌍 = 64
    assert rot.shape == (6, 64, 2, 2)
    # 각 2x2 블록은 회전 행렬 (R·Rᵀ = I, det = 1)
    eye = torch.eye(2).expand(6, 64, 2, 2)
    assert torch.allclose(rot @ rot.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rot),
                          torch.ones(6, 64), atol=1e-5)
    # 원점 토큰(0,0)은 모든 각도 0 → 항등
    assert torch.allclose(rot[0], eye[0])
    # 버퍼에 기본 지수 분수(arange/dim)를 넣으면 0-버퍼 폴백과 같은 테이블
    with torch.no_grad():
        dit.pos_embedder.dim_spatial_range.copy_(
            torch.arange(0, 42, 2).float() / 42)
        dit.pos_embedder.dim_temporal_range.copy_(
            torch.arange(0, 44, 2).float() / 44)
    rot_buf = dit.rope_matrix(2, 3)
    assert torch.allclose(rot, rot_buf, atol=1e-6)
    # h=1 토큰의 h축 첫 쌍 각도 = freq_h[0] = 10000^0 = 1 rad
    ang = torch.atan2(rot[3, 22, 1, 0], rot[3, 22, 0, 0])
    assert torch.allclose(ang, torch.tensor(1.0), atol=1e-5)


def test_rope_applies_to_self_attn_only():
    """Acceptance 4(구조): cross-attn에는 RoPE 인자가 없고, self-attn은 달라진다."""
    import inspect
    torch = pytest.importorskip("torch")
    dit = anima.build_anima_dit(_tiny_cfg())
    blk = dit.blocks[0]
    assert "rope" not in inspect.signature(
        blk.cross_attn.forward).parameters
    assert "rope" in inspect.signature(blk.self_attn.forward).parameters
    torch.manual_seed(0)
    x = torch.randn(1, 4, 64)
    rope = dit.rope_matrix(2, 2)
    out_plain = blk.self_attn(x)
    out_rope = blk.self_attn(x, rope)
    assert not torch.allclose(out_plain, out_rope)


def test_adapter_flow_with_mocks():
    """Acceptance 5: T5 ids 쿼리 경로 + norm(out_proj(x)) 순서 + GELU (D3)."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    cfg = _adapter_tiny_cfg()
    dit = anima.build_anima_dit(cfg)
    adapter = dit.llm_adapter
    # GELU 확인 (SiLU 아님)
    assert isinstance(adapter.blocks[0].mlp[1], torch.nn.GELU)
    # 체크포인트 키 계층 유지
    keys = set(dit.state_dict().keys())
    for k in ("llm_adapter.embed.weight", "llm_adapter.norm.weight",
              "llm_adapter.out_proj.weight", "llm_adapter.out_proj.bias",
              "llm_adapter.blocks.0.self_attn.q_proj.weight",
              "llm_adapter.blocks.0.cross_attn.k_proj.weight",
              "llm_adapter.blocks.0.mlp.0.weight",
              "llm_adapter.blocks.0.mlp.2.weight"):
        assert k in keys, k
    # 순서 검증: 어댑터 출력 == norm(out_proj(blocks(embed(ids), ctx)))
    ids = torch.tensor([[5, 7, 9]])
    ctx = torch.randn(1, 4, 32)
    with torch.no_grad():
        x = adapter.embed(ids)
        for blk in adapter.blocks:
            x = blk(x, ctx)
        expected = adapter.norm(adapter.out_proj(x))
        got = adapter(ids, ctx)
    assert torch.allclose(got, expected)

    # encode_prompt: 목 토크나이저/TE로 전체 경로 + 512 zero-pad
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    pipe._config = cfg
    pipe._dit = dit
    pipe.device = "cpu"
    pipe._t5tok = None

    def fake_tok06(text, **kw):
        return {"input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]])}

    class FakeTE:
        def __call__(self, **kw):
            return SimpleNamespace(
                last_hidden_state=torch.randn(1, 2, 32))

    def fake_t5(text, **kw):
        return {"input_ids": torch.tensor([[5, 7, 9]])}

    pipe._tok06 = fake_tok06
    pipe._te06 = FakeTE()
    cond, neg = pipe.encode_prompt("hello", "", t5_tokenizer=fake_t5)
    assert cond.shape == (1, 512, 32)
    assert torch.all(cond[0, 3:] == 0)  # 입력 3토큰 뒤는 zero-pad
    assert neg is None


def test_find_t5_tokenizer_missing_raises_korean(tmp_path, monkeypatch):
    """T5 토크나이저가 어디에도 없으면 HF 폴백 없이 한국어 에러."""
    monkeypatch.setenv("ATELIER_MODELS_DIR", str(tmp_path / "models"))
    orig_isdir = anima.os.path.isdir
    monkeypatch.setattr(
        anima.os.path, "isdir",
        lambda p: False if "t5_tokenizer" in str(p) else orig_isdir(p))
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    with pytest.raises(RuntimeError, match="T5 토크나이저를 찾을 수 없어요"):
        pipe._find_t5_tokenizer()


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_cfg_cond_in_pairing(batch):
    """Acceptance 6: CFG cond는 [neg×B, pos×B]로 lat_in과 짝이 맞는다 (D5)."""
    torch = pytest.importorskip("torch")
    neg = torch.full((1, 3, 4), -1.0)
    pos = torch.full((1, 3, 4), 1.0)
    cond_in = anima.AnimaPipeline._build_cond_in(pos, neg, batch, True)
    assert cond_in.shape[0] == 2 * batch
    # repeat_interleave 방식과 같은 배열인지
    expected = torch.cat([neg, pos], dim=0).repeat_interleave(batch, dim=0)
    assert torch.equal(cond_in, expected)
    # 앞 절반은 전부 neg, 뒤 절반은 전부 pos (프롬프트 뒤섞임 없음)
    assert torch.all(cond_in[:batch] == -1.0)
    assert torch.all(cond_in[batch:] == 1.0)
    # 비CFG: 단일 cond 확장
    single = anima.AnimaPipeline._build_cond_in(pos, None, batch, False)
    assert single.shape[0] == batch
    assert torch.all(single == 1.0)


# -- 블록 수 감지 (D8 엄격판) ---------------------------------------------------

def _write_blocks_file(tmp_path, n_blocks: int) -> str:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    p = tmp_path / f"dit{n_blocks}.safetensors"
    state = {f"net.blocks.{i}.weight": torch.zeros(1)
             for i in range(n_blocks)}
    if not state:
        state = {"other.weight": torch.zeros(1)}
    save_file(state, str(p))
    return str(p)


def test_detect_layers_accepts_28_and_40(tmp_path):
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    assert pipe._detect_layers(_write_blocks_file(tmp_path, 28)) == 28
    assert pipe._detect_layers(_write_blocks_file(tmp_path, 40)) == 40


def test_detect_layers_rejects_other_counts(tmp_path):
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    with pytest.raises(RuntimeError, match="28\\(2B\\)/40\\(2.9B\\)"):
        pipe._detect_layers(_write_blocks_file(tmp_path, 3))
    with pytest.raises(RuntimeError, match="28\\(2B\\)/40\\(2.9B\\)"):
        pipe._detect_layers(_write_blocks_file(tmp_path, 0))


# -- 토크나이저 오프라인 안전화 ---------------------------------------------------

def test_find_tokenizer_missing_raises_korean(tmp_path, monkeypatch):
    """리소스·모델 폴더 어디에도 없으면 HF 폴백 없이 한국어 에러."""
    monkeypatch.setenv("ATELIER_MODELS_DIR", str(tmp_path / "models"))
    orig_isdir = anima.os.path.isdir
    monkeypatch.setattr(
        anima.os.path, "isdir",
        lambda p: False if "qwen3_06b_tokenizer" in str(p)
        else orig_isdir(p))
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    with pytest.raises(RuntimeError, match="토크나이저를 찾을 수 없어요"):
        pipe._find_tokenizer()


def test_find_tokenizer_loads_bundled_resource():
    """내장 리소스(resources/qwen3_06b_tokenizer)에서 오프라인 로드."""
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    tok = pipe._find_tokenizer()
    assert tok.pad_token_id == 151643


def test_encode_prompt_zeroes_qwen_pad_hidden():
    """§3.2: Qwen hidden의 pad 위치는 cross-attn context 전에 0이 된다."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    cfg = _adapter_tiny_cfg()
    dit = anima.build_anima_dit(cfg)
    recorded = {}

    class RecordingAdapter(torch.nn.Module):
        def forward(self, t5_ids, context):
            recorded["context"] = context.clone()
            return torch.zeros(1, t5_ids.shape[1], cfg.adapter_dim)

    dit.llm_adapter = RecordingAdapter()
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    pipe._config = cfg
    pipe._dit = dit
    pipe.device = "cpu"
    pipe._t5tok = None

    def fake_tok06(text, **kw):
        return {"input_ids": torch.tensor([[1, 2, 0, 0]]),
                "attention_mask": torch.tensor([[1, 1, 0, 0]])}

    class FakeTE:
        def __call__(self, **kw):
            return SimpleNamespace(
                last_hidden_state=torch.ones(1, 4, cfg.adapter_dim))

    def fake_t5(text, **kw):
        return {"input_ids": torch.tensor([[5, 7, 9]])}

    pipe._tok06 = fake_tok06
    pipe._te06 = FakeTE()
    pipe.encode_prompt("hello", "", t5_tokenizer=fake_t5)
    ctx = recorded["context"]
    assert torch.all(ctx[0, :2] == 1)
    assert torch.all(ctx[0, 2:] == 0)


# -- 파이프라인 동작 ---------------------------------------------------------------

def test_ensure_loaded_converts_to_503():
    """RuntimeError → 503 변환 (generate._ensure_loaded)."""

    class BadPipe:
        def load(self):
            raise RuntimeError("GPU를 찾을 수 없습니다. 테스트")

    with pytest.raises(HTTPException) as ei:
        gen._ensure_loaded(BadPipe())
    assert ei.value.status_code == 503


def test_unsupported_modes_raise():
    pipe = anima.AnimaPipeline(model_path="/nonexistent")
    with pytest.raises(RuntimeError, match="지원되지 않아요"):
        pipe.img2img({})
    with pytest.raises(RuntimeError, match="지원되지 않아요"):
        pipe.inpaint({})
    with pytest.raises(RuntimeError, match="지원되지 않아요"):
        pipe.pose({})


def test_txt2img_records_lora_notice(monkeypatch):
    """LoRA 지정 시 print 대신 last_notices에 안내가 남는다 (Ticket 4).

    실제 생성까지 가지 않도록 _common_kwargs에서 중단시킨다 —
    안내는 그 전에 기록되므로 기록 여부만 검증할 수 있다.
    """
    pipe = anima.AnimaPipeline.__new__(anima.AnimaPipeline)
    pipe._dit = object()  # 로드 검사만 통과시키는 더미
    pipe.last_notices = ["이전 안내"]

    def stop(params):
        raise RuntimeError("여기서 중단")

    monkeypatch.setattr(pipe, "_common_kwargs", stop)

    loras = {"style.safetensors": {"enabled": True, "strength": 0.7}}
    with pytest.raises(RuntimeError, match="여기서 중단"):
        pipe.txt2img({"prompt": "x"}, loras)
    assert pipe.last_notices == [anima.LORA_UNSUPPORTED_NOTICE]

    # LoRA가 없으면 안내가 비워진다 (이전 생성의 안내가 남지 않음)
    with pytest.raises(RuntimeError, match="여기서 중단"):
        pipe.txt2img({"prompt": "x"})
    assert pipe.last_notices == []
