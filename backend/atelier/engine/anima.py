"""Anima 2B / 2.9B 전용 파이프라인 (Cosmos-Predict2 DiT + Qwen3-0.6B TE).

diffusers AutoPipeline으로 로드할 수 없는 커스텀 아키텍처이므로
torch 모듈을 직접 정의하고 safetensors 가중치를 키 매핑으로 로드한다.

torch / transformers / safetensors / diffusers는 함수 안에서 lazy import
하므로 이 모듈 자체는 GPU·torch 없이 import 가능하다 (pipeline.py 패턴).
torch가 필요한 nn.Module 정의는 build_* 팩토리 함수 안에 둔다
(upscale.py의 _build_rrdbnet 패턴).

구조 (체크포인트 실측 shape 기준):
- DiT: `net.blocks` 28개(2B) / 40개(2.9B), hidden 2048, MLP 8192.
  블록당 adaLN-Zero 3종, self/cross attention, x_embedder(68→2048),
  t_embedder, pos_embedder 버퍼, final_layer.
- llm_adapter: DiT 내장 6블록 (1024-dim) — T5 토큰 ids를 embed 쿼리로,
  Qwen3-0.6B hidden을 cross-attn context로 받아 cond를 만든다 (명세서 §3.2).
  embed [32128,1024], norm, out_proj를 포함한다.
- 텍스트 인코더: Qwen3-0.6B 단독 .safetensors (hidden 1024).
- VAE: Qwen-Image VAE (AutoencoderKLQwenImage, 16ch), 단독 .safetensors.

Anima 3.8B(52블록 + Qwen3.5 4B + v2 커넥터) 지원은 v2.1 명세서의 결정으로
제거됐다 (docs/refactor-anima-2b-29b.md).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 설정 (torch 불필요)
# ---------------------------------------------------------------------------

@dataclass
class AnimaDiTConfig:
    """DiT 설정. 체크포인트 실측 shape 기준.

    num_layers는 로드 시 _detect_layers()가 파일에서 감지해 덮어쓴다
    (28=2B, 40=2.9B).
    """

    num_layers: int = 28        # 실측: 2B 28블록 / 2.9B 40블록
    hidden_size: int = 2048     # 실측: attn/MLP 주 차원
    mlp_dim: int = 8192         # 실측: mlp.layer1 [8192,2048]
    num_heads: int = 16         # 실측: 2048/128, q_norm [128]
    head_dim: int = 128         # 실측: q_norm/k_norm [128]
    cond_dim: int = 1024        # 실측: cross k/v [2048,1024]
    patch_size: int = 2         # 실측: final linear [64,2048]=16ch×2×2
    in_channels: int = 16       # 실측 추정: 출력 64=16×2×2
    te06_hidden: int = 1024     # 실측: Qwen3 0.6B hidden
    # llm_adapter 실측 고정값 (DiT 차원과 독립 — 어댑터는 1024-dim 고정)
    adapter_dim: int = 1024         # 실측: embed [32128,1024], attn [1024,1024]
    adapter_layers: int = 6         # 실측: blocks 0..5
    adapter_heads: int = 16         # 실측: 1024 = 16 heads × 64 dim
    adapter_head_dim: int = 64      # 실측: q_norm/k_norm [64]
    adapter_mlp_dim: int = 4096     # 실측: mlp.0 [4096,1024]
    adapter_vocab: int = 32128      # 실측: embed [32128,1024] (T5 v1_1-xxl 어휘)

    @property
    def token_dim(self) -> int:
        """x_embedder 입력 차원: (latent ch + padding mask 1ch) × p × p.

        실측 기본값: (16+1)×2×2 = 68.
        """
        return (self.in_channels + 1) * self.patch_size ** 2

    @property
    def patch_dim(self) -> int:
        """final linear 출력 차원: latent ch × p × p (실측 기본값 64)."""
        return self.in_channels * self.patch_size ** 2


# 덤프에서 확인된 실제 키 이름 (테스트·매핑용)
DIT_PREFIX = "net."
CONFIRMED_DIT_KEYS = (
    "net.blocks",                       # 0..27(2B) / 0..39(2.9B) (indexed)
    "net.x_embedder.proj",
    "net.t_embedder",
    "net.final_layer.adaln_modulation",  # 2개
    "net.llm_adapter.blocks",           # 0..5 (indexed)
)


# ---------------------------------------------------------------------------
# DiT 파일 감지 — torch 불필요, models.py에서 사용
# ---------------------------------------------------------------------------

def is_anima_dit_file(path: str) -> bool:
    """단일 파일 Anima DiT 체크포인트인지 (2B/2.9B).

    `net.blocks.N.` 키가 있으면 Anima DiT로 판정.
    """
    if not os.path.isfile(path):
        return False
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                if k.startswith("net.blocks."):
                    return True
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# safetensors 로더 — torch는 함수 내 lazy import
# ---------------------------------------------------------------------------

def load_safetensors_mapped(path: str, key_map: dict[str, str] | None = None,
                            prefix_strip: str = "") -> dict:
    """safetensors 파일을 읽어 {모듈키: 텐서} dict로 반환.

    key_map: {파일키: 모듈키}. None이면 파일키 그대로(앞 prefix만 제거).
    torch는 여기서 import하므로 모듈 import 시점에는 불필요.
    """
    import torch
    from safetensors.torch import load_file

    raw = load_file(path, device="cpu")
    out: dict = {}
    for fkey, tensor in raw.items():
        mkey = key_map.get(fkey, fkey) if key_map else fkey
        if prefix_strip and mkey.startswith(prefix_strip):
            mkey = mkey[len(prefix_strip):]
        # FP8 텐서는 float32/bf16로 변환해 둔다 (TE 로더가 별도 처리하므로
        # 여기서는 안전하게 float32로)
        if str(tensor.dtype) in ("torch.float8_e4m3fn", "torch.float8_e5m2"):
            tensor = tensor.to(torch.float32)
        out[mkey] = tensor
    return out


def apply_state_dict(module, state: dict, prefix: str = "") -> dict:
    """모듈에 state_dict를 적용하고 {missing, unexpected}를 보고한다.

    strict=False로 로드하므로, 덤프에 없는 키(미확인 구조)는 missing으로
    남아 보고서에 명시된다.
    """
    result = module.load_state_dict(state, strict=False)
    missing = [prefix + k for k in result.missing_keys]
    unexpected = [prefix + k for k in result.unexpected_keys]
    return {"missing": missing, "unexpected": unexpected}


# ---------------------------------------------------------------------------
# DiT 모듈 — torch 필요이므로 팩토리 안에서 정의 (upscale.py 패턴)
# ---------------------------------------------------------------------------

def build_anima_dit(config: AnimaDiTConfig | None = None):
    """AnimaDiT 모듈을 생성한다. torch는 여기서 import.

    체크포인트 실측 shape 기준 (2026-10-20 포드 헤더 덤프):
    - x_embedder.proj: Sequential(Identity, Linear(68, 2048, bias=False))
    - t_embedder: ModuleList([Identity, TEmbedderMLP(linear_1/linear_2)])
    - t_embedding_norm: [2048] (RMSNorm)
    - pos_embedder: 버퍼 3개 (dim_spatial_range [21] 등)
    - num_layers× 블록: self_attn q/k/v/o [2048,2048] + q/k_norm [128],
      cross_attn q [2048,2048] + k/v [2048,1024] + o [2048,2048],
      mlp layer1 [8192,2048]/layer2 [2048,8192],
      adaln 3종 = Sequential(SiLU, Linear(2048,256), Linear(256,6144))
      (6144 = shift/scale/gate × 2048)
    - final_layer: adaln Sequential(SiLU, 2048→256→4096=shift/scale×2048)
      + linear [64,2048] (16ch×2×2)
    - llm_adapter: 6× 트랜스포머 블록 (1024-dim)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math

    cfg = config or AnimaDiTConfig()
    H = cfg.hidden_size
    NH, HD = cfg.num_heads, cfg.head_dim
    CD = cfg.cond_dim

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return F.rms_norm(x, (x.shape[-1],), self.weight)

    class _WeightParam(nn.Module):
        """단일 weight 파라미터 (`*.weight` 키와 정확히 매칭)."""

        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

    def _modulate(x, shift, scale):
        return x * (1 + scale) + shift

    def _apply_rope_3d(x, rope):
        """3D RoPE 행렬 쌍 적용. x: (B, T, NH, HD), rope: (T, HD//2, 2, 2)."""
        b, t, nh, hd = x.shape
        pairs = x.view(b, t, nh, hd // 2, 2)
        rot = torch.einsum("tpij,bthpj->bthpi",
                           rope.to(pairs.dtype), pairs)
        return rot.reshape(b, t, nh, hd)

    class SelfAttention(nn.Module):
        """실측: q/k/v/output_proj [2048,2048], q_norm/k_norm [128] (per-head).

        3D RoPE는 self-attn의 q/k에만 적용한다 (명세서 §3.4, cross-attn 미적용).
        """

        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(H, H, bias=False)
            self.k_proj = nn.Linear(H, H, bias=False)
            self.v_proj = nn.Linear(H, H, bias=False)
            self.q_norm = _RMSNorm(HD)
            self.k_norm = _RMSNorm(HD)
            self.output_proj = nn.Linear(H, H, bias=False)

        def forward(self, x, rope=None):
            b, t, _ = x.shape
            q = self.q_norm(self.q_proj(x).view(b, t, NH, HD))
            k = self.k_norm(self.k_proj(x).view(b, t, NH, HD))
            v = self.v_proj(x).view(b, t, NH, HD)
            if rope is not None:
                q = _apply_rope_3d(q, rope)
                k = _apply_rope_3d(k, rope)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return self.output_proj(out.transpose(1, 2).reshape(b, t, H))

    class CrossAttention(nn.Module):
        """실측: q [2048,2048], k/v [2048,1024], o [2048,2048].

        16 q-heads × 8 kv-heads (GQA) — k/v를 repeat해서 맞춘다.
        """

        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(H, H, bias=False)
            self.k_proj = nn.Linear(CD, H, bias=False)
            self.v_proj = nn.Linear(CD, H, bias=False)
            self.q_norm = _RMSNorm(HD)
            self.k_norm = _RMSNorm(HD)
            self.output_proj = nn.Linear(H, H, bias=False)

        def forward(self, x, cond):
            b, t, _ = x.shape
            n_kv = max(1, CD // HD)
            rep = max(1, NH // n_kv)
            q = self.q_norm(self.q_proj(x).view(b, t, NH, HD)).transpose(1, 2)
            k = self.k_norm(
                self.k_proj(cond).view(b, -1, n_kv, HD)).transpose(1, 2)
            v = self.v_proj(cond).view(b, -1, n_kv, HD).transpose(1, 2)
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v)
            return self.output_proj(out.transpose(1, 2).reshape(b, t, H))

    class _Mlp(nn.Module):
        """실측: mlp.layer1 [8192,2048], mlp.layer2 [2048,8192]."""

        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(H, cfg.mlp_dim, bias=False)
            self.layer2 = nn.Linear(cfg.mlp_dim, H, bias=False)

        def forward(self, x):
            return self.layer2(F.gelu(self.layer1(x), approximate="tanh"))

    def _adaln_mlp(out_dim: int):
        # 실측: Sequential(SiLU, Linear(2048,256), Linear(256,out_dim)), bias 없음
        return nn.Sequential(
            nn.SiLU(), nn.Linear(H, 256, bias=False),
            nn.Linear(256, out_dim, bias=False))

    class AnimaDiTBlock(nn.Module):
        """DiT 블록 1개 — adaLN-Zero (경로별 shift/scale/gate)."""

        def __init__(self):
            super().__init__()
            # 블록 norm 가중치가 체크포인트에 없음 → affine 없는 LayerNorm
            self.norm1 = nn.LayerNorm(H, elementwise_affine=False)
            self.self_attn = SelfAttention()
            self.norm2 = nn.LayerNorm(H, elementwise_affine=False)
            self.cross_attn = CrossAttention()
            self.norm3 = nn.LayerNorm(H, elementwise_affine=False)
            self.mlp = _Mlp()
            self.adaln_modulation_self_attn = _adaln_mlp(3 * H)
            self.adaln_modulation_cross_attn = _adaln_mlp(3 * H)
            self.adaln_modulation_mlp = _adaln_mlp(3 * H)

        def adaln_params(self, emb, adaln_lora):
            """경로별 (shift, scale, gate) — 명세서 §3.3 (D4).

            각 경로 MLP는 chunk된 temb가 아니라 emb 원본을 입력받고,
            출력에 공유 adaln_lora(t_embedder[1](emb))를 더한 뒤 chunk(3).
            """
            params = {}
            for name, mlp in (
                    ("self_attn", self.adaln_modulation_self_attn),
                    ("cross_attn", self.adaln_modulation_cross_attn),
                    ("mlp", self.adaln_modulation_mlp)):
                shift, scale, gate = (mlp(emb) + adaln_lora).chunk(3, dim=-1)
                params[name] = (shift, scale, gate)
            return params

        def forward(self, x, emb, adaln_lora, cond, rope=None):
            params = self.adaln_params(emb, adaln_lora)
            shift, scale, gate = params["self_attn"]
            h = _modulate(self.norm1(x), shift.unsqueeze(1), scale.unsqueeze(1))
            x = x + gate.unsqueeze(1) * self.self_attn(h, rope)
            if cond is not None:
                shift, scale, gate = params["cross_attn"]
                h = _modulate(self.norm2(x), shift.unsqueeze(1),
                              scale.unsqueeze(1))
                x = x + gate.unsqueeze(1) * self.cross_attn(h, cond)
            shift, scale, gate = params["mlp"]
            h = _modulate(self.norm3(x), shift.unsqueeze(1), scale.unsqueeze(1))
            return x + gate.unsqueeze(1) * self.mlp(h)

    AD = cfg.adapter_dim
    AHD = cfg.adapter_head_dim
    ANH = cfg.adapter_heads

    def _apply_rope_1d(x):
        """어댑터용 1D RoPE (theta=10000, 표준 rotate_half). x: (B, T, NH, HD)."""
        b, t, nh, hd = x.shape
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        freqs = torch.pow(10000.0,
                          -torch.arange(0, hd, 2, device=x.device).float() / hd)
        ang = pos[:, None] * freqs[None]  # (T, HD//2)
        cos = ang.cos().to(x.dtype)[None, :, None, :]
        sin = ang.sin().to(x.dtype)[None, :, None, :]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    class _Attn1024(nn.Module):
        """llm_adapter용 attention (실측: q/k/v/o [1024,1024], norm [64]).

        self/cross 모두 q/k에 1D RoPE를 적용한다 (명세서 §3.2).
        cross-attn에서는 q(쿼리 위치)와 k(context 위치)에 각각 적용.
        """

        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(AD, AD, bias=False)
            self.k_proj = nn.Linear(AD, AD, bias=False)
            self.v_proj = nn.Linear(AD, AD, bias=False)
            self.q_norm = _RMSNorm(AHD)
            self.k_norm = _RMSNorm(AHD)
            self.o_proj = nn.Linear(AD, AD, bias=False)

        def forward(self, x, context=None):
            b, t, _ = x.shape
            kv = x if context is None else context
            s = kv.shape[1]
            q = _apply_rope_1d(
                self.q_norm(self.q_proj(x).view(b, t, ANH, AHD)))
            k = _apply_rope_1d(
                self.k_norm(self.k_proj(kv).view(b, s, ANH, AHD)))
            v = self.v_proj(kv).view(b, s, ANH, AHD)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return self.o_proj(out.transpose(1, 2).reshape(b, t, AD))

    class LLMAdapterBlock(nn.Module):
        """llm_adapter 블록 실측: self/cross attn + mlp(0/2) + norm 3개.

        mlp 활성화는 GELU (명세서 §3.2 — SiLU 아님).
        """

        def __init__(self):
            super().__init__()
            self.self_attn = _Attn1024()
            self.cross_attn = _Attn1024()
            self.mlp = nn.Sequential(
                nn.Linear(AD, cfg.adapter_mlp_dim), nn.GELU(),
                nn.Linear(cfg.adapter_mlp_dim, AD))
            self.norm_self_attn = _RMSNorm(AD)
            self.norm_cross_attn = _RMSNorm(AD)
            self.norm_mlp = _RMSNorm(AD)

        def forward(self, x, context=None):
            x = x + self.self_attn(self.norm_self_attn(x))
            if context is not None:
                x = x + self.cross_attn(self.norm_cross_attn(x), context)
            return x + self.mlp(self.norm_mlp(x))

    class LLMAdapter(nn.Module):
        """llm_adapter 전체 (명세서 §3.2): T5 ids 쿼리 + Qwen hidden context.

        키 계층 유지: blocks / embed / norm / out_proj.
        cond = RMSNorm(out_proj(x)) — norm은 out_proj 뒤.
        """

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([LLMAdapterBlock()
                                         for _ in range(cfg.adapter_layers)])
            self.embed = nn.Embedding(cfg.adapter_vocab, AD)
            self.norm = _RMSNorm(AD)
            self.out_proj = nn.Linear(AD, AD)

        def forward(self, t5_ids, context):
            x = self.embed(t5_ids)
            for blk in self.blocks:
                x = blk(x, context)
            return self.norm(self.out_proj(x))

    class TEmbedderMLP(nn.Module):
        """t_embedder[1] 실측: linear_1 [2048,2048], linear_2 [2048,6144]."""

        def __init__(self):
            super().__init__()
            self.linear_1 = nn.Linear(H, H, bias=False)
            self.linear_2 = nn.Linear(H, 3 * H, bias=False)

        def forward(self, x):
            return self.linear_2(F.silu(self.linear_1(x)))

    class XEmbedder(nn.Module):
        """x_embedder 실측: proj = Sequential(?, Linear(68, 2048)).

        입력 68은 cfg.token_dim = (in_channels+1)×p² 의 실측 기본값.
        """

        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Identity(), nn.Linear(cfg.token_dim, H, bias=False))

        def forward(self, x):
            return self.proj(x)

    class AnimaDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            self.x_embedder = XEmbedder()
            # t_embedder[0]은 파라미터 없음, [1]이 linear_1/linear_2
            self.t_embedder = nn.ModuleList([nn.Identity(), TEmbedderMLP()])
            self.t_embedding_norm = _RMSNorm(H)
            self.pos_embedder = nn.Module()
            self.pos_embedder.register_buffer(
                "dim_spatial_range", torch.zeros(21))
            self.pos_embedder.register_buffer(
                "dim_temporal_range", torch.zeros(22))
            self.pos_embedder.register_buffer("seq", torch.zeros(256))
            self.blocks = nn.ModuleList([AnimaDiTBlock()
                                         for _ in range(cfg.num_layers)])
            # llm_adapter 실측 키: llm_adapter.blocks.0~5 / .embed / .norm / .out_proj
            self.llm_adapter = LLMAdapter()
            self.final_layer = nn.ModuleDict({
                "adaln_modulation": _adaln_mlp(2 * H),
                "linear": nn.Linear(H, cfg.patch_dim, bias=False),
            })

        def timestep_embedding(self, timesteps, dim=2048, max_period=10000):
            # sinusoidal: cos 먼저, 지수 분모는 half_dim (명세서 §3.3)
            half = dim // 2
            freqs = torch.exp(
                -math.log(max_period)
                * torch.arange(half, device=timesteps.device) / half)
            args = timesteps[:, None].float() * freqs[None]
            return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        def patchify(self, x):
            """latent (B, C, h, w) → 토큰 (B, gh*gw, token_dim).

            레이아웃은 channel-major (c r m n): 채널별로 패치 픽셀이 묶이고,
            마지막 채널 자리에는 padding mask(생성 시 0)를 concat한다
            (명세서 §3.4). 반환: (tokens, gh, gw)
            """
            b, c, h, w = x.shape
            p = cfg.patch_size
            gh, gw = h // p, w // p
            tok = x.unfold(2, p, p).unfold(3, p, p)
            tok = tok.permute(0, 2, 3, 1, 4, 5).reshape(b, gh * gw, c * p * p)
            pad = cfg.token_dim - tok.shape[-1]
            if pad > 0:
                tok = F.pad(tok, (0, pad))
            elif pad < 0:
                tok = tok[..., :cfg.token_dim]
            return tok, gh, gw

        def rope_matrix(self, gh, gw, device=None, dtype=None):
            """3D RoPE 회전 행렬 (L, head_dim//2, 2, 2) — 명세서 §3.4 (D6).

            축 분배: head_dim 128 → t:44 / h:42 / w:42 (공간 = head_dim//3,
            시간 = 나머지). freq = 1/10000^(arange(0,dim,2)/dim).
            pos_embedder 버퍼(dim_spatial_range/dim_temporal_range)가
            로드돼 0이 아니면 그 값을 지수 분수 테이블로 사용하고,
            0(미로드)이면 arange 기반 기본 테이블로 계산한다.
            격자는 (T=1, H=gh, W=gw), 축 순서는 t→h→w concat.
            """
            device = device or self.pos_embedder.seq.device
            hd = cfg.head_dim
            d_spatial = hd // 3
            d_temporal = hd - 2 * d_spatial

            def _freqs(dim, buf):
                pairs = dim // 2
                frac = None
                if buf is not None and buf.numel() >= pairs:
                    cand = buf.detach()[:pairs].float()
                    if torch.any(cand != 0):
                        frac = cand.to(device)
                if frac is None:
                    frac = (torch.arange(0, dim, 2, device=device).float()
                            / dim)
                return torch.pow(10000.0, -frac)

            f_t = _freqs(d_temporal, self.pos_embedder.dim_temporal_range)
            f_h = _freqs(d_spatial, self.pos_embedder.dim_spatial_range)
            f_w = _freqs(d_spatial, self.pos_embedder.dim_spatial_range)
            # T=1: 시간 위치는 seq 버퍼의 첫 항목 (실측 arange면 0)
            seq = self.pos_embedder.seq
            t_pos = seq[0].float().to(device) if seq.numel() else 0.0
            ang = torch.zeros(gh * gw, hd // 2, device=device)
            nt, nh_ = f_t.numel(), f_h.numel()
            ang[:, :nt] = t_pos * f_t
            hs = torch.arange(gh, device=device).float()
            ws = torch.arange(gw, device=device).float()
            ang[:, nt:nt + nh_] = torch.repeat_interleave(
                hs[:, None] * f_h[None], gw, dim=0)
            ang[:, nt + nh_:] = (ws[:, None] * f_w[None]).repeat(gh, 1)
            cos, sin = ang.cos(), ang.sin()
            rot = torch.stack([cos, -sin, sin, cos], dim=-1)
            rot = rot.view(gh * gw, hd // 2, 2, 2)
            return rot.to(dtype) if dtype is not None else rot

        def final_params(self, emb, adaln_lora):
            """final_layer (shift, scale) — 명세서 §3.3.

            (adaln(emb) + adaln_lora[..., :2H]).chunk(2).
            """
            out = (self.final_layer["adaln_modulation"](emb)
                   + adaln_lora[..., :2 * H])
            shift, scale = out.chunk(2, dim=-1)
            return shift, scale

        def forward(self, x, timesteps, cond=None):
            b = x.shape[0]
            tok, gh, gw = self.patchify(x)
            h_tok = self.x_embedder(tok)  # (B, T, H)
            # adaLN 분배 (명세서 §3.3): emb 원본 + 공유 adaln_lora, 사전 chunk 금지
            emb = self.t_embedding_norm(
                self.timestep_embedding(timesteps, dim=H))
            adaln_lora = self.t_embedder[1](emb)  # (B, 3H)
            rope = self.rope_matrix(gh, gw, device=x.device, dtype=x.dtype)
            for blk in self.blocks:
                h_tok = blk(h_tok, emb, adaln_lora, cond, rope)
            shift, scale = self.final_params(emb, adaln_lora)
            h_tok = _modulate(F.layer_norm(h_tok, (H,)),
                              shift.unsqueeze(1), scale.unsqueeze(1))
            out = self.final_layer["linear"](h_tok)  # (B, T, patch_dim)
            return out, (b, gh, gw)

    return AnimaDiT()


# ---------------------------------------------------------------------------
# 텍스트 인코더 로딩 — transformers는 함수 내 lazy import
# ---------------------------------------------------------------------------

def load_qwen3_te(path: str, dtype: str = "bfloat16"):
    """Qwen3 0.6B TE 로드 (표준 Qwen3 레이아웃 — 덤프 실측).

    체크포인트는 `model.` prefix가 있는 단독 .safetensors 파일이므로
    config를 직접 만들고 state_dict를 읽어 로드한다.
    (from_pretrained는 디렉토리/config.json를 요구해서 사용 불가)
    """
    import torch
    import transformers
    from safetensors.torch import load_file

    # Qwen3-0.6B 실측 (q_proj [2048,1024]=16×128, v_proj [1024,1024]=8×128)
    config = transformers.Qwen3Config(
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=40960,
    )
    model = transformers.Qwen3Model(config)
    state = load_file(path, device="cpu")
    # `model.` prefix 제거 (Qwen3Model은 prefix 없음)
    state = {k[6:] if k.startswith("model.") else k: v
             for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(dtype=getattr(torch, dtype))
    model.eval()
    return model


def load_tokenizer(tokenizer_dir: str):
    """Qwen3-0.6B용 토크나이저 로드 (로컬 디렉토리 전용)."""
    import transformers

    if not os.path.isdir(tokenizer_dir):
        raise RuntimeError(
            f"토크나이저 디렉토리를 찾을 수 없어요: {tokenizer_dir}")
    return transformers.AutoTokenizer.from_pretrained(
        tokenizer_dir, trust_remote_code=False)


# ---------------------------------------------------------------------------
# AnimaPipeline
# ---------------------------------------------------------------------------

# Anima에서 LoRA를 지정하면 건너뛰며, 이 문구를 API 응답 메타로 노출한다
# (generate job의 notices — 콘솔 print 대체, 명세서 Ticket 4).
LORA_UNSUPPORTED_NOTICE = "Anima에서는 LoRA가 지원되지 않아 건너뜁니다."


class AnimaPipeline:
    """Anima 2B(28블록) / 2.9B(40블록) 단일 파일 파이프라인.

    단일 .safetensors 파일에서 DiT를 로드.
    - DiT 블록 수는 파일에서 자동 감지 (28/40 외에는 에러)
    - Qwen3 0.6B TE → llm_adapter → cond
    - VAE: Qwen-Image VAE (base와 공유)
    """

    def __init__(self, model_path: str, output_dir: str = "outputs",
                 device: str | None = None, torch_dtype: str | None = None,
                 vae_path: str | None = None, te_path: str | None = None):
        self.model_path = model_path
        self.output_dir = output_dir
        self.device = device
        self.torch_dtype = torch_dtype
        self.vae_path = vae_path
        self.te_path = te_path
        self._dit = None
        self._te06 = None
        self._tok06 = None
        self._t5tok = None
        self._vae = None
        self._config = AnimaDiTConfig()
        # 마지막 생성에서 발생한 사용자 안내 (API 응답 메타로 전달됨)
        self.last_notices: list[str] = []

    def load(self) -> "AnimaPipeline":
        """DiT/TE/토크나이저/VAE 전체를 로드한다."""
        if self._dit is not None:
            return self
        import torch
        from atelier.engine.pipeline import _default_device, _default_dtype
        from atelier.api.routes import models as models_module

        device = self.device or _default_device()
        dtype_name = self.torch_dtype or _default_dtype(device)
        dtype = getattr(torch, dtype_name)

        # DiT 레이어 수 감지
        num_layers = self._detect_layers(self.model_path)
        self._config.num_layers = num_layers

        # 1) DiT
        dit = build_anima_dit(self._config)
        dit_state = load_safetensors_mapped(self.model_path,
                                            prefix_strip=DIT_PREFIX)
        report = apply_state_dict(dit, dit_state, prefix=DIT_PREFIX)
        dit.to(device=device, dtype=dtype)
        dit.eval()
        self._dit = dit

        # 2) Qwen3 0.6B TE
        te_path = self.te_path or self._find_te06()
        if not te_path:
            raise RuntimeError(
                "Qwen3 0.6B TE를 찾을 수 없어요. "
                "models/text_encoder/에 넣어주세요.")
        self._te06 = load_qwen3_te(te_path, dtype_name)
        self._te06.to(device=device, dtype=dtype)

        # 3) 토크나이저 (Qwen3-0.6B + T5 — llm_adapter 쿼리용)
        self._tok06 = self._find_tokenizer()
        self._t5tok = self._find_t5_tokenizer()

        # 4) VAE
        vae_path = self.vae_path or models_module.get_selected_vae_path()
        if not vae_path:
            vae_path = self._find_vae()
        if not vae_path:
            raise RuntimeError("VAE를 찾을 수 없어요.")
        self._vae = self._load_vae(vae_path, device, dtype)

        self.device = device
        self.torch_dtype = dtype_name
        return self

    def _detect_layers(self, path: str) -> int:
        """safetensors 헤더에서 블록 수 감지."""
        import re
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            blocks = set()
            for k in f.keys():
                m = re.match(r"net\.blocks\.(\d+)\.", k)
                if m:
                    blocks.add(int(m.group(1)))
        n = len(blocks)
        if n not in (28, 40):
            raise RuntimeError(
                "Anima DiT 블록 수가 28(2B)/40(2.9B)이 아니에요 "
                f"(감지: {n}개). Anima 2B/2.9B 체크포인트인지 확인해주세요.")
        return n

    def _find_te06(self) -> str | None:
        """Qwen3 0.6B TE 찾기."""
        import glob
        from atelier.api.routes import models as models_module
        # 선택된 TE 우선
        sel = models_module.get_selected_text_encoder()
        if sel:
            p = models_module.get_selected_text_encoder_path()
            if p and os.path.isfile(p):
                return p
        # models/text_encoders/ 또는 text_encoder/ 에서 찾기
        models_dir = models_module.models_dir()
        for d in ("text_encoders", "text_encoder"):
            for pat in (f"{d}/qwen_3_06b*.safetensors",
                        f"{d}/*06b*.safetensors"):
                for p in glob.glob(os.path.join(models_dir, pat)):
                    return p
        return None

    def _find_tokenizer(self):
        """Qwen3-0.6B 토크나이저 찾기 (오프라인 전용).

        1) 패키지 내장 리소스 backend/atelier/resources/qwen3_06b_tokenizer/
        2) 모델 폴더의 기존 위치들
        없으면 HF 온라인 폴백 없이 한국어 에러를 낸다.
        """
        atelier_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))
        resource = os.path.join(
            atelier_dir, "resources", "qwen3_06b_tokenizer")
        if os.path.isdir(resource):
            return load_tokenizer(resource)
        from atelier.api.routes import models as models_module
        models_dir = models_module.models_dir()
        for p in [
            os.path.join(models_dir, "qwen3_06b_tokenizer"),
            os.path.join(models_dir, "text_encoder", "qwen3_06b_tokenizer"),
        ]:
            if os.path.isdir(p):
                return load_tokenizer(p)
        raise RuntimeError(
            "Qwen3-0.6B 토크나이저를 찾을 수 없어요. "
            "backend/atelier/resources/qwen3_06b_tokenizer/ 에 토크나이저 "
            "파일(tokenizer.json 등)을 넣거나, 모델 폴더에 "
            "qwen3_06b_tokenizer/ 디렉토리를 넣어주세요.")

    def _find_t5_tokenizer(self):
        """T5 토크나이저 찾기 (오프라인 전용, _find_tokenizer와 동일 패턴).

        1) 패키지 내장 리소스 backend/atelier/resources/t5_tokenizer/
        2) 모델 폴더의 t5_tokenizer/
        없으면 HF 온라인 폴백 없이 한국어 에러를 낸다.
        """
        atelier_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))
        resource = os.path.join(atelier_dir, "resources", "t5_tokenizer")
        if os.path.isdir(resource):
            return load_tokenizer(resource)
        from atelier.api.routes import models as models_module
        models_dir = models_module.models_dir()
        for p in [
            os.path.join(models_dir, "t5_tokenizer"),
            os.path.join(models_dir, "text_encoder", "t5_tokenizer"),
        ]:
            if os.path.isdir(p):
                return load_tokenizer(p)
        raise RuntimeError(
            "T5 토크나이저를 찾을 수 없어요. "
            "backend/atelier/resources/t5_tokenizer/ 에 토크나이저 "
            "파일(tokenizer.json 등)을 넣거나, 모델 폴더에 "
            "t5_tokenizer/ 디렉토리를 넣어주세요.")

    def _find_vae(self) -> str | None:
        import glob
        from atelier.api.routes import models as models_module
        models_dir = models_module.models_dir()
        for p in glob.glob(os.path.join(models_dir, "vae", "*.safetensors")):
            return p
        return None

    def _load_vae(self, vae_path: str, device, dtype):
        import torch
        from diffusers import AutoencoderKLQwenImage
        from safetensors.torch import load_file
        # Qwen-Image VAE: from_single_file 미지원이라 수동 로드
        vae = AutoencoderKLQwenImage()
        state = load_file(vae_path, device="cpu")
        # 키 매핑이 필요하면 여기서 처리
        result = vae.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            # 키가 안 맞으면 랜덤 가중치가 섞이므로 반드시 흔적을 남긴다
            print(f"[atelier] VAE 로드 키 불일치: "
                  f"missing={len(result.missing_keys)} "
                  f"unexpected={len(result.unexpected_keys)} "
                  f"(missing 예시: {list(result.missing_keys)[:3]}, "
                  f"unexpected 예시: {list(result.unexpected_keys)[:3]})")
        vae.to(device=device, dtype=dtype)
        vae.eval()
        return vae

    def encode_prompt(self, prompt: str, negative_prompt: str = "",
                      t5_tokenizer=None):
        """텍스트 조건 생성 (명세서 §3.2): T5 ids 쿼리 + Qwen hidden context.

        - Qwen3-0.6B TE hidden → llm_adapter의 cross-attn context
        - T5 토크나이저 ids → llm_adapter.embed 쿼리
        - cond는 길이 512로 zero-pad 한다.
        t5_tokenizer를 주입하면 그 객체를, 아니면 load()에서 찾은
        self._t5tok을, 그것도 없으면 _find_t5_tokenizer()를 쓴다.
        """
        import torch
        import torch.nn.functional as F

        tok5 = t5_tokenizer or self._t5tok or self._find_t5_tokenizer()

        def _encode(text):
            ids = self._tok06(text, return_tensors="pt", padding=True,
                              truncation=True, max_length=512)
            ids = {k: v.to(self.device) for k, v in ids.items()}
            with torch.no_grad():
                out = self._te06(**ids)
            hidden = (out.last_hidden_state
                      if hasattr(out, "last_hidden_state") else out[0])
            # pad 위치의 hidden은 cross-attn context로 쓰면 안 되므로
            # attention mask로 0으로 만든다 (명세서 §3.2).
            mask = ids.get("attention_mask")
            if mask is not None:
                hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
            t5_ids = tok5(text, return_tensors="pt", truncation=True,
                          max_length=512)["input_ids"].to(self.device)
            cond = self._dit.llm_adapter(t5_ids, hidden)
            if cond.shape[1] < 512:
                cond = F.pad(cond, (0, 0, 0, 512 - cond.shape[1]))
            return cond

        with torch.no_grad():
            cond = _encode(prompt)
            neg_cond = _encode(negative_prompt) if negative_prompt else None
        return cond, neg_cond

    @staticmethod
    def _build_cond_in(cond, neg_cond, batch: int, use_cfg: bool):
        """생성 루프 입력 cond 구성 (명세서 §3.6).

        CFG: [neg×batch, pos×batch] — lat_in=[latents, latents]와 짝이 맞는다
        (각 원본을 batch만큼 반복하는 repeat_interleave와 같은 배열).
        비CFG: 단일 cond를 batch만큼 확장.
        """
        import torch
        if use_cfg:
            neg_b = (neg_cond.expand(batch, -1, -1)
                     if neg_cond.shape[0] == 1 else neg_cond)
            pos_b = (cond.expand(batch, -1, -1)
                     if cond.shape[0] == 1 else cond)
            return torch.cat([neg_b, pos_b], dim=0)
        if cond.shape[0] == 1 and batch > 1:
            return cond.expand(batch, -1, -1)
        return cond

    # -- 생성 --

    def _common_kwargs(self, params: dict):
        import torch
        from atelier.settings import defaults, validate

        errors = validate(params)
        if errors:
            raise ValueError(f"파라미터 오류: {errors}")
        p = defaults()
        p.update(params)
        seed = p["seed"]
        if seed is None or seed < 0:
            seed = int.from_bytes(os.urandom(4), "big")
        generator = torch.Generator(device=self.device).manual_seed(seed)
        return {
            "prompt": p["prompt"],
            "negative_prompt": p["negative_prompt"],
            "height": p["height"],
            "width": p["width"],
            "num_inference_steps": p["steps"],
            "guidance_scale": p["cfg_scale"],
            "generator": generator,
            "num_images_per_prompt": p["batch_size"],
        }, seed

    def txt2img(self, params: dict, loras: dict | None = None) -> list[str]:
        import torch
        from atelier.settings import defaults as _defaults

        # LoRA 미지원 안내는 print 대신 last_notices에 남겨
        # generate 라우트가 job 메타(notices)로 프론트에 노출한다.
        self.last_notices = [LORA_UNSUPPORTED_NOTICE] if loras else []
        if self._dit is None:
            raise RuntimeError("파이프라인이 로드되지 않았어요.")

        kwargs, seed = self._common_kwargs(params)
        sampler_name = params.get("sampler", _defaults()["sampler"])
        noise_schedule = params.get("scheduler", _defaults()["scheduler"])
        from atelier.engine.samplers import build_flow_scheduler
        # D11: 스케줄러 기본 config의 EDM 곡선이 아니라
        # flow native σ 곡선(shift=3.0)을 공급한다 (명세서 §3.6)
        scheduler = build_flow_scheduler(
            sampler_name, noise_schedule, kwargs["num_inference_steps"])

        cond, neg_cond = self.encode_prompt(kwargs["prompt"],
                                            kwargs["negative_prompt"])
        cond_in = cond

        h, w = kwargs["height"], kwargs["width"]
        lat_h, lat_w = h // 8, w // 8
        latents = torch.randn(
            (kwargs["num_images_per_prompt"], self._config.in_channels,
             lat_h, lat_w),
            generator=kwargs["generator"], device=self.device,
            dtype=getattr(torch, self.torch_dtype),
        )
        batch = latents.shape[0]
        use_cfg = neg_cond is not None and kwargs["guidance_scale"] > 1.0
        cond_in = self._build_cond_in(cond, neg_cond, batch, use_cfg)

        dit = self._dit
        for t in scheduler.timesteps:
            t_batch = t.expand(batch * 2 if use_cfg else batch).to(self.device)
            with torch.no_grad():
                if use_cfg:
                    lat_in = torch.cat([latents, latents], dim=0)
                    h_pred, _ = dit(lat_in, t_batch, cond_in)
                    noise_pred = self._unpatchify(h_pred, lat_h, lat_w)
                    n_neg, n_pos = noise_pred.chunk(2, dim=0)
                    noise_pred = (n_neg + kwargs["guidance_scale"]
                                  * (n_pos - n_neg))
                else:
                    h_pred, _ = dit(latents, t_batch, cond_in)
                    noise_pred = self._unpatchify(h_pred, lat_h, lat_w)
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        images = self._decode(latents)
        from atelier.pngmeta import build_meta_from_kwargs, build_pnginfo
        meta = build_meta_from_kwargs(kwargs, seed, sampler_name)
        return self._save(images, seed, "anima-txt2img", meta)

    def _unpatchify(self, tokens, lat_h: int, lat_w: int):
        p = self._config.patch_size
        b, t, _ = tokens.shape
        ch = self._config.in_channels
        x = tokens.view(b, lat_h // p, lat_w // p, ch, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(b, ch, lat_h, lat_w)
        return x

    def _decode(self, latents):
        import torch
        from PIL import Image
        import numpy as np
        vae = self._vae
        cfg = getattr(vae, "config", None)
        with torch.no_grad():
            # AutoencoderKLQwenImage는 5D (B, C, T, H, W) 입력 전용이며
            # scaling_factor 대신 latents_mean/std 역정규화를 쓴다
            # (diffusers QwenImage 파이프라인과 동일 규약, 실측 확인).
            z = latents.unsqueeze(2)
            mean = getattr(cfg, "latents_mean", None)
            std = getattr(cfg, "latents_std", None)
            if mean is not None and std is not None:
                mean_t = torch.tensor(
                    mean, device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
                std_t = torch.tensor(
                    std, device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
                z = z * std_t + mean_t
            imgs = vae.decode(z).sample[:, :, 0]
        imgs = (imgs / 2 + 0.5).clamp(0, 1)
        imgs = (imgs.cpu().permute(0, 2, 3, 1).float().numpy() * 255
                ).round().astype(np.uint8)
        return [Image.fromarray(imgs[i]) for i in range(imgs.shape[0])]

    def _save(self, images, seed: int, tag: str, meta) -> list[str]:
        import uuid
        from datetime import datetime
        from atelier.pngmeta import build_pnginfo
        os.makedirs(self.output_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        uniq = uuid.uuid4().hex[:6]
        paths = []
        for i, img in enumerate(images):
            path = os.path.join(
                self.output_dir, f"{stamp}-{tag}-s{seed}-{i}-{uniq}.png")
            info = build_pnginfo(meta) if meta else None
            img.save(path, pnginfo=info)
            paths.append(path)
        return paths

    def img2img(self, *a, **k):
        raise RuntimeError("Anima에서는 img2img가 지원되지 않아요.")

    def inpaint(self, *a, **k):
        raise RuntimeError("Anima에서는 inpaint가 지원되지 않아요.")

    def pose(self, *a, **k):
        raise RuntimeError("Anima에서는 pose가 지원되지 않아요.")
