"""Model geometry and precision assumptions for the Step 1 Decode workload study.

Geometry is traceable to official configurations and user workbooks. These are
model parameters, not measured hardware performance or future product claims.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Precision:
    """Byte counts for stored weights and state; not arithmetic execution formats."""

    matrix_weight: float = 1.0
    expert_weight: float = 1.0
    kv: float = 1.0
    indexer: float = 1.0
    recurrent_state: float = 1.0
    router: float = 4.0
    lm_head: float = 2.0
    norm_embedding: float = 2.0
    indexer_scalar_weight: float = 4.0
    kda_small_weight: float = 4.0
    latent_projection: float | None = None

    def latent_bytes(self) -> float:
        return self.matrix_weight if self.latent_projection is None else self.latent_projection


@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str
    display_name: str
    architecture: str
    role: str
    source_ids: str
    official_config: str
    hidden_size: int
    num_layers: int
    attention_heads: int
    vocab_size: int
    num_moe_layers: int
    num_dense_layers: int
    dense_intermediate: int
    expert_count: int
    experts_per_token: int
    shared_experts: int
    expert_intermediate: int
    expert_hidden: int
    attention_kind: str
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_dim: int = 0
    qk_rope_dim: int = 0
    value_dim: int = 0
    attention_head_dim: int = 0
    kv_heads: int = 0
    output_groups: int = 1
    output_lora_rank: int = 0
    hc_params: int = 0
    indexer_layers: int = 0
    indexer_heads: int = 0
    indexer_dim: int = 0
    index_topk: int = 0
    csa_layers: int = 0
    hca_layers: int = 0
    sliding_window: int = 0
    csa_ratio: int = 4
    hca_ratio: int = 128
    kda_layers: int = 0
    kda_head_dim: int = 0
    kda_small_projection: bool = False
    kda_recurrent_flops_factor: float = 6.0
    kda_short_conv_kernel: int = 4
    kda_state_bytes: float = 1.0
    learned_router_layers: int = 0
    attention_norms_per_layer: int = 2
    latent_moe: bool = False
    official_precision_note: str = ""

    @property
    def router_layers(self) -> int:
        return self.learned_router_layers or self.num_moe_layers

    @property
    def router_params_per_layer(self) -> int:
        bias = 0 if self.family == "deepseek" else self.expert_count
        return self.hidden_size * self.expert_count + bias

    @property
    def expert_params(self) -> int:
        return 3 * self.expert_hidden * self.expert_intermediate

    @property
    def shared_expert_params_per_layer(self) -> int:
        return 3 * self.hidden_size * self.expert_intermediate * self.shared_experts

    @property
    def latent_projection_params_per_layer(self) -> int:
        return 2 * self.hidden_size * self.expert_hidden if self.latent_moe else 0

    @property
    def kda_recurrent_elements(self) -> int:
        return self.kda_layers * self.attention_heads * self.kda_head_dim**2

    @property
    def kda_conv_elements(self) -> int:
        if not self.kda_layers:
            return 0
        return self.kda_layers * 3 * self.attention_heads * self.kda_head_dim * (self.kda_short_conv_kernel - 1)

    @property
    def kda_total_state_elements(self) -> int:
        return self.kda_recurrent_elements + self.kda_conv_elements

    def with_updates(self, **changes: float | int) -> "ModelSpec":
        return replace(self, **changes)


PRECISIONS = {
    "w8kv8": Precision(
        matrix_weight=1.0,
        expert_weight=1.0,
        kv=1.0,
        indexer=1.0,
        recurrent_state=1.0,
    ),
    "bf16": Precision(
        matrix_weight=2.0,
        expert_weight=2.0,
        kv=2.0,
        indexer=2.0,
        recurrent_state=2.0,
    ),
}


NATIVE_PRECISION_OVERRIDES: dict[str, Precision] = {}


def precision_for_model(spec: ModelSpec, scenario: str) -> Precision:
    """Resolve a scenario without erasing model-specific storage assumptions.

    ``w8kv8`` is the normalized structural comparison. ``native_w4`` uses the
    newer 3D-DRAM workbooks: GLM/Kimi W4 matrices and FP8 caches; DeepSeek FP8
    attention/shared matrices, FP4 routed experts and FP4 index cache.
    ``bf16`` is a high-precision sensitivity scenario, not a claimed deployment.
    """
    if scenario in PRECISIONS:
        return PRECISIONS[scenario]
    if scenario != "native_w4":
        raise ValueError(f"Unknown precision scenario: {scenario}")
    if spec.key in NATIVE_PRECISION_OVERRIDES:
        return NATIVE_PRECISION_OVERRIDES[spec.key]
    if spec.family == "deepseek":
        return Precision(matrix_weight=1.0, expert_weight=0.5, kv=1.0, indexer=0.5)
    return Precision(matrix_weight=0.53125, expert_weight=0.53125, kv=1.0, indexer=1.0)


GLM = ModelSpec(
    key="glm",
    family="glm",
    display_name="GLM-5.2 / 5.3",
    architecture="MLA + IndexShare DSA · MoE 256选8",
    role="共同结构基准；后训练差异不改变本模型几何",
    source_ids="S003, S004, S009, S010",
    official_config="https://huggingface.co/zai-org/GLM-5.3/raw/main/config.json",
    hidden_size=6144,
    num_layers=78,
    attention_heads=64,
    vocab_size=154880,
    num_moe_layers=75,
    num_dense_layers=3,
    dense_intermediate=12288,
    expert_count=256,
    experts_per_token=8,
    shared_experts=1,
    expert_intermediate=2048,
    expert_hidden=6144,
    attention_kind="mla_dsa",
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_dim=192,
    qk_rope_dim=64,
    value_dim=256,
    indexer_layers=21,
    indexer_heads=32,
    indexer_dim=128,
    index_topk=2048,
    attention_norms_per_layer=2,
    official_precision_note="官方GLM-5.3配置含FP8量化信息；W4/KV8为本研究情景。",
)


DEEPSEEK = ModelSpec(
    key="deepseek",
    family="deepseek",
    display_name="DeepSeek-V4-Pro",
    architecture="CSA c4a + HCA c128a · MoE 384选6",
    role="现有代理基准；不冒充用户所述下一代 Pro 参数",
    source_ids="S001, S002, S013",
    official_config="https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base/raw/main/config.json",
    hidden_size=7168,
    num_layers=61,
    attention_heads=128,
    vocab_size=129280,
    num_moe_layers=61,
    num_dense_layers=0,
    dense_intermediate=0,
    expert_count=384,
    experts_per_token=6,
    shared_experts=1,
    expert_intermediate=3072,
    expert_hidden=7168,
    attention_kind="csa_hca",
    q_lora_rank=1536,
    attention_head_dim=512,
    output_groups=16,
    output_lora_rank=1024,
    hc_params=1_500_000,
    indexer_layers=30,
    indexer_heads=64,
    indexer_dim=128,
    index_topk=1024,
    csa_layers=30,
    hca_layers=31,
    sliding_window=128,
    learned_router_layers=58,
    attention_norms_per_layer=0,
    official_precision_note="官方配置 expert_dtype=fp8；工作簿/研究场景的FP4专家不是官方配置事实。",
)


KIMI = ModelSpec(
    key="kimi",
    family="kimi",
    display_name="Kimi-K3.1-Pro",
    architecture="69 KDA + 24 Gated DSA · LatentMoE 896选16",
    role="主基准；稀疏注意力与线性注意力混合结构",
    source_ids="S005, S006, S011, S012",
    official_config="https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/main/config.json",
    hidden_size=7168,
    num_layers=93,
    attention_heads=96,
    vocab_size=163840,
    num_moe_layers=92,
    num_dense_layers=1,
    dense_intermediate=33792,
    expert_count=896,
    experts_per_token=16,
    shared_experts=2,
    expert_intermediate=3072,
    expert_hidden=3584,
    attention_kind="kda_dsa",
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_dim=128,
    qk_rope_dim=64,
    value_dim=128,
    indexer_layers=24,
    indexer_heads=32,
    indexer_dim=128,
    index_topk=2048,
    kda_layers=69,
    kda_head_dim=128,
    kda_small_projection=True,
    kda_recurrent_flops_factor=7.0,
    attention_norms_per_layer=3,
    latent_moe=True,
    official_precision_note="官方模型卡为MXFP4权重/MXFP8激活；统一W8/KV8是结构对照，不是发布格式。",
)


KIMI_DENSE = replace(
    KIMI,
    key="kimi_dense",
    display_name="Kimi-K3",
    architecture="69 KDA + 24 稠密 Gated MLA（结构对照）",
    role="上一代稠密MLA基准；用于隔离MLA→DSA的结构影响，不是默认未来路线",
    source_ids="S005, S007, S012",
    official_config="https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json",
    attention_kind="kda_dense",
    indexer_layers=0,
)


MODELS = {
    "glm": GLM,
    "deepseek": DEEPSEEK,
    "kimi": KIMI,
    "kimi_dense": KIMI_DENSE,
}
PRIMARY_MODELS = ("glm", "kimi", "deepseek", "kimi_dense")
BUILTIN_MODELS = dict(MODELS)
BUILTIN_PRIMARY_MODELS = PRIMARY_MODELS


def indexer_row_bytes(spec: ModelSpec, precision: Precision) -> float:
    """Index key plus one FP32 scale per token/layer when using FP8/FP4."""
    if spec.family in {"glm", "kimi"}:
        # S003/S005: index cache follows the KV format, FP8 by default.
        return spec.indexer_dim * precision.kv + (4.0 if precision.kv <= 1.0 else 0.0)
    if precision.indexer < 1.0:
        # S001 DeepSeek FP4 is a raw 64B key without an FP32 scale.
        return spec.indexer_dim * precision.indexer
    # DeepSeek W8 normalized comparison uses raw 128B rows.
    return spec.indexer_dim * precision.indexer


def model_summary(spec: ModelSpec, precision: Precision, batch_size: int = 1, context: int = 131072) -> dict[str, float | str]:
    """Small set of traceable static figures; no runtime stage duplication."""
    from workload import calculate_workload, unique_experts

    rows = calculate_workload(spec, precision, batch_size, context)
    return {
        "model": spec.display_name,
        "architecture": spec.architecture,
        "layers": spec.num_layers,
        "gemm_active_params_b": sum(row["gemm_params_b"] for row in rows),
        "context_flops_g": sum(row["context_flops_g"] for row in rows),
        "active_experts": unique_experts(spec, batch_size),
        "weight_gb": sum(row["weight_gb"] for row in rows),
        "cache_gb": sum(row["cache_read_gb"] + row["cache_write_gb"] for row in rows),
        "flops_g": sum(row["flops"] for row in rows) / 1e9,
        "state_gb": sum(row["resident_gb"] for row in rows),
    }
