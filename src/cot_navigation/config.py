"""Typed YAML configuration.

Unknown keys and configurations that cannot fit complete reference traces
fail before training. Experiment numbers live in YAML, not algorithm branches.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a config file or override is illegal."""


ANSWER_TAIL_TOKENS = 2  # YES/NO + EOS; there is no ANS or cutoff interface.


@dataclass
class ShapeSpec:
    layers: int
    width: int


@dataclass
class SplitsSpec:
    train: int
    val: int
    test: int


@dataclass
class DataConfig:
    knowledge: str
    n_nodes: int
    n_edges: int
    shapes: dict[str, ShapeSpec]
    splits: SplitsSpec
    root: str
    graph_family: str = "layered"  # layered | multiscale_dag_v1
    node_vocab: int = 256
    data_seed: int = 0
    graph_seeds: tuple[int, ...] = (0, 1, 2)
    max_attempts: int = 2000
    workers: int = 1
    chunk_size: int = 256
    audit_fraction: float = 0.02
    min_edge_coverage: int = 100
    n_walks: int = 50000
    walk_lengths: tuple[int, ...] = (1, 2, 3, 4)
    query_ratios: tuple[float, float, float] = (0.5, 0.2, 0.3)
    max_prepared_paths: int = 1_000_000
    max_prepared_path_nodes: int = 20_000_000
    # Parametric training must name exactly one world. Generation ignores these.
    graph_shape: str | None = None
    graph_seed: int | None = None
    # Append all adjacent-layer pairs to train without changing multi-hop splits.
    include_one_hop_queries: bool = False
    # Generate held-out graphs before train so size sweeps share exact holdouts.
    context_holdout_first: bool = False


@dataclass
class ModelConfig:
    architecture: str = "standard"  # standard | dual
    attention_order: str = "parallel"  # parallel | serial
    graph_attention: str = "causal"  # causal | bidirectional (prefix only)
    graph_max_tokens: int = 1024  # upper bound, including QUERY s t |
    layers: int = 6
    heads: int = 1
    d_model: int = 128
    d_ff: int = 512
    activation: str = "gelu"
    position_encoding: str = "rope"
    max_seq_len: int = 4096
    tie_embeddings: bool = True
    dropout: float = 0.0
    ffn: str = "standard"
    attn_impl: str = "sdpa"
    compile: bool = False
    compile_mode: str = "default"
    rope_base: float = 10000.0
    swa_records: int = 0  # 0: full causal; otherwise completed records retained
    swa_backend: str = "flex"  # flex (compiled GPU kernel) | sdpa (reference)


@dataclass
class ProtocolConfig:
    name: str = "direct"
    # None means K=N. It is fixed for an experiment, never oracle-dependent.
    filler_tokens: int | None = None
    negative_random_path: bool = False
    random_search_order: bool = False  # resample neighbor order per training exposure
    # 0 disables truncation. Otherwise the supervised sequence ends at least
    # this many positions before max_seq_len, after <STOP> and YES/NO/EOS.
    cot_margin: int = 0
    trajectory_variants: int = 0  # offline randomized traces; 0 keeps legacy behavior
    truncation_policy: str = "legacy"  # legacy | reject | prefix_only (no STOP/answer/EOS targets)
    enable_mistake: bool = False  # append MISTAKE without changing existing IDs
    mistake_rate: float = 0.0  # probability per training query exposure
    mistake_mask_errors: bool = True
    mistake_seed: int = 0
    mistake_cache_root: str = "data/mistake_v1"
    mistake_source: str = "synthetic"  # legacy single edits | observed model candidate fields
    natural_complex_share: float = 0.5  # prefer observed multi-edit/multi-event episodes
    paired_clean_max_seq_len: int = 0  # reuse shorter immutable clean traces with longer repair context
    paired_matched_sampling: bool = False  # common pool/ordinary exposure across corruption rates
    paired_pool_fraction: float = 0.6
    paired_max_events: int = 0  # 0: all observed errors; positive: cap per corrupted trajectory
    paired_error_style: str = 'explicit'  # explicit retry | action-preserving implicit_revisit


@dataclass
class TrainConfig:
    max_steps: int = 10000
    effective_query_batch_size: int = 64
    walk_batch_size: int = 16
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 500
    lr_decay_steps: int = 0  # 0 uses max_steps; otherwise hold min_lr after this step
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    trace_loss_lambda: float = 1.0  # normalized task loss: 2*(answer+lambda*trace)/(1+lambda)
    precision: str = "bf16"
    eval_interval: int = 20000
    free_eval_interval: int = 0  # 0 follows eval_interval; independent expensive rollouts
    save_interval: int = 10000
    save_steps: tuple[int, ...] = ()  # immutable milestone copies, independent of keep_last
    log_interval: int = 100
    microbatch_size: int = 0
    bucket_multiple: int = 64
    pin_memory: bool = True
    max_tokens_per_microbatch: int = 65536
    # Bound extra padding from mixing different length buckets, not the
    # unavoidable rounding of an individual row to bucket_multiple.
    max_padding_fraction: float = 0.30
    compile_loss: bool = True
    compile_model_loss: bool = False  # compile one forward/loss graph; same logical batch
    flat_prepared_cache: bool = False
    prepared_cache_root: str = ""  # optional verified derived cache tree
    render_cache_limit: int = 0  # 0 preserves historical eager cache
    semantic_evaluation: bool = False
    evaluate_previous_stage: bool = False
    trace_weight_policy: str = "fixed"  # fixed | actual_length
    persist_outputs: bool = True
    deterministic: bool = False
    stage: str = "context"
    task_only: bool = False  # fixed-graph tasks from random init; no Stage A or WALK
    skip_knowledge_stage: bool = False  # random fixed-graph init; task-stage WALK is allowed
    exposure_seed: int = 0
    keep_last: int = 3
    eval_samples: int = 64
    free_gen_samples: int = 16
    model_seed: int = 0
    fixed_query_pool: str = "balanced"  # balanced (legacy downsample) | full
    balance_query_labels: bool = False  # resample labels; never discard pool rows
    one_hop_fraction: float = 0.0  # fraction of the query batch, not walk batch
    shuffle_context_edges: bool = False
    query_hops: str = "all"  # all | one_hop | curriculum
    curriculum_stage_steps: tuple[int, ...] = ()  # 1 hop, then 1..2, etc.
    walk_loss_mode: str = "fixed"  # fixed | balanced | none (Stage B only)
    walk_loss_weight: float = 1.0
    walk_balance_decay: float = 0.98
    # Optional mixture of same-knowledge datasets. data.root must be one entry.
    # Stage weights are flattened stage-major and align with scale_roots.
    scale_roots: tuple[str, ...] = ()
    scale_weights: tuple[float, ...] = ()
    scale_stage_ends: tuple[int, ...] = ()
    scale_stage_weights: tuple[float, ...] = ()
    scale_walk_weights: tuple[float, ...] = ()  # optional knowledge-only worlds
    world_roots: tuple[str, ...] = ()  # fixed-world identity vocabulary, shared by tasks


@dataclass
class TrackingConfig:
    mode: str = "disabled"  # online | offline | disabled
    project: str = "cot-graph-reasoning"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: tuple[str, ...] = ()
    notes: str = ""
    variant: str = "baseline"  # experiment branch, independent of output protocol
    online_failure: str = "error"  # error | offline
    upload_artifacts: bool = False
    resume: str = "allow"


@dataclass
class RuntimeConfig:
    device: str = "auto"
    cuda_device: int | None = None
    probe_kernels: bool = False
    fused_adamw: str = "auto"
    smoke: bool = False


@dataclass
class EvaluationConfig:
    batch_size: int = 8
    free_batch_size: int = 64  # 0 follows batch_size, independent of teacher forcing
    free_max_cache_mb: int = 8192  # optional bound on estimated K/V allocation
    free_max_prefill_tokens: int = 65536  # optional padded prompt-token batch limit
    compile_generation: bool | None = None  # auto: CUDA full attention; CPU/SWA use reference
    mistake_samples: int = 0  # held-out error-prefix diagnostics, separate from clean selection
    seed: int = 1729
    # 0 means the entire test split, independently of short training validation.
    test_samples: int = 256
    # 0 uses remaining context. This is a loop guard, not a search budget:
    # hitting it is a failure and never triggers an oracle/forced answer.
    max_new_tokens: int = 0
    fixed_query_view: str = "balanced"  # balanced | full; affects val/test only
    selection_metric: str = "answer_accuracy"
    final_checkpoints: tuple[str, ...] = ("last",)  # optional full test after training
    # name=path entries. Context path is a dataset root; fixed path is a world dir.
    extra_sets: tuple[str, ...] = ()
    extra_query_views: bool = False  # opt-in specialized short-hop/block holdout views
    selection_min_step: int = 0  # free-gen val before this step cannot select best
    save_trace_tokens: bool = False  # retain free rollouts for semantic search audits
    trace_diagnostics: bool = False  # field-level DFS/BFS comparison during free eval


@dataclass
class AppConfig:
    output_dir: str
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        _require(self.protocol.truncation_policy in {"legacy", "reject", "prefix_only"}, "truncation_policy")
        _require(all(0 < x <= self.train.max_steps for x in self.train.save_steps), "save_steps")
        if self.evaluation.compile_generation is None:
            self.evaluation.compile_generation = not bool(self.model.swa_records)
        # Smoke is an ephemeral check, never a saved run, even with CLI overrides.
        if self.runtime.smoke:
            self.train.persist_outputs = False
            self.train.save_interval = 0
            self.evaluation.final_checkpoints = ()
        if not self.train.persist_outputs:
            self.tracking.mode = "disabled"
        _require(self.data.knowledge in {"context_graph", "parametric_graph"}, "data.knowledge")
        _require(self.data.n_nodes > 1 and self.data.n_edges >= 0, "data.n_nodes/n_edges")
        _require(self.data.node_vocab >= self.data.n_nodes, "node_vocab must cover N nodes")
        _require(self.data.shapes, "at least one shape")
        _require(self.data.max_attempts >= 1, "max_attempts")
        _require(self.data.workers >= 1 and self.data.chunk_size >= 1, "workers/chunk_size")
        _require(self.data.max_prepared_paths >= 1 and self.data.max_prepared_path_nodes >= 1,
                 "all-path preparation limits")
        for name, shape in self.data.shapes.items():
            product = shape.layers * shape.width
            if product != self.data.n_nodes:
                raise ConfigError(
                    f"shape {name}: layers*width={product} != n_nodes={self.data.n_nodes}"
                )
            if shape.layers < 2 or shape.width < 1:
                raise ConfigError(f"shape {name} needs layers>=2 and width>=1")
            candidates = (shape.layers - 1) * shape.width * shape.width
            if self.data.n_edges > candidates:
                raise ConfigError(
                    f"shape {name}: n_edges={self.data.n_edges} exceeds {candidates} candidate edges"
                )
        _require(self.data.graph_family in {"layered", "multiscale_dag_v1"}, "graph_family")
        n_shapes = len(self.data.shapes)
        for split_name, count in (
            ("train", self.data.splits.train),
            ("val", self.data.splits.val),
            ("test", self.data.splits.test),
        ):
            if count < 0 or count % n_shapes != 0:
                raise ConfigError(f"split {split_name}={count} must be divisible by {n_shapes} shapes")
            per_shape = count // n_shapes
            if per_shape % 2 != 0:
                raise ConfigError(f"split {split_name} per shape ({per_shape}) must be even for 1:1 labels")
        if abs(sum(self.data.query_ratios) - 1.0) > 1e-6:
            raise ConfigError("query_ratios must sum to 1")
        _require(self.protocol.name in {"direct", "path", "dfs_state", "bfs_state", "dfs_nodes", "dfs_nodes_backtrack", "bfs_nodes", "bfs_nodes_expand", "filler"}, "protocol.name")
        _require(self.protocol.filler_tokens is None or self.protocol.filler_tokens > 0, "filler_tokens")
        _require(not self.protocol.negative_random_path or self.protocol.name == "path", "negative_random_path requires path")
        _require(not self.protocol.random_search_order or self.protocol.name in {"dfs_state", "dfs_nodes", "dfs_nodes_backtrack", "bfs_state", "bfs_nodes", "bfs_nodes_expand"}, "random_search_order requires a search protocol")
        _require(0 <= self.protocol.cot_margin < self.model.max_seq_len, "cot_margin")
        _require(math.isfinite(self.protocol.mistake_rate) and 0 <= self.protocol.mistake_rate <= 1,
                 "mistake_rate must be in [0,1]")
        _require(self.protocol.enable_mistake or self.protocol.mistake_rate == 0,
                 "mistake_rate requires enable_mistake")
        _require(self.protocol.mistake_source in {'synthetic', 'natural', 'natural_paired'}, 'mistake_source')
        _require(self.protocol.paired_error_style in {'explicit','implicit_revisit'}, 'paired_error_style')
        if self.protocol.paired_error_style == 'implicit_revisit':
            _require(self.protocol.mistake_source == 'natural_paired' and self.protocol.name == 'dfs_state'
                     and self.protocol.paired_matched_sampling and self.protocol.paired_max_events == 0
                     and not self.protocol.mistake_mask_errors,
                     'implicit revisit requires matched DFS natural pool with full loss and all eligible events')
        _require(isinstance(self.protocol.paired_max_events, int) and self.protocol.paired_max_events >= 0,
                 'paired_max_events must be a nonnegative integer')
        _require(self.protocol.paired_max_events == 0 or self.protocol.mistake_source == 'natural_paired',
                 'paired_max_events requires the paired natural pool')
        if self.protocol.paired_matched_sampling:
            _require(self.protocol.mistake_source == 'natural_paired' and self.protocol.enable_mistake,
                     'matched sampling requires the paired natural pool')
            _require(0 <= self.protocol.mistake_rate <= self.protocol.paired_pool_fraction <= 1,
                     'matched pool exposure must cover the corruption rate')
            _require(all(abs(x*10-round(x*10)) < 1e-8 for x in
                         [self.protocol.mistake_rate,self.protocol.paired_pool_fraction]),
                     'matched sampling uses exact tenths of query exposure')
        _require(self.protocol.paired_clean_max_seq_len == 0 or
                 (self.protocol.mistake_source == 'natural_paired' and
                  0 < self.protocol.paired_clean_max_seq_len <= self.model.max_seq_len),
                 'paired clean context must be positive and no larger than model context')
        _require(0 <= self.protocol.natural_complex_share <= 1, 'natural_complex_share')
        _require(self.protocol.mistake_source not in {'natural', 'natural_paired'} or
                 (self.protocol.enable_mistake and (not self.protocol.mistake_mask_errors or
                  self.protocol.mistake_source == 'natural_paired' or self.protocol.name in {'dfs_nodes','bfs_nodes'})),
                 'natural candidate study requires MISTAKE; masking state errors requires a paired pool')
        if self.protocol.enable_mistake:
            _require(self.data.knowledge == "context_graph" and self.protocol.name in {"dfs_state", "bfs_state", "dfs_nodes", "bfs_nodes"}
                     and self.protocol.trajectory_variants > 0 and bool(self.train.scale_roots),
                     "MISTAKE study requires context state traces with offline scale variants")
            _require(self.protocol.cot_margin >= 1, "MISTAKE traces require boundary-aware truncation")
        _require(self.evaluation.mistake_samples >= 0, "mistake_samples")
        _require(self.evaluation.free_batch_size >= 0 and self.evaluation.free_max_cache_mb >= 0
                 and self.evaluation.free_max_prefill_tokens >= 0, "free generation batch limits")
        _require(not self.evaluation.compile_generation or not self.model.swa_records,
                 "compiled generation currently requires full attention, not record SWA")
        _require(not self.evaluation.mistake_samples or self.protocol.enable_mistake,
                 "mistake diagnostics require enable_mistake")
        _require(math.isfinite(self.train.trace_loss_lambda) and self.train.trace_loss_lambda > 0, "trace_loss_lambda must be finite and positive")
        _require(self.model.swa_records >= 0, "swa_records must be nonnegative")
        _require(self.model.swa_backend in {"flex", "sdpa"}, "swa_backend")
        _require(not self.model.swa_records or self.protocol.name in {"dfs_state", "bfs_state"}, "record SWA requires DFS/BFS state protocol")
        _require(not self.model.swa_records or not self.model.compile, "record SWA compiles its attention kernel separately; set model.compile=false")
        _require(self.model.architecture in {"standard", "dual"}, "model.architecture")
        _require(self.model.attention_order in {"parallel", "serial"}, "attention_order")
        _require(self.model.graph_attention in {"causal", "bidirectional"}, "graph_attention")
        if self.model.architecture == "dual":
            _require(self.data.knowledge == "context_graph", "dual requires in-context graphs")
            _require(self.model.heads == 2 and self.model.d_model % 4 == 0,
                     "dual requires two even half-width branches")
            _require(self.model.ffn == "standard" and self.model.dropout == 0
                     and self.model.swa_records == 0 and self.model.attn_impl == "sdpa",
                     "dual currently supports standard FFN, zero dropout, SDPA and full history")
            _require(self.model.graph_max_tokens >= max_prompt_tokens(self.data), "graph_max_tokens")
        _require(self.model.ffn in {"standard", "shared_dense"}, "model.ffn")
        if self.model.ffn not in {"standard", "shared_dense"}:
            raise ConfigError("unsupported ffn")
        _require(self.model.attn_impl in {"sdpa", "math"}, "attn_impl")
        _require(self.model.position_encoding == "rope", "only rope is implemented")
        _require(self.model.activation == "gelu", "only gelu is implemented")
        _require(self.model.heads > 0 and self.model.d_model > 0 and self.model.d_ff > 0, "model dimensions")
        if self.model.d_model % self.model.heads != 0:
            raise ConfigError("d_model must be divisible by heads")
        _require((self.model.d_model // self.model.heads) % 2 == 0, "RoPE head dimension must be even")
        if self.model.heads < 1 or self.model.layers < 1:
            raise ConfigError("layers/heads must be positive")
        _require(self.model.tie_embeddings, "this project ties embeddings; set tie_embeddings true")
        _require(self.train.bucket_multiple >= 1, "bucket_multiple")
        _require(not self.train.semantic_evaluation or self.data.knowledge == "context_graph",
                 "semantic_evaluation currently requires context_graph")
        _require(not (self.train.semantic_evaluation and self.protocol.enable_mistake)
                 or self.protocol.name in {"dfs_state", "bfs_state"}, "correction replay requires state protocol")
        _require(self.train.trace_weight_policy in {"fixed", "actual_length"}, "trace_weight_policy")
        _require(self.train.render_cache_limit >= 0, "render_cache_limit")
        _require(not self.train.compile_model_loss or self.model.compile, "compile_model_loss requires model.compile")
        _require(self.train.trace_weight_policy == "fixed" or self.train.walk_loss_mode != "balanced",
                 "actual_length does not support balanced WALK weighting")
        _require(self.protocol.cot_margin >= 0 and self.protocol.trajectory_variants >= 0, 'CoT cache/margin')
        if self.protocol.cot_margin:
            _require(max_prompt_tokens(self.data) + 3 + bool(self.train.world_roots)
                     <= self.model.max_seq_len - self.protocol.cot_margin, 'prompt must leave STOP/answer space')
        _require(not self.train.world_roots or self.data.knowledge == 'parametric_graph', 'world_roots requires fixed graphs')
        _require(len(set(self.train.world_roots)) == len(self.train.world_roots), 'duplicate world_roots')
        worst = _worst_sequence_len(self)
        worst = ((worst + self.train.bucket_multiple - 1) // self.train.bucket_multiple) * self.train.bucket_multiple
        if worst > self.model.max_seq_len:
            raise ConfigError(
                f"complete sequence overflow: conservative bound needs {worst} tokens "
                f"but max_seq_len={self.model.max_seq_len}"
            )
        _require(self.train.precision in {"bf16", "fp32"}, "precision")
        _require(self.train.stage in {"context", "A", "B"}, "train.stage")
        _require(len(self.train.betas) == 2, "betas")
        _require(self.train.effective_query_batch_size >= 1, "batch")
        _require(self.train.max_steps >= 1, "max_steps")
        _require(self.train.lr_decay_steps == 0 or
                 self.train.warmup_steps < self.train.lr_decay_steps <= self.train.max_steps,
                 "lr_decay_steps must follow warmup and be at most max_steps")
        _require(self.train.fixed_query_pool in {"balanced", "full"}, "fixed_query_pool")
        _require(self.train.query_hops in {"all", "one_hop", "curriculum"}, "query_hops")
        _require(self.train.walk_loss_mode in {"fixed", "balanced", "none"}, "walk_loss_mode")
        _require(self.train.walk_loss_weight >= 0, "walk_loss_weight")
        if self.train.task_only:
            _require(self.data.knowledge == "parametric_graph" and self.train.stage == "B"
                     and self.train.walk_loss_mode == "none",
                     "task_only requires fixed Stage B with walk_loss_mode=none")
        if self.train.skip_knowledge_stage:
            _require(self.data.knowledge == "parametric_graph" and self.train.stage == "B",
                     "skip_knowledge_stage requires fixed Stage B")
            _require(not self.train.task_only,
                     "use task_only alone for the no-WALK random-init setup")
        _require(0 <= self.train.walk_balance_decay < 1, "walk_balance_decay")
        if self.train.query_hops == "curriculum" and self.train.stage != "A":
            hops = max(s.layers for s in self.data.shapes.values()) - 1
            _require(len(self.train.curriculum_stage_steps) == hops
                     and all(n > 0 for n in self.train.curriculum_stage_steps)
                     and sum(self.train.curriculum_stage_steps) == self.train.max_steps,
                     "curriculum_stage_steps must give positive budgets for all hops and sum to max_steps")
        _require(0 <= self.train.one_hop_fraction < 1, "one_hop_fraction must be in [0,1)")
        if self.train.one_hop_fraction > 0 and self.train.stage == "B":
            _require(self.data.include_one_hop_queries, "one_hop_fraction requires include_one_hop_queries")
        _require(self.evaluation.fixed_query_view in {"balanced", "full"}, "fixed_query_view")
        _require(self.evaluation.selection_metric in {"answer_accuracy", "balanced_accuracy"}, "selection_metric")
        _require(all(x in {"best", "last"} for x in self.evaluation.final_checkpoints), "final_checkpoints")
        _require(self.evaluation.selection_min_step >= 0, "selection_min_step")
        for spec in self.evaluation.extra_sets:
            name, sep, path = spec.partition("=")
            _require(bool(name) and bool(sep) and bool(path) and "/" not in name, f"extra set must be name=path, got {spec}")
        roots = self.train.scale_roots
        if self.train.scale_walk_weights:
            _require(len(self.train.scale_walk_weights) == len(roots)
                     and all(x >= 0 for x in self.train.scale_walk_weights)
                     and sum(self.train.scale_walk_weights) > 0, 'scale_walk_weights')
        if roots or self.train.scale_weights or self.train.scale_stage_ends or self.train.scale_stage_weights:
            _require(len(roots) >= 1 and self.data.root in roots, "data.root must be one of train.scale_roots")
            ends = self.train.scale_stage_ends
            if ends:
                _require(all(ends[i] < ends[i + 1] for i in range(len(ends) - 1)) and ends[-1] == self.train.max_steps,
                         "scale_stage_ends must increase and finish at max_steps")
                _require(len(self.train.scale_stage_weights) == len(ends) * len(roots), "scale_stage_weights")
                width = len(roots)
                for index in range(len(ends)):
                    chunk = self.train.scale_stage_weights[index * width:(index + 1) * width]
                    _require(all(item >= 0 for item in chunk) and sum(chunk) > 0, "each scale stage needs a positive weight sum")
            else:
                _require(len(self.train.scale_weights) == len(roots)
                         and all(item >= 0 for item in self.train.scale_weights)
                         and sum(self.train.scale_weights) > 0, "scale_weights")
        _require(self.train.microbatch_size >= 0 and self.train.max_tokens_per_microbatch >= 0, "microbatch limits")
        _require(self.train.free_eval_interval >= 0, "free_eval_interval must be nonnegative")
        _require(math.isfinite(self.train.max_padding_fraction) and 0 <= self.train.max_padding_fraction <= 1,
                 "max_padding_fraction must be in [0,1]")
        _require(self.evaluation.batch_size >= 1 and self.evaluation.test_samples >= 0
                 and self.evaluation.max_new_tokens >= 0, "evaluation limits")
        if self.train.stage == "A" or (self.train.stage == "B" and self.train.walk_loss_mode != "none"):
            _require(self.train.walk_batch_size > 0, "stages A/B require a positive walk_batch_size")
        _require(self.tracking.resume in {"allow", "must", "never"}, "tracking.resume")
        _require(self.tracking.mode in {"online", "offline", "disabled"}, "tracking.mode")
        _require(self.tracking.online_failure in {"error", "offline"}, "online_failure")
        _require(self.runtime.fused_adamw in {"auto", "enabled", "disabled"}, "fused_adamw")
        _require(self.runtime.device in {"auto", "cpu", "cuda"}, "device")
        if self.train.stage in {"A", "B"} and self.data.knowledge != "parametric_graph":
            raise ConfigError("stages A/B require parametric_graph")
        if self.train.stage == "context" and self.data.knowledge != "context_graph":
            raise ConfigError("stage context requires context_graph")
        if self.data.knowledge == "parametric_graph" and self.train.stage in {"A", "B", "context"}:
            # Training a parametric world must select one graph. Generation CLI does not.
            pass


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def max_prompt_tokens(data: DataConfig) -> int:
    """M*(EDGE,u,v) + QUERY,s,t,|, or only QUERY,s,t,|."""
    if data.knowledge == "context_graph":
        return 3 * data.n_edges + 4
    return 4


def filler_length(cfg: AppConfig) -> int:
    return cfg.data.n_nodes if cfg.protocol.filler_tokens is None else cfg.protocol.filler_tokens


def dfs_body_bound(data: DataConfig) -> int:
    """Conservative full-trace bound for an adjacent-layer DAG.

    <=2N-1 records, <=N^2 stack tokens, <=N(2N-1) VIS tokens.
    Each out-neighbor is consumed once; candidate-list sum is at most
    sum k(k+1)/2 <= M(W+1)/2. Each record has 3 separators, action, end;
    at most N-1 PUSH arguments. No example is filtered by trace length.
    """
    n = data.n_nodes
    w = max(s.width for s in data.shapes.values()) if data.graph_family == "layered" else n - 1
    return n*n + n*(2*n-1) + (data.n_edges*(w+1)+1)//2 + 5*(2*n-1) + n-1


def _worst_sequence_len(cfg: AppConfig) -> int:
    if cfg.train.stage == "A":
        return max(cfg.data.walk_lengths) + 3  # WALK, start, transitions, EOS
    prompt = max_prompt_tokens(cfg.data)
    if cfg.protocol.name == "direct":
        body = 0
    elif cfg.protocol.name == "filler":
        body = filler_length(cfg)
    elif cfg.protocol.name == "path":
        body = max(s.layers for s in cfg.data.shapes.values()) if cfg.data.graph_family == "layered" else cfg.data.n_nodes
    elif cfg.protocol.name == "dfs_nodes_backtrack":
        body = 2 * cfg.data.n_nodes - 1  # root plus one descent and return per tree edge
    elif cfg.protocol.name == "bfs_nodes_expand":
        body = 4 * cfg.data.n_nodes - 1
    elif cfg.protocol.name in {"dfs_nodes", "bfs_nodes"}:
        body = cfg.data.n_nodes
    elif cfg.protocol.name == "bfs_state":
        # FIFO frontier area <=N^2: its size changes by +/-1 for each
        # enqueue/dequeue. Other list/action bounds are shared with DFS.
        body = dfs_body_bound(cfg.data)
    else:
        body = dfs_body_bound(cfg.data)
    longest = prompt + body + ANSWER_TAIL_TOKENS
    if cfg.train.stage == "B":
        longest = max(longest, max(cfg.data.walk_lengths) + 3)
    if cfg.protocol.cot_margin:
        longest = min(longest, cfg.model.max_seq_len - cfg.protocol.cot_margin)
    return longest


def apply_training_profile(raw: Mapping[str, Any]) -> dict:
    """Apply current defaults when creating a NEW trial from a historical config.

    Saved/resolved run configurations are never rewritten by the loader.
    Explicit experiment/CLI overrides should be applied after this function.
    """
    profile = Path(__file__).resolve().parents[2] / "configs/train/throughput.yaml"
    out = deep_merge(raw, _load_yaml_tree(profile))
    if out.get("train", {}).get("stage") == "A":
        out["evaluation"]["final_checkpoints"] = []
    if out.get("model", {}).get("swa_records", 0):
        out["evaluation"]["compile_generation"] = False
        out["model"]["compile"] = False
    return out


def load_config(paths: list[str | Path], overrides: list[str] | None = None) -> AppConfig:
    raw: dict[str, Any] = {}
    for path in paths:
        from cot_navigation.runtime.workspace import artifact_path
        source = _load_yaml_tree(artifact_path(path))
        if Path(path).name == 'resolved_config.yaml':
            # Older saved runs predate opt-in diagnostics. Preserve their
            # behavior without changing immutable files; a later overlay wins.
            evaluation = source.setdefault('evaluation', {})
            evaluation.setdefault('trace_diagnostics', True)
            evaluation.setdefault('extra_query_views', True)
        raw = deep_merge(raw, source)
    # Materialize typed defaults so valid optional settings are CLI-overridable
    # even when an experiment YAML does not repeat every default field.
    raw = to_plain(_app_from_dict(raw))
    for item in overrides or []:
        _apply_override(raw, item)
    from cot_navigation.runtime.workspace import relocate
    cfg = _app_from_dict(relocate(raw))
    cfg.validate()
    return cfg


def dump_config(cfg: AppConfig) -> str:
    return yaml.safe_dump(to_plain(cfg), sort_keys=False, allow_unicode=True)


def to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [to_plain(v) for v in obj]
    if isinstance(obj, list):
        return [to_plain(v) for v in obj]
    return obj


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for key, value in update.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml_tree(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a mapping")
    includes = data.pop("includes", []) or []
    merged: dict[str, Any] = {}
    for rel in includes:
        inc = (path.parent / rel).resolve()
        merged = deep_merge(merged, _load_yaml_tree(inc))
    return deep_merge(merged, data)


def _apply_override(raw: dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ConfigError(f"override must be key=value, got {item}")
    dotted, raw_value = item.split("=", 1)
    value = yaml.safe_load(raw_value)
    cursor: Any = raw
    keys = dotted.split(".")
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            raise ConfigError(f"cannot set unknown path {dotted}")
        cursor = cursor[key]
    if keys[-1] not in cursor and keys[0] not in raw:
        raise ConfigError(f"cannot set unknown path {dotted}")
    # Allow creating a leaf that already exists. Reject brand new top-level names
    # later in the dataclass parser. Nested missing leaves are rejected here if
    # the parent exists but the leaf does not — overrides may change values only.
    if keys[-1] not in cursor:
        raise ConfigError(f"unknown config key in override: {dotted}")
    cursor[keys[-1]] = value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"unknown config keys at {where}: {sorted(unknown)}")


def _need(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise ConfigError(f"missing {where}.{key}")
    return data[key]


def _as_int_tuple(value: Any, where: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{where} must be a non-empty list")
    return tuple(int(v) for v in value)


def _as_float_tuple(value: Any, n: int, where: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ConfigError(f"{where} must have {n} numbers")
    return tuple(float(v) for v in value)


def _app_from_dict(raw: Mapping[str, Any]) -> AppConfig:
    _reject_unknown(
        raw,
        {"output_dir", "data", "model", "protocol", "train", "tracking", "runtime", "evaluation"},
        "root",
    )
    if "output_dir" not in raw or "data" not in raw:
        raise ConfigError("output_dir and data are required")
    return AppConfig(
        output_dir=str(raw["output_dir"]),
        data=_data_from_dict(raw["data"]),
        model=_model_from_dict(raw.get("model", {})),
        protocol=_protocol_from_dict(raw.get("protocol", {})),
        train=_train_from_dict(raw.get("train", {})),
        tracking=_tracking_from_dict(raw.get("tracking", {})),
        runtime=_runtime_from_dict(raw.get("runtime", {})),
        evaluation=_fill(EvaluationConfig, raw.get("evaluation", {}), "evaluation",
                         {"final_checkpoints": lambda v: tuple(str(x) for x in v),
                          "extra_sets": lambda v: tuple(str(x) for x in v)}),
    )


def _data_from_dict(raw: Mapping[str, Any]) -> DataConfig:
    allowed = {f.name for f in fields(DataConfig)}
    _reject_unknown(raw, allowed, "data")
    shapes_raw = _need(raw, "shapes", "data")
    if not isinstance(shapes_raw, dict) or not shapes_raw:
        raise ConfigError("data.shapes must be a mapping")
    shapes: dict[str, ShapeSpec] = {}
    for name, spec in shapes_raw.items():
        if not isinstance(spec, dict):
            raise ConfigError(f"shape {name} must be a mapping")
        _reject_unknown(spec, {"layers", "width"}, f"data.shapes.{name}")
        shapes[str(name)] = ShapeSpec(layers=int(spec["layers"]), width=int(spec["width"]))
    splits_raw = _need(raw, "splits", "data")
    _reject_unknown(splits_raw, {"train", "val", "test"}, "data.splits")
    splits = SplitsSpec(
        train=int(splits_raw["train"]),
        val=int(splits_raw["val"]),
        test=int(splits_raw["test"]),
    )
    kwargs: dict[str, Any] = {
        "knowledge": str(_need(raw, "knowledge", "data")),
        "n_nodes": int(_need(raw, "n_nodes", "data")),
        "n_edges": int(_need(raw, "n_edges", "data")),
        "shapes": shapes,
        "splits": splits,
        "root": str(_need(raw, "root", "data")),
    }
    if "graph_family" in raw:
        kwargs["graph_family"] = str(raw["graph_family"])
    if "graph_seeds" in raw:
        kwargs["graph_seeds"] = _as_int_tuple(raw["graph_seeds"], "graph_seeds")
    if "walk_lengths" in raw:
        kwargs["walk_lengths"] = _as_int_tuple(raw["walk_lengths"], "walk_lengths")
    if "query_ratios" in raw:
        kwargs["query_ratios"] = _as_float_tuple(raw["query_ratios"], 3, "query_ratios")
    for key in (
        "node_vocab",
        "data_seed",
        "max_attempts",
        "workers",
        "chunk_size",
        "min_edge_coverage",
        "n_walks",
        "max_prepared_paths",
        "max_prepared_path_nodes",
    ):
        if key in raw:
            kwargs[key] = int(raw[key])
    if "audit_fraction" in raw:
        kwargs["audit_fraction"] = float(raw["audit_fraction"])
    if "graph_shape" in raw and raw["graph_shape"] is not None:
        kwargs["graph_shape"] = str(raw["graph_shape"])
    if "graph_seed" in raw and raw["graph_seed"] is not None:
        kwargs["graph_seed"] = int(raw["graph_seed"])
    for key in ("include_one_hop_queries", "context_holdout_first"):
        if key in raw:
            if not isinstance(raw[key], bool):
                raise ConfigError(f"data.{key} must be boolean")
            kwargs[key] = raw[key]
    return DataConfig(**kwargs)


def _fill(cls: type, raw: Mapping[str, Any], where: str, converters: dict[str, Any] | None = None):
    allowed = {f.name for f in fields(cls)}
    _reject_unknown(raw, allowed, where)
    base = cls()
    values = to_plain(base)
    # to_plain turns tuples into lists; rebuild from the instance instead.
    values = {f.name: getattr(base, f.name) for f in fields(cls)}
    converters = converters or {}
    for key, value in raw.items():
        if key in converters:
            values[key] = converters[key](value)
        else:
            current = values[key]
            if isinstance(current, bool):
                values[key] = bool(value)
            elif isinstance(current, int) and not isinstance(current, bool):
                values[key] = int(value)
            elif isinstance(current, float):
                values[key] = float(value)
            elif isinstance(current, str):
                values[key] = str(value)
            else:
                values[key] = value
    return cls(**values)


def _model_from_dict(raw: Mapping[str, Any]) -> ModelConfig:
    return _fill(ModelConfig, raw, "model")


def _protocol_from_dict(raw: Mapping[str, Any]) -> ProtocolConfig:
    return _fill(
        ProtocolConfig,
        raw,
        "protocol",
        {"filler_tokens": lambda v: None if v is None else int(v), "name": str},
    )


def _train_from_dict(raw: Mapping[str, Any]) -> TrainConfig:
    return _fill(
        TrainConfig,
        raw,
        "train",
        {"betas": lambda v: _as_float_tuple(v, 2, "train.betas"),
         "curriculum_stage_steps": lambda v: (() if v == [] or v == () else _as_int_tuple(v, "curriculum_stage_steps")),
         "scale_roots": lambda v: tuple(str(x) for x in v),
         "scale_weights": lambda v: tuple(float(x) for x in v),
         "scale_stage_ends": lambda v: tuple(int(x) for x in v),
         "scale_stage_weights": lambda v: tuple(float(x) for x in v),
         "scale_walk_weights": lambda v: tuple(float(x) for x in v),
         "world_roots": lambda v: tuple(str(x) for x in v)},
    )


def _tracking_from_dict(raw: Mapping[str, Any]) -> TrackingConfig:
    def _opt_str(v: Any) -> str | None:
        return None if v is None else str(v)

    return _fill(
        TrackingConfig,
        raw,
        "tracking",
        {
            "tags": lambda v: tuple(str(x) for x in v),
            "entity": _opt_str,
            "name": _opt_str,
        },
    )


def _runtime_from_dict(raw: Mapping[str, Any]) -> RuntimeConfig:
    def _opt_int(v: Any) -> int | None:
        return None if v is None else int(v)

    return _fill(RuntimeConfig, raw, "runtime", {"cuda_device": _opt_int})
