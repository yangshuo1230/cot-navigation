"""Single-device trainer.

``step`` counts optimizer updates, not microbatches. Microbatch losses are
divided by the logical query count and the logical walk count, so splitting a
batch or a walk set does not change example weight. Stage B can use fixed,
EMA-balanced, or no WALK supervision. Evaluation uses its own forwards and
does not draw training RNGs.
"""

from __future__ import annotations

import json
import shutil
import math
import random
import time
import uuid
import hashlib
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path

import numpy as np
import torch

from cot_navigation.config import AppConfig, dump_config, filler_length
from cot_navigation.data.reachability.dataset import ContextStore, ParametricWorld, collate_examples
from cot_navigation.data.reachability.prepared import PreparedRows
from cot_navigation.data.reachability.shards import file_sha256
from cot_navigation.evaluation.reachability.metrics import MetricAccumulator, prefix_length
from cot_navigation.evaluation.reachability.sampling import stratified_ids
from cot_navigation.evaluation.reachability.rollout import generate
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.render import truncate_example
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.validate_trace import parse_completed_steps, compare_completed
from cot_navigation.tools.envcheck import probe_environment
from cot_navigation.tracking.logger import Tracker
from cot_navigation.sft.checkpoint import (
    capture_rng,
    load_checkpoint,
    restore_rng,
    save_best,
    save_training_checkpoint,
)
from cot_navigation.sft.loss import combine_losses
from cot_navigation.sft.reachability.sampler import FixedQuerySampler, IndexSampler, HopCurriculumSampler, ScaleMixtureSampler
from cot_navigation.sft.reachability.augmentation import transform
from cot_navigation.sft.schedule import WarmupCosine


class TrainError(RuntimeError):
    pass


@dataclass
class ScaleMember:
    root: str
    store: object
    world: object
    train_ids: np.ndarray
    n_walks: int
    prepared_tasks: object = None
    prepared_walks: object = None
    correction_catalog: object = None


def _optimizer(model, cfg, device: torch.device):
    decay, nodecay = [], []
    seen: set[int] = set()
    for _name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        (decay if param.ndim >= 2 else nodecay).append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.train.weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]
    kwargs = {"lr": cfg.train.lr, "betas": tuple(cfg.train.betas)}
    impl = "adamw"
    if cfg.runtime.fused_adamw != "disabled" and device.type == "cuda":
        try:
            opt = torch.optim.AdamW(groups, fused=True, **kwargs)
            return opt, {"impl": "fused_adamw", "n_param_tensors": len(seen)}
        except (RuntimeError, TypeError) as exc:
            if cfg.runtime.fused_adamw == "enabled":
                raise TrainError(f"fused AdamW was requested and is unavailable: {exc}") from exc
            impl = f"foreach_fallback ({exc.__class__.__name__})"
    try:
        opt = torch.optim.AdamW(groups, foreach=True, **kwargs)
        impl = "foreach_adamw" if impl == "adamw" else impl
    except TypeError:
        opt = torch.optim.AdamW(groups, **kwargs)
        impl = "adamw"
    return opt, {"impl": impl, "n_param_tensors": len(seen)}


def _arch_snapshot(cfg: AppConfig, tok: Tokenizer, manifest_hash: str) -> dict:
    return {
        "checkpoint_version": 4 if cfg.data.knowledge == "parametric_graph" else 3,
        "vocab_hash": tok.hash(),
        "vocab_size": len(tok),
        "manifest_hash": manifest_hash,
        "architecture": cfg.model.architecture,
        "attention_order": cfg.model.attention_order,
        "graph_attention": cfg.model.graph_attention,
        "graph_max_tokens": cfg.model.graph_max_tokens,
        "layers": cfg.model.layers,
        "heads": cfg.model.heads,
        "d_model": cfg.model.d_model,
        "d_ff": cfg.model.d_ff,
        "ffn": cfg.model.ffn,
        "max_seq_len": cfg.model.max_seq_len,
        "protocol": cfg.protocol.name,
        "filler_tokens": filler_length(cfg) if cfg.protocol.name == "filler" else 0,
        "lr": cfg.train.lr,
        "min_lr": cfg.train.min_lr,
        "betas": list(cfg.train.betas),
        "weight_decay": cfg.train.weight_decay,
        "precision": cfg.train.precision,
        "query_batch": cfg.train.effective_query_batch_size,
        "walk_batch": cfg.train.walk_batch_size,
        "stage": cfg.train.stage,
        "task_only": cfg.train.task_only,
        "skip_knowledge_stage": cfg.train.skip_knowledge_stage,
        "knowledge": cfg.data.knowledge,
        "graph_shape": cfg.data.graph_shape,
        "graph_seed": cfg.data.graph_seed,
        "max_steps": cfg.train.max_steps,
        "rope_base": cfg.model.rope_base,
        "swa_records": cfg.model.swa_records,
        "swa_backend": cfg.model.swa_backend,
        "trace_loss_lambda": cfg.train.trace_loss_lambda,
        **({"truncation_policy": cfg.protocol.truncation_policy} if cfg.protocol.truncation_policy != 'legacy' else {}),
        "dropout": cfg.model.dropout,
        "activation": cfg.model.activation,
        "position_encoding": cfg.model.position_encoding,
        "tie_embeddings": cfg.model.tie_embeddings,
        "exposure_seed": cfg.train.exposure_seed,
        "warmup_steps": cfg.train.warmup_steps,
        **({"lr_decay_steps": cfg.train.lr_decay_steps} if cfg.train.lr_decay_steps else {}),
        "grad_clip": cfg.train.grad_clip,
        "fixed_query_pool": cfg.train.fixed_query_pool,
        "balance_query_labels": cfg.train.balance_query_labels,
        "one_hop_fraction": cfg.train.one_hop_fraction,
        "selection_metric": cfg.evaluation.selection_metric,
        "fixed_query_view": cfg.evaluation.fixed_query_view,
        "shuffle_context_edges": cfg.train.shuffle_context_edges,
        "query_hops": cfg.train.query_hops,
        "curriculum_stage_steps": list(cfg.train.curriculum_stage_steps),
        "walk_loss_mode": cfg.train.walk_loss_mode,
        "walk_loss_weight": cfg.train.walk_loss_weight,
        "walk_balance_decay": cfg.train.walk_balance_decay,
        "negative_random_path": cfg.protocol.negative_random_path,
        "random_search_order": cfg.protocol.random_search_order,
        "cot_margin": cfg.protocol.cot_margin,
        "trace_diagnostics": cfg.evaluation.trace_diagnostics,
        "scale_roots": list(cfg.train.scale_roots),
        "scale_weights": list(cfg.train.scale_weights),
        "scale_stage_ends": list(cfg.train.scale_stage_ends),
        "scale_stage_weights": list(cfg.train.scale_stage_weights),
        "scale_walk_weights": list(cfg.train.scale_walk_weights),
        "world_roots": list(cfg.train.world_roots),
        "trajectory_variants": cfg.protocol.trajectory_variants,
        "enable_mistake": cfg.protocol.enable_mistake,
        "mistake_rate": cfg.protocol.mistake_rate,
        "mistake_mask_errors": cfg.protocol.mistake_mask_errors,
        "mistake_seed": cfg.protocol.mistake_seed,
        "mistake_cache_root": cfg.protocol.mistake_cache_root,
        "mistake_version": 1,
        "mistake_samples": cfg.evaluation.mistake_samples,
        "mistake_source": cfg.protocol.mistake_source,
        "natural_complex_share": cfg.protocol.natural_complex_share,
        "paired_clean_max_seq_len": cfg.protocol.paired_clean_max_seq_len,
        "paired_matched_sampling": cfg.protocol.paired_matched_sampling,
        "paired_pool_fraction": cfg.protocol.paired_pool_fraction,
        "paired_error_style": cfg.protocol.paired_error_style,
        "selection_min_step": cfg.evaluation.selection_min_step,
        "extra_sets": list(cfg.evaluation.extra_sets),
    }


def _is_curriculum_extension(saved: dict, current: dict) -> bool:
    """Only append stages after the old horizon; never rewrite past exposure."""
    old, new = saved.get('scale_stage_ends', []), current.get('scale_stage_ends', [])
    width = len(saved.get('scale_roots', []))
    return bool(width and old and len(new) > len(old)
                and new[:len(old)] == old and old[-1] == saved['max_steps']
                and new[-1] == current['max_steps']
                and all(a < b for a, b in zip(new, new[1:]))
                and saved.get('scale_roots') == current.get('scale_roots')
                and len(saved.get('scale_stage_weights', [])) == width * len(old)
                and len(current.get('scale_stage_weights', [])) == width * len(new)
                and current['scale_stage_weights'][:width*len(old)] == saved['scale_stage_weights'])


def _check_resume(saved: dict, current: dict) -> list[str]:
    # Root relocation is not a dataset/objective change. Dataset hashes and all
    # scientific fields below still have to match; no filesystem fallback.
    if saved.get("trace_weight_policy_name", "fixed") != current.get("trace_weight_policy_name", "fixed"):
        raise TrainError("resume mismatch on trace_weight_policy_name")
    if saved.get("lr_decay_steps", 0) != current.get("lr_decay_steps", 0):
        raise TrainError("resume mismatch on lr_decay_steps")
    for key, default in {"architecture": "standard", "attention_order": "parallel",
                         "graph_attention": "causal", "graph_max_tokens": 1024}.items():
        saved.setdefault(key, default)
    for key, default in {"enable_mistake": False, "mistake_rate": 0.0,
                         "mistake_mask_errors": True, "mistake_seed": 0,
                         "mistake_cache_root": "data/mistake_v1", "mistake_version": 1,
                         "mistake_samples": 0, "mistake_source": "synthetic",
                         "natural_complex_share": 0.5, "paired_clean_max_seq_len": 0,
                         "paired_matched_sampling": False, "paired_pool_fraction": 0.6,
                         "paired_error_style": 'explicit'}.items():
        saved.setdefault(key, default)
    # Old runs remain resumable only with their original sampling/eval defaults.
    for key, default in {"fixed_query_pool": "balanced", "balance_query_labels": False,
                         "one_hop_fraction": 0.0, "selection_metric": "answer_accuracy",
                         "fixed_query_view": "balanced", "shuffle_context_edges": False,
                         "query_hops": "all", "curriculum_stage_steps": [],
                         "walk_loss_mode": "fixed", "walk_loss_weight": 1.0,
                         "walk_balance_decay": 0.98, "negative_random_path": False,
                         "random_search_order": False, "cot_margin": 0,
                         "trace_diagnostics": True, "scale_roots": [], "scale_weights": [],
                         "scale_stage_ends": [], "scale_stage_weights": [],
                         "scale_walk_weights": [], "world_roots": [], "trajectory_variants": 0,
                         "selection_min_step": 0, "extra_sets": [], "task_only": False, "skip_knowledge_stage": False, "swa_records": 0, "swa_backend": "flex", "trace_loss_lambda": 1.0}.items():
        saved.setdefault(key, default)
    if saved.get("checkpoint_version") != current["checkpoint_version"]:
        raise TrainError("legacy checkpoint is incompatible with this data/path sampling version; start a new run")
    allowed = []
    extended = _is_curriculum_extension(saved, current)
    for key, value in saved.items():
        if key == "max_steps":
            if current["max_steps"] < value:
                raise TrainError("max_steps can only increase on resume")
            if current["max_steps"] != value:
                allowed.append(f"max_steps {value} -> {current['max_steps']}")
            continue
        if current[key] != value:
            if extended and key in {'scale_stage_ends', 'scale_stage_weights'}:
                allowed.append(f'{key}: append stages beyond the original training horizon')
                continue
            if key in {'trace_diagnostics', 'extra_sets'}:
                allowed.append(f"evaluation {key} updated")
                continue
            raise TrainError(f"resume mismatch on {key}: checkpoint={value} config={current[key]}")
    return allowed


def _chunk(rows: list, micro: int, max_tokens: int = 0, multiple: int = 1,
           max_padding_fraction: float = 1.0) -> list[list]:
    if not rows:
        return []
    size = len(rows) if micro <= 0 else micro
    chunks, current, padded_sum = [], [], 0
    # Reorder only inside this optimizer update. Logical query/walk exposure
    # and their separately normalized losses remain unchanged.
    for row in sorted(rows, key=lambda r: len(r.tokens)):
        padded = ((len(row.tokens) + multiple - 1) // multiple) * multiple
        proposed = padded * (len(current) + 1)
        extra_padding = (proposed - padded_sum - padded) / proposed
        if current and (len(current) >= size or (max_tokens and proposed > max_tokens)
                        or extra_padding > max_padding_fraction):
            chunks.append(current)
            current = []
            padded_sum = 0
        current.append(row)
        padded_sum += padded
    if current:
        chunks.append(current)
    return chunks


def _generation_chunks(rows, batch_size: int, max_prefill_tokens: int = 0,
                       filler_tokens: int = 0):
    """Batch in original order using INPUT lengths only, never gold CoT lengths."""
    current, width = [], 0
    for row in rows:
        proposed_width = max(width, row.prompt_len + filler_tokens)
        if current and (len(current) >= batch_size or
                        (max_prefill_tokens and proposed_width * (len(current) + 1) > max_prefill_tokens)):
            yield current
            current, width = [], 0
        current.append(row)
        width = max(width, row.prompt_len + filler_tokens)
    if current:
        yield current


class Trainer:
    def __init__(self, cfg: AppConfig, resume: str | None = None, init_from: str | None = None,
                 *, init_state: dict | None = None, evaluation_checkpoint: str | None = None,
                 load_correction_catalog: bool = True):
        cfg.validate()
        if sum(x is not None for x in (resume, init_from, init_state, evaluation_checkpoint)) > 1:
            raise TrainError("resume, stage initialization and evaluation checkpoint are distinct operations")
        random_fixed_init = cfg.train.task_only or cfg.train.skip_knowledge_stage
        if random_fixed_init and (init_from is not None or init_state is not None):
            raise TrainError("random fixed-graph training forbids pretrained stage initialization")
        if (cfg.train.stage == "B" and not random_fixed_init
                and all(x is None for x in (resume, init_from, init_state, evaluation_checkpoint))):
            raise TrainError("stage B requires a shared stage-A checkpoint via init_from/init_state, or resume")
        self.cfg = cfg
        self.load_correction_catalog = load_correction_catalog
        self.persist = cfg.train.persist_outputs
        self.out = artifact_path(cfg.output_dir)
        if self.persist:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "resolved_config.yaml").write_text(dump_config(cfg))
        self.device = _resolve_device(cfg)
        if cfg.train.precision == "bf16" and self.device.type != "cuda":
            raise TrainError("precision bf16 requires CUDA; set train.precision=fp32 for CPU")
        if cfg.train.deterministic:
            torch.use_deterministic_algorithms(True)
        if self.device.type == "cuda" and cfg.train.precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.tok = Tokenizer.from_config(cfg)
        self.store = None
        self.world = None
        self.scale_members: list[ScaleMember] = []
        self._active_member = "primary"
        self._fixed_graphs = {}
        self._load_data()
        self.render_cache: dict = {}
        self._preload_training_rows()
        self.manifest_hash = self.store.fingerprint if self.store is not None else self.world.fingerprint
        if self.scale_members:
            value = [(m.root, (m.store if m.store is not None else m.world).fingerprint) for m in self.scale_members]
            self.manifest_hash = hashlib.sha256(json.dumps(value).encode()).hexdigest()
        torch.manual_seed(cfg.train.model_seed)
        np.random.seed(cfg.train.model_seed)
        random.seed(cfg.train.model_seed)
        self.raw = build_model(cfg.model, len(self.tok), pad_id=self.tok.pad).to(self.device)
        self.opt, self.opt_info = _optimizer(self.raw, cfg, self.device)
        self.schedule = WarmupCosine(self.opt, cfg.train.warmup_steps,
                                    cfg.train.lr_decay_steps or cfg.train.max_steps,
                                    cfg.train.lr, cfg.train.min_lr)
        self.snapshot = _arch_snapshot(cfg, self.tok, self.manifest_hash)
        if cfg.train.trace_weight_policy != "fixed":
            self.snapshot["trace_weight_policy_name"] = cfg.train.trace_weight_policy
        self.parent_run_id = None
        self.run_id = uuid.uuid4().hex
        self.completed = 0
        self.best_score = -1.0
        self.queries_seen = 0
        self.walks_seen = 0
        self.tokens_seen = 0
        self.loss_balance_ema = None
        self._init_samplers()
        if cfg.protocol.enable_mistake:
            self.augmentation_rngs['mistake'] = np.random.default_rng(cfg.protocol.mistake_seed + 739)
        if init_from and resume:
            raise TrainError("stage init-from and resume are different operations; pass only one")
        if init_from:
            self._load_init(init_from)
        if init_state is not None:
            self._load_initial_payload(init_state, "in-memory")
        if evaluation_checkpoint:
            self._load_evaluation(evaluation_checkpoint)
        if resume:
            self._load_resume(resume)
        self.model = self.raw
        if cfg.model.compile:
            if self.device.type != "cuda":
                raise TrainError("torch.compile training path is implemented for CUDA")
            self.model = torch.compile(self.raw, mode=cfg.model.compile_mode,
                                       **({'dynamic': True} if cfg.protocol.trajectory_variants else {}))
        # Fuse vocabulary NLL and the unchanged per-example masked reductions.
        # CPU and ephemeral smoke checks retain the eager reference path.
        self.loss_fn = combine_losses
        if cfg.train.trace_weight_policy == "actual_length":
            from cot_navigation.sft.length_loss import combine_length_losses
            self.loss_fn = combine_length_losses
        objective = self.loss_fn
        if cfg.train.compile_loss and self.device.type == "cuda" and not cfg.runtime.smoke:
            self.loss_fn = torch.compile(objective, dynamic=True, fullgraph=True)
        self.model_loss_fn = None
        if cfg.train.compile_model_loss:
            def forward_loss(tokens, answer_mask, trace_mask, walk_mask,
                             n_task, n_walk, walk_weight, trace_lambda):
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                    enabled=cfg.train.precision == "bf16"):
                    logits = self.raw(tokens)
                return objective(logits, tokens, answer_mask, trace_mask, walk_mask,
                                 n_task, n_walk, walk_weight, trace_lambda)
            self.model_loss_fn = torch.compile(forward_loss, dynamic=True, fullgraph=True)
        env = probe_environment(probe_kernels=cfg.runtime.probe_kernels and self.device.type == "cuda")
        env["optimizer"] = self.opt_info
        env["parameters"] = self.raw.report()
        env["training_performance"] = {
            "max_tokens_per_microbatch": cfg.train.max_tokens_per_microbatch,
            "max_padding_fraction": cfg.train.max_padding_fraction,
            "compile_loss": self.loss_fn is not combine_losses,
            "logical_query_batch": cfg.train.effective_query_batch_size,
        }
        if self.persist:
            (self.out / "env.json").write_text(json.dumps(env, indent=2, default=str) + "\n")
        self.tracker = Tracker(cfg, self.run_id, self.parent_run_id, env, resume=resume is not None)
        self.schedule.set_lr()

    def _manifest_path(self) -> Path:
        return artifact_path(self.cfg.data.root) / "manifest.json"

    def _load_data(self) -> None:
        cfg = self.cfg
        if cfg.data.knowledge == "context_graph":
            self.store = ContextStore(cfg.data.root)
            self.train_ids = self.store.indices("train")
            if cfg.train.query_hops == "one_hop":
                self.train_ids = self.train_ids[self.store.arrays["distance"][self.train_ids] == 1]
            self.val_ids = self.store.indices("val")
            self._load_scale_members()
            return
        if cfg.data.graph_shape is None or cfg.data.graph_seed is None:
            raise TrainError("parametric training requires data.graph_shape and data.graph_seed")
        world = Path(cfg.data.root) / f"{cfg.data.graph_shape}-seed{cfg.data.graph_seed}"
        self.world = ParametricWorld(world, include_queries=cfg.train.stage != "A")
        if cfg.train.stage == "A":
            self.train_ids = np.arange(self.world.n_walks(), dtype=np.int64)
            self.val_ids = np.zeros(0, dtype=np.int64)
            self._load_scale_members()
            return
        ids = self.world.indices("train", "multi_hop" if cfg.train.fixed_query_pool == "full" else "balanced")
        if cfg.train.one_hop_fraction > 0 or cfg.train.query_hops != "all":
            ids = np.concatenate([ids, self.world.indices("train", "one_hop")])
        if cfg.train.query_hops == "one_hop":
            ids = ids[self.world.queries["distance"][ids] == 1]
        if ids.size == 0:
            raise TrainError(f"balanced train query pool is empty in {world}")
        self.train_ids = ids.astype(np.int64)
        self.val_ids = self.world.indices("val", cfg.evaluation.fixed_query_view)
        self._load_scale_members()

    def _load_scale_members(self) -> None:
        roots = self.cfg.train.scale_roots
        if not roots:
            return
        parametric = self.cfg.data.knowledge == "parametric_graph"
        for root in roots:
            if not parametric:
                store = self.store if root == self.cfg.data.root else ContextStore(root)
                self.scale_members.append(ScaleMember(root, store, None, store.indices("train"), 0))
                continue
            if root == self.cfg.data.root and self.world is not None:
                world = self.world
            else:
                world_dir = Path(root) / f"{self.cfg.data.graph_shape}-seed{self.cfg.data.graph_seed}"
                world = ParametricWorld(world_dir, include_queries=self.cfg.train.stage != "A")
            if self.cfg.train.stage == "A":
                ids = np.arange(world.n_walks(), dtype=np.int64)
            else:
                view = "multi_hop" if self.cfg.train.fixed_query_pool == "full" else "balanced"
                ids = world.indices("train", view).astype(np.int64)
                if self.cfg.train.one_hop_fraction > 0 or self.cfg.train.query_hops != 'all':
                    ids = np.concatenate([ids, world.indices('train', 'one_hop')])
                if self.cfg.train.query_hops == 'one_hop':
                    ids = ids[world.queries['distance'][ids] == 1]
                if ids.size == 0:
                    raise TrainError(f"scale member {root} has no training queries")
            self.scale_members.append(ScaleMember(root, None, world, ids, world.n_walks()))

    def _primary_member(self) -> ScaleMember:
        for member in self.scale_members:
            if member.root == self.cfg.data.root:
                return member
        raise TrainError("data.root is missing from the scale mixture")

    def _activate(self, member: ScaleMember) -> None:
        self._active_member = member.root
        self.store = member.store
        self.world = member.world
        self.prepared_tasks = member.prepared_tasks
        self.prepared_walks = member.prepared_walks
        self.correction_catalog = member.correction_catalog

    def _scale_weights(self):
        ends = self.cfg.train.scale_stage_ends
        width = len(self.scale_members)
        if not ends:
            return self.cfg.train.scale_weights
        stage = int(np.searchsorted(ends, self.completed, side="right"))
        stage = min(stage, len(ends) - 1)
        start = stage * width
        return self.cfg.train.scale_stage_weights[start:start + width]

    def _sync_scale_weights(self) -> None:
        if not getattr(self, "scale_members", None):
            return
        weights = self._scale_weights()
        for sampler in (self.query_sampler, self.walk_sampler):
            if isinstance(sampler, ScaleMixtureSampler):
                sampler.set_weights(self.cfg.train.scale_walk_weights
                                    if sampler is self.walk_sampler and self.cfg.train.scale_walk_weights else weights)

    def _init_samplers(self) -> None:
        seed = self.cfg.train.exposure_seed
        stage = self.cfg.train.stage
        self.query_sampler = None
        self.walk_sampler = None
        if getattr(self, "scale_members", None):
            weights = self._scale_weights()
            if stage != "A":
                self.query_sampler = ScaleMixtureSampler(
                    [len(member.train_ids) for member in self.scale_members],
                    self.cfg.train.effective_query_batch_size, seed + 3, weights)
                if self.world is not None and (self.cfg.train.one_hop_fraction or self.cfg.train.balance_query_labels):
                    from cot_navigation.sft.reachability.sampler import BufferedSampler
                    # WALK-only worlds may lack query strata. Keep their unused
                    # index sampler, but include every future curriculum stage
                    # when deciding whether a balanced query sampler is needed.
                    width = len(self.scale_members)
                    schedule = self.cfg.train.scale_stage_weights or weights
                    for i, m in enumerate(self.scale_members):
                        if not any(weight > 0 for weight in schedule[i::width]):
                            continue
                        self.query_sampler.samplers[i] = BufferedSampler(FixedQuerySampler(
                            m.world.queries['distance'][m.train_ids], m.world.queries['label'][m.train_ids],
                            self.cfg.train.effective_query_batch_size, seed + 103 + i,
                            self.cfg.train.one_hop_fraction, self.cfg.train.balance_query_labels))
            if stage == "A" or (stage == "B" and self.cfg.train.walk_loss_mode != "none"):
                self.walk_sampler = ScaleMixtureSampler(
                    [member.n_walks for member in self.scale_members],
                    self.cfg.train.walk_batch_size if stage != "A" else self.cfg.train.walk_batch_size,
                    seed + 17, weights)
                if self.cfg.train.scale_walk_weights:
                    self.walk_sampler.set_weights(self.cfg.train.scale_walk_weights)
            self.augmentation_rngs = {name: np.random.default_rng(seed + offset) for name, offset in
                                     (("edges", 701), ("search", 709), ("negative", 719), ("trajectory", 727))}
            self.path_rng = (np.random.default_rng(seed + 29)
                             if stage == "B" and self.cfg.protocol.name == "path" else None)
            return
        # Independent streams: adding a trace augmentation cannot change query,
        # walk, positive-path, or edge-presentation exposure in another branch.
        self.augmentation_rngs = {name: np.random.default_rng(seed + offset) for name, offset in
                                 (("edges", 701), ("search", 709), ("negative", 719))}
        if self.cfg.protocol.trajectory_variants:
            self.augmentation_rngs['trajectory'] = np.random.default_rng(seed + 727)
        # Path choices must not change query/walk exposure across protocols.
        self.path_rng = (np.random.default_rng(seed + 29)
                         if stage == "B" and self.cfg.protocol.name == "path" else None)
        if stage == "A":
            self.walk_sampler = IndexSampler(len(self.train_ids), self.cfg.train.walk_batch_size, seed + 17)
        elif stage == "B":
            if self.cfg.train.query_hops != "all":
                self.query_sampler = self._hop_sampler(self.world.queries)
            elif self.cfg.train.one_hop_fraction > 0 or self.cfg.train.balance_query_labels:
                self.query_sampler = FixedQuerySampler(
                    self.world.queries["distance"][self.train_ids], self.world.queries["label"][self.train_ids],
                    self.cfg.train.effective_query_batch_size, seed + 3,
                    self.cfg.train.one_hop_fraction, self.cfg.train.balance_query_labels)
            else:
                self.query_sampler = IndexSampler(len(self.train_ids), self.cfg.train.effective_query_batch_size, seed + 3)
            if self.cfg.train.walk_loss_mode != "none":
                self.walk_sampler = IndexSampler(self.world.n_walks(), self.cfg.train.walk_batch_size, seed + 17)
        else:
            self.query_sampler = (self._hop_sampler(self.store.arrays) if self.cfg.train.query_hops != "all"
                                  else IndexSampler(len(self.train_ids), self.cfg.train.effective_query_batch_size, seed + 3))

    def _hop_sampler(self, arrays):
        stages = (self.cfg.train.max_steps,) if self.cfg.train.query_hops == "one_hop" else self.cfg.train.curriculum_stage_steps
        return HopCurriculumSampler(arrays["distance"][self.train_ids], arrays["label"][self.train_ids],
                                    self.cfg.train.effective_query_batch_size, self.cfg.train.exposure_seed+3, stages)

    def _preload_training_rows(self) -> None:
        """Pay token loading/conversion once, before model/GPU initialization.

        Raw-only datasets remain usable: render once at startup. Formal data
        preparation supplies persisted tokens, so no DFS is needed here.
        Neither path draws training RNGs or prepares held-out supervision.
        Online experiments transform these immutable rows after sampling.
        """
        self.prepared_tasks = self.prepared_walks = None
        if getattr(self, "scale_members", None):
            for member in self.scale_members:
                self._preload_member(member)
            self._activate(self._primary_member())
            return
        source = self.store if self.store is not None else self.world
        if self.cfg.train.stage != "A":
            try:
                if self.cfg.train.flat_prepared_cache and self.cfg.protocol.trajectory_variants:
                    from cot_navigation.data.reachability.flat_cache import load_flat_cache
                    self.prepared_tasks = load_flat_cache(source, self.cfg, self.tok)
                else:
                    self.prepared_tasks = PreparedRows(source, self.cfg.protocol.name, self.tok, filler_length(self.cfg))
            except FileNotFoundError:
                if self.cfg.train.flat_prepared_cache:
                    raise
                pass
            for index in (() if self.cfg.train.flat_prepared_cache else self.train_ids):
                variants = (max(1, self.world.path_count(int(index)))
                            if self.world is not None and self.cfg.protocol.name == "path" else 1)
                for path_index in range(variants):
                    self._render_task(int(index), path_index=path_index)
        if self.world is not None and (self.cfg.train.stage == "A" or self.cfg.train.walk_loss_mode != "none"):
            try:
                self.prepared_walks = PreparedRows(source, "walk", self.tok)
            except FileNotFoundError:
                pass
            for index in range(self.world.n_walks()):
                self._render_walk(index)

    def _preload_member(self, member: ScaleMember) -> None:
        source = member.store if member.store is not None else member.world
        cfg = self.cfg
        if cfg.train.stage != "A":
            try:
                if cfg.protocol.trajectory_variants:
                    from cot_navigation.data.reachability.scale_prepared import ScalePreparedRows
                    if cfg.train.flat_prepared_cache:
                        from cot_navigation.data.reachability.flat_cache import load_flat_cache
                        member.prepared_tasks = load_flat_cache(source, cfg, self.tok)
                    else:
                        member.prepared_tasks = ScalePreparedRows(source, cfg, self.tok)
                else:
                    member.prepared_tasks = PreparedRows(source, cfg.protocol.name, self.tok, filler_length(cfg))
            except FileNotFoundError:
                if cfg.protocol.trajectory_variants:
                    raise
                member.prepared_tasks = None
            self._activate(member)
            for index in (() if cfg.train.flat_prepared_cache else member.train_ids):
                if cfg.protocol.trajectory_variants:
                    variants = member.prepared_tasks.variants(int(index))
                else:
                    variants = (max(1, member.world.path_count(int(index)))
                                if member.world is not None and cfg.protocol.name == "path" else 1)
                for path_index in range(variants):
                    self._render_task(int(index), path_index=path_index)
        if cfg.protocol.enable_mistake and self.load_correction_catalog:
            if cfg.protocol.mistake_source == 'natural_paired':
                from cot_navigation.data.reachability.paired_natural import PairedNaturalPool
                member.correction_catalog = PairedNaturalPool(source, member.prepared_tasks, cfg, self.tok)
            elif cfg.protocol.mistake_source == 'natural':
                from cot_navigation.data.reachability.natural_mistakes import NaturalCorrectionPool
                member.correction_catalog = NaturalCorrectionPool(source, cfg, self.tok)
            else:
                from cot_navigation.data.reachability.mistakes import CorrectionCatalog
                member.correction_catalog = CorrectionCatalog(source, member.prepared_tasks, cfg, self.tok)
            self.correction_catalog = member.correction_catalog
        if member.world is not None and (cfg.train.stage == "A" or cfg.train.walk_loss_mode != "none"):
            try:
                member.prepared_walks = PreparedRows(source, "walk", self.tok)
            except FileNotFoundError:
                member.prepared_walks = None
            self._activate(member)
            for index in range(member.n_walks):
                self._render_walk(index)

    def _load_init(self, path: str) -> None:
        blob = load_checkpoint(path, map_location="cpu")
        self._load_initial_payload(blob, str(path))
        if self.persist:
            note = {"init_from": str(path), "init_sha256": file_sha256(path),
                    "parent_run_id": self.parent_run_id, "parent_step": blob["step"]}
            (self.out / "init_from.json").write_text(json.dumps(note, indent=2) + "\n")

    def _compatible_model(self, blob: dict) -> None:
        for key, default in {"architecture": "standard", "attention_order": "parallel",
                             "graph_attention": "causal", "graph_max_tokens": 1024}.items():
            if blob["arch"].get(key, default) != self.snapshot[key]:
                raise TrainError(f"checkpoint mismatch on {key}")
        keys = ("checkpoint_version", "layers", "heads", "d_model", "d_ff", "ffn", "max_seq_len", "vocab_hash",
                "rope_base", "dropout", "activation", "position_encoding", "tie_embeddings", "knowledge")
        for key in keys:
            if blob["arch"].get(key) != self.snapshot[key]:
                raise TrainError(f"checkpoint mismatch on {key}")

        if blob["arch"].get("stage") != "A" and blob["arch"].get("swa_records", 0) != self.cfg.model.swa_records:
            raise TrainError("checkpoint record-attention window mismatch")

    def _load_initial_payload(self, blob: dict, source: str) -> None:
        self._compatible_model(blob)
        if self.cfg.train.stage != "B" or blob["arch"].get("stage") != "A":
            raise TrainError("stage initialization requires a stage-A checkpoint and a stage-B target")
        for key in ("graph_shape", "graph_seed", "manifest_hash"):
            if blob["arch"].get(key) != self.snapshot[key]:
                raise TrainError(f"stage initialization world/provenance mismatch on {key} ({source})")
        self.raw.load_state_dict(blob["model"])
        self.parent_run_id = blob.get("wandb_run_id")

    def initial_state(self) -> dict:
        """In-memory stage handoff for smoke: no checkpoint is written."""
        return {"model": {k: v.detach().cpu().clone() for k, v in self.raw.state_dict().items()},
                "arch": dict(self.snapshot), "step": self.completed, "wandb_run_id": self.run_id}

    def _load_evaluation(self, path: str) -> None:
        blob = load_checkpoint(path, map_location="cpu")
        self._compatible_model(blob)
        if blob["arch"].get("filler_tokens") != self.snapshot["filler_tokens"]:
            raise TrainError("evaluation filler length does not match checkpoint")
        if blob["arch"]["protocol"] != self.cfg.protocol.name:
            raise TrainError("evaluation protocol does not match checkpoint")
        if self.world is not None and blob["arch"]["manifest_hash"] != self.manifest_hash:
            raise TrainError("evaluation fixed world does not match checkpoint")
        self.raw.load_state_dict(blob["model"])
        self.parent_run_id = blob.get("wandb_run_id")
        self.completed = int(blob["step"])

    def _load_resume(self, path: str) -> None:
        blob = load_checkpoint(path, map_location="cpu")
        notes = _check_resume(dict(blob["arch"]), self.snapshot)
        if blob["step"] > self.cfg.train.max_steps:
            raise TrainError("checkpoint step is already past max_steps")
        self.raw.load_state_dict(blob["model"])
        self.opt.load_state_dict(blob["optimizer"])
        for state in self.opt.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)
        self.schedule.load_state_dict(blob["schedule"])
        if self.query_sampler is not None:
            self.query_sampler.load_state_dict(blob["query_sampler"])
        if self.walk_sampler is not None:
            self.walk_sampler.load_state_dict(blob["walk_sampler"])
        if self.path_rng is not None:
            self.path_rng.bit_generator.state = blob["path_rng"]
        for name, rng in self.augmentation_rngs.items():
            if name in blob.get("augmentation_rngs", {}):
                rng.bit_generator.state = blob["augmentation_rngs"][name]
        if blob.get("loss_balance_ema") is not None:
            self.loss_balance_ema = [v.to(self.device) for v in blob["loss_balance_ema"]]
        restore_rng(blob["rng"])
        self.completed = int(blob["step"])
        self._resuming = True
        self.run_id = blob["wandb_run_id"]
        self.parent_run_id = blob.get("parent_run_id")
        self.best_score = float(blob.get("best_score", -1.0))
        self.queries_seen = int(blob.get("queries_seen", 0))
        self.walks_seen = int(blob.get("walks_seen", 0))
        self.tokens_seen = int(blob.get("tokens_seen", 0))
        if self.persist:
            (self.out / "resume_notes.json").write_text(json.dumps({"allowed_changes": notes, "from": str(path)}, indent=2) + "\n")

    def fit(self, *, stop_at: int | None = None) -> dict:
        cfg = self.cfg
        end = cfg.train.max_steps if stop_at is None else stop_at
        if not self.completed <= end <= cfg.train.max_steps:
            raise TrainError("segment boundary must lie within the remaining training horizon")
        self.raw.train()
        last_metrics = {}
        # A periodic checkpoint is committed before validation. If restart
        # interrupted that validation, finish it before advancing training.
        if getattr(self, "_resuming", False) and self.persist and self.completed > 0:
            intervals = [("teacher_forced", cfg.train.eval_interval),
                         ("free", cfg.train.free_eval_interval or cfg.train.eval_interval)]
            refreshed = False
            for kind, interval in intervals:
                if not interval or self.completed % interval or cfg.train.stage == "A":
                    continue
                if kind == "free" and cfg.train.free_gen_samples <= 0:
                    continue
                path = self.out / "eval" / f"{kind}_{self.completed:08d}.json"
                try:
                    recorded_step = json.loads(path.read_text()).get("step")
                except (OSError, ValueError):
                    recorded_step = None
                if (kind == 'free' and getattr(cfg.train, 'evaluate_previous_stage', False)
                        and self.completed in cfg.train.scale_stage_ends):
                    for member in self.scale_members:
                        panel = self.out / 'eval' / f'panel_{self.completed:08d}_{Path(member.root).name}.json'
                        try:
                            if json.loads(panel.read_text()).get('step') != self.completed:
                                recorded_step = None
                        except (OSError, ValueError):
                            recorded_step = None
                if recorded_step != self.completed:
                    self._evaluate(kind=kind)
                    refreshed = True
            if refreshed:
                self._save()
        while self.completed < end:
            collect = (self.completed + 1) % cfg.train.log_interval == 0 or self.completed + 1 == end
            metrics = self._update(collect_metrics=collect)
            self.completed += 1
            self._touch_rng()
            metrics["step"] = self.completed
            if self.completed % cfg.train.log_interval == 0 or self.completed == end:
                self.tracker.log(self.completed, metrics)
            last_metrics = metrics
            # Commit training state before fallible/long-running validation.
            # Refresh it below after validation to retain the updated best score.
            save_due = bool(cfg.train.save_interval and self.completed % cfg.train.save_interval == 0) or self.completed in getattr(cfg.train, 'save_steps', ())
            if save_due:
                self._save()
            if cfg.train.eval_interval and self.completed % cfg.train.eval_interval == 0:
                self._evaluate(kind="teacher_forced")
            free_interval = cfg.train.free_eval_interval or cfg.train.eval_interval
            if (free_interval and self.completed % free_interval == 0
                    and cfg.train.free_gen_samples > 0 and cfg.train.stage != "A"):
                self._evaluate(kind="free")
            if save_due and ((cfg.train.eval_interval and self.completed % cfg.train.eval_interval == 0)
                             or (free_interval and self.completed % free_interval == 0
                                 and cfg.train.free_gen_samples > 0 and cfg.train.stage != "A")):
                self._save()
        self._save()
        if end == cfg.train.max_steps and self.persist and cfg.train.stage != "A" and cfg.evaluation.final_checkpoints:
            self._evaluate_final_checkpoints()
        self.tracker.finish()
        return last_metrics

    def _touch_rng(self) -> None:
        # Advance the global streams once per optimizer update so resume restores them.
        # The values are intentionally unused. Sampler RNGs are separate.
        random.random()
        np.random.random()
        torch.rand((), device="cpu")

    def _training_task(self, index: int):
        """Render a sampled query; matched sampling shares pool substitutions across arms."""
        path_index = 0
        if self.cfg.protocol.trajectory_variants:
            path_index = int(self.augmentation_rngs['trajectory'].integers(self.prepared_tasks.variants(index)))
            row = self._render_task(index, path_index=path_index)
            if self.cfg.protocol.paired_matched_sampling:
                from cot_navigation.data.reachability.paired_natural import matched_training_row
                row = matched_training_row(self,index,path_index,row)
                self._check_length(row)
            elif self.cfg.protocol.enable_mistake:
                rng = self.augmentation_rngs['mistake']
                # Always draw both values: masks and rates preserve paired
                # query, trajectory, edge and error-field exposure streams.
                inject, field = float(rng.random()), int(rng.integers(2))
                if inject < self.cfg.protocol.mistake_rate:
                    if self.cfg.protocol.mistake_source == 'natural_paired':
                        row = self.correction_catalog.apply(row, index, path_index)
                    elif self.cfg.protocol.mistake_source == 'natural':
                        # Direct observed episodes, preserving active scale and
                        # label. No transfer of invented edit rules to a new graph.
                        row = self.correction_catalog.sample(row.label, rng,
                                  self.cfg.protocol.natural_complex_share)
                    else:
                        from cot_navigation.data.reachability.mistakes import apply_plan
                        row = apply_plan(row, self.correction_catalog.plan(index, path_index, field),
                                         self.tok, self.cfg)
                    self._check_length(row)
            if self.cfg.train.shuffle_context_edges and self.store is not None:
                edges = np.asarray(row.tokens[:row.prompt_len - 4]).reshape(-1, 3)
                prompt = edges[self.augmentation_rngs['edges'].permutation(len(edges))].ravel().tolist() + row.tokens[row.prompt_len - 4:row.prompt_len]
                row = replace(row, tokens=prompt + row.tokens[row.prompt_len:])
            return row
        if self.path_rng is not None:
            if int(self.world.queries["split"][index]) != 0:
                raise TrainError("held-out queries cannot be sampled for training")
            count = self.world.path_count(index)
            if count:
                path_index = int(self.path_rng.integers(count))
        row = self._render_task(index, path_index=path_index)
        cfg = self.cfg
        edges = self.augmentation_rngs["edges"] if cfg.train.shuffle_context_edges and self.store is not None else None
        search = self.augmentation_rngs["search"] if cfg.protocol.random_search_order else None
        negative = self.augmentation_rngs["negative"] if cfg.protocol.negative_random_path and row.label == 0 else None
        if edges is not None or search is not None or negative is not None:
            adj, nodes, src, dst = self._graph_fields(index)
            row = transform(row, cfg.protocol.name, self.tok, adj, nodes, src, dst,
                            edge_rng=edges, search_rng=search, negative_rng=negative)
        return self._fit_context(row)

    def _fit_context(self, rendered):
        rendered = truncate_example(rendered, self.tok, self.cfg.model.max_seq_len, self.cfg.protocol.cot_margin)
        from cot_navigation.data.reachability.scale_prepared import apply_budget_policy
        rendered = apply_budget_policy(rendered, self.tok, self.cfg.protocol.truncation_policy)
        self._check_length(rendered)
        return rendered

    def _graph_fields(self, index):
        if self.store is not None:
            arrays = self.store.arrays
            return (self.store.adj(index), self.store.node_vocab_ids(index, self.tok),
                    int(arrays["s_topo"][index]), int(arrays["t_topo"][index]))
        # Each fixed world keeps its own adjacency. Mixing scales must not reuse another graph.
        graphs = self.__dict__.setdefault("_fixed_graphs", {})
        key = id(self.world)
        if key not in graphs:
            graphs[key] = self.world.adj(), self.world.node_vocab_ids(self.tok)
        adj, nodes = graphs[key]
        return adj, nodes, int(self.world.queries["s_topo"][index]), int(self.world.queries["t_topo"][index])

    def _world_prefix(self, rendered):
        if not self.cfg.train.world_roots or self.world is None:
            return rendered
        roots = [artifact_path(p).resolve() for p in self.cfg.train.world_roots]
        try:
            index = roots.index(self.world.root.resolve())
        except ValueError:
            raise TrainError(f'unknown fixed-world identity {self.world.root}') from None
        token = self.tok.id(f'<WORLD_{index}>')
        return replace(rendered, tokens=[token] + rendered.tokens, prompt_len=rendered.prompt_len + 1,
                       answer_index=rendered.answer_index + 1 if rendered.answer_index >= 0 else -1,
                       trace_indices=[i + 1 for i in rendered.trace_indices],
                       walk_indices=[i + 1 for i in rendered.walk_indices])

    def _render_task(self, index: int, *, path_index: int = 0):
        # Validation uses path zero and never draws from the training RNG.
        key = ("task", getattr(self, "_active_member", "primary"), int(index), self.cfg.protocol.name, filler_length(self.cfg), path_index)
        cached = self.render_cache.get(key)
        if cached is not None:
            return cached
        if getattr(self, "prepared_tasks", None) is not None:
            rendered = self.prepared_tasks.row(int(index), path_index)
        elif self.store is not None:
            rendered = self.store.render(int(index), self.cfg.protocol.name, self.tok, filler_tokens=filler_length(self.cfg))
        else:
            rendered = self.world.render_query(int(index), self.cfg.protocol.name, self.tok,
                                               filler_tokens=filler_length(self.cfg), path_index=path_index)
        if self.cfg.protocol.negative_random_path and rendered.label == 0 and not self.cfg.protocol.trajectory_variants:
            adj, nodes, src, dst = self._graph_fields(index)
            rendered = transform(rendered, "path", self.tok, adj, nodes, src, dst,
                                 negative_rng=np.random.default_rng(self.cfg.evaluation.seed + index))
        rendered = self._fit_context(self._world_prefix(rendered))
        self.render_cache[key] = rendered
        if self.cfg.train.render_cache_limit and len(self.render_cache) > self.cfg.train.render_cache_limit:
            self.render_cache.pop(next(iter(self.render_cache)))
        return rendered

    def _check_length(self, rendered) -> None:
        multiple = self.cfg.train.bucket_multiple
        padded = ((len(rendered.tokens) + multiple - 1) // multiple) * multiple
        if padded > self.cfg.model.max_seq_len:
            raise TrainError(f"complete example needs {padded} padded tokens, exceeding context "
                             f"{self.cfg.model.max_seq_len}; no samples were truncated")

    def _render_walk(self, index: int):
        key = ("walk", getattr(self, "_active_member", "primary"), int(index))
        cached = self.render_cache.get(key)
        if cached is not None:
            return cached
        rendered = (self.prepared_walks.row(int(index)) if getattr(self, "prepared_walks", None) is not None
                    else self.world.render_walk(int(index), self.tok))
        rendered = self._world_prefix(rendered)
        self._check_length(rendered)
        self.render_cache[key] = rendered
        return rendered

    def _update(self, collect_metrics: bool = True) -> dict:
        cfg = self.cfg
        data_t0 = time.perf_counter()
        task_rows = []
        walk_rows = []
        n_task = 0
        n_walk = 0
        self._sync_scale_weights()
        global_ids = None
        if self.query_sampler is not None:
            if self.scale_members:
                task_rows = []
                for member, local in self.query_sampler.next():
                    chosen = self.scale_members[member]
                    self._activate(chosen)
                    task_rows.append(self._training_task(int(chosen.train_ids[local])))
            else:
                local = self.query_sampler.next()
                global_ids = [int(self.train_ids[i]) for i in local]
                task_rows = [self._training_task(i) for i in global_ids]
            n_task = len(task_rows)
        if self.walk_sampler is not None:
            if self.scale_members:
                walk_rows = []
                for member, local in self.walk_sampler.next():
                    self._activate(self.scale_members[member])
                    walk_rows.append(self._render_walk(int(local)))
            else:
                local = self.walk_sampler.next()
                if cfg.train.stage == "A":
                    global_walks = [int(self.train_ids[i]) for i in local]
                else:
                    global_walks = local
                walk_rows = [self._render_walk(i) for i in global_walks]
            n_walk = len(walk_rows)
        task_chunks = _chunk(task_rows, cfg.train.microbatch_size, cfg.train.max_tokens_per_microbatch,
                             cfg.train.bucket_multiple, cfg.train.max_padding_fraction)
        walk_chunks = _chunk(walk_rows, cfg.train.microbatch_size, cfg.train.max_tokens_per_microbatch,
                             cfg.train.bucket_multiple, cfg.train.max_padding_fraction)
        data_s = time.perf_counter() - data_t0
        self.opt.zero_grad(set_to_none=True)
        lr = self.schedule.set_lr()
        if collect_metrics and self.device.type == "cuda":
            torch.cuda.synchronize()
        step_t0 = time.perf_counter()
        parts_list = []
        balancing = cfg.train.stage == "B" and cfg.train.walk_loss_mode == "balanced"
        walk_weight = cfg.train.walk_loss_weight if cfg.train.stage == "B" else 1.0
        if balancing and self.loss_balance_ema is not None:
            # Previous-update EMA: one detached coefficient for the whole logical
            # batch. No second forward and no per-microbatch reweighting.
            walk_weight = (self.loss_balance_ema[0] / self.loss_balance_ema[1].clamp_min(1e-12)).clamp(max=100).detach()
        task_value = torch.zeros((), device=self.device)
        walk_value = torch.zeros((), device=self.device)
        real_tokens = 0
        pad_tokens = 0
        for rows in task_chunks + walk_chunks:
            arrays = collate_examples(rows, self.tok.pad, cfg.train.bucket_multiple)
            real = int(arrays["lengths"].sum())
            real_tokens += real
            pad_tokens += int(arrays["tokens"].size - real)
            # Lengths/labels/answer indices are CPU metadata, not model inputs.
            batch = {k: torch.from_numpy(arrays[k])
                     for k in ("tokens", "answer_mask", "trace_mask", "walk_mask")}
            if self.device.type == "cuda" and cfg.train.pin_memory:
                batch = {k: v.pin_memory() for k, v in batch.items()}
            batch = {k: v.to(self.device, non_blocking=self.device.type == "cuda") for k, v in batch.items()}
            if self.model_loss_fn is not None:
                parts = self.model_loss_fn(
                    batch["tokens"], batch["answer_mask"], batch["trace_mask"], batch["walk_mask"],
                    n_task, n_walk, walk_weight, cfg.train.trace_loss_lambda)
            else:
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=cfg.train.precision == "bf16"):
                    logits = self.model(batch["tokens"])
                parts = self.loss_fn(
                    logits,
                    batch["tokens"],
                    batch["answer_mask"],
                    batch["trace_mask"],
                    batch["walk_mask"],
                    n_task=n_task,
                    n_walk=n_walk,
                    walk_weight=walk_weight,
                    trace_lambda=cfg.train.trace_loss_lambda,
                )
            parts["total_loss"].backward()
            if balancing:
                task_value += (2.0 / (1.0 + cfg.train.trace_loss_lambda)) * (parts["answer"].detach().sum() + cfg.train.trace_loss_lambda * parts["trace"].detach().sum()) / max(n_task, 1)
                walk_value += parts["walk"].detach().sum() / max(n_walk, 1)
            if collect_metrics:
                saved = {k: parts[k].detach() for k in ("answer", "trace", "walk", "has_answer", "has_trace", "has_walk")}
                saved["backward_total"] = parts["total_loss"].detach()
                if cfg.train.trace_weight_policy == "actual_length":
                    for key in ("weighted_answer", "weighted_trace", "trace_weights", "trace_lengths"):
                        saved[key] = parts[key].detach()
                parts_list.append(saved)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.raw.parameters(), cfg.train.grad_clip, error_if_nonfinite=True)
        self.opt.step()
        self.schedule.step()
        if balancing:
            if self.loss_balance_ema is None:
                self.loss_balance_ema = [task_value, walk_value]
            else:
                decay = cfg.train.walk_balance_decay
                for average, value in zip(self.loss_balance_ema, (task_value, walk_value)):
                    average.mul_(decay).add_(value, alpha=1-decay)
        if collect_metrics and self.device.type == "cuda":
            torch.cuda.synchronize()
        step_s = time.perf_counter() - step_t0
        self.queries_seen += n_task
        self.walks_seen += n_walk
        self.tokens_seen += real_tokens
        if not collect_metrics:
            return {"lr": lr}
        metrics = _reduce_logged(parts_list, n_task, n_walk)
        if n_task:
            metrics["task_loss"] = (2.0 / (1.0 + cfg.train.trace_loss_lambda)) * (metrics["answer_loss"] + cfg.train.trace_loss_lambda * metrics["trace_loss"]) if "trace_loss" in metrics else metrics["answer_loss"]
            metrics["trace_loss_lambda"] = cfg.train.trace_loss_lambda
            metrics["weighted_answer_loss"] = metrics["answer_loss"] * (2.0 / (1.0 + cfg.train.trace_loss_lambda)) if "trace_loss" in metrics else metrics["answer_loss"]
            metrics["weighted_trace_loss"] = metrics.get("trace_loss", 0.0) * (2.0 * cfg.train.trace_loss_lambda / (1.0 + cfg.train.trace_loss_lambda))
            if self.scale_members:
                distances = np.asarray([row.meta.get("distance", -1) for row in task_rows])
                metrics["scale_stage"] = int(np.searchsorted(self.cfg.train.scale_stage_ends, self.completed, side="right")) + 1 if self.cfg.train.scale_stage_ends else 1
            else:
                distances = (self.store.arrays if self.store is not None else self.world.queries)["distance"][global_ids]
            for hop in np.unique(distances):
                metrics[f"train_hops/{int(hop)}_fraction"] = float(np.mean(distances == hop))
            if isinstance(self.query_sampler, HopCurriculumSampler):
                # .step already points at the next batch; report the stage used.
                metrics["curriculum_stage"] = int(np.searchsorted(self.query_sampler.ends, self.query_sampler.step-1, side="right"))+1
        if cfg.train.trace_weight_policy == "actual_length" and parts_list:
            values = torch.stack([torch.stack([
                p["weighted_answer"].sum(), p["weighted_trace"].sum(),
                torch.where(p["has_answer"], p["trace_weights"], 0.).sum(),
                torch.where(p["has_answer"], p["trace_lengths"], 0.).sum()
            ]) for p in parts_list]).sum(0).cpu().tolist()
            a, t, w, length = [v / max(n_task, 1) for v in values]
            metrics.update(weighted_answer_loss=a, weighted_trace_loss=t, task_loss=a+t,
                           **{"trace_weight/mean": w, "trace_length/mean": length})
            metrics.pop("trace_loss_lambda", None)
        if n_walk and n_task:
            metrics["walk_weight"] = float(walk_weight)
            metrics["weighted_walk_loss"] = float(walk_weight) * metrics["walk_loss"]
            metrics["walk_loss_share"] = metrics["weighted_walk_loss"] / max(metrics["task_loss"]+metrics["weighted_walk_loss"], 1e-12)
        total = metrics.get("total_loss")
        if total is None or not math.isfinite(total):
            raise TrainError(f"non-finite loss at step {self.completed + 1}: {metrics}")
        metrics.update(
            {
                "lr": lr,
                "grad_norm": float(grad_norm),
                "step_time": step_s,
                "data_time": data_s,
                "tokens_per_s": real_tokens / max(step_s, 1e-9),
                "padding_fraction": pad_tokens / max(real_tokens + pad_tokens, 1),
                "effective_tokens": real_tokens,
                "microbatches": len(task_chunks) + len(walk_chunks),
            }
        )
        if cfg.protocol.enable_mistake and n_task:
            metrics['mistake_batch_fraction'] = sum(bool(row.meta.get('mistake')) for row in task_rows)/n_task
            if cfg.protocol.paired_matched_sampling:
                metrics['matched_pool_batch_fraction'] = sum(bool(row.meta.get('matched_pool')) for row in task_rows)/n_task
        if n_task:
            metrics["queries_seen"] = self.queries_seen
            metrics["prefix_only_queries"] = sum(not row.meta.get('answer_supervised',True) for row in task_rows)
            metrics["answer_supervised_queries"] = sum(row.meta.get('answer_supervised',True) for row in task_rows)
            metrics["input_tokens"] = sum(row.prompt_len for row in task_rows)
            metrics["trace_supervised_tokens"] = sum(len(row.trace_indices) for row in task_rows)
            metrics["answer_supervised_tokens"] = metrics["answer_supervised_queries"]
            if cfg.train.scale_stage_ends:
                metrics["main_stage_iter"] = max(0,self.completed+1-cfg.train.scale_stage_ends[-2]) if len(cfg.train.scale_stage_ends)>1 else self.completed+1
        if n_walk:
            metrics["walks_seen"] = self.walks_seen
        metrics["tokens_seen"] = self.tokens_seen
        if self.device.type == "cuda":
            metrics["gpu_mem_mb"] = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
            metrics["gpu_reserved_mb"] = torch.cuda.max_memory_reserved(self.device) / (1024 * 1024)
        # Include rendering, collation, H2D, and scalar logging reductions.
        # step_time alone historically omitted rendering and logging overhead.
        metrics["update_time"] = time.perf_counter() - data_t0
        metrics["end_to_end_tokens_per_s"] = real_tokens / max(metrics["update_time"], 1e-9)
        return metrics

    def _evaluate(self, kind: str) -> None:
        if self.val_ids.size == 0 or self.cfg.train.stage == "A":
            return
        evaluation_t0 = time.perf_counter()
        if self.scale_members:
            weights = self._scale_weights()
            if self.cfg.train.evaluate_previous_stage and self.cfg.train.scale_stage_ends:
                stage = int(np.searchsorted(self.cfg.train.scale_stage_ends,
                                            max(0, self.completed - 1), side="right"))
                width = len(self.scale_members)
                weights = self.cfg.train.scale_stage_weights[stage*width:(stage+1)*width]
            self._activate(self.scale_members[int(np.argmax(weights))])
        self.raw.eval()
        self.model.eval()
        limit = self.cfg.train.eval_samples if kind == "teacher_forced" else self.cfg.train.free_gen_samples
        chosen = self._selected_ids("val", limit)
        rows = (self._render_task(i) for i in chosen)
        if kind == "teacher_forced":
            packed = self._teacher_forced(rows)
        else:
            packed = self._free(rows)
        record = {"kind": kind, "step": self.completed, **packed}
        if self.persist:
            eval_dir = self.out / "eval"
            eval_dir.mkdir(exist_ok=True)
            (eval_dir / f"{kind}_{self.completed:08d}.json").write_text(json.dumps(record, indent=2) + "\n")
        flat = {f"{kind}/{key}": value for key, value in _flatten_numbers(packed).items()}
        flat[f"{kind}/wall_time"] = time.perf_counter() - evaluation_t0
        self.tracker.log(self.completed, flat)
        if kind == 'free' and self.cfg.evaluation.mistake_samples:
            self._evaluate_mistakes('val')
        # Gold traces can disclose the answer. Only free-rollout final answers
        # select the main best checkpoint; teacher forcing is diagnostic.
        score = packed["overall"].get(self.cfg.evaluation.selection_metric)
        if (kind == "free" and score is not None and self.completed >= self.cfg.evaluation.selection_min_step
                and score > self.best_score):
            self.best_score = float(score)
            if self.persist:
                save_best(self.out / "checkpoints", self._payload())
        if (kind == "free" and self.cfg.train.evaluate_previous_stage
                and self.completed in self.cfg.train.scale_stage_ends):
            # A fixed panel at each boundary makes curriculum checkpoints comparable.
            active = self._active_member
            try:
                for member in self.scale_members:
                    self._activate(member)
                    name = f"panel_{self.completed:08d}_{Path(member.root).name}"
                    rows = (self._render_task(i) for i in self._selected_ids("val", self.cfg.train.free_gen_samples))
                    report = self._free(rows, record_name=name)
                    report.update(step=self.completed, data_root=member.root, split="val")
                    if self.persist:
                        (self.out / "eval" / f"{name}.json").write_text(json.dumps(report, indent=2))
            finally:
                self._activate(next(m for m in self.scale_members if m.root == active))
        self.raw.train()
        self.model.train()

    def _selected_ids(self, split: str, limit: int, query_view: str | None = None) -> list[int]:
        if self.store is not None:
            ids = self.store.indices(split)
            arrays = self.store.arrays
            if self.cfg.train.query_hops == "one_hop":
                ids = ids[arrays["distance"][ids] == 1]
            shapes = arrays["shape_id"]
        else:
            ids = self.world.indices(split, query_view or self.cfg.evaluation.fixed_query_view)
            arrays = self.world.queries
            shapes = np.zeros(len(arrays["label"]), dtype=np.int8)
        return stratified_ids(ids, shapes, arrays["distance"], arrays["label"], limit, self.cfg.evaluation.seed)

    def evaluate_split(self, split: str, *, query_view: str | None = None,
                       checkpoint_tag: str | None = None, checkpoint_step: int | None = None) -> dict:
        """Free-generation eval. Does not draw the training samplers."""
        if self.cfg.train.stage == "A":
            raise TrainError("stage A has no query evaluation")
        ids = self._selected_ids(split, self.cfg.evaluation.test_samples, query_view)
        rows = (self._render_task(index) for index in ids)
        report = (self._free(rows, record_name=f"{split}_{checkpoint_tag}") if checkpoint_tag
                  else self._free(rows))
        report["unique_queries"] = len(ids)
        report["evaluation_batch_size"] = self._free_batch_size()
        report["teacher_forced_batch_size"] = self.cfg.evaluation.batch_size
        report["query_view"] = query_view or self.cfg.evaluation.fixed_query_view
        report["checkpoint_step"] = self.completed if checkpoint_step is None else checkpoint_step
        report["training_step"] = self.completed
        if checkpoint_tag:
            report["checkpoint_tag"] = checkpoint_tag
        if self.persist:
            suffix = f"_{checkpoint_tag}" if checkpoint_tag else ""
            path = self.out / "eval" / f"free_{split}{suffix}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
        prefix = f"{split}/{checkpoint_tag}" if checkpoint_tag else split
        self.tracker.log(self.completed, {f"{prefix}/{k}": v for k, v in _flatten_numbers(report).items()})
        if checkpoint_tag in {'best', 'last'} and self.cfg.evaluation.mistake_samples:
            self._evaluate_mistakes(split, checkpoint_tag=checkpoint_tag)
        return report

    def _evaluate_mistakes(self, split, *, checkpoint_tag=None):
        """Error-prefix diagnostics never enter clean checkpoint selection."""
        if self.cfg.protocol.mistake_source == 'natural':
            from cot_navigation.evaluation.reachability.mistakes import evaluate_cases
            cases = self.correction_catalog.cases(split, self.cfg.evaluation.mistake_samples,
                                                  self.cfg.evaluation.seed)
            report = evaluate_cases(self.raw, cases, self.cfg, self.tok)
        else:
            from cot_navigation.evaluation.reachability.mistakes import evaluate_mistakes
            ids = self._selected_ids(split, self.cfg.evaluation.mistake_samples)
            rows = [self._render_task(i) for i in ids]
            report = evaluate_mistakes(self.raw, rows, self.cfg, self.tok)
        prefix = 'correction' if split == 'val' else f'correction/{checkpoint_tag}'
        self.tracker.log(self.completed, {f'{prefix}/{k}': v for k, v in _flatten_numbers(report).items()})
        if self.persist:
            suffix = 'latest' if split == 'val' else f'{split}_{checkpoint_tag}'
            path = self.out/'eval'/f'correction_{suffix}.json'
            path.write_text(json.dumps({'step': self.completed, **report}, indent=2)+'\n')

    def _evaluate_extra(self, tag: str, step: int, spec: str) -> None:
        name, path = spec.split("=", 1)
        saved = (self.store, self.world, self.prepared_tasks, self.prepared_walks,
                 self._active_member, self.render_cache)
        self.render_cache = {}
        self.prepared_tasks = None
        self.prepared_walks = None
        try:
            if self.cfg.data.knowledge == "context_graph":
                self.store = ContextStore(path)
                self.world = None
            else:
                self.store = None
                self.world = ParametricWorld(path, include_queries=True)
            self._active_member = f"extra:{name}"
            if self.cfg.protocol.trajectory_variants:
                from cot_navigation.data.reachability.scale_prepared import ScalePreparedRows
                source = self.store if self.store is not None else self.world
                try:
                    if self.cfg.train.flat_prepared_cache:
                        from cot_navigation.data.reachability.flat_cache import load_flat_cache
                        self.prepared_tasks = load_flat_cache(source, self.cfg, self.tok)
                    else:
                        self.prepared_tasks = ScalePreparedRows(source, self.cfg, self.tok)
                except FileNotFoundError:
                    # Free context evaluation only consumes the graph/query
                    # prompt, which is independent of the reference variant.
                    if self.store is None or self.cfg.evaluation.trace_diagnostics:
                        raise
            self.evaluate_split("test", checkpoint_tag=f"{tag}-{name}", checkpoint_step=step)
        finally:
            (self.store, self.world, self.prepared_tasks, self.prepared_walks,
             self._active_member, self.render_cache) = saved

    def _reuse_final_reports(self, source: str, target: str, step: int) -> bool:
        """Alias completed reports; both tags use the same weights/data/settings."""
        suffixes = [''] + ['-' + spec.split('=', 1)[0]
                           for spec in self.cfg.evaluation.extra_sets]
        eval_dir = self.out / 'eval'
        if not self.persist or not all((eval_dir / f'free_test_{source}{x}.json').exists()
                                       for x in suffixes):
            return False
        for suffix in suffixes:
            a, b = source + suffix, target + suffix
            report = json.loads((eval_dir / f'free_test_{a}.json').read_text())
            report.update(checkpoint_tag=b, checkpoint_step=step,
                          training_step=self.completed, reused_from_checkpoint_tag=a)
            for key in ('generation_wall_time', 'diagnostics_wall_time'):
                if key in report:
                    report['reused_' + key] = report[key]
                    report[key] = 0.0
            (eval_dir / f'free_test_{b}.json').write_text(json.dumps(report, indent=2) + '\n')
            for directory, pattern in [('eval', 'predictions_test_{}.jsonl'),
                                       ('traces', 'free_test_{}.txt')]:
                original = self.out / directory / pattern.format(a)
                if original.exists():
                    shutil.copyfile(original, self.out / directory / pattern.format(b))
            self.tracker.log(self.completed, {f'test/{b}/{k}': v
                                             for k, v in _flatten_numbers(report).items()})
        original = eval_dir / f'correction_test_{source}.json'
        if original.exists():
            report = json.loads(original.read_text())
            report.update(reused_from_checkpoint_tag=source, step=self.completed)
            (eval_dir / f'correction_test_{target}.json').write_text(json.dumps(report, indent=2) + '\n')
            self.tracker.log(self.completed, {f'correction/{target}/{k}': v
                                             for k, v in _flatten_numbers(report).items()})
        return True

    def _evaluate_final_checkpoints(self):
        """Select on val, test once, and retain last weights and optimizer state.

        Reports are tagged so best/last scores never overwrite each other.
        Test metrics cannot select a checkpoint or affect training samplers.
        """
        tags = tuple(dict.fromkeys(self.cfg.evaluation.final_checkpoints))
        if self.scale_members:
            self._activate(self._primary_member())
        evaluated = {}
        try:
            for tag in tags:
                path = self.out / "checkpoints" / ("latest.pt" if tag == "last" else "best.pt")
                if not path.exists():
                    raise TrainError(f"missing {tag} checkpoint for final evaluation; enable free validation/save")
                blob = load_checkpoint(path, map_location="cpu")
                step = int(blob["step"])
                digest = hashlib.sha256()
                for name, value in sorted(blob["model"].items()):
                    tensor = value.detach().cpu().contiguous()
                    digest.update(str((name, tensor.dtype, tuple(tensor.shape))).encode())
                    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
                fingerprint = digest.hexdigest()
                source = evaluated.get(fingerprint)
                if source is not None and self._reuse_final_reports(source, tag, step):
                    continue
                self.raw.load_state_dict(blob["model"])
                self.evaluate_split("test", checkpoint_tag=tag, checkpoint_step=step)
                for spec in self.cfg.evaluation.extra_sets:
                    self._evaluate_extra(tag, step, spec)
                evaluated[fingerprint] = tag
        finally:
            latest = load_checkpoint(self.out / "checkpoints/latest.pt", map_location="cpu")
            self.raw.load_state_dict(latest["model"])

    def _inference_model(self):
        if self.cfg.evaluation.compile_generation and self.device.type == "cuda":
            if not hasattr(self, "_generation_model"):
                from cot_navigation.models.compiled_inference import CompiledInference
                self._generation_model = CompiledInference(self.raw)
            return self._generation_model
        return self.raw

    def _teacher_forced(self, rows) -> dict:
        accumulator = MetricAccumulator()
        nll_sums = {'trace':0.,'answer':0.}
        nll_counts = {'trace':0,'answer':0}
        prefix_only = 0
        # Keep no-grad inference specializations out of training's code cache.
        inference = (self._inference_model() if self.cfg.evaluation.compile_generation
                     and self.device.type == "cuda" else self.model)
        iterator = iter(rows)
        while chunk := list(islice(iterator, self.cfg.evaluation.batch_size)):
            arrays = collate_examples(chunk, self.tok.pad, self.cfg.train.bucket_multiple)
            batch = {k: torch.from_numpy(v).to(self.device) for k, v in arrays.items()}
            with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                               enabled=self.cfg.train.precision == "bf16"):
                logits = inference(batch["tokens"])
            from cot_navigation.sft.loss import token_nll
            nll = token_nll(logits,batch['tokens'])
            for name in ('trace','answer'):
                mask=batch[name+'_mask'][:,1:]
                nll_sums[name]+=float((nll*mask).sum().item())
                nll_counts[name]+=int(mask.sum().item())
            index = batch["answer_index"]
            picked = logits[torch.arange(logits.shape[0], device=self.device), index - 1].argmax(dim=-1).tolist()
            for token, row in zip(picked, chunk):
                supervised=row.meta.get('answer_supervised',True)
                prefix_only+=int(not supervised)
                accumulator.update({"correct": supervised and token == self.tok.label_id(row.label),
                                    "format_fail": not supervised or token not in (self.tok.yes, self.tok.no),
                                    "label": row.label, "shape": row.meta.get("shape"),
                                    "distance": row.meta.get("distance"), "filler_tokens": row.filler_tokens})
        return {**accumulator.result(), "source": "teacher_forced",
                "prefix_only_rows_answer_not_evaluated":prefix_only,
                "token_nll":{name:dict(sum=nll_sums[name],tokens=nll_counts[name],mean=nll_sums[name]/nll_counts[name] if nll_counts[name] else None) for name in nll_sums}}

    def _free_batch_size(self) -> int:
        cfg = self.cfg
        size = cfg.evaluation.free_batch_size or cfg.evaluation.batch_size
        if cfg.evaluation.free_max_cache_mb and cfg.protocol.name not in {"direct", "filler"}:
            element_bytes = 2 if cfg.train.precision == "bf16" and self.device.type == "cuda" else 4
            per_row = 2 * cfg.model.layers * cfg.model.d_model * cfg.model.max_seq_len * element_bytes
            size = min(size, max(1, int(cfg.evaluation.free_max_cache_mb * 1024**2 // per_row)))
        return size

    def _free(self, rows, *, record_name: str | None = None) -> dict:
        accumulator = MetricAccumulator()
        semantic = {"n": 0, "n_positive": 0, "valid": 0, "positive_valid": 0, "joint": 0}
        semantic_errors = {}
        marker_queries = marker_events = marker_correct = query_count = 0
        generation_seconds = diagnostic_seconds = 0.
        generation_batches = 0
        preview = []
        predictions = None
        if self.persist and (record_name or self.cfg.evaluation.save_trace_tokens):
            record_name = record_name or f"val_{self.completed:08d}"
            (self.out / "eval").mkdir(exist_ok=True)
            predictions = self.out / "eval" / f"predictions_{record_name}.jsonl"
            predictions.write_text("")
        generation_model = self._inference_model()
        size = self._free_batch_size()
        for chunk in _generation_chunks(rows, size, self.cfg.evaluation.free_max_prefill_tokens,
                                        filler_length(self.cfg) if self.cfg.protocol.name == "filler" else 0):
            prompts = [row.tokens[:row.prompt_len] for row in chunk]
            generation_t0 = time.perf_counter()
            with torch.no_grad():
                generated = generate(generation_model, prompts, self.cfg.protocol.name, self.tok, self.cfg.train.precision,
                                     filler_tokens=filler_length(self.cfg),
                                     max_new_tokens=self.cfg.evaluation.max_new_tokens,
                                     cot_margin=self.cfg.protocol.cot_margin)
            generation_seconds += time.perf_counter() - generation_t0
            generation_batches += 1
            diagnostic_t0 = time.perf_counter()
            for row, gen in zip(chunk, generated):
                if self.cfg.protocol.enable_mistake:
                    events = gen['trace_tokens'].count(self.tok.id('<MISTAKE>'))
                    query_count += 1
                    marker_queries += int(events > 0)
                    marker_events += events
                    marker_correct += int(events > 0 and gen['pred'] == row.label)
                item = {"correct": gen["pred"] == row.label and not gen["format_fail"],
                        "format_fail": gen["format_fail"], "label": row.label, "shape": row.meta.get("shape"),
                        "distance": row.meta.get("distance"), "filler_tokens": row.filler_tokens, "generation_limit_reached": gen["generation_limit_reached"]}
                item.update(cot_interrupted=gen.get('cot_interrupted', False),
                            forced_stop=gen.get('forced_stop', False),
                            answer_constrained=gen.get('answer_constrained',False))
                if self.cfg.evaluation.trace_diagnostics and self.cfg.protocol.name in {"dfs_state", "bfs_state"}:
                    reference = row.tokens[row.prompt_len:row.answer_index]
                    item["correct_prefix_tokens"] = prefix_length(gen["trace_tokens"], reference)
                    item["search_complete"] = (not gen["generation_limit_reached"]) and gen["trace_tokens"] == reference
                    parsed = parse_completed_steps(gen["trace_tokens"], self.tok, fifo=self.cfg.protocol.name == "bfs_state")
                    # Search state is diagnostic-only. Offline caches persist
                    # tokens, not Python DFS objects for every training row.
                    meta = row.meta
                    if "reference_steps" not in meta:
                        index = int(meta["index"])
                        full = (self.store.render(index, self.cfg.protocol.name, self.tok) if self.store is not None
                                else self.world.render_query(index, self.cfg.protocol.name, self.tok))
                        meta = full.meta
                    comparison = compare_completed(meta["reference_steps"], parsed, meta["node_token"])
                    malformed = max(0, gen["trace_tokens"].count(self.tok.id(";")) - len(parsed))
                    item.update(completed_records=len(parsed) + malformed,
                                malformed_completed_records=malformed,
                                completed_records_match=comparison["matched_records"],
                                field_correct=comparison["field_correct"])
                if self.cfg.train.semantic_evaluation:
                    from cot_navigation.protocols.trace_audit import validate_trace
                    prompt = row.tokens[:row.prompt_len]
                    q = prompt.index(self.tok.id("<QUERY>"))
                    adj = {self.tok.node_id(i): [] for i in range(self.tok.n_node_tokens)}
                    for at in range(0, q, 3):
                        adj[prompt[at+1]].append(prompt[at+2])
                    if self.cfg.protocol.enable_mistake:
                        from cot_navigation.protocols.correction_replay import replay
                        check = replay(gen["trace_tokens"], gen["pred"], adj, prompt[q+1], prompt[q+2],
                                       self.tok, label=row.label, prompt_len=len(prompt),
                                       interrupted=gen.get("cot_interrupted", False),
                                       fifo=self.cfg.protocol.name == "bfs_state")
                        valid = check["trace_valid"]
                        error = check["first"]["kind"] if check["first"] else "incomplete"
                    else:
                        from cot_navigation.protocols.clean_audit import audit_clean_trace
                        check = audit_clean_trace(gen["trace_tokens"], row.label, self.cfg.protocol.name,
                                               adj, prompt[q+1], prompt[q+2], self.tok,
                                               gen.get('generation_limit_reached',False) or gen.get('cot_interrupted',False))
                        valid = check['valid']
                        error = check['first']['kind'] if check['first'] else None
                        item.update(semantic_valid=valid,first_error=check['first'],
                                    budget_terminated=check['budget_terminated'])
                    semantic["n"] += 1
                    semantic["n_positive"] += row.label == 1
                    semantic["valid"] += int(valid)
                    semantic["positive_valid"] += int(valid and row.label == 1)
                    semantic["joint"] += int(valid and item["correct"])
                    if not valid:
                        semantic_errors[error] = semantic_errors.get(error, 0) + 1
                accumulator.update(item)
                if predictions is not None:
                    # Full-test rows permit paired comparisons across methods;
                    # token traces are previewed separately, not copied en masse.
                    record = {"query_id": int(row.meta["index"]), "pred": gen["pred"],
                              **{k: v for k, v in item.items() if k in (
                                  "correct", "format_fail", "label", "shape", "distance",
                                  "cot_interrupted", "forced_stop", "answer_constrained")}}
                    record.update({k:item[k] for k in ('semantic_valid','first_error','budget_terminated') if k in item})
                    record.update({k:row.meta[k] for k in ('graph_id','query_uid','shortest_hops','reference_full_tokens','reference_full_body_tokens','reference_budget_exceeded') if k in row.meta})
                    record.update(checkpoint_step=self.completed,protocol=self.cfg.protocol.name,
                                  reference_truncated=bool(row.meta.get('truncated',False)),
                                  dataset_fingerprint=self.store.fingerprint if self.store is not None else self.world.fingerprint,
                                  context_limit=self.cfg.model.max_seq_len)
                    if self.cfg.evaluation.save_trace_tokens:
                        record.update(prompt_tokens=row.tokens[:row.prompt_len],
                                      trace_tokens=gen["trace_tokens"],
                                      generation_limit_reached=gen["generation_limit_reached"])
                    with predictions.open("a") as handle:
                        handle.write(json.dumps(record) + "\n")
                if self.persist and len(preview) < 4:
                    preview.append(self.tok.decode(gen["tokens"]))
        if self.persist:
            (self.out / "traces").mkdir(exist_ok=True)
            suffix = record_name or f"{self.completed:08d}"
            (self.out / "traces" / f"free_{suffix}.txt").write_text("\n\n".join(preview) + "\n")
            diagnostic_seconds += time.perf_counter() - diagnostic_t0
        report = accumulator.result()
        report.update(generation_wall_time=generation_seconds, diagnostics_wall_time=diagnostic_seconds,
                      generation_batches=generation_batches, generation_batch_limit=size,
                      compiled_generation=generation_model is not self.raw,
                      generation_compile_fallbacks=len(getattr(generation_model, "compile_fallbacks", ())))
        if self.cfg.train.semantic_evaluation:
            report["semantic"] = dict(
                n=semantic["n"], n_positive=semantic["n_positive"],
                valid_rate=semantic["valid"]/max(1, semantic["n"]),
                positive_valid_rate=semantic["positive_valid"]/semantic["n_positive"] if semantic['n_positive'] else None,
                n_negative=semantic['n']-semantic['n_positive'],
                valid_positive=semantic['positive_valid'],valid_negative=semantic['valid']-semantic['positive_valid'],
                negative_valid_rate=(semantic['valid']-semantic['positive_valid'])/(semantic['n']-semantic['n_positive']) if semantic['n']>semantic['n_positive'] else None,
                joint_rate=semantic["joint"]/max(1, semantic["n"]), errors=semantic_errors)
        report["source"] = "free_generation"
        report["filler_prefill"] = self.cfg.protocol.name == "filler"
        if self.cfg.protocol.enable_mistake:
            report['mistake_markers'] = dict(n=query_count, events=marker_events,
                query_rate=marker_queries/max(1,query_count),
                accuracy_with_marker=marker_correct/marker_queries if marker_queries else None)
        return report

    def _payload(self) -> dict:
        return {
            "model": self.raw.state_dict(),
            "optimizer": self.opt.state_dict(),
            "schedule": self.schedule.state_dict(),
            "step": self.completed,
            "rng": capture_rng(),
            "query_sampler": None if self.query_sampler is None else self.query_sampler.state_dict(),
            "walk_sampler": None if self.walk_sampler is None else self.walk_sampler.state_dict(),
            "path_rng": None if self.path_rng is None else self.path_rng.bit_generator.state,
            "augmentation_rngs": {k: rng.bit_generator.state for k, rng in self.augmentation_rngs.items()},
            "loss_balance_ema": self.loss_balance_ema,
            "arch": self.snapshot,
            "wandb_run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "best_score": self.best_score,
            "queries_seen": self.queries_seen,
            "walks_seen": self.walks_seen,
            "tokens_seen": self.tokens_seen,
            "config": json.loads(json.dumps(self.snapshot)),
        }

    def _save(self) -> None:
        if self.persist:
            save_training_checkpoint(self.out / "checkpoints", self._payload(), self.cfg.train.keep_last)
            if (self.cfg.train.evaluate_previous_stage and self.completed in self.cfg.train.scale_stage_ends) or self.completed in self.cfg.train.save_steps:
                import shutil
                prefix = 'milestone' if self.completed in self.cfg.train.save_steps else 'stage'
                target = self.out / "checkpoints" / f"{prefix}_{self.completed:08d}.pt"
                temporary = target.with_suffix(".writing")
                shutil.copyfile(self.out / "checkpoints/latest.pt", temporary)
                temporary.replace(target)


def _reduce_logged(parts_list: list[dict], n_task: int, n_walk: int) -> dict:
    if not parts_list:
        return {}
    # Transfer seven scalars once, rather than synchronizing three masks and
    # three indexed means for every microbatch. No dynamic GPU indexing.
    fields = (("answer", "has_answer"), ("trace", "has_trace"), ("walk", "has_walk"))
    totals = []
    for parts in parts_list:
        values = []
        for field, mask in fields:
            take = parts[mask]
            values.extend((torch.where(take, parts[field], 0.).sum(), take.sum()))
        values.append(parts.get("backward_total", parts["answer"].new_zeros(())))
        totals.append(torch.stack(values))
    sums = torch.stack(totals).sum(0).detach().cpu().tolist()
    answer, trace, walk = [sums[i] / sums[i + 1] if sums[i + 1] else None for i in (0, 2, 4)]
    out = {}
    total = 0.0
    have = False
    if n_task > 0 and (answer is not None or trace is not None):
        out["answer_loss"] = answer if answer is not None else 0.
        total += answer if answer is not None else 0.
        have = True
        if trace is not None:
            out["trace_loss"] = trace
            total += trace
    if walk is not None and n_walk > 0:
        out["walk_loss"] = walk
        total += walk
        have = True
    if have:
        out["total_loss"] = sums[6] if "backward_total" in parts_list[0] else total
    return out


def _flatten_numbers(payload: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in payload.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            result.update(_flatten_numbers(value, name))
        elif isinstance(value, (int, float)):
            result[name] = value
    return result


def _resolve_device(cfg: AppConfig) -> torch.device:
    if cfg.runtime.device == "cpu":
        return torch.device("cpu")
    if cfg.runtime.device == "cuda" or (cfg.runtime.device == "auto" and torch.cuda.is_available()):
        if cfg.runtime.cuda_device is None:
            return torch.device("cuda")
        return torch.device(f"cuda:{cfg.runtime.cuda_device}")
    return torch.device("cpu")
