"""Side-effect-free PPO architecture and hyperparameter introspection."""

from __future__ import annotations

from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from .config import OnlineDRLConfig
from .features import ACTOR_FEATURE_DIM, GLOBAL_FEATURE_DIM, TASK_FEATURE_DIM

DEFAULT_PPO_WARM_EPISODES: int = 250
PPO_WARM_EPISODES_ENV: str = "FB6_PPO_WARM_EPISODES"
HEFT_PROFILE_ENV: str = "FB6_HEFT_PROFILE_JSON"

ACTOR_FEATURE_NAMES: tuple[str, ...] = (
    "log2_cpu_cores_norm",
    "cpu_frequency_norm",
    "cpu_utilization",
    "log2_memory_max_norm",
    "memory_utilization",
    "running_containers_norm",
    "image_available",
    "assigned_task_ratio",
    "projected_load",
    "local_parent_ratio",
    "avg_parent_latency_norm",
    "processing_estimate_norm",
)

TASK_FEATURE_NAMES: tuple[str, ...] = (
    "step_progress",
    "parent_ratio",
    "child_ratio",
    "is_entry_task",
    "is_exit_task",
    "entry_task_ratio",
    "task_hash_sin",
    "task_hash_cos",
    "mean_actor_proc_norm",
    "max_actor_proc_norm",
)

GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    "actor_count_norm",
    "task_count_norm",
    "step_progress",
    "mean_cpu_utilization",
    "max_cpu_utilization",
    "mean_memory_utilization",
    "max_memory_utilization",
    "placed_task_ratio",
)


def ppo_architecture_and_hyperparameters(
    config: OnlineDRLConfig | None = None,
) -> dict[str, Any]:
    """Export complete PPO neural architecture and hyperparameter record."""
    cfg = config if config is not None else OnlineDRLConfig(algorithm="PPO")
    hidden = int(cfg.hidden_dim)
    if torch is not None:
        from .models import ActorCriticNetwork

        net = ActorCriticNetwork(hidden_dim=hidden)
        param_count = int(sum(p.numel() for p in net.parameters()))
        num_threads = int(torch.get_num_threads())
        try:
            interop_threads = int(torch.get_num_interop_threads())
        except Exception:
            interop_threads = 1
    else:
        # Exact closed-form parameter count of ActorCriticNetwork(hidden_dim=hidden):
        # actor_encoder: (A*H + H) + (H*H + H)
        # task_encoder:  (T*H + H)
        # global_encoder:(G*H + H)
        # policy_head:   (3*H*H + H) + (H + 1)
        # value_head:    (3*H*H + H) + (H + 1)
        param_count = int(
            7 * hidden * hidden
            + (ACTOR_FEATURE_DIM + TASK_FEATURE_DIM + GLOBAL_FEATURE_DIM + 8) * hidden
            + 2
        )
        num_threads = 1
        interop_threads = 1
    return {
        "algorithm": str(cfg.algorithm),
        "network_class": "ActorCriticNetwork",
        "parameter_count": param_count,
        "architecture": {
            "hidden_dim": hidden,
            "activation": "Tanh",
            "actor_encoder": [
                {"layer": "Linear", "in": ACTOR_FEATURE_DIM, "out": hidden},
                {"layer": "Tanh"},
                {"layer": "Linear", "in": hidden, "out": hidden},
                {"layer": "Tanh"},
            ],
            "task_encoder": [
                {"layer": "Linear", "in": TASK_FEATURE_DIM, "out": hidden},
                {"layer": "Tanh"},
            ],
            "global_encoder": [
                {"layer": "Linear", "in": GLOBAL_FEATURE_DIM, "out": hidden},
                {"layer": "Tanh"},
            ],
            "policy_head": [
                {"layer": "Linear", "in": hidden * 3, "out": hidden},
                {"layer": "Tanh"},
                {"layer": "Linear", "in": hidden, "out": 1},
            ],
            "value_head": [
                {"layer": "Linear", "in": hidden * 3, "out": hidden},
                {"layer": "Tanh"},
                {"layer": "Linear", "in": hidden, "out": 1},
            ],
            "actor_pooling_for_critic": "mean_over_actors",
        },
        "state_vector": {
            "actor_feature_dim": ACTOR_FEATURE_DIM,
            "task_feature_dim": TASK_FEATURE_DIM,
            "global_feature_dim": GLOBAL_FEATURE_DIM,
            "total_feature_dim": (
                ACTOR_FEATURE_DIM + TASK_FEATURE_DIM + GLOBAL_FEATURE_DIM
            ),
            "actor_feature_names": list(ACTOR_FEATURE_NAMES),
            "task_feature_names": list(TASK_FEATURE_NAMES),
            "global_feature_names": list(GLOBAL_FEATURE_NAMES),
        },
        "action_space": {
            "type": "discrete_variable_actor",
            "cardinality": "|H| (variable number of registered actors)",
            "invalid_action_logit_masking_rule": (
                "logits = logits.masked_fill(~action_mask, -1e9)"
            ),
            "sampling_distribution": (
                "Categorical(logits=(logits + heuristic_weight * heuristic_logits) "
                "/ action_temperature)"
            ),
            "mask_predicates": [
                "container_image_present",
                "stage1_tier_residency_and_security_mask",
                "cpu_utilization < max_cpu_utilization",
                "memory_utilization < max_memory_utilization",
                "optional_constraint_mode_load_bound",
            ],
        },
        "hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": float(cfg.learning_rate),
            "gamma": float(cfg.gamma),
            "gae_lambda": float(cfg.gae_lambda),
            "clip_ratio": float(cfg.clip_ratio),
            "entropy_coef": float(cfg.entropy_coef),
            "value_coef": float(cfg.value_coef),
            "max_grad_norm": float(cfg.max_grad_norm),
            "update_epochs": int(cfg.update_epochs),
            "rollout_batch_episodes": int(cfg.batch_episodes),
            "batch_mode": str(cfg.batch_mode),
            "advantage_normalization": bool(cfg.normalizes_advantages("PPO")),
            "action_temperature": float(cfg.action_temperature),
            "deterministic_eval": bool(cfg.deterministic),
            "heuristic_start_weight": float(cfg.heuristic_start_weight),
            "heuristic_end_weight": float(cfg.heuristic_end_weight),
            "heuristic_decay_episodes": int(cfg.heuristic_decay_episodes),
            "reward_shaping_mode": str(cfg.reward_shaping_mode),
            "reward_time_scale_ms": float(cfg.reward_time_scale_ms),
            "reward_clip": float(cfg.reward_clip),
            "reward_weights": {
                "response": float(cfg.reward_response_weight),
                "processing": float(cfg.reward_processing_weight),
                "network": float(cfg.reward_network_weight),
                "imbalance": float(cfg.reward_imbalance_weight),
                "overload": float(cfg.reward_overload_weight),
            },
        },
        "compute": {
            "device": str(cfg.device),
            "torch_num_threads": num_threads,
            "torch_num_interop_threads": interop_threads,
            "learner_workers": int(cfg.learner_workers),
        },
        "warm_start": {
            "episodes_env_var": PPO_WARM_EPISODES_ENV,
            "default_episodes": DEFAULT_PPO_WARM_EPISODES,
            "profile_env_var": HEFT_PROFILE_ENV,
            "reward_mode": "certified_physical_zero_shaping",
            "stage1_action_masking": True,
        },
    }
