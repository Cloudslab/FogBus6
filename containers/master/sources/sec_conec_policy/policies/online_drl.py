"""Real-system online DRL scheduler policies.

A selected policy is usable with no pre-trained checkpoint.  It makes a safe,
exploratory placement immediately, then learns in the background from actual
SecConEC task metrics and final-result latency.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from random import randint
from time import perf_counter, time
from typing import Any
from uuid import uuid4

import torch

from sec_conec_drl import (
    OnlineDRLConfig,
    OnlineFeedbackManager,
    OnlineLearningRuntime,
)
from sec_conec_drl.features import (
    ACTOR_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    TASK_FEATURE_DIM,
    PlacementFeatureBuilder,
)
from sec_conec_drl.models import ActorCriticNetwork
from sec_conec_drl.types import (
    CompletedTrajectory,
    Observation,
    PlacementEpisode,
    PolicyStep,
)
from sec_conec_policy.registry import register_scheduler
from sec_conec_twin import DigitalTwinManager

from utils.master.scheduler.base import BaseScheduler as SchedulerPolicy
from utils.master.scheduler.baseScaler.base import Scaler
from utils.master.scheduler.baseScaler.policies.scalerRandomPolicy import (
    ScalerRandomPolicy,
)
from utils.master.scheduler.tierMask import placementIndices
from utils.master.scheduler.types import Decision
from utils.types import Component

from sec_conec_drl.metadata import (
    ACTOR_FEATURE_NAMES,
    DEFAULT_PPO_WARM_EPISODES,
    GLOBAL_FEATURE_NAMES,
    HEFT_PROFILE_ENV,
    PPO_WARM_EPISODES_ENV,
    TASK_FEATURE_NAMES,
    ppo_architecture_and_hyperparameters,
)


class OnlineDRLScheduler(SchedulerPolicy):
    """Base policy implementing real online placement and feedback hooks."""

    forced_algorithm: str | None = None

    def __init__(
        self,
        isContainerMode: bool,
        basicComponent=None,
        parsedArgs=None,
        *args,
        **kwargs,
    ):
        super().__init__(
            schedulerName=self.forced_algorithm or "DRL",
            isContainerMode=isContainerMode,
            *args,
            **kwargs,
        )
        self.basicComponent = basicComponent
        self.logger = (
            basicComponent.debugLogger if basicComponent is not None else None
        )
        self.config = OnlineDRLConfig.from_sources(
            parsed_args=parsedArgs,
            forced_algorithm=self.forced_algorithm,
        )
        self.runtime = OnlineLearningRuntime(self.config, logger=self.logger)
        self.twin = DigitalTwinManager(
            self.config, self.runtime, logger=self.logger
        )
        self.feedback = OnlineFeedbackManager(
            self.config,
            self.runtime,
            logger=self.logger,
            twin_manager=self.twin,
        )
        self._actors_by_user: dict[str, list] = {}

    def _heuristic_weight(self) -> float:
        return self.runtime.heuristic_weight()

    def _apply_stage1_tier_mask(self, user, actors: list, task_name: str,
                                observation: Observation) -> Observation:
        tier_mask = getattr(user.application, "tierMask", None) or {}
        if not tier_mask:
            return observation
        stage_names = list(
            getattr(user.application, "stageTaskNames", None) or []
        )
        allowed = set(
            placementIndices(actors, task_name, tier_mask, stage_names)
        )
        masked = [
            bool(valid) and (idx in allowed)
            for idx, valid in enumerate(observation.action_mask)
        ]
        if not any(masked):
            masked = [idx in allowed for idx in range(len(actors))]
        observation.action_mask = masked
        return observation

    def _schedule(self, *args, **kwargs) -> Decision:
        user = kwargs["user"]
        actors = list(kwargs["allActors"])
        system_performance = kwargs["systemPerformance"]
        started = time()
        builder = PlacementFeatureBuilder(
            user=user,
            actors=actors,
            system_performance=system_performance,
            is_container_mode=self.isContainerMode,
            config=self.config,
        )
        steps: list[PolicyStep] = []
        while not builder.done:
            task_name = builder.current_task_name
            observation = self._apply_stage1_tier_mask(
                user, actors, task_name, builder.observe()
            )
            heuristic_weight = self._heuristic_weight()
            action_output = self.runtime.act(
                observation, heuristic_weight=heuristic_weight
            )
            if not observation.action_mask[action_output.action]:
                action_output.action = next(
                    index
                    for index, valid in enumerate(observation.action_mask)
                    if valid
                )
            steps.append(PolicyStep(
                task_name=task_name,
                original_task_index=builder.task_original_index(task_name),
                observation=observation,
                action=action_output.action,
                behavior_log_prob=action_output.log_prob,
                behavior_value=action_output.value,
                policy_version=action_output.policy_version,
                heuristic_weight=heuristic_weight,
            ))
            builder.apply(action_output.action)

        assignments = builder.assignments_in_original_order()
        index_sequence = [str(index) for index in assignments]
        index_to_host_id = {
            str(index): actor.hostID for index, actor in enumerate(actors)
        }
        scheduling_time = (time() - started) * 1000
        dependencies = {
            name: [
                parent.name
                for parent in task.parents
                if parent.name in user.application.tasksWithDependency
            ]
            for name, task in user.application.tasksWithDependency.items()
        }
        episode = PlacementEpisode(
            episode_id=uuid4().hex,
            user_id=user.componentID,
            application_name=user.application.nameWithLabel,
            algorithm=self.config.algorithm,
            steps=steps,
            actor_host_ids=[actor.hostID for actor in actors],
            assignments=assignments,
            task_dependencies=dependencies,
            task_order=list(builder.original_task_order),
            constraint_blocks=builder.constraint_blocks,
            constraint_yield_steps=builder.constraint_yield_steps,
            twin_scenario=builder.export_twin_scenario(),
        )
        self.feedback.register_episode(episode)
        self._actors_by_user[user.componentID] = actors
        if self.logger:
            self.logger.info(
                "Online DRL scheduled episode=%s algorithm=%s policy=%d "
                "tasks=%d actors=%d assignments=%s",
                episode.episode_id,
                self.config.algorithm,
                max(step.policy_version for step in steps),
                len(assignments),
                len(actors),
                assignments,
            )
        return Decision(
            user=user,
            indexSequence=index_sequence,
            indexToHostID=index_to_host_id,
            schedulingTime=scheduling_time,
            cost=-1.0,
            evaluationRecord=[],
        )

    def on_request_started(self, user, data: dict) -> None:
        self.feedback.start_request(user, data)

    def on_task_metric(self, metric: dict) -> None:
        self.feedback.record_task_metric(metric)

    def on_request_finished(
        self, user, data: dict, success: bool = True
    ) -> None:
        actors = self._actors_by_user.get(user.componentID, [])
        actor_snapshot = []
        for actor in actors:
            cpu = actor.actorResources.cpu
            memory = actor.actorResources.memory
            actor_snapshot.append({
                "host_id": actor.hostID,
                "cpu_utilization": float(cpu.utilization),
                "memory_utilization": float(memory.utilization),
            })
        self.feedback.finish_request(
            user=user,
            data=data,
            actor_snapshot=actor_snapshot,
            success=success,
        )

    def on_user_terminated(self, user, reason: str = "deregistered",
                           success: bool = False) -> None:
        if not success:
            self.feedback.fail_user(user.componentID, reason)
        self._actors_by_user.pop(user.componentID, None)

    def wait_until_idle(self, timeout: float = 15.0) -> bool:
        twin_idle = self.twin.wait_until_idle(timeout=timeout)
        runtime_idle = self.runtime.wait_until_idle(timeout=timeout)
        return twin_idle and runtime_idle

    def close(self) -> None:
        self.feedback.close()
        self.twin.close()
        self.runtime.close()

    def getBestMaster(self, *args, **kwargs) -> Component | None:
        known_masters = kwargs["knownMasters"]
        if not known_masters:
            return None
        return known_masters[randint(0, len(known_masters) - 1)]

    def prepareScaler(self, *args, **kwargs) -> Scaler:
        return ScalerRandomPolicy(*args, **kwargs)


@register_scheduler("DRL")
class DRLScheduler(OnlineDRLScheduler):
    forced_algorithm = None


@register_scheduler("PPO")
class PPOScheduler(OnlineDRLScheduler):
    forced_algorithm = "PPO"


def _load_warm_twin_profile(profile_path: str | None = None) -> dict[str, Any]:
    """Load calibrated continuum profile from ``FB6_HEFT_PROFILE_JSON`` or fallback."""
    raw = str(
        profile_path
        if profile_path is not None
        else os.environ.get(HEFT_PROFILE_ENV, "")
    ).strip()
    payload: dict[str, Any] | None = None
    source = "default_synthetic_continuum"
    if raw:
        try:
            if raw.startswith("{"):
                loaded = json.loads(raw)
                source = "inline_json"
            else:
                path = Path(raw)
                if path.is_file():
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    source = str(path)
                else:
                    loaded = None
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, TypeError, ValueError):
            payload = None

    hosts: list[dict[str, Any]] = []
    comm = {"same_host": 0.0, "same_tier": 1.8, "edge_fog": 1.9, "cloud": 2.2}
    if isinstance(payload, dict):
        inner = payload.get("profile", payload)
        raw_hosts = inner.get("hosts") if isinstance(inner, dict) else None
        if isinstance(raw_hosts, list) and raw_hosts:
            for item in raw_hosts:
                if not isinstance(item, dict):
                    continue
                hid = str(item.get("host_id") or item.get("host") or "")
                if not hid:
                    continue
                tier = str(item.get("tier") or "edge").strip().lower()
                mu = float(item.get("mu", item.get("service_rate", 1.0)) or 1.0)
                cores = int(item.get("cores_assumed", item.get("cpu_cores", 4)) or 4)
                quota = float(item.get("quota", cores) or cores)
                hosts.append({
                    "host_id": hid,
                    "tier": tier,
                    "mu": max(0.05, mu),
                    "cores": max(1, cores),
                    "quota": max(0.25, quota),
                })
        raw_comm = payload.get("comm_ms")
        if isinstance(raw_comm, dict):
            for key in ("same_host", "same_tier", "edge_fog", "cloud"):
                if key in raw_comm:
                    try:
                        comm[key] = max(0.0, float(raw_comm[key]))
                    except (TypeError, ValueError):
                        pass

    if len(hosts) < 2:
        hosts = [
            {"host_id": "edge0", "tier": "edge", "mu": 0.25, "cores": 4, "quota": 1.0},
            {"host_id": "edge1", "tier": "edge", "mu": 0.55, "cores": 4, "quota": 1.0},
            {"host_id": "fog0", "tier": "fog", "mu": 1.40, "cores": 4, "quota": 2.0},
            {"host_id": "fog1", "tier": "fog", "mu": 1.35, "cores": 4, "quota": 2.0},
            {"host_id": "cloud0", "tier": "cloud", "mu": 0.85, "cores": 4, "quota": 4.0},
            {"host_id": "cloud1", "tier": "cloud", "mu": 0.87, "cores": 4, "quota": 4.0},
        ]
        source = "default_synthetic_continuum"

    n_hosts = len(hosts)
    lat_matrix: list[list[float]] = [[0.0] * n_hosts for _ in range(n_hosts)]
    for i in range(n_hosts):
        for j in range(n_hosts):
            if i == j:
                lat_matrix[i][j] = 0.0
            elif hosts[i]["tier"] == hosts[j]["tier"]:
                lat_matrix[i][j] = comm["same_tier"]
            elif "cloud" in (hosts[i]["tier"], hosts[j]["tier"]):
                lat_matrix[i][j] = comm["cloud"]
            else:
                lat_matrix[i][j] = comm["edge_fog"]
    return {
        "source": source,
        "hosts": hosts,
        "latency_ms": lat_matrix,
    }


_WARM_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "name": "WearableECG6",
        "compute_ms": (18.0, 22.0, 35.0, 28.0, 42.0, 12.0),
        "parents": ((), (0,), (1,), (2,), (3,), (4,)),
        "tiers": (
            ("edge", "fog"), ("edge", "fog"), ("edge", "fog"),
            ("edge", "fog"), ("edge", "fog"), ("edge", "fog", "cloud"),
        ),
    },
    {
        "name": "DeFogTrafficONNX5",
        "compute_ms": (28.0, 16.0, 210.0, 30.0, 12.0),
        "parents": ((), (0,), (1,), (2,), (3,)),
        "tiers": (
            ("edge", "fog"), ("edge", "fog"), ("edge", "fog", "cloud"),
            ("edge", "fog", "cloud"), ("edge", "fog", "cloud"),
        ),
    },
    {
        "name": "SurveillanceCascade9",
        "compute_ms": (14.0, 18.0, 24.0, 45.0, 38.0, 26.0, 32.0, 40.0, 12.0),
        "parents": ((), (0,), (1,), (2,), (2,), (3,), (4,), (5, 6), (7,)),
        "tiers": (
            ("edge", "fog"), ("edge", "fog"), ("edge", "fog"),
            ("edge", "fog", "cloud"), ("edge", "fog", "cloud"),
            ("edge", "fog", "cloud"), ("edge", "fog", "cloud"),
            ("edge", "fog", "cloud"), ("edge", "fog", "cloud"),
        ),
    },
    {
        "name": "MicroChain4",
        "compute_ms": (8.0, 12.0, 15.0, 10.0),
        "parents": ((), (0,), (1,), (2,)),
        "tiers": (
            ("edge", "fog", "cloud"), ("edge", "fog", "cloud"),
            ("edge", "fog", "cloud"), ("edge", "fog", "cloud"),
        ),
    },
)


def _clip01(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


@register_scheduler("PPOWarm")
class PPOWarmScheduler(OnlineDRLScheduler):
    """Digital-twin pre-trained PPO scheduler.

    On startup, warm-trains the PPO actor-critic network for
    ``FB6_PPO_WARM_EPISODES`` (default 250) synthetic calibrated digital-twin
    episodes using ``FB6_HEFT_PROFILE_JSON`` (when present) under certified
    physical reward (zero shaping penalty) and Stage 1 tier/security action
    masking before serving live requests.
    """

    forced_algorithm = "PPO"

    def __init__(
        self,
        isContainerMode: bool,
        basicComponent=None,
        parsedArgs=None,
        warm_episodes: int | None = None,
        profile_path: str | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(
            isContainerMode=isContainerMode,
            basicComponent=basicComponent,
            parsedArgs=parsedArgs,
            *args,
            **kwargs,
        )
        self.name = "PPOWarm"
        if warm_episodes is None:
            raw_ep = os.environ.get(
                PPO_WARM_EPISODES_ENV, str(DEFAULT_PPO_WARM_EPISODES)
            )
            try:
                warm_episodes = max(0, int(raw_ep))
            except (TypeError, ValueError):
                warm_episodes = DEFAULT_PPO_WARM_EPISODES
        else:
            warm_episodes = max(0, int(warm_episodes))
        self.warm_start_episodes = warm_episodes
        self.warm_start_summary: dict[str, Any] = {
            "episodes": 0,
            "updates": 0,
            "profile_source": None,
            "elapsed_ms": 0.0,
            "reward_mode": "certified_physical_zero_shaping",
            "stage1_action_masking": True,
        }
        if warm_episodes > 0 and self.runtime.update_count == 0:
            self._warm_train_on_twin(warm_episodes, profile_path=profile_path)

    def _heuristic_weight(self) -> float:
        decay = max(1, self.config.heuristic_decay_episodes)
        effective = (
            self.runtime.completed_episodes
            + self.runtime.completed_twin_episodes
        )
        progress = min(1.0, effective / decay)
        return (
            self.config.heuristic_start_weight
            + progress
            * (
                self.config.heuristic_end_weight
                - self.config.heuristic_start_weight
            )
        )

    def _warm_train_on_twin(
        self, episodes: int, *, profile_path: str | None = None
    ) -> dict[str, Any]:
        """Pre-train PPO synchronously on calibrated digital-twin trajectories."""
        started = perf_counter()
        prev_threads = int(torch.get_num_threads())
        try:
            # Tiny per-step MLP matmuls (hidden_dim=128) run ~10x faster on 1 CPU
            # thread than across multi-core OpenMP barriers; restore afterwards.
            if prev_threads > 1:
                torch.set_num_threads(1)
            return self._warm_train_on_twin_impl(
                episodes, profile_path=profile_path, started=started
            )
        finally:
            if prev_threads > 1:
                torch.set_num_threads(prev_threads)

    def _warm_train_on_twin_impl(
        self,
        episodes: int,
        *,
        profile_path: str | None = None,
        started: float | None = None,
    ) -> dict[str, Any]:
        if started is None:
            started = perf_counter()
        profile = _load_warm_twin_profile(profile_path)
        hosts = profile["hosts"]
        lat_matrix = profile["latency_ms"]
        n_hosts = len(hosts)
        rng = random.Random(int(self.config.seed) + 601)

        batch: list[CompletedTrajectory] = []
        batch_size = max(1, int(self.config.batch_episodes))
        scale = float(self.config.reward_time_scale_ms)
        w_resp = float(self.config.reward_response_weight)
        w_proc = float(self.config.reward_processing_weight)
        w_net = float(self.config.reward_network_weight)
        success_bonus = float(self.config.reward_success_bonus)
        reward_clip = float(self.config.reward_clip)

        makespans: list[float] = []
        rewards: list[float] = []
        updates = 0
        decay = max(1, int(self.config.heuristic_decay_episodes))

        for ep in range(episodes):
            archetype = _WARM_ARCHETYPES[ep % len(_WARM_ARCHETYPES)]
            comp_base = archetype["compute_ms"]
            parents_spec = archetype["parents"]
            tiers_spec = archetype["tiers"]
            n_tasks = len(comp_base)

            # Mild randomized background utilization + optional single quarantined host.
            cpu_utils = [rng.uniform(0.05, 0.45) for _ in range(n_hosts)]
            mem_utils = [rng.uniform(0.10, 0.40) for _ in range(n_hosts)]
            queue_ms = [
                cpu_utils[h] * rng.uniform(0.0, 25.0) for h in range(n_hosts)
            ]
            quarantined_idx = (
                rng.randrange(n_hosts)
                if (n_hosts >= 4 and (ep % 5 == 4))
                else -1
            )

            # Decay heuristic weight over warm-start so the neural policy takes over.
            progress = min(1.0, ep / decay)
            hw = (
                self.config.heuristic_start_weight
                + progress
                * (
                    self.config.heuristic_end_weight
                    - self.config.heuristic_start_weight
                )
            )

            children_counts = [0] * n_tasks
            for t_idx, p_tuple in enumerate(parents_spec):
                for p in p_tuple:
                    children_counts[p] += 1
            entry_count = sum(1 for p in parents_spec if not p)

            assigned_counts = [0] * n_hosts
            host_free = [
                queue_ms[h] / hosts[h]["mu"] for h in range(n_hosts)
            ]
            task_host: list[int] = [-1] * n_tasks
            task_finish: list[float] = [0.0] * n_tasks
            total_proc = 0.0
            total_net = 0.0
            steps: list[PolicyStep] = []

            for t_idx in range(n_tasks):
                work_ms = float(comp_base[t_idx]) * rng.uniform(0.85, 1.15)
                p_list = parents_spec[t_idx]
                allowed_tiers = set(tiers_spec[t_idx])
                actor_features: list[list[float]] = []
                action_mask: list[bool] = []
                heuristic_logits: list[float] = []

                for h_idx, h_info in enumerate(hosts):
                    mu_h = float(h_info["mu"])
                    proc_est = work_ms / mu_h
                    parent_hosts = [task_host[p] for p in p_list]
                    local_ratio = (
                        sum(ph == h_idx for ph in parent_hosts) / len(parent_hosts)
                        if parent_hosts else 1.0
                    )
                    avg_lat = (
                        sum(lat_matrix[ph][h_idx] for ph in parent_hosts)
                        / len(parent_hosts)
                        if parent_hosts else 0.0
                    )
                    assigned_ratio = assigned_counts[h_idx] / max(1, n_tasks)
                    proj_load = _clip01(
                        max(cpu_utils[h_idx], mem_utils[h_idx])
                        + assigned_ratio * 0.5,
                        0.0,
                        2.0,
                    )
                    freq_eff = 2400.0 * mu_h
                    actor_features.append([
                        _clip01(math.log2(max(1.0, float(h_info["cores"]))) / 6.0),
                        _clip01(freq_eff / 5000.0),
                        cpu_utils[h_idx],
                        _clip01(math.log2(8.0 * 1024**3) / 40.0),
                        mem_utils[h_idx],
                        _clip01(assigned_counts[h_idx] / 32.0),
                        1.0,
                        assigned_ratio,
                        proj_load,
                        local_ratio,
                        _clip01(avg_lat / 1000.0),
                        _clip01(proc_est / 5000.0),
                    ])
                    valid = (
                        h_info["tier"] in allowed_tiers
                        and h_idx != quarantined_idx
                    )
                    action_mask.append(valid)
                    heuristic_logits.append(float(
                        2.0 * (1.0 - cpu_utils[h_idx])
                        + 1.5 * local_ratio
                        - 1.0 * assigned_ratio
                        - min(2.0, avg_lat / 250.0)
                        - min(3.0, proc_est / 100.0)
                    ))

                if not any(action_mask):
                    action_mask = [
                        h_info["tier"] in allowed_tiers for h_info in hosts
                    ]
                if not any(action_mask):
                    action_mask = [True] * n_hosts

                angle = (t_idx + 1) * 1.13
                proc_norms = [feat[11] for feat in actor_features]
                task_features = [
                    t_idx / max(1, n_tasks),
                    len(p_list) / max(1, n_tasks),
                    children_counts[t_idx] / max(1, n_tasks),
                    1.0 if not p_list else 0.0,
                    1.0 if children_counts[t_idx] == 0 else 0.0,
                    entry_count / max(1, n_tasks),
                    math.sin(angle),
                    math.cos(angle),
                    sum(proc_norms) / len(proc_norms),
                    max(proc_norms),
                ]
                global_features = [
                    _clip01(n_hosts / 32.0),
                    _clip01(n_tasks / 128.0),
                    t_idx / max(1, n_tasks),
                    sum(cpu_utils) / n_hosts,
                    max(cpu_utils),
                    sum(mem_utils) / n_hosts,
                    max(mem_utils),
                    sum(assigned_counts) / max(1, n_tasks),
                ]
                obs = Observation(
                    actor_features=actor_features,
                    task_features=task_features,
                    global_features=global_features,
                    action_mask=action_mask,
                    heuristic_logits=heuristic_logits,
                )
                act_out = self.runtime.act(obs, heuristic_weight=hw)
                chosen = act_out.action
                if not action_mask[chosen]:
                    chosen = next(
                        i for i, ok in enumerate(action_mask) if ok
                    )
                steps.append(PolicyStep(
                    task_name=f"{archetype['name']}_t{t_idx}",
                    original_task_index=t_idx,
                    observation=obs,
                    action=chosen,
                    behavior_log_prob=act_out.log_prob,
                    behavior_value=act_out.value,
                    policy_version=act_out.policy_version,
                    heuristic_weight=hw,
                ))

                # Advance calibrated twin physics for this step.
                ready = host_free[chosen]
                hop_max = 0.0
                for p in p_list:
                    ph = task_host[p]
                    hop = lat_matrix[ph][chosen]
                    if hop > hop_max:
                        hop_max = hop
                    arr = task_finish[p] + hop
                    if arr > ready:
                        ready = arr
                dur = 0.885 + work_ms / float(hosts[chosen]["mu"])
                finish = ready + dur
                task_host[t_idx] = chosen
                task_finish[t_idx] = finish
                host_free[chosen] = finish
                assigned_counts[chosen] += 1
                total_proc += dur
                total_net += hop_max

            makespan_ms = max(task_finish) if task_finish else 0.0
            # Certified physical reward (kappa = 0, zero shaping terms).
            cost = (
                w_resp * math.log1p(makespan_ms / scale)
                + w_proc * math.log1p(total_proc / scale)
                + w_net * math.log1p(total_net / scale)
            )
            reward = max(-reward_clip, min(reward_clip, success_bonus - cost))
            makespans.append(makespan_ms)
            rewards.append(reward)
            batch.append(CompletedTrajectory(
                episode_id=f"warm-{ep:04d}",
                user_id="warm-twin",
                application_name=archetype["name"],
                algorithm="PPO",
                steps=steps,
                reward=reward,
                metrics={
                    "response_time_ms": makespan_ms,
                    "processing_time_ms": total_proc,
                    "network_wait_ms": total_net,
                    "load_imbalance": 0.0,
                    "overload_ratio": 0.0,
                    "success": True,
                },
                source="twin",
                sample_weight=1.0,
            ))

            if len(batch) >= batch_size or ep == episodes - 1:
                with self.runtime.learner_lock:
                    metrics = self.runtime.learner.update(
                        batch, current_policy_version=self.runtime.policy_version
                    )
                    self.runtime.completed_twin_episodes += len(batch)
                    if metrics.get("updated", 0.0) > 0.0:
                        self.runtime.update_count += 1
                        self.runtime.policy_version += 1
                        updates += 1
                        self.runtime._publish_policy()
                batch = []

        elapsed_ms = (perf_counter() - started) * 1000.0
        window = max(1, min(20, len(makespans)))
        self.warm_start_summary = {
            "episodes": int(episodes),
            "updates": int(updates),
            "profile_source": profile["source"],
            "n_hosts": n_hosts,
            "elapsed_ms": round(elapsed_ms, 3),
            "mean_first_window_makespan_ms": round(
                sum(makespans[:window]) / window, 3
            ),
            "mean_last_window_makespan_ms": round(
                sum(makespans[-window:]) / window, 3
            ),
            "mean_first_window_reward": round(
                sum(rewards[:window]) / window, 4
            ),
            "mean_last_window_reward": round(
                sum(rewards[-window:]) / window, 4
            ),
            "policy_version_after_warm": int(self.runtime.policy_version),
            "reward_mode": "certified_physical_zero_shaping",
            "stage1_action_masking": True,
        }
        if self.logger:
            self.logger.info(
                "PPOWarm pre-trained %d twin episodes (%d updates, %.1f ms, "
                "profile=%s)",
                episodes,
                updates,
                elapsed_ms,
                profile["source"],
            )
        return dict(self.warm_start_summary)


@register_scheduler("A2C")
class A2CScheduler(OnlineDRLScheduler):
    forced_algorithm = "A2C"


@register_scheduler("A3C")
class A3CScheduler(OnlineDRLScheduler):
    forced_algorithm = "A3C"


@register_scheduler("DQN")
class DQNScheduler(OnlineDRLScheduler):
    forced_algorithm = "DQN"


@register_scheduler("IMPALA")
class IMPALAScheduler(OnlineDRLScheduler):
    forced_algorithm = "IMPALA"


@register_scheduler("APPO")
class APPOScheduler(OnlineDRLScheduler):
    forced_algorithm = "APPO"
