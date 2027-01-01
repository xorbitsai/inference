# Copyright 2022-2026 XProbe Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import copy
import json
import logging
import time
import uuid
import weakref
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from functools import wraps
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Set,
)

import xoscar as xo
from xoscar.api import IteratorWrapper

from ..constants import XINFERENCE_PD_LOAD_ROUTING
from ..model.llm.tool_controls import is_forced_tool_choice
from ..model.llm.xavier.constants import CROSS_ENGINE_TRANSFER_ACTOR_UID
from .exceptions import InvalidModelRequestError, RequestIdConflictError
from .rpc_context import (
    actor_call,
    get_current_rpc_metadata,
    rpc_context,
    wrap_async_iterator,
)
from .utils import log_async

if TYPE_CHECKING:
    from .model import ModelActor

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _PDRequest:
    # Xoscar may drop a running generator and let it close after the next yield.
    stream_ref: Optional[weakref.ReferenceType[AsyncIterator[Any]]] = None


_RELEASING = _PDRequest()


def _release_load(load: Counter[xo.ActorRef], replica: xo.ActorRef) -> None:
    # A removed replica can still have requests draining on the old actor.
    load[replica] -= 1
    if not load[replica]:
        del load[replica]


def _pd_generator(func: Callable) -> Callable:
    generate = xo.generator(func)

    @wraps(func)
    async def wrapped(self, *args, **kwargs):
        result = await generate(self, *args, **kwargs)
        if isinstance(result, IteratorWrapper):
            # The SSE controller can then target this exact stream on disconnect.
            result._xinference_stream_uid = result._uid
        return result

    return wrapped


async def _own_stream(
    stream: AsyncIterator[Any], owner: _PDRequest
) -> AsyncIterator[Any]:
    # Enter the stream's finally under its RPC context before handing it off.
    # Closing an unstarted async generator would otherwise skip its cleanup.
    owned_stream = wrap_async_iterator(stream, get_current_rpc_metadata())
    await anext(owned_stream)
    owner.stream_ref = weakref.ref(owned_stream)
    return owned_stream


class SchedulingPolicy(ABC):
    """调度策略抽象基类"""

    @abstractmethod
    def schedule(self) -> xo.ActorRefType["ModelActor"]:
        raise NotImplementedError("Scheduling Policy is not set.")

    @abstractmethod
    def update_replicas(self, model_replicas: List[xo.ActorRefType["ModelActor"]]):
        raise NotImplementedError("Scheduling Policy is not set.")


class RoundRobinSchedulingPolicy(SchedulingPolicy):
    """轮询调度策略"""

    def __init__(self, model_replicas: List[xo.ActorRefType["ModelActor"]]):
        self._model_replicas = model_replicas
        self._model_replicas_cycle = iter(self._model_replicas)
        super().__init__()

    def schedule(self) -> xo.ActorRefType["ModelActor"]:
        if not self._model_replicas:
            raise RuntimeError("No model replicas available for scheduling")
        try:
            return next(self._model_replicas_cycle)
        except StopIteration:
            self._model_replicas_cycle = iter(self._model_replicas)
            return next(self._model_replicas_cycle)

    def update_replicas(self, model_replicas: List[xo.ActorRefType["ModelActor"]]):
        """更新副本列表，重置轮询迭代器"""
        self._model_replicas = model_replicas
        self._model_replicas_cycle = iter(self._model_replicas)

    def __repr__(self) -> str:
        return f"RoundRobinSchedulingPolicy({len(self._model_replicas)} replicas)"


class PDModelActor(xo.StatelessActor):
    """PD分离模型Actor - 支持多P多D"""

    @classmethod
    def default_uid(cls):
        return "pd-model-actor"

    def __init__(
        self,
        model_uid: str,
        scheduling_policy: Callable[
            [List[xo.ActorRefType["ModelActor"]]], SchedulingPolicy
        ] = RoundRobinSchedulingPolicy,
        transport_backend: str = "xavier",
        model_engine: str = "vllm",
        handoff_mode: str = "gpu",
        mlx_prefill: bool = False,
    ):
        super().__init__()
        # A public ID may be reused after abort while its old stream still exists.
        self._request_set: Set[str] = set()
        self._request_owners: Dict[str, _PDRequest] = {}
        self._pd_load: dict[str, tuple[Any, Any, int]] = {}
        self._prefill_load: Counter[xo.ActorRef] = Counter()
        self._decode_load: Counter[xo.ActorRef] = Counter()
        self._direct_transfers: dict[str, dict] = {}
        self._trt_prefill_requests: dict[str, xo.ActorRef] = {}

        self._model_uid = model_uid
        self._transport_backend = transport_backend
        self._model_engine = (model_engine or "vllm").lower()
        self._direct_handoff = transport_backend == "xavier"
        self._handoff_mode = handoff_mode
        self._mlx_prefill = mlx_prefill

        # 使用字典存储副本：{replica_uid: actor_ref}
        self._prefill_replicas: Dict[str, xo.ActorRefType["ModelActor"]] = {}
        self._decode_replicas: Dict[str, xo.ActorRefType["ModelActor"]] = {}
        self._sglang_bootstrap: dict[str, dict] = {}
        self._trt_prefill_replicas: set[str] = set()

        self._prefill_policy: Optional[SchedulingPolicy] = None
        self._decode_policy: Optional[SchedulingPolicy] = None
        self._scheduling_policy: Callable[
            [List[xo.ActorRefType["ModelActor"]]], SchedulingPolicy
        ] = scheduling_policy

        logger.info(
            f"Initialize PDModelActor for model {model_uid} using {scheduling_policy.__name__}"
        )

    async def __post_create__(self):
        pass

    async def __xoscar_destroy_generator__(self, generator_uid: str):
        # xoscar's default destroy only drops the reference. Await the router
        # stream's cleanup so its selected decode slot is released before return.
        stream = self._generators.pop(generator_uid, None)
        if stream is not None and not stream.ag_running:
            try:
                await stream.aclose()
            except Exception:
                logger.warning(
                    "Failed to close P/D stream %s", generator_uid, exc_info=True
                )

    async def __pre_destroy__(self):
        await asyncio.gather(
            *[
                self._finish_request(request_id, self._request_owners.get(request_id))
                for request_id in list(self._request_set)
            ],
            return_exceptions=True,
        )
        await super().__pre_destroy__()

    async def add_prefill_actor(
        self,
        replica_uid: str,
        actor: xo.ActorRefType["ModelActor"],
        model_engine: Optional[str] = None,
    ):
        """添加 Prefill Actor"""
        if (model_engine or "").lower() == "trt-llm":
            self._trt_prefill_replicas.add(replica_uid)
        if self._prefill_replicas.get(replica_uid) != actor:
            if self._model_engine == "sglang" and self._transport_backend == "nixl":
                self._sglang_bootstrap[replica_uid] = await actor_call(
                    actor, "get_sglang_pd_bootstrap"
                )
            self._prefill_replicas[replica_uid] = actor
            # 更新调度策略的副本列表
            if self._prefill_policy:
                self._prefill_policy.update_replicas(
                    list(self._prefill_replicas.values())
                )
            else:
                self._prefill_policy = self._scheduling_policy(
                    list(self._prefill_replicas.values())
                )
            logger.info(
                f"Added prefill actor {replica_uid}, total prefill actors: {len(self._prefill_replicas)}"
            )
        else:
            logger.debug(f"Prefill actor {replica_uid} already exists, skipping")

    async def add_decode_actor(
        self,
        replica_uid: str,
        actor: xo.ActorRefType["ModelActor"],
    ):
        """添加 Decode Actor"""
        if self._decode_replicas.get(replica_uid) != actor:
            self._decode_replicas[replica_uid] = actor
            # 更新调度策略的副本列表
            if self._decode_policy:
                self._decode_policy.update_replicas(
                    list(self._decode_replicas.values())
                )
            else:
                self._decode_policy = self._scheduling_policy(
                    list(self._decode_replicas.values())
                )
            logger.info(
                f"Added decode actor {replica_uid}, total decode actors: {len(self._decode_replicas)}"
            )
        else:
            logger.debug(f"Decode actor {replica_uid} already exists, skipping")

    async def remove_prefill_actor(self, replica_uid: str):
        """移除 Prefill Actor"""
        if replica_uid in self._prefill_replicas:
            del self._prefill_replicas[replica_uid]
            self._sglang_bootstrap.pop(replica_uid, None)
            self._trt_prefill_replicas.discard(replica_uid)
            # 更新调度策略的副本列表
            if self._prefill_replicas and self._prefill_policy:
                self._prefill_policy.update_replicas(
                    list(self._prefill_replicas.values())
                )
            elif self._prefill_replicas:
                self._prefill_policy = self._scheduling_policy(
                    list(self._prefill_replicas.values())
                )
            else:
                self._prefill_policy = None
            logger.info(
                f"Removed prefill actor {replica_uid}, remaining prefill actors: {len(self._prefill_replicas)}"
            )
        else:
            logger.warning(f"Prefill actor {replica_uid} not found, skipping")

    async def remove_decode_actor(self, replica_uid: str):
        """移除 Decode Actor"""
        if replica_uid in self._decode_replicas:
            del self._decode_replicas[replica_uid]
            # 更新调度策略的副本列表
            if self._decode_replicas and self._decode_policy:
                self._decode_policy.update_replicas(
                    list(self._decode_replicas.values())
                )
            elif self._decode_replicas:
                self._decode_policy = self._scheduling_policy(
                    list(self._decode_replicas.values())
                )
            else:
                self._decode_policy = None
            logger.info(
                f"Removed decode actor {replica_uid}, remaining decode actors: {len(self._decode_replicas)}"
            )
        else:
            logger.warning(f"Decode actor {replica_uid} not found, skipping")

    def get_prefill_actor(self, replica_uid: str) -> xo.ActorRefType["ModelActor"]:
        """获取指定的 Prefill Actor"""
        return self._prefill_replicas.get(replica_uid)

    def get_decode_actor(self, replica_uid: str) -> xo.ActorRefType["ModelActor"]:
        """获取指定的 Decode Actor"""
        return self._decode_replicas.get(replica_uid)

    def has_prefill_replica(self, replica_uid: str) -> bool:
        """检查 Prefill 副本是否存在"""
        return replica_uid in self._prefill_replicas

    def has_decode_replica(self, replica_uid: str) -> bool:
        """检查 Decode 副本是否存在"""
        return replica_uid in self._decode_replicas

    def get_all_replica_uids(self) -> dict:
        """获取所有副本 UID"""
        return {
            "prefill": list(self._prefill_replicas.keys()),
            "decode": list(self._decode_replicas.keys()),
        }

    def __repr__(self) -> str:
        return f"PDModelActor(Prefill: {len(self._prefill_replicas)}, Decode: {len(self._decode_replicas)})"

    async def decrease_serve_count(self):
        # The stream wrapper releases its selected decode replica's slot.
        # API callers still invoke this compatibility method on the router.
        pass

    def _start_request(self, request_id: str) -> _PDRequest:
        owner = _PDRequest()
        self._request_set.add(request_id)
        self._request_owners[request_id] = owner
        return owner

    def _claim_cleanup(self, request_id: str, owner: Optional[_PDRequest]) -> bool:
        current = self._request_owners.get(request_id)
        # None matches only a legacy request without an owner.
        if current is _RELEASING or current is not owner:
            return False
        # Keep the ID reserved until all backend calls addressed by ID have drained.
        self._request_set.add(request_id)
        self._request_owners[request_id] = _RELEASING
        return True

    @log_async(logger=logger)
    async def free_prefill_model_cache(self, request_id: str):
        """Handle legacy ID-only unpin callbacks.

        This router never registers an unpin handler. A delayed callback
        cannot identify the owner of a new request that reused the ID.
        """
        if request_id in self._request_set:
            await self._finish_request(request_id, None)

    def _complete_handoff(self, request_id: str, owner: _PDRequest) -> None:
        # Mark success before awaiting stream teardown, which can race with abort.
        if self._request_owners.get(request_id) is owner:
            self._direct_transfers.pop(request_id, None)

    async def _finish_request(
        self, request_id: str, owner: Optional[_PDRequest]
    ) -> None:
        if self._claim_cleanup(request_id, owner):
            await self._release_request(request_id)

    async def _release_request(self, request_id: str) -> None:
        pair = self._pd_load.pop(request_id, None)
        if pair is not None:
            prefill, decode, prefilling = pair
            if prefilling:
                _release_load(self._prefill_load, prefill)
            _release_load(self._decode_load, decode)
        trt_prefill = self._trt_prefill_requests.pop(request_id, None)
        handoff = self._direct_transfers.pop(request_id, None)
        try:
            if trt_prefill is not None:
                try:
                    await actor_call(trt_prefill, "release_trt_pd_request", request_id)
                except Exception:
                    logger.warning(
                        "Failed to release TRT-LLM P/D source", exc_info=True
                    )
        finally:
            try:
                await self._abandon_handoff(handoff)
            finally:
                self._request_owners.pop(request_id, None)
                self._request_set.discard(request_id)

    async def _abandon_handoff(self, handoff: Optional[dict]) -> None:
        if handoff:
            try:
                if handoff.get("engine") in ("sglang", "mlx"):
                    ref = await xo.actor_ref(
                        address=handoff["address"], uid=handoff["uid"]
                    )
                    if handoff.get("mode") in ("gpu", "host"):
                        if handoff.get("heterogeneous"):
                            try:
                                source = await ref.source(handoff["room"])
                            except RuntimeError:
                                source = None
                            if source:
                                sender = await xo.actor_ref(
                                    address=source["address"],
                                    uid=source.get("uid")
                                    or f"{CROSS_ENGINE_TRANSFER_ACTOR_UID}-{source['rank']}",
                                )
                                await sender.abort(handoff["room"])
                        await ref.release(handoff["room"])
                    else:
                        await ref.release_handoff(handoff["ticket"])
                elif handoff.get("ticket"):
                    await self._abandon_vllm_handoff(handoff)
            except Exception:
                logger.warning("Failed to abandon Xavier handoff", exc_info=True)

    @staticmethod
    async def _abandon_vllm_handoff(handoff):
        from ..model.llm.vllm.xavier.transfer import TransferActor

        ref = await xo.actor_ref(
            address=handoff["address"],
            uid=f"{TransferActor.default_uid()}-{handoff['rank']}",
        )
        # D owns claimed tickets until its writes drain. Only reclaim
        # a handoff that was never accepted by D (router failure/abort).
        await ref.abandon_direct_gpu_v1(handoff["ticket"])

    async def is_vllm_backend(self):
        return True

    async def get_limit_mm_per_prompt(self) -> Optional[Dict[str, int]]:
        # P/D scheduling does not bind this API-side call to the later prefill
        # and decode replicas, so keep the conservative compatibility limits.
        return {"image": 2, "video": 2, "audio": 2}

    @staticmethod
    def _count_multimodal_items(messages: List[Dict], item_type: str) -> int:
        count = 0
        keys = {item_type, f"{item_type}_url"}
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in keys or any(key in part for key in keys):
                    count += 1
        return count

    @classmethod
    def _enforce_multimodal_limits(
        cls, messages: List[Dict], limits: Optional[Dict[str, int]]
    ) -> None:
        for item_type, limit in (limits or {}).items():
            if type(limit) is not int or limit < 0:
                continue
            count = cls._count_multimodal_items(messages, item_type)
            if count > limit:
                raise ValueError(
                    f"At most {limit} {item_type}(s) may be provided in one prompt; "
                    f"received {count}."
                )

    async def _get_multimodal_limit_policy(self) -> Dict[str, Any]:
        fallback = {"image": 2, "video": 2, "audio": 2}
        policies: List[Optional[Dict[str, int]]] = []
        try:
            for replica in self._decode_replicas.values():
                policy = await actor_call(replica, "get_explicit_limit_mm_per_prompt")
                policies.append(policy if isinstance(policy, dict) else None)
        except Exception:
            logger.error(
                "Failed to read P/D multimodal deployment limits; rejecting "
                "the request before generation.",
                exc_info=True,
            )
            raise

        limits = dict(fallback)
        explicit_modalities = {
            modality for policy in policies if policy is not None for modality in policy
        }
        for modality in explicit_modalities:
            candidates = [
                policy.get(modality, fallback.get(modality, 2))
                for policy in policies
                if policy is not None
            ]
            candidates.extend(
                fallback.get(modality, 2) for policy in policies if policy is None
            )
            if candidates:
                limits[modality] = min(candidates)
        consistent_explicit = bool(
            policies
            and policies[0] is not None
            and all(policy == policies[0] for policy in policies[1:])
        )
        if explicit_modalities and not consistent_explicit:
            logger.warning(
                "P/D replicas report inconsistent multimodal deployment limits; "
                "using the conservative per-modality minimum."
            )
        return {
            "mode": "explicit_limit" if consistent_explicit else "compat_fallback",
            "limits": limits,
        }

    async def preflight_multimodal_request(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ) -> Any:
        # Accurate counting is only safe when counting and generation use the
        # same loaded engine instance. Current P/D routing cannot guarantee that,
        # but a representative decode replica can still validate media and
        # reject deterministic input/context errors before an API stream starts.
        if not self._decode_replicas:
            from .model import ModelNotReadyError

            raise ModelNotReadyError("No decode replicas available")

        representative = next(iter(self._decode_replicas.values()))
        representative_result = await actor_call(
            representative,
            "preflight_multimodal_request",
            messages,
            generate_config,
        )
        parsed_representative = representative_result
        if isinstance(representative_result, (str, bytes)):
            try:
                parsed_representative = json.loads(representative_result)
            except (TypeError, ValueError):
                # Let the API reject the malformed response as an internal error.
                return representative_result
        if not isinstance(parsed_representative, dict):
            return representative_result
        if "_xinference_error" in parsed_representative:
            return representative_result

        # Discard the representative's dynamic token budget. The later P/D
        # generation may use a different replica, so only the validation result
        # is portable across the routing decision.
        policy = await self._get_multimodal_limit_policy()
        return {
            **policy,
            "input_tokens": None,
            "max_model_len": None,
            "effective_max_tokens": None,
        }

    async def get_reasoning_capabilities(self) -> Dict[str, bool]:
        for replica in self._decode_replicas.values():
            result = await actor_call(replica, "get_reasoning_capabilities")
            if isinstance(result, (str, bytes)):
                result = json.loads(result)
            if (
                not isinstance(result, dict)
                or result.get("supports_thinking_budget") is not True
            ):
                return {"supports_thinking_budget": False}
        return {"supports_thinking_budget": bool(self._decode_replicas)}

    @rpc_context
    async def supports_chat_priority(self) -> bool:
        prefill = self._prefill_replicas.copy()
        decode = self._decode_replicas.copy()
        if not prefill or not decode:
            return False
        results = await asyncio.gather(
            *(
                actor_call(replica, "supports_chat_priority")
                for replica in (*prefill.values(), *decode.values())
            ),
            return_exceptions=True,
        )
        return (
            all(result is True for result in results)
            and prefill == self._prefill_replicas
            and decode == self._decode_replicas
        )

    @log_async(logger=logger)
    async def prepare_reasoning_request(self, generate_config: Dict):
        if not self._decode_replicas:
            from .model import ModelNotReadyError

            raise ModelNotReadyError("No decode replicas available")
        # Every possible decoder must support the requested budget. Native
        # sampling fields are applied again by the selected decoder at generation.
        # Include the decode role without a transfer, which is created at dispatch.
        decode_config = {
            **generate_config,
            "_pd_kv_transfer_params": {"do_remote_prefill": True},
        }
        for replica in self._decode_replicas.values():
            result = await actor_call(
                replica, "prepare_reasoning_request", decode_config
            )
            if isinstance(result, (str, bytes)):
                result = json.loads(result)
            if not isinstance(result, dict) or "error" in result:
                return result
        return copy.deepcopy(generate_config)

    @log_async(logger=logger)
    async def prepare_anthropic_request(
        self, messages: List[Dict], generate_config: Dict
    ):
        if is_forced_tool_choice(generate_config):
            raise NotImplementedError(
                "Forced tool choice is not supported for P/D models"
            )
        if not self._decode_replicas:
            from .model import ModelNotReadyError

            raise ModelNotReadyError("No decode replicas available")
        has_requested_max_tokens = "max_tokens" in generate_config
        requested_max_tokens = generate_config.get("max_tokens")
        replica = next(iter(self._decode_replicas.values()))
        prepared_result = await actor_call(
            replica, "prepare_anthropic_request", messages, generate_config
        )
        prepared = prepared_result
        if isinstance(prepared_result, (str, bytes)):
            try:
                prepared = json.loads(prepared_result)
            except (TypeError, ValueError):
                return prepared_result
        if not isinstance(prepared, dict) or "_xinference_error" in prepared:
            return prepared_result

        prepared_messages = prepared.get("messages")
        if not isinstance(prepared_messages, list):
            return prepared_result
        media_counts = {
            item_type: self._count_multimodal_items(prepared_messages, item_type)
            for item_type in ("image", "video", "audio")
        }
        if any(media_counts.values()):
            policy = await self._get_multimodal_limit_policy()
            self._enforce_multimodal_limits(prepared_messages, policy.get("limits"))

            # A representative replica may derive a dynamic output budget while
            # preparing Anthropic messages. The later P/D generation can select a
            # different replica, so preserve the caller's original budget instead.
            prepared_config = prepared.get("generate_config")
            if isinstance(prepared_config, dict):
                if has_requested_max_tokens:
                    prepared_config["max_tokens"] = requested_max_tokens
                else:
                    prepared_config.pop("max_tokens", None)

        if isinstance(prepared_result, bytes):
            return json.dumps(prepared).encode()
        if isinstance(prepared_result, str):
            return json.dumps(prepared)
        return prepared

    @log_async(logger=logger)
    async def get_anthropic_capabilities(self):
        if not self._decode_replicas:
            from .model import ModelNotReadyError

            raise ModelNotReadyError("No decode replicas available")
        replica = next(iter(self._decode_replicas.values()))
        return await actor_call(replica, "get_anthropic_capabilities")

    @log_async(logger=logger)
    async def count_tokens(
        self, messages: List[Dict], generate_config: Optional[Dict] = None
    ):
        if not self._decode_replicas:
            from .model import ModelNotReadyError

            raise ModelNotReadyError("No decode replicas available")
        replica = next(iter(self._decode_replicas.values()))
        return await actor_call(replica, "count_tokens", messages, generate_config)

    def _select_pair(self):
        """Use round robin for ties. No RPC between the ID check and claim."""
        assert self._prefill_policy is not None and self._decode_policy is not None
        prefill = self._prefill_policy.schedule()
        decode = self._decode_policy.schedule()
        if (
            not XINFERENCE_PD_LOAD_ROUTING
            or self._scheduling_policy is not RoundRobinSchedulingPolicy
            or not self._pd_load
        ):
            return prefill, decode
        # Keep the round-robin choice first so it wins ties. Only inspect the
        # replicas, regardless of how many streams are still decoding.
        return (
            min(
                (prefill, *self._prefill_replicas.values()),
                key=self._prefill_load.__getitem__,
            ),
            min(
                (decode, *self._decode_replicas.values()),
                key=self._decode_load.__getitem__,
            ),
        )

    def _record_pair(self, request_id, prefill, decode):
        if not XINFERENCE_PD_LOAD_ROUTING:
            return
        # This router has no per-replica cache probe. Raw prompt characters
        # do not measure prefill work. Count unfinished phases independently.
        self._pd_load[request_id] = (prefill, decode, 1)
        self._prefill_load[prefill] += 1
        self._decode_load[decode] += 1

    def _prefill_done(self, request_id, prefill, decode):
        if self._pd_load.get(request_id) == (prefill, decode, 1):
            self._pd_load[request_id] = (prefill, decode, 0)
            _release_load(self._prefill_load, prefill)

    async def _infer(self, method, inputs, *args, **kwargs):
        if not self._prefill_policy or not self._decode_policy:
            from .model import ModelNotReadyError

            raise ModelNotReadyError(
                "Both prefill and decode replicas must be available"
            )
        kwargs = dict(kwargs)
        request_id = str(kwargs.get("request_id") or uuid.uuid4().hex)
        kwargs["request_id"] = request_id
        if request_id in self._request_set:
            raise RequestIdConflictError(f"Request {request_id} is already running")
        if "generate_config" in kwargs:
            if args:
                raise TypeError("Generation config supplied twice")
            args = (kwargs.pop("generate_config"),)
        if args and args[0] is not None and not isinstance(args[0], dict):
            raise TypeError("Generation config must be a dict or None")
        if args and args[0] and args[0].get("n", 1) != 1:
            # Handoff leases cover one decoder, not parallel sampling children.
            raise InvalidModelRequestError("PD KV handoff currently requires n=1")
        if self._model_engine == "heterogeneous":
            config = (args[0] if args else {}) or {}
            if self._mlx_prefill and any(
                parameters.get(key) is not None
                for parameters in (config, kwargs.get("raw_params") or {})
                for key in ("min_p", "presence_penalty", "frequency_penalty", "seed")
            ):
                raise InvalidModelRequestError(
                    "MLX cross-engine prefill does not support min_p, presence_penalty, frequency_penalty or seed"
                )
            if (
                any(
                    config.get(key) is not None and config.get(key) is not False
                    for key in ("logprobs", "prompt_logprobs")
                )
                or any(
                    config.get(key)
                    for key in (
                        "top_logprobs",
                        "return_logprob",
                        "top_logprobs_num",
                        "guided_json",
                        "guided_regex",
                        "guided_choice",
                        "guided_grammar",
                        "guided_json_object",
                        "structured_outputs",
                        "json_schema",
                        "regex",
                        "ebnf",
                    )
                )
                or (
                    isinstance(config.get("response_format"), dict)
                    and config["response_format"].get("type")
                    in ("json_object", "json_schema")
                )
            ):
                raise InvalidModelRequestError(
                    "Cross-engine PD does not yet transfer structured sampling or logprobs"
                )
        if self._model_engine in ("sglang", "heterogeneous"):
            return await self._infer_sglang(method, inputs, args, kwargs, request_id)
        prefill, decode = self._select_pair()
        logger.debug(
            "PD route: request=%s prefill=%s decode=%s backend=%s",
            request_id,
            prefill.uid,
            decode.uid,
            self._transport_backend,
        )
        prefill_args = list(copy.deepcopy(args))
        if not prefill_args or prefill_args[0] is None:
            prefill_args = [{}] + prefill_args[1:]
        prefill_args[0]["max_tokens"] = 1
        prefill_args[0]["stream"] = False
        prefill_args[0]["n"] = 1
        prefill_args[0]["_pd_kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
        }
        prefill_kwargs = copy.deepcopy(kwargs)
        if isinstance(prefill_kwargs.get("raw_params"), dict):
            prefill_kwargs["raw_params"].update(max_tokens=1, stream=False)
        owner = self._start_request(request_id)
        self._record_pair(request_id, prefill, decode)
        if self._model_engine == "trt-llm":
            self._trt_prefill_requests[request_id] = prefill
        prefill_start = time.perf_counter()
        try:
            result = await actor_call(
                prefill, method, inputs, *prefill_args, **prefill_kwargs
            )
            if hasattr(result, "__aiter__"):
                async for _ in result:
                    pass
            logger.debug(
                "PD prefill complete: request=%s backend=%s elapsed_s=%.6f",
                request_id,
                self._transport_backend,
                time.perf_counter() - prefill_start,
            )
            payload = json.loads(result) if isinstance(result, (bytes, str)) else result
            transfer = (
                payload.get("_pd_kv_transfer_params")
                if isinstance(payload, dict)
                else None
            )
            handoff = None
            if self._direct_handoff and isinstance(transfer, dict):
                handoff = (
                    transfer.get("xavier_direct")
                    or transfer.get("sglang_xavier")
                    or transfer.get("mlx_xavier")
                )
            if (
                self._request_owners.get(request_id) is not owner
                or request_id not in self._request_set
            ):
                # A cancelled prefill can still return its own unclaimed ticket.
                await self._abandon_handoff(handoff)
                raise asyncio.CancelledError(f"PD request {request_id} was aborted")
            self._prefill_done(request_id, prefill, decode)
            if handoff:
                self._direct_transfers[request_id] = handoff
            if not isinstance(transfer, dict) or not transfer.get("do_remote_prefill"):
                raise RuntimeError("PD prefill did not return KV transfer metadata")
            if self._direct_handoff:
                from ..model.llm.xavier.pd_contract import validate_handoff_scope

                validate_handoff_scope(
                    handoff or {}, (prefill_args[0] or {}).get("cache_salt")
                )
            decode_args = list(copy.deepcopy(args))
            if not decode_args or decode_args[0] is None:
                decode_args = [{}] + decode_args[1:]
            decode_args[0]["_pd_kv_transfer_params"] = transfer
            args = tuple(decode_args)
            result = await actor_call(
                decode,
                method,
                inputs,
                *args,
                _rpc_operation_request_id=request_id,
                **kwargs,
            )
        except BaseException:
            await self._finish_request(request_id, owner)
            raise
        if not hasattr(result, "__aiter__"):
            # A successful D response has already completed its handoff.
            self._complete_handoff(request_id, owner)
            await self._finish_request(request_id, owner)
            return result

        async def stream():
            try:
                yield None
                async for chunk in result:
                    yield chunk
                self._complete_handoff(request_id, owner)
            finally:
                try:
                    if hasattr(result, "aclose"):
                        await result.aclose()
                    elif hasattr(result, "destroy"):
                        await result.destroy()
                finally:
                    try:
                        await actor_call(
                            decode,
                            "decrease_serve_count",
                            _rpc_operation_request_id=request_id,
                        )
                    finally:
                        await self._finish_request(request_id, owner)

        return await _own_stream(stream(), owner)

    async def _infer_sglang(self, method, inputs, args, kwargs, request_id):
        """Native SGLang owns live P/D slots until the selected transport drains."""
        prefill, decode = self._select_pair()
        native = self._transport_backend == "nixl"
        bootstrap = (
            self._sglang_bootstrap[
                next(
                    uid for uid, ref in self._prefill_replicas.items() if ref == prefill
                )
            ]
            if native
            else dict(address=self.address, uid=f"xavier-cache-{self._model_uid}")
        )
        handoff = dict(
            engine="sglang",
            mode="nixl" if native else self._handoff_mode,
            room=uuid.uuid4().int % (2**63 - 1) + 1,
            **bootstrap,
        )
        from ..cache_isolation import cache_scope

        scope = cache_scope((args[0] or {}).get("cache_salt") if args else None)
        if scope is not None:
            handoff["cache_scope"] = scope
        if self._model_engine == "heterogeneous":
            handoff["heterogeneous"] = True
        transfer_key = "sglang_nixl" if native else "sglang_xavier"
        prefill_args = list(copy.deepcopy(args)) or [{}]
        prefill_args[0] = dict(prefill_args[0] or {})
        prefill_args[0].update(
            max_tokens=1,
            stream=False,
            n=1,
            _pd_kv_transfer_params={"do_remote_decode": True, transfer_key: handoff},
        )
        decode_args = list(copy.deepcopy(args)) or [{}]
        decode_args[0] = dict(decode_args[0] or {})
        decode_args[0]["_pd_kv_transfer_params"] = {
            "do_remote_prefill": True,
            transfer_key: handoff,
        }
        prefill_kwargs = copy.deepcopy(kwargs)
        if isinstance(prefill_kwargs.get("raw_params"), dict):
            prefill_kwargs["raw_params"].update(max_tokens=1, stream=False)
        owner = self._start_request(request_id)
        if not native:
            self._direct_transfers[request_id] = handoff
        if any(
            self._prefill_replicas.get(uid) == prefill
            for uid in self._trt_prefill_replicas
        ):
            self._trt_prefill_requests[request_id] = prefill
        self._record_pair(request_id, prefill, decode)

        async def run_prefill():
            try:
                return await actor_call(
                    prefill, method, inputs, *prefill_args, **prefill_kwargs
                )
            finally:
                if self._request_owners.get(request_id) is owner:
                    self._prefill_done(request_id, prefill, decode)

        p_task = asyncio.create_task(run_prefill())
        d_task = asyncio.create_task(
            actor_call(
                decode,
                method,
                inputs,
                *decode_args,
                _rpc_operation_request_id=request_id,
                **kwargs,
            )
        )
        result = None

        async def close_decode_stream():
            try:
                if hasattr(result, "aclose"):
                    await result.aclose()
                elif hasattr(result, "destroy"):
                    await result.destroy()
            finally:
                await actor_call(
                    decode,
                    "decrease_serve_count",
                    _rpc_operation_request_id=request_id,
                )

        async def stop():
            claimed = self._claim_cleanup(request_id, owner)
            try:
                if claimed:
                    # Drain GPU work before reclaiming source or destination slots.
                    await asyncio.gather(
                        *(
                            actor_call(
                                replica,
                                "abort_request",
                                request_id,
                                30,
                                _rpc_operation_request_id=request_id,
                            )
                            for replica in (prefill, decode)
                        ),
                        return_exceptions=True,
                    )
            finally:
                p_task.cancel()
                d_task.cancel()
                try:
                    await asyncio.gather(p_task, d_task, return_exceptions=True)
                finally:
                    if claimed:
                        await self._release_request(request_id)

        try:
            await asyncio.wait({p_task, d_task}, return_when=asyncio.FIRST_COMPLETED)
            if p_task.done():
                await p_task
            result = await d_task
            if not hasattr(result, "__aiter__"):
                await p_task
                self._complete_handoff(request_id, owner)
                await self._finish_request(request_id, owner)
                return result
        except BaseException:
            await stop()
            # The decode RPC can transfer stream ownership before the prefill
            # task fails, including when both tasks finish in the same turn.
            if d_task.done() and not d_task.cancelled() and d_task.exception() is None:
                result = d_task.result()
                if hasattr(result, "__aiter__"):
                    try:
                        await close_decode_stream()
                    except Exception:
                        logger.warning(
                            "Failed to close SGLang decode stream", exc_info=True
                        )
            raise

        async def stream():
            completed = False
            next_chunk = None
            try:
                yield None
                iterator = result.__aiter__()
                while True:
                    next_chunk = asyncio.create_task(anext(iterator))
                    if not p_task.done():
                        await asyncio.wait(
                            {p_task, next_chunk}, return_when=asyncio.FIRST_COMPLETED
                        )
                    if p_task.done():
                        await p_task
                    try:
                        chunk = await next_chunk
                    except StopAsyncIteration:
                        break
                    # Native D output follows GPU transfer completion.
                    await p_task
                    yield chunk
                await p_task
                completed = True
                self._complete_handoff(request_id, owner)
            finally:
                if next_chunk is not None:
                    next_chunk.cancel()
                    await asyncio.gather(next_chunk, return_exceptions=True)
                try:
                    await close_decode_stream()
                finally:
                    if completed:
                        await self._finish_request(request_id, owner)
                    else:
                        await stop()

        return await _own_stream(stream(), owner)

    @_pd_generator
    # _infer enters the stream's RPC-context wrapper before handing it off.
    # A second, unstarted wrapper would hide its cleanup from destroy().
    @log_async(logger=logger, wrap_result=False)
    async def generate(self, prompt: str, *args, **kwargs):
        return await self._infer("generate", prompt, *args, **kwargs)

    @_pd_generator
    @log_async(logger=logger, wrap_result=False)
    async def chat(self, messages, *args, **kwargs):
        return await self._infer("chat", messages, *args, **kwargs)

    async def decision(self, payload: Dict, request_id: str) -> bytes:
        raise NotImplementedError(
            "Decision inference is unavailable for prefill/decode deployments"
        )

    @rpc_context
    def supports_execution_handle(self) -> bool:
        return False

    @log_async(logger=logger)
    async def abort_request(self, request_id, block_duration=30, stream_uid=None):
        owner = self._request_owners.get(request_id)
        if stream_uid is not None:
            stream = self._generators.get(stream_uid)
            if (
                owner is None
                or owner.stream_ref is None
                or stream is None
                or owner.stream_ref() is not stream
            ):
                return "NO_OP"
        if not self._claim_cleanup(request_id, owner):
            return "NOT_FOUND"
        try:
            results = await asyncio.gather(
                *[
                    actor_call(
                        model,
                        "abort_request",
                        request_id,
                        block_duration,
                        _rpc_operation_request_id=request_id,
                    )
                    for model in [
                        *self._prefill_replicas.values(),
                        *self._decode_replicas.values(),
                    ]
                ],
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return "DONE" if "DONE" in results else "NOT_FOUND"
        finally:
            await self._release_request(request_id)

    async def get_pd_info(self):
        """获取PD分离信息"""
        return {
            "model_uid": self._model_uid,
            "transport_backend": self._transport_backend,
            "prefill_count": len(self._prefill_replicas),
            "decode_count": len(self._decode_replicas),
            "prefill_replica_uids": list(self._prefill_replicas.keys()),
            "decode_replica_uids": list(self._decode_replicas.keys()),
            "prefill_policy": str(self._prefill_policy),
            "decode_policy": str(self._decode_policy),
        }
