"""LLM management adapters. Import backend libraries only in model processes."""

import asyncio
import inspect
import os
import threading
import uuid
from pathlib import Path

import aiohttp

from ...constants import XINFERENCE_HOME
from ...core.engine_control import EngineControlError


class EngineControls:
    name: str
    caches: tuple[str, ...] = ("prefix",)
    profile_options: tuple[str, ...] = ("output_dir", "activities", "num_steps")
    profiling = True
    auto_stop = True

    def __init__(self, model):
        self.model = model
        self.engine = model._engine
        if self.engine is None:
            raise RuntimeError("Engine not ready")

    @property
    def requires_stop(self) -> bool:
        return (
            getattr(self.model, "_control_profile_engine", None) is self.engine
            and self.model._control_profile_manual
        )

    def capabilities(self):
        return dict(
            requires_stop=self.requires_stop,
            cache_types=list(self.caches),
            profiling=self.profiling,
            profile_options=list(self.profile_options) if self.profiling else [],
        )

    async def run(self, operation, options):
        if operation == "flush_cache":
            kind = options.get("cache_type", "prefix")
            if kind not in self.caches:
                raise EngineControlError(f"{self.name} cannot flush {kind} cache")
            if await self.flush(kind) is False:
                raise EngineControlError("Engine declined the reset. Retry when idle")
            return {"cache_type": kind}
        if not self.profiling:
            raise EngineControlError(
                getattr(
                    self,
                    "unavailable",
                    f"Profiling is unavailable on this {self.name} engine",
                )
            )
        if operation == "stop_profile":
            if getattr(self.model, "_control_profile_engine", None) is not self.engine:
                raise EngineControlError("No open profile on this replica")
            export = await self.stop()
            self.model._control_profile_engine = None
            if export is not None:
                await asyncio.to_thread(export)
            return {}
        if operation != "start_profile":
            raise EngineControlError("Unknown engine control")
        if self.requires_stop:
            raise EngineControlError("A profile is already active on this replica")
        extra = options.keys() - set(self.profile_options)
        if extra:
            raise EngineControlError(f"Unsupported profile options: {sorted(extra)}")
        params = options.copy()
        if "output_dir" in self.profile_options:
            root = Path(XINFERENCE_HOME) / "profiles"
            # The caller supplies a label, never an absolute worker path.
            parent = root / params.get("output_dir", "default")
            if root.is_symlink() or parent.is_symlink():
                raise EngineControlError("Invalid trace directory")
            directory = parent / uuid.uuid4().hex
            directory.mkdir(parents=True, mode=0o700)
            params["output_dir"] = str(directory)
        try:
            await self.start(params)
        except (
            asyncio.TimeoutError,
            ConnectionError,
            aiohttp.ServerConnectionError,
        ) as exc:
            # An HTTP start can reach the scheduler even when the response
            # is lost. Permit a stop, but do not block a future start.
            self.model._control_profile_engine = self.engine
            self.model._control_profile_manual = False
            raise EngineControlError(
                "Profile start outcome unknown. Try stop_profile"
            ) from exc
        except Exception:
            if "output_dir" in params:
                # Only remove an empty directory created by this request.
                try:
                    Path(params["output_dir"]).rmdir()
                except OSError:
                    pass
            raise
        manual = not (self.auto_stop and "num_steps" in params)
        # A bounded profile may still be running when inference goes idle.
        # Let the engine arbitrate an early stop or a subsequent start.
        self.model._control_profile_engine = self.engine
        self.model._control_profile_manual = manual
        return dict(requires_stop=manual, output_dir=params.get("output_dir"))

    async def flush(self, kind):
        raise NotImplementedError

    async def start(self, params):
        raise NotImplementedError

    async def stop(self):
        raise NotImplementedError


class VLLMControls(EngineControls):
    name = "vLLM"
    auto_stop = False
    unavailable = "Enable vLLM profiling at model launch with profiler_config"

    def __init__(self, model):
        super().__init__(model)
        self.caches = tuple(
            k
            for k in ("prefix", "mm", "encoder")
            if callable(getattr(self.engine, f"reset_{k}_cache", None))
        )
        config = getattr(
            getattr(self.engine, "vllm_config", None), "profiler_config", None
        )
        # Legacy AsyncLLM exposes a nullable profiler instead of a config.
        enabled = (
            bool(config.profiler)
            if config is not None
            else getattr(self.engine, "profiler", True) is not None
        )
        self.profiling = (
            enabled
            and callable(getattr(self.engine, "start_profile", None))
            and callable(getattr(self.engine, "stop_profile", None))
        )
        self.profile_options = ()
        if (
            self.profiling
            and "max_iterations"
            in inspect.signature(self.engine.start_profile).parameters
        ):
            self.profile_options = ("num_steps",)

    async def flush(self, kind):
        # Never preempt live requests or reset a shared connector implicitly.
        return await getattr(self.engine, f"reset_{kind}_cache")()

    async def start(self, params):
        kwargs = {"max_iterations": params["num_steps"]} if params else {}
        await self.engine.start_profile(**kwargs)

    async def stop(self):
        await self.engine.stop_profile()


class SGLangControls(EngineControls):
    name = "SGLang"
    unavailable = "This SGLang runtime requires admin_api_key at model launch"

    def __init__(self, model):
        super().__init__(model)
        self.admin = (self.model._model_config or {}).get("admin_api_key") or os.getenv(
            "SGLANG_ADMIN_API_KEY"
        )
        if not self.admin:
            try:
                from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
            except ImportError:
                # Older runtimes do not use the route authorization table.
                return
            self.profiling = AUTH_LEVELS.get("/start_profile") != AuthLevel.ADMIN_FORCE

    async def _post(self, path, payload=None):
        headers = (
            {"Authorization": f"Bearer {self.admin}"}
            if self.admin
            else self.model._engine_headers()
        )
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=110)
        ) as session:
            async with session.post(
                self.engine.url + path,
                headers=headers,
                json=payload,
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise EngineControlError(
                        f"SGLang {path} returned HTTP {response.status}"
                    )
                if response.content_type == "application/json":
                    result = await response.json()
                    if result is False or (
                        isinstance(result, dict) and result.get("success") is False
                    ):
                        raise EngineControlError(f"SGLang declined {path}")

    async def flush(self, kind):
        await self._post("/flush_cache")

    async def start(self, params):
        # SGLang defaults to collecting Python stacks even on idle scheduler
        # iterations. While another replica exports its trace this can exhaust
        # host memory. Keep CPU operators and GPU kernels without those stacks
        # or the tensor references retained by shape recording.
        await self._post(
            "/start_profile", dict(params, with_stack=False, record_shapes=False)
        )

    async def stop(self):
        await self._post("/stop_profile")


class TRTControls(EngineControls):
    name = "TRT-LLM"

    def __init__(self, model):
        super().__init__(model)
        self.executor = getattr(getattr(self.engine, "_executor", None), "engine", None)
        self.public_reset = callable(getattr(self.engine, "reset_prefix_cache", None))
        self.native = callable(
            getattr(self.engine, "start_profile", None)
        ) and callable(getattr(self.engine, "stop_profile", None))
        # A local PyExecutor exists only for a single-process engine. Do not
        # attempt to reset just rank zero of an MPI-backed replica.
        local = callable(getattr(self.executor, "control_action", None))
        if not self.public_reset and not (
            local and callable(getattr(self.executor, "reset_prefix_cache", None))
        ):
            self.caches = ()
        if self.native:
            arguments = inspect.signature(self.engine.start_profile).parameters
            self.profile_options = tuple(
                k for k in self.profile_options if k in arguments
            )
        else:
            self.profiling = (
                local
                and isinstance(
                    getattr(self.executor, "control_request_barrier", None),
                    threading.Event,
                )
                and not os.getenv("TLLM_PROFILE_START_STOP")
            )
            self.profile_options = ("output_dir", "activities")

    async def flush(self, kind):
        if self.public_reset:
            return await asyncio.to_thread(self.engine.reset_prefix_cache)
        if self.model._requests:
            raise EngineControlError("TRT-LLM is busy")

        def reset():
            executor = self.executor
            with executor.control_action():
                # The last Xavier send may have completed after the executor
                # went idle. Poll under the scheduler barrier, just as the
                # next batch would. Only the connector may release its pins.
                if getattr(executor, "ctx_in_transmission_requests", None):
                    pd = getattr(self.model, "_pd", None)
                    poll = getattr(executor, "_kv_connector_terminate_requests", None)
                    if (
                        getattr(pd, "backend", None) == "xavier"
                        and pd.role == "prefill"
                        and callable(poll)
                    ):
                        poll()
                    if executor.ctx_in_transmission_requests:
                        raise EngineControlError("TRT-LLM is transferring KV pages")
                return executor.reset_prefix_cache()

        return await asyncio.to_thread(reset)

    async def start(self, params):
        if self.native:
            await asyncio.to_thread(self.engine.start_profile, **params)
        else:
            from .trt_llm.profiling import prepare_profiler, start_profile

            prepare_profiler(self.executor, params.get("activities"))
            await asyncio.to_thread(start_profile, self.executor, **params)

    async def stop(self):
        if self.native:
            await asyncio.to_thread(self.engine.stop_profile)
        else:
            from .trt_llm.profiling import stop_profile

            return await asyncio.to_thread(stop_profile, self.executor)
