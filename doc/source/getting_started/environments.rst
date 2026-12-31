.. _environments:

======================
Environments Variables
======================

XINFERENCE_ENDPOINT
~~~~~~~~~~~~~~~~~~~~
Endpoint of Xinference, used to connect to Xinference service.
Default value is http://127.0.0.1:9997 , you can get it through logs.

.. _actor_transport_authentication:

XOSCAR_AUTH_KEY
~~~~~~~~~~~~~~~
Shared secret for Xoscar actor transport authentication, supported by Xoscar
0.12.0 and later. Unset or empty keeps the legacy unauthenticated transport;
upgrading alone does not enable protection. HTTP API authentication does not
protect actor ports. See the `security advisory
<https://github.com/xorbitsai/xoscar/security/advisories/GHSA-mmvj-m246-m9vf>`_.

Generate one random secret per deployment with the following command. Distribute
the same value through your secret-management system before starting
``xinference-local``, ``xinference-supervisor``, every ``xinference-worker``,
and any direct Xoscar actor clients. Child processes, including model virtual
environments, inherit the variable. HTTP clients do not need this secret.

.. code-block:: bash

   python -c "import secrets; print(secrets.token_hex(32))"
   export XOSCAR_AUTH_KEY='<same-random-deployment-secret>'

Upgrade all actor peers to Xoscar 0.12.0 or later before enabling the key, then
coordinate a restart with the same key on every peer. Keyed and unkeyed peers
cannot communicate; there is no automatic downgrade or mixed-mode rolling
upgrade. Key rotation also requires a coordinated restart. For ``docker run``,
pass the exported variable with ``-e XOSCAR_AUTH_KEY``; for Kubernetes, inject
the same Secret into each server container's environment.

Socket and UCX messages are authenticated before deserialization. Anyone holding
the key is a trusted peer with Python execution privileges. Deployment
administrators must restrict actor ports to intended cluster peers. Authentication
does not encrypt traffic or prevent replay; authenticated GPU transfers stage
device buffers in host memory for hashing and add CPU and host-memory overhead.

XINFERENCE_TRUST_REMOTE_CODE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CosyVoice configurations can execute Python code while loading. Built-in models downloaded from their registered model hub remain supported. Loading a custom CosyVoice model or overriding its local model path requires ``XINFERENCE_TRUST_REMOTE_CODE=1`` on the worker before startup. Enable this only for model sources you trust.

XINFERENCE_MODEL_REGISTER_ROOTS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

LLM auto-registration reads files only under ``XINFERENCE_MODEL_DIR`` and ``XINFERENCE_CACHE_DIR`` by default. Configure additional directories in the server environment with this variable, separated by ``:`` on Unix or ``;`` on Windows. Referenced files and symbolic-link targets must also lie under an allowed directory. For Hugging Face caches, allow the repository root containing both snapshots and blobs.

XINFERENCE_FLEXIBLE_LAUNCHERS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The shipped Flexible launchers remain available. Permit additional launchers by listing their exact dotted names in this comma-separated variable before starting workers. Allowlisted launchers execute Python code with worker privileges; add only trusted implementations.

XINFERENCE_MODEL_SRC
~~~~~~~~~~~~~~~~~~~~~
Modelhub used for downloading models. Options are "huggingface", "modelscope"
and "auto". When unset or set to "auto", Xinference probes whether the Hugging
Face endpoint (including ``HF_ENDPOINT``) would use an environment-configured
proxy. If so, or if the endpoint is not directly reachable, it falls back to
"modelscope"; otherwise it picks "huggingface". ``NO_PROXY`` is honored. Set an
explicit value to pin the download source. An explicit value can be overridden
for an individual launch with ``--download_hub``.

XINFERENCE_HUB_DETECT_TIMEOUT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Timeout in seconds for probing hub connectivity when the download hub is
automatically detected. Default is 3.

.. _environments_xinference_home:

XINFERENCE_HOME
~~~~~~~~~~~~~~~~
By default, Xinference uses ``<HOME>/.xinference`` as home path to store
necessary files such as logs and models, where ``<HOME>`` is the home
path of current user. You can change this directory by configuring this environment
variable.

XINFERENCE_SYSTEM_SETTINGS_PATH
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Path to the JSON file that stores system settings configured through the Web UI,
including the independent ``settings`` (download) and ``observability`` sections.
Default value is ``<XINFERENCE_HOME>/system-settings.json``.
Each Web UI tab updates only its own section. An absent section falls back to
the corresponding startup environment variables.

XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The maximum number of failed health checks tolerated at Xinference startup.
The supervisor also uses it to detect dead workers: a worker is declared dead
once it has not reported for longer than ``XINFERENCE_HEALTH_CHECK_TIMEOUT`` on
this many consecutive checks, ``XINFERENCE_HEALTH_CHECK_INTERVAL`` seconds
apart. A worker uses the same window,
``XINFERENCE_HEALTH_CHECK_TIMEOUT + XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD *
XINFERENCE_HEALTH_CHECK_INTERVAL`` seconds since its last successful call to the
supervisor, before heartbeat transport errors (timeouts or connection errors)
make it drop its cached supervisor references. It registers again on its next
full status report, sent every ``XINFERENCE_STATUS_REPORT_MULTIPLIER``
heartbeats. A shorter outage keeps the registration. A supervisor that answers
a status report with ``WorkerNotRegisteredError`` (for example after a restart)
makes the worker re-register on its next status report.
Default value is 5.

XINFERENCE_HEALTH_CHECK_INTERVAL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Health check interval (seconds) at Xinference startup. The supervisor's
dead-worker check and the worker's heartbeat also run at this interval.
Default value is 5.

XINFERENCE_HEALTH_CHECK_TIMEOUT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Health check timeout (seconds) at Xinference startup. The supervisor also
counts a worker as missing a check once its last report is older than this.
Default value is 10.

XINFERENCE_STARTUP_TIMEOUT
~~~~~~~~~~~~~~~~~~~~~~~~~~
How long (seconds) Xinference waits for the local cluster, Supervisor or API
process to start before startup fails. Increase it when cold starts are slow,
for example on the first run of a large Docker image.
Default value is 120.

XINFERENCE_MODEL_GPU_MEMORY_CACHE_TTL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum age in seconds of the last valid per-model GPU-memory snapshot retained
by the supervisor after a worker omits the field because collection failed or
was skipped. An explicit empty snapshot still clears the cache immediately.
Default value is 90.

XINFERENCE_DISABLE_HEALTH_CHECK
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Set this variable to 1 to disable health checks and periodic resource reports.
Administrators can still select registered workers for replica placement in
the Web UI. Without a report, the UI shows the GPU count recorded at
registration but cannot show live utilization.

XINFERENCE_DISABLE_METRICS
~~~~~~~~~~~~~~~~~~~~~~~~~~
Xinference will by default enable the metrics exporter on the supervisor and worker.
Setting this environment to 1 will disable the /metrics endpoint on the supervisor
and the HTTP service (only provide the /metrics endpoint) on the worker.

XINFERENCE_DOWNLOAD_MAX_ATTEMPTS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum download retry attempts for model files.
Default value is 3.

XINFERENCE_LLMMAN_BIN
~~~~~~~~~~~~~~~~~~~~~
Path to the ``llmman`` executable used to resolve ``oci://`` model URIs.
Defaults to ``llmman`` on ``PATH``. Set ``LLMMAN_HOST`` to reach an
``llmman serve`` daemon that is not on ``127.0.0.1:17434``.

XINFERENCE_SSE_PING_ATTEMPTS_SECONDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Server-Sent Events keepalive ping interval (seconds).
Default value is 600.

XINFERENCE_MAX_TOKENS
~~~~~~~~~~~~~~~~~~~~~
Global max tokens limit override for requests. Default is unset.

XINFERENCE_ALLOWED_IPS
~~~~~~~~~~~~~~~~~~~~~~
Restrict access to specified IPs or CIDR blocks. Default is unset (no restriction).

XINFERENCE_HTTP_REQUEST_TIMEOUT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum seconds allowed to receive a complete HTTP request (headers and body).
Connections that fail to deliver a full request in time are closed, protecting
against slow-request denial-of-service attacks such as Slowloris. Streaming
responses and websockets are not affected. Set to 0 to disable.
Default value is 120.

XINFERENCE_HTTP_TIMEOUT_KEEP_ALIVE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Idle timeout (seconds) for keep-alive connections between requests.
Default value is 5.

XINFERENCE_HTTP_LIMIT_CONCURRENCY
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum number of concurrent connections or tasks the HTTP server allows
before returning 503 responses. Default is unset (unlimited).

XINFERENCE_BATCH_SIZE
~~~~~~~~~~~~~~~~~~~~~
Default batch size used by the server when batching is enabled.
Default value is 32.

For text-only ``sentence_transformers`` models, the engine may group similar
character lengths to reduce padding while preserving response order. The
internal ``encode()`` ``batch_size`` limits these groups; ``XINFERENCE_BATCH_SIZE``
controls input merging by the server.

Text-only CrossEncoder rerankers may also group pairs by combined query and
document character length to reduce padding. The native ``predict()``
``batch_size`` still limits each forward pass; short pairs stay together.

XINFERENCE_BATCH_INTERVAL
~~~~~~~~~~~~~~~~~~~~~~~~~
Default batching interval (seconds).
Default value is 0.003.

XINFERENCE_EMBEDDING_GC_INTERVAL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Minimum interval (seconds) between full Python garbage collections during
embedding cache cleanup. Default is 60. The first cleanup collects immediately.
Set to 0 to collect on every cleanup. GPU cache release frequency is unchanged.

The cooldown also applies to token-triggered cleanup. Tensors kept alive by
Python reference cycles may remain allocated until automatic GC or a later full
collection; ``empty_cache()`` cannot release them. Set this interval to 0 for
models that require full collection on every cleanup.

XINFERENCE_RERANK_EMPTY_CACHE_COUNT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Number of completed inference groups between cache releases in the Sentence
Transformers and synchronous vLLM rerank engines. Default is 10. A merged group
counts once, regardless of how many requests it contains.

XINFERENCE_RERANK_GC_INTERVAL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Minimum interval (seconds) between full Python garbage collections during
rerank cache cleanup. Default is 60. The first cache cleanup collects immediately.
Set to 0 to collect on every cache cleanup. GPU cache release still follows
``XINFERENCE_RERANK_EMPTY_CACHE_COUNT``.

Python reference cycles may keep tensors allocated until automatic GC or a
later full collection; ``empty_cache()`` cannot release them. Set this interval
to 0 for models that need full collection on every cache cleanup.

XINFERENCE_ALLOW_MULTI_REPLICA_PER_GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Whether to allow multiple replicas on a single GPU.
Default value is 1 (enabled).

XINFERENCE_LAUNCH_STRATEGY
~~~~~~~~~~~~~~~~~~~~~~~~~~
GPU allocation strategy for replicas. Default is ``IDLE_FIRST_LAUNCH_STRATEGY``.

XINFERENCE_SCHEDULER_NUMA_AWARE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Set to 1 on the worker to prefer GPUs on the same NUMA node for equal loads on Linux with CUDA. The default is 0. Explicit GPU choices, per-rank NUMA mappings and CUDA device order overrides take precedence. With all four scheduler options off, the worker skips topology discovery and keeps the original placement rules. Binding alone does not change GPU selection.

XINFERENCE_SCHEDULER_NUMA_BIND
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Set to 1 on the worker to bind eligible single-GPU models to nearby CPUs and prefer local memory. The default is 0. This requires a known Linux CUDA topology and skips multi-worker launches, vLLM and SGLang. Multi-GPU Transformers models also qualify when all visible GPUs belong to the same NUMA node.

XINFERENCE_SCHEDULER_XOSCAR_RANK_NUMA_BIND
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Set to 1 on the worker to bind each Xinference-managed Xoscar rank to CPUs near its GPU and prefer local memory. This includes the vLLM Xoscar executor. Native vLLM and SGLang processes keep their own policies. Explicit engine NUMA settings take precedence. The default is 0.

XINFERENCE_SCHEDULER_GPU_TOPOLOGY
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Set to 1 on the worker to query nvidia-smi at startup. For equally loaded GPU groups, prefer stronger NVLink or shorter PCIe paths, comparing the weakest links first, then NUMA locality. Missing data and large searches fall back to NUMA placement. The default is 0.

With NUMA-aware or GPU topology placement, initial launches and batch scale-ups account for other replicas’ pinned GPUs on each worker. Shared GPUs count pending assignments toward load. Exclusive GPUs stay reserved. If workers disagree on the download source, the supervisor retries placement once without topology preferences.

On recovery, explicit assignments take priority. The worker stores previous automatic assignments separately in scheduler_placement.json. It can reuse available GPUs even after you disable placement or if topology discovery fails. Older workers can still read models.json.

For rolling upgrades, upgrade the supervisor first. When an older supervisor cannot report pending GPU reservations, an upgraded worker uses the original GPU selection rules for automatic single-worker launches. Worker handoff keeps matching placement history even when topology detection fails or placement is disabled.

XINFERENCE_MAX_CONCURRENT_LAUNCHES
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum number of model launches that can proceed concurrently on a single
worker node. When more replicas are launched than this limit, excess launches
queue and proceed as slots free up. This prevents resource exhaustion (fork
storms, disk IO saturation, GPU memory contention) that can cause heartbeat
timeouts. Default value is 5.

XINFERENCE_ENABLE_VIRTUAL_ENV
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Enable model virtual environments globally.
Default value is 1 (enabled, starting from v2.0).

XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Skip packages already present in system site-packages when creating virtual environments.
Default value is 1.

XINFERENCE_CSG_TOKEN
~~~~~~~~~~~~~~~~~~~~
Authentication token for CSGHub model source.
Default is unset.

XINFERENCE_CSG_ENDPOINT
~~~~~~~~~~~~~~~~~~~~~~~
CSGHub endpoint for model source.
Default value is ``https://hub-stg.opencsg.com/``.

XINFERENCE_QWEN3_RERANK_TEMPLATE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Enable template for Qwen3 rerank model family (0.6B, 4B, 8B,etc) globally.
Default value is 1.

XINFERENCE_LAUNCH_HISTORY_DB_PATH
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Path to the SQLite database that stores the model launch configuration history
shown in the "Launch Model" drawer of the Web UI. This store is shared across
all clients so the history is available from any browser or machine, and it is
independent of the authentication database. When authentication is enabled, each
record keeps the creator's username (``created_by``).
Default value is ``<XINFERENCE_HOME>/launch_history.db``.

XINFERENCE_MODEL_ACTOR_AUTO_RECOVER_LIMIT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum number of times a crashed model actor is automatically recovered.
Default is unset (no limit).

XINFERENCE_FRONTEND_DIST_DIR
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Path to a static export of the web UI to serve instead of the one bundled
with the package. Default is unset (serve the bundled Next.js export).

.. versionchanged:: 3.0
   Replaces the removed ``XINFERENCE_FRONTEND_ENDPOINT`` variable; the web UI
   is now served by the Xinference server itself.

XINFERENCE_AUTH_ADVANCED
~~~~~~~~~~~~~~~~~~~~~~~~
Enable the database-backed authentication system. Default value is 1
(enabled, starting from v3.0). Set to ``0`` / ``false`` / ``no`` to run
Xinference without any authentication.
See :ref:`user_guide_auth_system`.

XINFERENCE_AUTH_DB_PATH
~~~~~~~~~~~~~~~~~~~~~~~
Path to the SQLite database that stores users, permissions, API keys, and
refresh tokens. Default value is ``<XINFERENCE_HOME>/auth/auth.db``.

XINFERENCE_AUTH_JWT_SECRET_KEY
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
JWT signing secret for the authentication system. If unset, a secret is
auto-generated and persisted at ``<XINFERENCE_HOME>/auth/jwt_secret_key`` on
first run.

XINFERENCE_AUTH_ENCRYPTION_KEY
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Key used to encrypt stored API keys at rest. If unset, a key is
auto-generated and persisted at ``<XINFERENCE_HOME>/auth/encryption_key`` on
first run.

XINFERENCE_ACCESS_TOKEN_EXPIRE_MINUTES
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Lifetime (minutes) of access tokens issued by the authentication system.
Default value is 30.

XINFERENCE_OIDC_ENABLED
~~~~~~~~~~~~~~~~~~~~~~~
Enable OIDC single sign-on (e.g. Keycloak). Default value is 0 (disabled).
When enabled, ``XINFERENCE_OIDC_ISSUER``, ``XINFERENCE_OIDC_CLIENT_ID``,
``XINFERENCE_OIDC_CLIENT_SECRET``, and ``XINFERENCE_OIDC_REDIRECT_URI`` are
required. See :ref:`user_guide_oidc`.

XINFERENCE_AUDIT_LOG_RETENTION_DAYS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Number of days audit log files are retained.
Default value is 90. See :ref:`user_guide_audit_security`.

XINFERENCE_GENERATION_TASK_RETENTION_SECONDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Number of seconds the Web UI keeps finished image and video generation results
in Recent generations. Default value is 86400 (24 hours).

XINFERENCE_GENERATION_ABORT_BLOCK_DURATION
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Number of seconds a Stop keeps rejecting a late dispatch of a Web UI generation
task that had not reached its worker yet. Default value is 300.

XINFERENCE_TOKEN_ROUTER_AGENT_STARTUP_RETRY_INITIAL_SECONDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Initial delay in seconds between Router Agent bootstrap retries. The delay uses
exponential backoff with jitter. Default value is 1.

XINFERENCE_TOKEN_ROUTER_AGENT_STARTUP_RETRY_MAX_SECONDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum delay in seconds between Router Agent bootstrap retries. Default value
is 15 and must not be lower than the initial delay.

XINFERENCE_TOKEN_ROUTER_AGENT_STARTUP_RETRY_TIMEOUT_SECONDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Total deadline in seconds for Router Agent startup registration and initial
synchronization retries. Default value is 120.

.. _environments_media:

XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Refuse client-supplied ``image_url`` / ``video_url`` / ``audio_url`` values that
resolve to loopback, private, or link-local addresses, which otherwise let a
chat request probe the server's own network (SSRF).
Default value is ``true``.

.. versionadded:: 3.5
   Enabled by default. Requests referencing intranet hosts such as
   ``http://minio.internal/x.png`` or a Kubernetes Service DNS name now fail.
   Set this to ``false`` if the deployment is not publicly exposed and the
   server is trusted to reach those hosts.

XINFERENCE_MEDIA_ALLOW_LOCAL_PATH
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Allow ``file://`` URLs and bare filesystem paths in chat media parts. When
disabled, such values are rejected instead of being read off the server's disk.
Default value is ``false``.

.. versionadded:: 3.5
   Disabled by default. Server-local paths that previously worked
   (an ``image_url`` of ``/data/img.png``) now error. Send the media as a
   ``data:`` URI or an HTTP(S) URL, or set this to ``true`` when every API
   caller is already trusted with the server's filesystem.

XINFERENCE_MEDIA_FETCH_TIMEOUT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Total wall-clock seconds allowed for fetching one remote media URL, redirects
included. A single request's media as a whole is capped at three times this
value. Default value is 20.

XINFERENCE_MEDIA_MAX_BYTES
~~~~~~~~~~~~~~~~~~~~~~~~~~
Maximum size in bytes of one fetched media file.
Default value is 67108864 (64 MiB).

Xinference Assistant
~~~~~~~~~~~~~~~~~~~~

.. versionadded:: v5.0.0

Enable advanced authentication (``XINFERENCE_AUTH_ADVANCED``) and deploy Xagent
with the Xinference Widget integration. Configure the same Widget-enabled agent
on both services. Set ``XAGENT_XINFERENCE_WIDGET_AGENT_ID`` on Xagent and point
``XAGENT_XINFERENCE_WIDGET_MCP_URL`` at the server-side URL of Xinference's
``/v1/assistant/mcp`` endpoint.

``XINFERENCE_ASSISTANT_XAGENT_URL`` is the Xagent base URL that users' browsers
open. Set ``XINFERENCE_ASSISTANT_XAGENT_API_URL`` if Xinference should use a
different base URL to request Widget tickets, such as an internal service URL.
The API URL defaults to the browser URL.

Generate a shared secret with at least 32 bytes, for example with
``openssl rand -hex 32``. Set it privately as
``XINFERENCE_ASSISTANT_SHARED_SECRET`` on Xinference and
``XAGENT_XINFERENCE_WIDGET_SHARED_SECRET`` on Xagent.

Set ``XINFERENCE_ASSISTANT_AGENT_ID`` to the numeric Xagent agent ID. If it is
unset, Xinference reads the ID from the JSON file named by
``XINFERENCE_ASSISTANT_BINDING_FILE``, for example ``{"agent_id": 7}``.
A configured binding without a valid ID reports that initialization is in
progress. A binding with ``{"failed": true}`` and no valid ID reports the
assistant as unavailable. Without the required settings, the assistant is disabled.

Users need a signed-in session with ``models:list`` to open or renew the Widget
session. Tool access lasts up to 15 minutes and ends sooner if the login token
expires. The same user can renew the session with a valid login token for up
to one hour after tool access expires. The session is kept in memory, so
users must reopen it after Xinference restarts.

XINFERENCE_GATEWAY_CONFIG
~~~~~~~~~~~~~~~~~~~~~~~~~
Path to a JSON file that maps aliases to OpenAI-compatible chat endpoints. Set
the provider key on the API server and restart it after changes. Use HTTPS
except for loopback tests. In this example, requests to ``/v1/chat/completions``
with ``model="external:deepseek"`` send the conversation to DeepSeek and may
incur charges. Restrict access to this alias with Xinference authentication.

.. code-block:: bash

   cat > gateway.json <<'JSON'
   {
     "deepseek": {
       "base_url": "https://api.deepseek.com/v1",
       "model": "deepseek-flash",
       "api_key_env": "DEEPSEEK_API_KEY"
     }
   }
   JSON
   read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
   export DEEPSEEK_API_KEY
   export XINFERENCE_GATEWAY_CONFIG="$PWD/gateway.json"
   xinference-local -H 127.0.0.1 -p 9997

With advanced authentication, administrators can also open **Providers** to
test an endpoint, select or enter chat model IDs and assign aliases. Testing
reads the model list without sending a chat request. Saving applies immediately
on this API host. The server encrypts these settings in
``$XINFERENCE_HOME/gateway/providers.enc`` with a key derived from the
authentication encryption secret. File aliases are read-only in the UI.
External models reject requests that require ``cache_salt``.

Discovery excludes known non-chat models from the list and count. If the
provider returns only model IDs, Xinference uses the built-in catalog and
common naming patterns. Check unfamiliar IDs before adding them.

The provider name is visible to users who can see the alias. Model Services and
the model list and detail APIs use the name set in **Providers**. For a file
alias, set the optional ``provider_name`` field to supply this display name.

An invalid configuration or missing API key prevents startup. If a file alias
conflicts with an enabled alias in **Providers**, Xinference omits it from the
model list and returns HTTP 409 for that ID. Disable or rename the stored alias
to resolve the conflict.

An enabled autostart entry reserves its model ID even before the model starts.
At startup, Xinference logs any conflict with a file alias. It hides the
conflicting ID from the model list and returns HTTP 409 for requests to that ID
until you resolve the conflict.

Each API process shares a pool of 100 connections across external chat
providers and keeps up to 20 idle connections. Requests wait up to 5 seconds
for a connection from the pool before returning HTTP 504. Non-streaming
responses larger than 8 MiB return HTTP 502.

For external chat requests, the connection timeout is 10 seconds. The read
timeout is 300 seconds of inactivity, including gaps between chunks. A timeout
before the response starts returns HTTP 504. If streaming has already started,
the stream ends early.

Changing ``XINFERENCE_AUTH_ENCRYPTION_KEY`` makes ``providers.enc`` unreadable
(HTTP 503). Restore the original key or move the file aside and reconfigure the
providers.

Keep provider settings and startup aliases identical on all API servers
sharing a supervisor. Xinference does not synchronize them across hosts.

Administrators can list, create, test, update and delete providers using these
endpoints. Use the current ``revision`` in the update body or delete query.

These endpoints require advanced authentication and the ``admin`` scope. With
advanced authentication disabled, they return HTTP 404.

Create and update return the saved provider with ``id`` and ``revision``,
without ``api_key``. Send the full ``models`` list on update. To reuse a
stored key, keep ``base_url`` unchanged and omit ``api_key``. For discovery
with a stored key, also supply ``id`` and ``revision``.

.. code-block:: text

   GET /v1/providers
   200 {"data": [{"id": "p0", "revision": "r1", "name": "Other",
                  "base_url": "https://other.example/v1", "models": []}],
        "file_models": ["external:deepseek"]}

   POST /v1/providers
   {"name": "Example", "base_url": "https://example.com/v1", "api_key": "<key>",
    "models": [{"model": "vendor/chat", "alias": "fast", "enabled": true}]}
   201 {"id": "p1", "revision": "r1", "name": "Example",
        "base_url": "https://example.com/v1",
        "models": [{"model": "vendor/chat", "alias": "fast", "enabled": true}]}

   POST /v1/providers/discover
   {"base_url": "https://example.com/v1", "api_key": "<key>"}
   200 {"models": ["vendor/chat"]}

   POST /v1/providers/discover
   {"base_url": "https://example.com/v1", "id": "p1", "revision": "r1"}
   200 {"models": ["vendor/chat"]}

   PUT /v1/providers/p1
   {"revision": "r1", "name": "Example", "base_url": "https://example.com/v1",
    "models": [{"model": "vendor/chat", "alias": "fast", "enabled": false}]}
   200 {"id": "p1", "revision": "r2", "name": "Example",
        "base_url": "https://example.com/v1",
        "models": [{"model": "vendor/chat", "alias": "fast", "enabled": false}]}

   DELETE /v1/providers/p1?revision=r2
   200 {"deleted": true}

=====  ======================================================================
HTTP   Cause
=====  ======================================================================
400    Invalid JSON or a body that is not an object
409    Stale revision, missing provider or model ID conflict
422    Invalid fields, missing revision on delete or new key required
502    Discovery failed or the provider returned an invalid catalog
503    Provider storage or model ownership check unavailable
504    Provider discovery timed out
=====  ======================================================================

Local-first chat routing
^^^^^^^^^^^^^^^^^^^^^^^^

With advanced authentication, administrators configure routes separately on
each API host. Routes do not sync across hosts. Each route requires a local
chat model UID, an enabled external alias in ``fallback`` and explicit consent
(``allow_external`` must be ``true``). Sending conversations may incur charges.

.. code-block:: text

   POST /v1/routed_models
   {"id": "smart-chat", "strategy": "local_first", "primary": "qwen3-32b",
    "fallback": "external:deepseek", "allow_external": true,
    "fallback_on_overload": false, "enabled": true}

   POST /v1/chat/completions
   {"model": "routed:smart-chat", "messages": [{"role": "user", "content": "Hi"}]}

The route appears in ``/v1/models``. The caller needs access to the route,
the local model and, for fallback, the external alias. Send the header
``X-Xinference-Local-Only: true`` to prevent external calls.

Xinference uses the fallback when the primary is missing or loading.
Set ``fallback_on_overload`` to ``true`` to include exhausted local capacity.
Authorization and admission failures never trigger fallback. Once local
inference starts, Xinference never replays the request, even if a stream fails.

Use ``GET /v1/routed_models`` to list configurations. Include the current
``revision`` in the full configuration for ``PUT`` or in the query for ``DELETE``.
Both use ``/v1/routed_models/smart-chat`` in this example. Stale revisions
return HTTP 409.

``PUT`` replaces the entire route. Omitting ``enabled`` resets it to ``true``.
Omitting ``fallback_on_overload`` resets it to ``false``.

Requests with ``cache_salt`` can only run locally. An attempted fallback
returns HTTP 400. With ``XINFERENCE_REQUIRE_CACHE_SALT=1``, external fallback
is unavailable.

=====  ======================================================================
HTTP   Cause
=====  ======================================================================
400    Invalid JSON or attempted fallback with cache isolation
409    Model ID conflict or stale revision
422    Invalid route, missing consent or unknown fallback alias
503    Route storage, ownership check or fallback unavailable
=====  ======================================================================

Ordered chat fallback
^^^^^^^^^^^^^^^^^^^^^

Use ``fallback`` to try 2 to 8 distinct chat targets in order. You can mix local
model UIDs and enabled external aliases. Set ``allow_external`` to ``true``
if any target is external.

.. code-block:: text

   POST /v1/routed_models
   {"id": "team-chat", "strategy": "fallback", "allow_external": true,
    "targets": [{"model": "qwen3-32b"}, {"model": "qwen3-8b"},
                {"model": "external:deepseek"}, {"model": "external:fast"}]}

Call ``routed:team-chat`` through ``/v1/chat/completions``. The caller needs
access to the route and each attempted target. Both ``X-Xinference-Local-Only: true``
and ``cache_salt`` skip external targets.

Local targets follow the same fallback rules as ``local_first``. Xinference
skips unavailable aliases and tries the next target if it cannot establish
a connection or obtain one from the pool.

Once a request may have reached a provider, Xinference stops switching targets.
This includes HTTP errors, write or read timeouts and interrupted streams.

For requests with ``logit_bias``, ``fallback`` follows the configured order.
Xinference forwards the parameter unchanged to a selected external target.
If it selects a local model, it returns HTTP 501 and stops.

Inspect a routed chat request
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For ``local_first`` and ``fallback``, inspect the response headers from
``/v1/chat/completions``. In this example a busy local model caused a switch
to an external alias. The provider display name is optional. Decode percent
escapes in the backend and provider values.

.. code-block:: text

   X-Request-ID: chat-42
   X-Xinference-Router-Strategy: fallback
   X-Xinference-Router-Backend: external:fast
   X-Xinference-Router-Provider: Example%20Cloud
   X-Xinference-Router-Reason: overloaded
   X-Xinference-Router-Attempts: 2

``primary`` means the first eligible target was selected. Otherwise the reason
describes the last switch. Targets excluded by local-only or cache isolation
rules do not count as attempts.

Find ``X-Request-ID`` in the API host's ``routed_chat`` log to see the ordered
attempts, outcome and elapsed time in milliseconds. This record excludes
message content and credentials. Streaming duration includes generation.
A stream can fail after HTTP 200. When OpenTelemetry is enabled, the request
span also includes routing attributes and attempt events.

With metrics enabled, query ``/metrics`` on the API host. Each request
contributes one outcome and one duration. Each switch contributes one
fallback. Model names and request IDs stay out of metric labels.

.. code-block:: text

   xinference:routed_chat_requests_total
   xinference:routed_chat_fallbacks_total
   xinference:routed_chat_duration_seconds
