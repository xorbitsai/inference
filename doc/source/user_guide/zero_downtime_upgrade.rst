.. _zero_downtime_upgrade:

Zero-downtime upgrades (Experimental)
=====================================

.. versionadded:: v4.1.0

Upgrade one component at a time while inference continues. Choose the component whose code or environment needs changing; replacing a control process keeps existing model processes and their loaded weights running.

Prepare an upgrade
------------------

The running deployment must already support the relevant replacement protocol and service host. API, Supervisor and Worker replacement support local and distributed deployments on Linux, macOS and Windows. Model-engine replacement has the Linux GPU requirements described below. On Windows, run original and replacement processes under the same user and privilege level. On Windows, the local service host and API subprocesses use selector event loops, each limited to 512 sockets.

By default, a replacement uses the component's current Python environment. No Python path is required. Use an administrator session when authentication is enabled.

In local mode, startup still uses an API parent and one shared Supervisor/Worker process. A component moves into a separate process only on its first upgrade; use the same commands and Web UI actions below. The original parent and shared process stay alive as service hosts, so stopping the original local service stops its replacement processes too. If a migrated Worker exits unexpectedly, the API and Supervisor stay available; attach a Worker to restore serving capacity.

.. note::

   An extension can optionally require controller sessions for Worker management RPCs. Callers must attach the versioned session and an operation ID; normal Supervisors do not add them automatically. A newer session is acknowledged only after management work drains, and failed drain keeps old sessions fenced. The provider must validate current authority on every check. Election and endpoint discovery are separate responsibilities. Worker replacement and model reload are rejected in this mode until session/resource transfer is supported. Without a provider, normal upgrade behavior is unchanged.

   Session metadata is also required through same-process ActorRefs. Startup recovery records are retained until an active session is installed. If installation happens during fencing or reconciliation, retry ``install_controller_session`` after activation to resume recovery. Recovery interrupted by a newer session preserves unfinished records.

   Worker-owned crash recovery and pending cache inventory publication acquire active-session admission for new events; already admitted operations keep their original session. Model OOM reports update only diagnostics for the current model incarnation and do not authorize management commands. Admitted termination finishes cleanup of its original model registration before drain completes. Interrupted native faults retain their intent and retry under active-session admission during installation or a later status report. This mechanism covers public management methods; private Python helpers remain internal. Lightweight heartbeats continue before session installation, during draining and after a drain timeout; they never register the Worker or resume recovery. Full status reports and their registration/recovery work still require active-session admission.

   A Supervisor authority provider can implement ``create_supervisor_control_authority(context)`` with a fixed process session, ``validate`` and ``close``. ``context.runtime`` supplies process-local ``pause(timeout)``, ``restore_worker(ref, replicas, incarnation)`` and ``resume()`` primitives. Optional async ``execute(operation, payload)`` and ``worker_registered(ref)`` hooks delegate extension-owned behavior. The runtime does not select Workers, probe models, confirm membership or orchestrate replacement. Old processes retain their original session. Fixed-session mode rejects native component replacement until session transfer is supported. These mechanisms add no failover command or HA service. Without a provider, normal upgrade behavior is unchanged. The port also provides a settings snapshot. Async provider callbacks execute on the actor loop and may overlap; providers synchronize their own services. A busy pause is rejected before management admission closes. Inference reads are unavailable before the first successful ``resume()``; afterwards, existing routes remain readable through later management pauses. Session-protected startup recovery retries outside the registration lock and retains persisted intent while access is fenced.

   Admitted calls can use optional asynchronous provider callbacks: ``around_supervisor_call(invocation, call)``, ``around_worker_call(invocation, call)`` and ``around_control_call(invocation, call)``. The immutable invocation describes the target, method, original control context and arguments. Await ``call()`` to execute; argument overrides preserve that context. The runtime supplies no receipts or replay policy. Worker callbacks also retain their original session when the Supervisor reference changes. Read-only ``controller_resource_state``, ``controller_catalog`` and ``control_operation_receipt`` expose observations or provider evidence; unavailable receipts raise. The local port can capture or replace catalogs and settings, list Worker references and invoke a public Supervisor method. Catalog replacement validates definitions first and does not rewrite registration files.

   Providers can opt in to ``controller_inventory(include_services=True)`` for ready specialized replicas, shard identities and coordinator observations. Setting the authority attribute ``include_model_services=True`` includes these replicas in ordinary registration reports as well. The local port supplies ``with_service_address(address, call)``, ``model_services(model_uid)`` and ``restore_model_services(model_uid, services)`` for scoped support-actor placement and reference restoration. An optional async ``model_services_changed(model_uid)`` callback can persist completed routing changes. Default placement and registration behavior are unchanged; these primitives do not select a host or perform recovery.

   For Xavier scale-in with LMCache, the replica policy provider must set ``SUPPORTS_XAVIER_SCALE_IN = True``. If a Supervisor authority is configured, it must also set ``supports_model_service_recovery = True`` and be able to restore the shared cache service after failover. The authority must implement ``destroy_model_service(ref)`` and reject stale sessions when destroying the cache.

   The optional async ``model_service_address(model_uid)`` callback selects a support-actor address for both internal and public launches.

   Optional ``create_model_service(actor_class, args, kwargs, address, uid)`` and ``destroy_model_service(ref)`` callbacks can delegate actor lifetime to Worker ``create_runtime_actor`` and ``destroy_runtime_actor`` management calls, which participate in session admission and draining. Without callbacks, ordinary actor creation and destruction remain unchanged.

   Interceptors describe admitted method calls, not a single overall operation. Child-task cleanup and Worker recovery helpers may produce additional calls with the original command; distinguish them by target and method. Use ``call(args=..., kwargs=...)`` for explicit argument overrides. The top-level keyword mapping is copied; nested payloads are not deep copies. Actor lifetime callbacks preserve native lifetimes and original exceptions. Cleanup notification failures are logged without aborting termination.

   ``restore_worker(..., coordinators=...)`` accepts a list or tuple of ``-rank0`` UIDs, validated before registry mutation. Async ``filter_worker_inventory(ref, replicas)`` may only narrow observations; errors or its ten-second timeout reject registration before publication. Worker catalog replacement participates in management admission and draining; providers serialize snapshot selection with catalog writes. API extensions may set async ``app.state.system_settings_provider(operation, data)`` for ``get``, ``save`` and ``reset``. It owns persistence and token masking; ``ValueError`` from ``save`` returns HTTP 422.

   Providers must await ``call()`` directly in the callback task. Task-spawning wrappers such as ``asyncio.wait_for`` and ``asyncio.shield`` are unsupported. Call ``restore_worker`` while management is paused. Once admission is active, ``restore_model_routes`` takes the model lock and checks each replica's registration on a single Worker. A busy lock or a changed registration raises ``ControlSessionRejected``. Explicit coordinator UIDs are selected by the caller separately from replica filtering, because a Worker may host only a coordinator.

   Pass ``restore_model_routes(model_uid, services, groups)`` a list of ``(worker_ref, incarnation, rows)`` groups. Use current replica rows with their ``registration_id`` from ``controller_inventory(include_services=True)``. Include a service-only Worker with empty ``rows`` to verify its incarnation. Use the current ``worker_ref`` object from the local port’s ``workers()`` list. A raw or recreated reference to the same address is rejected with ``worker_registration_changed``. On a new Supervisor or after Worker replacement, pass the current ``extension_resources`` from ``controller_inventory(include_services=True)`` to ``restore_worker(..., extension_resources=...)`` so admission uses the Worker’s GPU allowlist. Omitting the argument preserves existing resources only for the same Worker incarnation. Passing ``None`` clears them.

   After registration commits, ``worker_inventory_applied(address)`` is a best-effort notification. It does not confirm route restoration. The provider must retry failed restores. The authority can set ``worker_registration_timeout`` to a finite positive number of seconds for the registration hook. The default is 60. Only values above 60 extend the Worker’s registration budget.

Check and install updates
-------------------------

.. versionadded:: v4.2.0

Use the version control at the bottom left of the Web UI to check for updates. Choose **Install and upgrade** to update Workers, then Supervisor, then API. Each component shows its progress; the displayed version changes after the API takes over. Detection uses the configured package source (``PIP_INDEX_URL``, or PyPI by default) on each component's machine and offers newer stable versions compatible with its Python.

.. figure:: /_static/upgrade_version_entry.png
   :alt: Open the update dialog from the version at the bottom left of the Web UI.
   :width: 360px
   :align: center

   Open the update dialog from the version at the bottom left of the Web UI.

.. figure:: /_static/upgrade_available.png
   :alt: Review available updates for each component, then choose Install and upgrade.
   :width: 100%
   :align: center

   Review available updates for each component, then choose Install and upgrade.

.. figure:: /_static/upgrade_installing.png
   :alt: Components upgrade one at a time. Expand Installation output to view the installation log.
   :width: 100%
   :align: center

   Components upgrade one at a time. Expand Installation output to view the installation log.

.. figure:: /_static/upgrade_completed.png
   :alt: When all components are updated, choose Refresh interface to load the new Web UI.
   :width: 100%
   :align: center

   When all components are updated, choose Refresh interface to load the new Web UI.

.. figure:: /_static/upgrade_up_to_date.png
   :alt: Check for updates again to confirm that all components report the new version.
   :width: 100%
   :align: center

   Check for updates again to confirm that all components report the new version.

Xinference installs the selected version and its dependencies into a separate directory under ``XINFERENCE_HOME/upgrades``. Status shows ``installing`` and ``migrating`` before the usual replacement states. Preparation failure leaves the current component serving. Existing model environments and service hosts keep running; prepared environments are retained for diagnosis and reuse.

Worker upgrades first try the installed package versions. If the selected release requires newer dependencies, Xinference retries in the new environment with compatible updates to its core runtime dependencies. Xinference pins installed inference engines, Torch builds, extensions, and packages installed from direct references. If dependency resolution still fails, the current Worker keeps serving. Use a manually prepared compatible environment for that upgrade.

API and Supervisor upgrades use the same dependency rules when guard protection or ``XINFERENCE_EXTENSIONS`` is enabled. Guard-enabled upgrades install the target release's ``guard`` extra.

For preserved PyTorch builds with CUDA, CPU, ROCm or XPU version tags, Xinference first checks the configured package source. If that source cannot provide the build, uv selects the matching official PyTorch backend; other packages keep the configured source. The original build remains pinned. Bundled ``pip`` is excluded from the runtime package profile.

Use ``GET /v1/api/updates``, ``GET /v1/supervisor/updates`` or ``GET /v1/workers/{worker_address}/updates`` to check a component. Pass ``version`` to its existing relaunch endpoint to install and upgrade; ``version`` and ``python_executable`` are mutually exclusive. To use your own Xinference package source, set ``XINFERENCE_UPGRADE_INDEX_URL`` before starting the service on each relevant machine. The override applies to both detection and installation.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://127.0.0.1:9997")
    update = client.check_component_update("api")
    if update["update_available"]:
        operation = client.relaunch_api(version=update["latest_version"])

A release can register optional ``xinference.migrations`` entry points in its package metadata. Each hook runs in the installed target environment before replacement and receives a dictionary with ``component``, ``source_version``, ``target_version`` and ``home``. Hooks must be safe to retry and compatible with components still serving. A hook failure stops the upgrade; the framework does not undo its data changes.

.. code-block:: toml

    [project.entry-points."xinference.migrations"]
    prepare = "xinference.deploy.migrations:migrate"

Use a custom package source
~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can publish your own Xinference builds to a PyPI-compatible package index, such as an internal repository or private mirror. The index must also provide or proxy the required dependencies. Keep the package name ``xinference`` and use a newer stable version compatible with the component's Python. Set ``XINFERENCE_UPGRADE_INDEX_URL`` to the index's simple API URL for both update checks and installation.

.. code-block:: bash

    export XINFERENCE_UPGRADE_INDEX_URL=https://packages.example.com/simple
    xinference-local --host 127.0.0.1 --port 9997

For a local package source, run the following helper from the checkout in the Xinference environment. It builds the current code into a Xinference wheel with the specified version and serves it over HTTP. Dependency requests are forwarded to ``PIP_INDEX_URL`` (or PyPI); use ``--upstream`` to select another dependency source.

.. code-block:: bash

    python scripts/mock_upgrade_index.py --version 9999.0.0 --port 18080

Run the package source on the same machine as the service, or use an address reachable by every component. For the local example above, set the URL below before starting Xinference. Use the version control at the bottom left to check for updates and install. After upgrading, confirm that ``GET /v1/cluster/version`` reports the version you published and the service still handles requests.

.. code-block:: bash

    export XINFERENCE_UPGRADE_INDEX_URL=http://127.0.0.1:18080/simple
    xinference-local --host 127.0.0.1 --port 9997

API and Web UI
--------------

After API, Supervisor or Worker replacement finishes, the Web UI refreshes cluster resource data. See :ref:`cluster_information` for GPU metrics and navigation.

In **Cluster Information**, choose **Restart / upgrade API**, or run:

.. code-block:: bash

    xinference relaunch-api --endpoint http://127.0.0.1:9997

.. figure:: /_static/supervisor_restart.png
   :alt: Restart or upgrade the API and Supervisor from Cluster Information.
   :width: 100%
   :align: center

   Restart or upgrade the API and Supervisor from Cluster Information.

The public HTTP address stays the same. New connections use the replacement API; existing requests and streams finish on the previous API. The Supervisor, Workers and models keep running. Refresh the browser to load the upgraded Web UI.

REST API: ``POST /v1/api/relaunch``.

The HTTP 202 response contains an ``operation_id``. Poll ``GET /v1/api-relaunches/{operation_id}`` or list operations with ``GET /v1/api-relaunches``. States are ``installing``, ``migrating``, ``starting``, ``switching``, ``draining``, ``succeeded`` and ``failed``. ``draining`` means the new API is serving while the previous API finishes admitted requests.

A failed startup leaves the previous API serving. Reuse ``request_id`` when retrying the same request. Only one replacement may run at a time. Operation history belongs to the stable service host and lasts until it stops. Supervisor upgrades are separate operations.

Supervisor
----------

In **Cluster Information**, choose **Restart / upgrade Supervisor**, or run:

.. code-block:: bash

    xinference relaunch-supervisor --endpoint http://127.0.0.1:9997

On Linux, macOS and Windows, ``xinference-supervisor`` and ``xinference-local`` can replace their Supervisor control process while retaining the API, Workers and model processes. The HTTP address and Supervisor actor address stay the same. New inference requests continue using the serving routes while the replacement prepares; existing streams stay on their model processes.

The replacement loads persisted configuration and checks the registered Workers' live model inventories and ownership. Management operations briefly wait during state transfer; model route lookups remain available. An active model launch, download, model reload or Worker handoff prevents replacement until that operation finishes. Failed preparation leaves the previous Supervisor serving.

REST API: ``POST /v1/supervisor/relaunch``.

The HTTP 202 response includes an ``operation_id``. Poll ``GET /v1/supervisor-relaunches/{operation_id}`` or list operations with ``GET /v1/supervisor-relaunches``. States are ``installing``, ``migrating``, ``starting``, ``preparing``, ``switching``, ``draining``, ``succeeded`` and ``failed``. Only one Supervisor replacement runs at a time. Reuse ``request_id`` when retrying the same operation; history lasts until the stable service host stops.

The service must have been started with Supervisor hosting support. The stable host and its state, cache, event, progress and model-routing actors retain their original environments. This operation upgrades Supervisor control logic; upgrading retained actors requires a planned restart.

.. _worker_hot_replacement:

Worker
------

Replace a Worker on Linux, macOS or Windows while retaining its model processes. The Supervisor and API server keep running. Both Workers and the model processes must support the handoff protocol and use Xoscar 0.12.2 or later, compatible Python versions, the same Supervisor, GPU visibility and extensions. Models spanning Workers and Xavier or P/D deployments are currently unsupported.

Worker relaunch requires the target Xinference version to support the running host's registration protocol. A downgrade to a version without that support fails while the current Worker keeps serving.

In **Cluster Information**, administrators can use **Restart / upgrade Worker** on a Worker. Operation records remain visible when its address changes or the page is refreshed. This retains the current model processes; model-engine upgrades use **Reconfigure / upgrade model** from **Running Models** or the model's detail view.

.. figure:: /_static/worker_restart.png
   :alt: Restart or upgrade a Worker from its row in Cluster Information.
   :width: 100%
   :align: center

   Restart or upgrade a Worker from its row in Cluster Information.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://127.0.0.1:9997")
    operation = client.relaunch_worker("127.0.0.1:9978")
    status = client.get_worker_relaunch(operation["operation_id"])

To relaunch an existing Worker, send ``POST /v1/workers/{worker_address}/relaunch``. The Worker starts its replacement automatically and inherits its Supervisor, GPU visibility, runtime configuration and configured metrics exporter port; a new actor port is selected automatically.

The response is HTTP 202 with an ``operation_id``. Poll ``GET /v1/worker-relaunches/{operation_id}`` or list recent operations with ``GET /v1/worker-relaunches``. Status is one of ``installing``, ``migrating``, ``starting``, ``transferring``, ``pending``, ``succeeded`` or ``failed``. These routes require administrator access when authentication is enabled.

The Supervisor stores operation records in ``XINFERENCE_HOME/worker-relaunches.json``, so status remains available after the old Worker exits and can be reconciled after a Supervisor restart. Duplicate requests reuse an active operation. Keep the same optional ``request_id`` when retrying a request; use a new ID for a new operation. ``pending`` means the transfer outcome is uncertain: keep the processes alive and continue polling instead of starting another replacement.

The Supervisor also stores ownership reservations in ``XINFERENCE_HOME/worker-handoffs.json`` so an interrupted handoff can resume after a Supervisor restart. Replacement Workers keep updating the recovery file for the original Worker address, including models launched after relaunch.

Model management changes pause during handoff; inference calls continue. Failure before ownership transfer restores the old Worker. After transfer starts, keep both processes alive while the replacement retries. The old Worker stops automatically after successful replacement.

The model processes retain their original Xinference and engine code and loaded weights. This replaces the Worker control process. Deploy both processes on the same machine, and configure the service manager to let retained processes outlive the old Worker instead of killing its process group or container.

Service and container ownership
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On Linux, macOS and Windows, ``xinference-worker`` automatically keeps a stable Worker host as its main process. Replacement Workers register before handoff, so retirement of the original Worker does not stop its models, replacement, service or container. Explicitly stopping the host terminates its owned processes. Custom launch commands can use the host wrapper below.

On Windows, stopping the Worker host forcibly terminates its owned processes. The Supervisor detects the stopped Worker after its heartbeat timeout.

.. code-block:: bash

    python -m xinference.deploy.worker_host xinference-worker \
      --endpoint http://127.0.0.1:9997 --host 0.0.0.0

A systemd service can keep its normal process-group cleanup, because the Worker host remains its main process.

For Docker, use the same host command as the container command. Install or mount prepared Python environments inside the running container. Keep that container running during upgrades: replacing or stopping the container terminates its model processes and cannot preserve their GPU allocations.

Model and engine
----------------

.. versionchanged:: v4.2.0

   The default for ``enable_weight_cache`` changed from ``False`` to automatic selection (``None``). Retained-weight models now support multiple replicas, scale-out and sequential reload.

Open a running model's detail view and choose **Reconfigure / upgrade model**. Engine replacement requires GPU weight retention enabled at launch, either automatically on a supported configuration or explicitly with ``enable_weight_cache=True``. See :ref:`launch_weight_cache_reload` for prerequisites and the **Auto**, **Enabled** and **Disabled** settings. Multiple replicas are supported: each keeps its own weight cache, and model reload updates them sequentially. See the linked guide for partial failures, retries and scale-out.

.. figure:: /_static/reconfigure_in_running.png
   :alt: Open model reconfiguration from Running Models.
   :width: 100%
   :align: center

   Open model reconfiguration from Running Models.

.. figure:: /_static/reconfigure_in_detail.png
   :alt: Open Reconfigure / upgrade model from the model's detail view.
   :width: 100%
   :align: center

   Open Reconfigure / upgrade model from the model's detail view.

For vLLM:

.. code-block:: python

    from xinference.client import Client

    client = Client("http://127.0.0.1:9997")
    operation = client.reload_model("my-model", {"max_num_seqs": 32})
    status = client.get_model_reload_status("my-model")

vLLM in-place upgrades reuse the retained weights and the shared GPU KV pool. New requests switch to the replacement after its health check. Existing requests finish on the old engine. If the pool is unavailable or memory is insufficient, the upgrade fails and the current engine keeps serving. See :ref:`launch_weight_cache_reload` for requirements.

Xinference ignores the retired ``enable_kv_cache_handoff`` setting, even when a saved launch configuration sets it to ``false``. Supported vLLM launches use the shared KV pool automatically. Setting ``enable_weight_cache=False`` at launch disables weight retention, the shared pool and in-place engine replacement.

If the original vLLM engine cannot synchronize all KV ranks during handoff, it shuts down to protect the cache. This interrupts active requests and reload reports ``restored=false``.

Send ``POST /v1/models/{model_uid}/reload`` to submit a model upgrade. Poll ``GET /v1/models/{model_uid}/reload`` until ``status`` is ``ready`` or ``error``. On error, ``restored=true`` confirms that the previous engine is serving.

Switch environments (optional)
------------------------------

Use Python 3.11 or later for the target model environment. Xinference sets ``PYTHONSAFEPATH`` automatically and rejects the switch if the interpreter ignores it.

You can also prepare a compatible Xinference environment manually. Pass its absolute Python path with ``python_executable`` in Python/REST calls or ``--python-executable`` in CLI commands. API/Supervisor paths are on the Supervisor machine; Worker/model paths are on the Worker machine. Omit ``version`` when using a prepared environment.

Upgrade boundaries
------------------

Keep service hosts and containers running throughout an upgrade. Stopping them also stops retained processes and releases GPU allocations. Supervisor support actors retain their original environments. Updating these hosts or retained support actors requires a planned restart; these operations do not upgrade an entire installation at once.
