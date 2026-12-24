.. _installation:

============
Installation
============

Xinference requires Python 3.11 or later.

Choose the :ref:`one-command installer <one_line_install>`, :ref:`pip <pip_installation>`, or :ref:`Docker Compose <installation_docker_compose>`.

.. _one_line_install:

One-command installation
~~~~~~~~~~~~~~~~~~~~~~~~

.. _one-command-installation-and-startup:

Installation and startup
------------------------
The installer prepares uv, Python 3.12, and an isolated Xinference tool environment, then starts the local server in the foreground. Press Ctrl+C to stop it. On Linux and macOS::

   curl -fsSL https://raw.githubusercontent.com/xorbitsai/inference/main/scripts/install.sh | sh

On Windows, run this in PowerShell::

   irm https://raw.githubusercontent.com/xorbitsai/inference/main/scripts/install.ps1 | iex

Set ``XINFERENCE_START=0`` to install without starting. Use ``XINFERENCE_VERSION`` to pin a release, ``XINFERENCE_PYTHON`` to select Python, ``XINFERENCE_EXTRAS`` to preinstall backends, and ``XINFERENCE_TOOL_DIR`` to change the uv tool store. ``XINFERENCE_HOME`` controls persistent model data; it is separate from the tool environment.

.. versionadded:: v5.0.0

For releases with the AI Assistant, the installer installs ``xagent-ai>=0.9.1`` by default in a separate uv environment. Foreground startup and newly registered services start both components. The first setup on a clean data directory stores the generated administrator login in ``assistant/admin.json`` under ``XINFERENCE_HOME``. For an existing administrator, set ``XINFERENCE_ASSISTANT_ADMIN_USERNAME`` and ``XINFERENCE_ASSISTANT_ADMIN_PASSWORD`` when initializing the assistant. Set ``XINFERENCE_XAGENT_PACKAGE`` to pin a compatible Xagent version or use a candidate wheel. Set ``XINFERENCE_INSTALL_XAGENT=0`` to skip preparing Xagent.

When the installer starts the assistant, Xinference automatically launches a
dedicated Qwen3.5 0.8B (Q4_K_M) model. The first launch downloads the model weights
if they are not cached.

On Linux and Windows, ``XINFERENCE_BACKEND=auto`` selects PyTorch for the detected GPU driver or CPU. Override it with ``cpu``, ``cu128``, or another backend supported by uv. macOS uses its native PyTorch wheel. Recent PyTorch wheels require Apple Silicon; Intel Macs may resolve older dependencies or fail installation. Model virtual environments install engine dependencies on demand. Engine platform restrictions still apply, including Linux-only vLLM and Apple-Silicon-only MLX.

To run without a persistent tool installation, use ``uvx``. This requires uv; the first invocation downloads the Python environment and dependencies::

   uvx --python 3.12 --from xinference xinference-local

Use a recent uv supporting ``uv tool install --torch-backend`` (tested with uv 0.11.26). Services require a persistent installation; uvx environments can be removed by cache cleanup.

Upgrading an installation
-------------------------
.. note::

   Starting with v4.2.0, administrators can upgrade a running deployment from the Web UI: click the version at the bottom left, check for updates, then choose **Install and upgrade**. Existing models continue serving while components are replaced. See :ref:`zero_downtime_upgrade` for requirements and supported deployments.

Run the same one-command installer again to update to the latest stable release. Set ``XINFERENCE_VERSION`` each time to select a specific release, including a downgrade. Without this variable, a previously pinned installation also updates to the latest stable release. If the selected version, Python, extras, and PyTorch backend are unchanged and no new Xagent environment is needed, the installer keeps the existing environment without restarting a running service.

If your installation uses Python 3.10, set ``XINFERENCE_PYTHON=3.12`` or ``XINFERENCE_PYTHON=3.11`` in your environment before rerunning the installer. After a successful upgrade, the installer reuses the selected Python version for future upgrades.

With the default ``XINFERENCE_START=1``, the installer restarts a running managed service to activate a replacement Xagent environment. For example, rerunning the installer with the new default ``xagent-ai>=0.9.1`` replaces an environment recorded under the old ``xagent-ai`` default, even if the installed Xagent version already meets the new requirement.

The default ``XINFERENCE_SERVICE=auto`` detects an existing managed service for this tool environment. Upgrades preserve its service account, address, port, data directory, and registration. Python, extras, and the PyTorch backend are also retained unless explicitly overridden. Run as the original installation account and reuse any custom ``XINFERENCE_TOOL_DIR`` and ``UV_TOOL_BIN_DIR``. Stop a foreground server before updating it.

During an upgrade, the installer downloads and checks the candidate environment before stopping a service. It then backs up the complete previous environment, switches versions, and waits for the service to become ready. If installation or service startup fails, it restores the previous environment and the service's original running or stopped state. Preparing the candidate and keeping the full backup require additional disk space. On a first installation, failed startup removes a newly registered service and keeps the installed package for retrying. Model data and caches are preserved; models that were running must be launched again after a service restart. Foreground startup does not perform a service readiness check or automatic startup rollback.

Concurrent installers for the same tool store are rejected. If an upgrade is interrupted, the next run restores the saved environment before trying again. Keep the recovery files in the tool store until recovery completes. ``XINFERENCE_TIMEOUT`` sets the service readiness timeout in seconds (default 120). With ``XINFERENCE_START=0``, an updated service remains stopped.

The installer checks the candidate's service installer API before stopping a service. An incompatible release cannot be managed in service mode. Same-version checks still prepare a candidate to resolve the requested Python, extras, and backend. Installed dependencies are constrained to that candidate, so use this installer for upgrades; ``uv tool upgrade xinference`` retains these constraints.

Do not run ``xinference service`` commands while the installer is running; they do not share its lock. If a service was uninstalled after an interrupted upgrade, recovery restores the package without recreating the service. For manual recovery, stop processes using the tool, read ``.xinference-transaction.json`` in the tool store, copy its backup's ``environment`` and ``shims`` back to their original tool and command directories, and remove the journal only after restoration succeeds.

System services
---------------
After installing with pip, Conda, or uv, register and start a local service with::

   xinference service install --start
   xinference service status
   xinference service logs
   xinference service restart
   xinference service stop
   xinference service uninstall

Linux uses a systemd user service. To start it at boot without logging in, enable lingering for the account with ``loginctl enable-linger USER``. macOS uses a LaunchAgent that starts at login. For a systemd system service or macOS LaunchDaemon, use an elevated terminal, an absolute command path, and ``--system`` before the action::

   sudo /absolute/path/to/xinference service --system install --user USER --start
   sudo /absolute/path/to/xinference service --system status
   sudo /absolute/path/to/xinference service --system uninstall

For ``--user USER``, that account must be able to traverse the Python installation's parent directories and execute its interpreter. The environment owner can modify code executed as the service account. Use a shared installation with appropriate ownership and permissions when these accounts differ.

Windows services currently require x86-64 Windows and an Administrator PowerShell terminal and run as LocalSystem. The installer downloads a pinned, checksum-verified WinSW wrapper. Service control files and the working directory use ``%ProgramFiles%\Xinference\service``. Use an administrator-controlled Python installation and model data because the service executes model code with its account's privileges. Service data defaults to ``%PROGRAMDATA%\Xinference\data``. Linux and macOS default to the runtime account's ``~/.xinference``. Override the data directory with ``--home`` and the address with ``--host`` and ``--port`` on ``service install``.

The one-command Windows system installer uses the installing user's uv tool store and does not restrict runtime or data ACLs. This default is not an administrator-only Python installation. Protect both Python (including packages) and model data before starting a LocalSystem service, or use foreground mode. Any account able to modify them can execute code with the service account's privileges.

A macOS user service requires a logged-in graphical session; use system mode on headless hosts. The launchd ``console.log`` does not rotate automatically.

For one-command service installation, set ``XINFERENCE_SERVICE=user`` on Linux/macOS or ``XINFERENCE_SERVICE=system`` on any supported platform. System mode uses sudo on Linux/macOS after installing as your account, and requires an Administrator Windows terminal. ``XINFERENCE_START=0`` registers without starting. ``XINFERENCE_HOST`` and ``XINFERENCE_PORT`` default to ``127.0.0.1`` and ``9997``. Service mode requires a Xinference release containing the service CLI::

   curl -fsSL https://raw.githubusercontent.com/xorbitsai/inference/main/scripts/install.sh | XINFERENCE_SERVICE=user sh

   curl -fsSL https://raw.githubusercontent.com/xorbitsai/inference/main/scripts/install.sh | XINFERENCE_SERVICE=system sh

   $env:XINFERENCE_SERVICE='system'; irm https://raw.githubusercontent.com/xorbitsai/inference/main/scripts/install.ps1 | iex

Services restart after failures. Starting waits for the cluster's ``/status`` response; a failed readiness check stops a newly started service. Repeated installation reuses the same configuration. Stop and uninstall before changing the installation environment or service settings. Uninstall preserves model data and logs. This service interface manages single-machine local mode.

.. _pip_installation:

Installation with pip
~~~~~~~~~~~~~~~~~~~~~
Install Xinference with ``pip`` on Linux, Windows, or macOS::

   pip install xinference

Automatic engine installation
-----------------------------
Model virtual environments are enabled by default. When you launch a model,
Xinference prepares a virtual environment for that model and engine and
automatically installs the dependencies declared by its configuration.
You do not need to install ``xinference[all]`` or an engine extra first.

This applies to engines such as Transformers, vLLM, SGLang, llama.cpp, and MLX.
Choose a supported engine when launching the model; Xinference manages its
Python dependencies. The engine's operating system, hardware, and driver
requirements still apply.

The first launch may take longer while packages are downloaded and installed.
Later launches reuse the prepared environment when its dependencies are unchanged.
The Worker needs access to the configured package indexes, or a prepared offline
package source. See :ref:`model_virtual_env` for dependency overrides and local
wheel sources, and :ref:`using_docker_compose` for offline deployments.

The following sections describe the available engines. Manual installation is
covered in :ref:`manual_backend_installation` for deployments that disable model
virtual environments.


.. _inference_backend:

Transformers Backend
--------------------
PyTorch (transformers) supports the inference of most state-of-art models. It is the default backend for models in PyTorch format.

Notes:

- The transformers engine supports ``pytorch`` / ``gptq`` / ``awq`` / ``bnb`` / ``fp4`` formats.
- FP4 format requires ``transformers`` with ``FPQuantConfig`` support. Use
  :ref:`model_virtual_env` to override dependencies for a model when needed.


vLLM Backend
------------
vLLM is a fast and easy-to-use library for LLM inference and serving. Xinference will choose vLLM as the backend to achieve better throughput when the following conditions are met:

- The model format is ``pytorch``, ``gptq``, ``awq``, ``fp4``, ``fp8`` or ``bnb``.
- When the model format is ``pytorch``, the quantization is ``none``.
- When the model format is ``awq``, the quantization is ``Int4``.
- When the model format is ``gptq``, the quantization is ``Int3``, ``Int4`` or ``Int8``.
- The system is Linux and has at least one CUDA device
- The model family (for custom models) / model name (for builtin models) is within the list of models supported by vLLM

Currently, supported models include:

.. vllm_start

- ``code-llama``, ``code-llama-instruct``, ``code-llama-python``, ``deepseek``, ``deepseek-chat``, ``deepseek-coder``, ``deepseek-coder-instruct``, ``deepseek-r1-distill-llama``, ``HuatuoGPT-o1-LLaMA-3.1``, ``llama-2``, ``llama-2-chat``, ``llama-3``, ``llama-3-instruct``, ``llama-3.1``, ``llama-3.1-instruct``, ``llama-3.3-instruct``, ``minicpm5-1b``, ``tiny-llama``, ``Yi``, ``Yi-1.5``, ``Yi-1.5-chat``, ``Yi-1.5-chat-16k``, ``Yi-200k``, ``Yi-chat``
- ``codestral-v0.1``, ``mistral-instruct-v0.1``, ``mistral-instruct-v0.2``, ``mistral-instruct-v0.3``, ``mistral-large-instruct``, ``mistral-nemo-instruct``, ``mistral-v0.1``, ``openhermes-2.5``, ``seallm_v2``
- ``Baichuan-M2``, ``codeqwen1.5``, ``codeqwen1.5-chat``, ``deepseek-r1-distill-qwen``, ``DianJin-R1``, ``fin-r1``, ``HuatuoGPT-o1-Qwen2.5``, ``KAT-V1``, ``marco-o1``, ``qwen1.5-chat``, ``qwen2-instruct``, ``qwen2.5``, ``qwen2.5-coder``, ``qwen2.5-coder-instruct``, ``qwen2.5-instruct``, ``qwen2.5-instruct-1m``, ``qwenLong-l1``, ``QwQ-32B``, ``QwQ-32B-Preview``, ``seallms-v3``, ``skywork-or1``, ``skywork-or1-preview``, ``vibethinker``, ``XiYanSQL-QwenCoder-2504``
- ``llama-3.2-vision``, ``llama-3.2-vision-instruct``
- ``baichuan-2``, ``baichuan-2-chat``
- ``InternLM2ForCausalLM``
- ``qwen-chat``
- ``mixtral-8x22B-instruct-v0.1``, ``mixtral-instruct-v0.1``, ``mixtral-v0.1``
- ``cogagent``
- ``glm-edge-chat``, ``glm4-chat``, ``glm4-chat-1m``
- ``codegeex4``, ``glm-4v``
- ``qwen3.8-max``
- ``seallm_v2.5``
- ``orion-chat``
- ``qwen1.5-moe-chat``, ``qwen2-moe-instruct``
- ``CohereForCausalLM``
- ``deepseek-v2-chat``, ``deepseek-v2-chat-0628``, ``deepseek-v2.5``, ``deepseek-vl2``
- ``deepseek-prover-v2``, ``deepseek-r1``, ``deepseek-r1-0528``, ``deepseek-v3``, ``deepseek-v3-0324``, ``Deepseek-V3.1``, ``moonlight-16b-a3b-instruct``
- ``deepseek-r1-0528-qwen3``, ``qwen3``
- ``minicpm3-4b``
- ``internlm3-instruct``
- ``gemma-3-1b-it``
- ``glm4-0414``
- ``minicpm-2b-dpo-bf16``, ``minicpm-2b-dpo-fp16``, ``minicpm-2b-dpo-fp32``, ``minicpm-2b-sft-bf16``, ``minicpm-2b-sft-fp32``, ``minicpm4``
- ``Ernie4.5``
- ``Qwen3-Coder``, ``Qwen3-Instruct``, ``Qwen3-Thinking``
- ``glm-4.5``, ``GLM-4.6``, ``GLM-4.7``
- ``gpt-oss``
- ``seed-oss``
- ``Qwen3-Next-Instruct``, ``Qwen3-Next-Thinking``
- ``DeepSeek-V3.2``, ``DeepSeek-V3.2-Exp``
- ``MiniMax-M2``, ``MiniMax-M2.5``, ``MiniMax-M2.7``
- ``GLM-4.7-Flash``
- ``glm-5``, ``glm-5.1``, ``glm-5.2``, ``glm-5.3``
- ``DeepSeek-V4-Flash``, ``DeepSeek-V4-Flash-0731``, ``DeepSeek-V4-Pro``
- ``Hy-MT2-1.8B``, ``Hy-MT2-7B``, ``Hy-MT3-1.8B``, ``Hy-MT3-7B``
- ``Hy-MT2-30B-A3B``, ``Hy-MT3-30B-A3B``

.. vllm_end

With model virtual environments enabled, Xinference installs the configured
vLLM dependencies at launch. No separate vLLM or FlashInfer installation command
is required for this path.

.. _installation_gguf:

Llama.cpp Backend
-----------------
Xinference supports models in ``gguf`` format via ``xllamacpp``.
`xllamacpp <https://github.com/xorbitsai/xllamacpp>`_ is developed by Xinference team,
and is the sole backend for llama.cpp since v1.6.0.

.. warning::

    Since Xinference v1.5.0, ``llama-cpp-python`` is deprecated.
    Since Xinference v1.6.0, ``llama-cpp-python`` has been removed.

With per-model virtual environments enabled, Xinference 3.0 automatically
selects the matching ``xllamacpp`` GPU wheel for supported CUDA versions; see
:ref:`user_guide_backends`. For a manual installation into the process
environment, refer to https://github.com/xorbitsai/xllamacpp.

.. _installation_strata:

Strata Backend
--------------

.. versionadded:: v5.1.0

On Linux (x86-64 or ARM64) and Apple Silicon, Xinference reuses ``strata``
on the worker's ``PATH``. If it is missing, the first launch downloads
Strata Terminal, verifies its SHA-256 checksum and installs it in the
model's virtual environment. See :ref:`strata_backend` for a launch example.

If model virtual environments are disabled or the worker is offline,
install `Strata Terminal <https://github.com/Niko1221/Strata/blob/main/docs/INSTALL.md>`_
in advance. Run these checks as the worker's service account.

.. code-block:: bash

   strata --version
   strata models list --installed --output json

SGLang Backend
--------------
SGLang has a high-performance inference runtime with RadixAttention. It significantly accelerates the execution of complex LLM programs by automatic KV cache reuse across multiple calls. And it also supports other common techniques like continuous batching and tensor parallelism.

Select ``SGLang`` as the engine when launching a supported model. Xinference
installs the configured SGLang dependencies in that model's virtual environment;
you do not need to install ``xinference[sglang]`` separately.


MLX Backend
-----------
MLX-lm is designed for Apple silicon users to run LLM efficiently.

Xinference installs the configured MLX dependencies automatically when you launch
a supported model with the MLX engine.

Optional components
-------------------

Token Router
^^^^^^^^^^^^
Token Router is an optional component for routing requests across model replicas.
It is not required to install Xinference or launch models. If your deployment
uses the Token Router Runtime or Router Agent, install the ``router`` extra in
the environment where those processes run::

   pip install "xinference[router]"

When installing from a source checkout, use::

   uv pip install -e ".[router]"

Installing the package creates the ``xinference-router`` and
``xinference-router-agent`` commands. Installing the extra provides their
dependencies; start the required processes separately.

.. _manual_backend_installation:

Manual backend installation
---------------------------
If you disable model virtual environments with
``XINFERENCE_ENABLE_VIRTUAL_ENV=0`` or ``--disable-virtual-env`` at model launch,
install the required backend dependencies in the Xinference Worker environment
yourself. Engine extras such as ``transformers``, ``vllm``, ``sglang``,
``llama_cpp``, and ``mlx`` remain available for this use case, for example:

.. code-block:: bash

   pip install "xinference[transformers]"

Some hardware or quantization configurations require additional installation
steps. Follow the selected backend's installation instructions for compatible
packages and GPU support. Avoid installing unrelated engines together, since
their dependencies may conflict.

.. only:: zh_cn

   Other Platforms
   ---------------

   * :ref:`Ascend NPU <installation_npu>`

Docker Compose deployment
~~~~~~~~~~~~~~~~~~~~~~~~~

.. _installation_docker_compose:

.. versionadded:: v5.0.0

Starting with Xinference 5.0.0, we recommend Docker Compose with the AI Assistant
for Docker deployments. This configuration starts Xinference and Xagent together.

Xinference automatically launches the dedicated Qwen3.5 0.8B (Q4_K_M) model
when the assistant starts.

.. code-block:: bash

   git clone https://github.com/xorbitsai/inference.git
   cd inference/xinference/deploy/docker
   docker compose -f docker-compose.yml -f docker-compose.assistant.yml up -d

For CPU-only hosts, add ``-f docker-compose.cpu.yml`` before
``-f docker-compose.assistant.yml``. See :ref:`using_docker_compose` for
prerequisites, the initial login, and remote access.
