.. _enterprise:

Enterprise and hosted services
==============================

Xinference Enterprise is the commercial edition for teams operating models in their own cloud
or data center. It builds on the open-source inference runtime and adds shared administration,
high availability, and managed batch and fine-tuning workflows.

Enterprise includes the SaaS edition as a delivery option for larger deployments.

Community and Enterprise
------------------------

The open-source edition already includes the model catalog, multiple engines, heterogeneous
hardware, distributed serving, a Web UI, accounts, API keys, per-user permissions, OIDC login,
and audit logs. Enterprise extends these capabilities for team operations.

.. container:: table-responsive

   .. list-table::
      :header-rows: 1
      :widths: 18 36 46

      * - Area
        - Community
        - Enterprise
      * - Inference runtime
        - Model catalog, engines, heterogeneous hardware, and distributed serving.
        - Built on the same open-source runtime.
      * - Autoscaling
        - Online manual replica scale-out and scale-in.
        - Automatically scale replicas from queue pressure and idle time, with GPU resource
          pools and configurable minimum/maximum replica counts.
      * - Identity and access
        - Accounts, API keys, per-user permissions, and OIDC login.
        - Reusable roles, account membership, page permissions, and Google/Feilian SSO account
          bindings.
      * - Management storage
        - Local SQLite accounts and API keys, with local management state.
        - Shared management storage with MySQL, PostgreSQL, or Dameng DM8, in addition to SQLite.
      * - Supervisor availability
        - Supervisor/Worker deployment and upgrade/handoff primitives.
        - Database-coordinated automatic Supervisor failover and planned switching, retaining
          supported running model processes on healthy Workers.
      * - Batch inference
        - Online inference APIs.
        - Persistent JSONL batch jobs with progress, cancellation, result downloads, and
          OpenAI-compatible Batch and Files APIs.
      * - Fine-tuning
        - Serve models and externally prepared LoRA adapters.
        - Manage datasets and training jobs, inspect logs, cancel jobs, resume from checkpoints,
          and download outputs.

Autoscaling is available for supported embedding, reranking, image, video, and audio
model/engine combinations. Configure GPU resources, replica bounds, and scaling thresholds.
The current policy uses automatic placement and one GPU per replica.

High availability is opt-in and requires configured candidates, a shared database, and a load
balancer or virtual IP. It covers Supervisor takeover for supported deployments; it does not
replay requests or recover a failed Worker.

Fine-tuning requires a separately configured training environment on selected Workers.
Supported training methods and hardware depend on the deployment. Enterprise extensions require
a commercial license.

Hosted inference services
-------------------------

Use a hosted OpenAI-compatible API when you want to call models without operating inference
infrastructure. The following services have different operators and hosting locations.

.. container:: table-responsive

   .. list-table::
      :header-rows: 1
      :widths: 30 45 25

      * - Service
        - Operator
        - Hosting location
      * - `Xinference Model API <https://xinference.co>`_
        - Operated by the Xinference team.
        - Australia
      * - `Tuas AI <https://tuas.ai>`_
        - Operated and managed by Tuas AI, powered by Xinference.
        - Singapore

Xinference Cloud also offers managed dedicated deployments. Contact the Xinference team to
discuss a dedicated deployment and its hosting location.

Contact
-------

For Enterprise licensing, deployment options, and support, visit the `Enterprise overview <https://xinference.co/enterprise.html>`_ or email `info@xinference.co <mailto:info@xinference.co>`_. For the Singapore-hosted service, contact `Tuas AI <https://tuas.ai>`_.
