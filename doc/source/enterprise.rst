.. _enterprise:

Enterprise and hosted services
==============================

Xinference Enterprise adds active/standby high availability, centralized security and access
governance, and integrated observability to the open-source inference platform. Deploy it in
your own cloud or data center.

Enterprise includes the SaaS edition as a delivery option for larger deployments.

Open source and Enterprise
--------------------------

.. container:: table-responsive

   .. list-table::
      :header-rows: 1
      :widths: 64 18 18
      :class: edition-comparison

      * - Capability
        - Open source
        - Enterprise
      * - Active/standby control plane and automatic failover
        - |not-included|
        - |included|
      * - Centralized roles and page/API permissions
        - |not-included|
        - |included|
      * - Enterprise SSO and account binding
        - |not-included|
        - |included|
      * - Inference tracing and usage analytics console
        - |not-included|
        - |included|
      * - Autoscaling with GPU pools and replica bounds
        - |not-included|
        - |included|
      * - Multiple database backends
        - |not-included|
        - |included|
      * - OpenAI-compatible Batch / Files APIs
        - |not-included|
        - |included|
      * - Fine-tuning jobs and checkpoint resume
        - |not-included|
        - |included|
      * - Multi-engine, heterogeneous and distributed serving
        - |included|
        - |included|
      * - Web UI / CLI / OpenAI-compatible APIs
        - |included|
        - |included|
      * - Accounts / API keys / OIDC login
        - |included|
        - |included|
      * - Metrics / logs / audit / OpenTelemetry export
        - |included|
        - |included|
      * - Online manual replica scaling
        - |included|
        - |included|

|included| Included · |not-included| Not included

.. dropdown:: Scope and deployment requirements

   Comparison covers built-in edition features. Model, engine, and hardware availability depends on the deployment.

   Autoscaling is available for supported embedding, reranking, image, video, and audio
   model/engine combinations. Configure GPU resources, replica bounds, and scaling thresholds.
   The current policy uses automatic placement and one GPU per replica.

   High availability uses active/standby candidates with database-backed leader election and
   fencing. Supported running models on healthy Workers can remain loaded during takeover.
   Enable it with a shared database and a load balancer or virtual IP; it does not replay
   requests or recover a failed Worker.

   Enterprise security and access governance combines centrally managed roles, page/API
   permissions and SSO account bindings. Monitoring and tracing connection credentials are
   encrypted and access is permission-checked.

   Integrated observability adds an inference trace browser and dashboards for request latency,
   errors and reported token usage. Configure the supported monitoring and tracing integrations
   to enable these views.

   Fine-tuning requires a separately configured training environment on selected Workers.
   Supported training methods and hardware depend on the deployment. Enterprise extensions require
   a commercial license.

Hosted inference services
-------------------------

Use the Xinference Model API for LLMs, embeddings, OCR/document parsing, and video generation
without operating inference infrastructure. The following services have different operators and hosting locations.

.. container:: table-responsive

   .. list-table::
      :header-rows: 1
      :widths: 30 45 25

      * - Service
        - Operator
        - Hosting location
      * - `Xinference Model API <https://cloud.xinference.co/en/hosted-models>`_
        - Operated by the Xinference team.
        - Australia
      * - `Tuas AI <https://tuas.ai>`_
        - Operated and managed by Tuas AI, powered by Xinference.
        - Singapore

Xinference Cloud also offers managed dedicated deployments. Contact the Xinference team to
discuss a dedicated deployment and its hosting location.

Contact
-------

`Enterprise enquiry form <https://docs.google.com/forms/d/e/1FAIpQLSf3f_G6aayz27RMiY8XI2XYXimhlH7H4GpktP6Qq1_7e9VFmQ/viewform>`_

For Enterprise licensing, deployment options, and support, visit the `Enterprise overview <https://xinference.co/enterprise.html>`_ or email `info@xinference.co <mailto:info@xinference.co>`_. For the Singapore-hosted service, contact `Tuas AI <https://tuas.ai>`_.


.. |included| image:: ../../assets/compare-supported.svg
   :alt: Included
   :width: 20px
   :height: 20px
   :align: middle

.. |not-included| image:: ../../assets/compare-undocumented.svg
   :alt: Not included
   :width: 20px
   :height: 20px
   :align: middle
