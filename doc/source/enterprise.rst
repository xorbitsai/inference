.. _enterprise:

Enterprise and hosted services
==============================

Xinference Enterprise adds autoscaling, high availability, and team workflows to the
open-source inference platform. Deploy it in your own cloud or data center.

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
      * - Autoscaling with GPU pools and replica bounds
        - |not-included|
        - |included|
      * - Automatic Supervisor failover
        - |not-included|
        - |included|
      * - Reusable roles and page permissions
        - |not-included|
        - |included|
      * - Google / Feilian SSO account binding
        - |not-included|
        - |included|
      * - MySQL / PostgreSQL / DM8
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
      * - Accounts / API keys / OIDC / audit logs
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
