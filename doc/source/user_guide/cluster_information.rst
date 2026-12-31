.. _cluster_information:

Cluster information
===================

Open **Cluster Information** to inspect Worker, Supervisor and Router nodes. Search Workers by node address or GPU model, and switch between GPU grid and list views.

The GPU grid shows up to four cards per row and two rows per page on wide screens, or two cards per row on narrow screens. Use the arrows to see additional devices, and select a card to see its model and used, total and available GPU memory. Each card shows GPU utilization and memory usage; progress bars turn red above 90%. Null or non-finite readings are shown as unavailable; backend zero sentinels can still appear as 0% utilization.

Detailed cluster API
--------------------

``GET /v1/cluster/info?detailed=true`` includes a ``gpus`` array for each Worker. Each device reports ``index``, ``name``, ``utilization``, ``memory_used``, ``memory_total``, ``memory_available``. ``index`` is an opaque device key (for example, ``"gpu-0"`` or ``"gpu-0-0"``), not a numeric ordinal. Utilization is a percentage and memory values are in bytes. Memory without explicitly normalized measurements is ``null``, including legacy Worker reports and backend placeholders. Some backends return zero for unsupported utilization, which cannot be distinguished from measured 0%. Compact responses keep their existing structure.

Registered Workers appear in both responses even before their first resource report or when health checks are disabled. Without a report, the compact response includes two resource fields. ``gpu_count`` comes from registration and ``gpu_vram_total`` is ``0``. The detailed response also returns an empty ``gpus`` array, ``0`` for ``gpu_vram_available``, and ``null`` for ``gpu_utilization`` and all CPU and system memory fields.
