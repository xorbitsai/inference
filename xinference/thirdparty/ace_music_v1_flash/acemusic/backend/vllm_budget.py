"""How much of a shared GPU the vLLM language model may take.

vLLM's own defaults assume it has the card to itself: a 0.92 memory share and, in this
package, a 12 GiB KV cache. Here the DiT and the audio decoder share the card with it, so a
card gets the budget the service's plan gives its size (the rows of
``src/crates/acemusic/src/plan.rs``, which ``src/tests/test_vllm_budget.py`` checks this
against). The service passes the plan's values itself; this is for every route that does not:
``acemusic profile``, and a worker started without ``--kv-cache-memory-bytes`` or
``--gpu-memory-utilization``.
"""

GIB = 1024**3
MIB = 1024**2

# (largest card in GiB, KV cache in MiB, vLLM memory share), as plan.rs's rows that keep the
# language model resident. Smaller cards stage the models instead; they get the first step.
STEPS = (
    (10.5, 512, 0.3),
    (12.5, 1024, 0.4),
    (22.0, 2048, 0.5),
    (float("inf"), 4096, 0.6),
)


def budget(total_bytes):
    """(KV cache bytes, vLLM memory share) for a card of ``total_bytes``."""
    gib = total_bytes / GIB
    for largest, kv_mib, share in STEPS:
        if gib <= largest:
            return kv_mib * MIB, share
    raise AssertionError("the last step has no upper bound")
