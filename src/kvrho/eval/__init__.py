"""E3 evaluation: per-head delta-KL under the prefill-then-continuation protocol.

per_head_dkl is the reference (one full forward pass per head/method/budget); per_head_dkl_fast prefills the
context once and runs only the continuation per evaluation, and is tested to match the reference.
"""

from .dkl import CachedContext, continuation_kl, multi_head_dkl, per_head_dkl, per_head_dkl_fast

__all__ = ["CachedContext", "continuation_kl", "multi_head_dkl", "per_head_dkl", "per_head_dkl_fast"]
