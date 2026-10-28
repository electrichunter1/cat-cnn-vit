"""Process-scoped execution policy for reproducible checkpoint forward passes."""
from contextlib import contextmanager
import torch

EXACT_GELU = {"version": "exact_gelu_v1", "mha_fastpath_enabled": False, "gelu_approximation": "none"}


@contextmanager
def execution_policy(policy=None):
    previous = torch.backends.mha.get_fastpath_enabled()
    if policy is not None:
        if policy != EXACT_GELU:
            raise ValueError("Unsupported checkpoint execution policy")
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)


def checkpoint_execution(checkpoint):
    return execution_policy(checkpoint.get("execution_semantics"))
