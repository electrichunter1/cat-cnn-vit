"""Process-scoped execution policy for reproducible checkpoint forward passes."""
from contextlib import contextmanager
import torch

EXACT_GELU = {"version": "exact_gelu_ieee_v1", "mha_fastpath_enabled": False, "gelu_approximation": "none",
              "cuda_matmul_fp32_precision": "ieee", "cudnn_conv_fp32_precision": "ieee", "cudnn_benchmark": False}


def validate_checkpoint_execution(checkpoint):
    if checkpoint.get("preprocessing") == "letterbox" or checkpoint.get("preprocessing_spec") is not None:
        if checkpoint.get("preprocessing") != "letterbox":
            raise ValueError("Versioned full-frame checkpoint must declare letterbox preprocessing")
        from data.full_frame import checkpoint_preprocessing
        checkpoint_preprocessing(checkpoint)
        if checkpoint.get("execution_semantics") != EXACT_GELU:
            raise ValueError("Versioned full-frame checkpoint requires canonical exact-GELU/IEEE execution semantics")


@contextmanager
def execution_policy(policy=None):
    previous = torch.backends.mha.get_fastpath_enabled()
    cuda_built = torch.backends.cuda.is_built()
    previous_precision = ((torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision,
                           torch.backends.cudnn.benchmark) if cuda_built else None)
    if policy is not None:
        if policy != EXACT_GELU:
            raise ValueError("Unsupported checkpoint execution policy")
        torch.backends.mha.set_fastpath_enabled(False)
        if cuda_built:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
            torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        if policy is not None:
            torch.backends.mha.set_fastpath_enabled(previous)
            if cuda_built:
                torch.backends.cuda.matmul.fp32_precision = previous_precision[0]
                torch.backends.cudnn.conv.fp32_precision = previous_precision[1]
                torch.backends.cudnn.benchmark = previous_precision[2]


def checkpoint_execution(checkpoint):
    validate_checkpoint_execution(checkpoint)
    return execution_policy(checkpoint.get("execution_semantics"))
