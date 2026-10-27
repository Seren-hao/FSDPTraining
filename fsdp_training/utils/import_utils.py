import importlib.util

IS_FLA_NPU_AVAILABLE = False
try:
    import fla_npu

    IS_FLA_NPU_AVAILABLE = True
except Exception:
    IS_FLA_NPU_AVAILABLE = False

IS_TRITON_AVAILABLE = False
try:
    import triton

    IS_TRITON_AVAILABLE = True
except Exception:
    IS_TRITON_AVAILABLE = False


def require_fsdp_turbo(feature):
    if importlib.util.find_spec("fsdp_turbo") is None:
        raise ModuleNotFoundError(
            f"No module named 'fsdp_turbo' (required by {feature})"
        )
