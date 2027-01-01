"""The kernels compile to PTX. Triton does this without a GPU."""

import pytest

triton = pytest.importorskip("triton")
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from flash_sae import kernels  # noqa: E402

INTEGERS = (
    "rows_ptr",
    "start_ptr",
    "feature_ptr",
    "token_ptr",
    "group_ptr",
    "slot_ptr",
    "count_ptr",
)
LOW = ("low_dec_ptr", "low_enc_ptr", "error_ptr", "x_ptr", "acts_ptr", "threshold_ptr", "value_ptr")
FLOATS = ("lr", "scale", "beta1", "beta2", "step_size", "root_correction2", "eps")

VARIANTS = [
    (kernels.select_kernel, dict(SHARED=False, BLOCK=1024)),
    (kernels.select_kernel, dict(SHARED=True, BLOCK=1024)),
    (kernels.decode_kernel, dict(BIAS=True, RESIDUAL=True)),
    (kernels.decode_kernel, dict(BIAS=False, RESIDUAL=False)),
    (kernels.measure_kernel, dict(GROUPS=1, NORM=True)),
    (kernels.measure_kernel, dict(GROUPS=3, NORM=False)),
    (kernels.update_kernel, dict(GROUPS=1, EXTRA=True, COPY=True)),
    (kernels.update_kernel, dict(GROUPS=3, EXTRA=False, COPY=False)),
]


@pytest.mark.parametrize("d_model", [768, 4096])
@pytest.mark.parametrize("low", ["bf16", "fp32"])
@pytest.mark.parametrize(("kernel", "constants"), VARIANTS)
def test_compiles(kernel, constants, low, d_model):
    options = {"num_warps": 4}
    if "WIDTH" in kernel.arg_names:
        layout = kernels.layout(d_model)
        options["num_warps"] = layout.pop("num_warps")
        constants = constants | layout
    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            signature[name] = "constexpr"
        elif name in INTEGERS:
            signature[name] = "*i32"
        elif name == "index_ptr":
            signature[name] = "*i64"
        elif name.endswith("_ptr"):
            signature[name] = f"*{low}" if name in LOW else "*fp32"
        else:
            signature[name] = "fp32" if name in FLOATS else "i32"
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    binary = triton.compile(source, target=GPUTarget("cuda", 80, 32), options=options)
    assert ".entry" in binary.asm["ptx"]
