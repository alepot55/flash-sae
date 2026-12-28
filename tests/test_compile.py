"""The kernels compile to PTX. Triton does this without a GPU."""

from __future__ import annotations

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from flash_sae.kernels.decoder import _decoder_forward_kernel
from flash_sae.kernels.ghost_grads import _ghost_grads_kernel


@pytest.mark.parametrize(
    ("kernel", "constants"),
    [
        (_decoder_forward_kernel, {"k": 64, "BLOCK_D": 128}),
        (_ghost_grads_kernel, {"BLOCK_B": 32, "BLOCK_D": 64, "BLOCK_DEAD": 64}),
    ],
    ids=["decoder", "ghost_grads"],
)
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_compiles(kernel, constants, dtype) -> None:
    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            signature[name] = "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = "*i32" if "indices" in name else f"*{dtype}"
        else:
            signature[name] = "i32"
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    binary = triton.compile(source, target=GPUTarget("cuda", 89, 32), options={"num_warps": 4})
    assert ".entry" in binary.asm["ptx"]
