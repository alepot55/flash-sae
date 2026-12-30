import pytest
import torch

from flash_sae import backend

if backend.kernels is not None:
    from tests import interpreter

BACKENDS = ["pytorch"]
if backend.kernels is not None:
    BACKENDS.append("interpreted")
    if torch.cuda.is_available():
        BACKENDS.append("gpu")


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture(params=BACKENDS)
def device(request, monkeypatch) -> str:
    """The device to test on. Each test runs in PyTorch, through the kernels, and on a GPU."""
    if request.param == "interpreted":
        monkeypatch.setattr(backend, "uses_triton", lambda tensor: True)
        monkeypatch.setattr(backend.kernels, "launch", interpreter.launch)
    elif request.param == "pytorch":
        monkeypatch.setattr(backend, "uses_triton", lambda tensor: False)
    return "cuda" if request.param == "gpu" else "cpu"
