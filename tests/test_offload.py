"""Reading from llama.cpp's log whether the layers are on the card. The log lines are what load_tensors and the device list print."""
import pytest

from testnzort import offload
from testnzort import selftest as T
from testnzort.llamacpp import LlamaServer

GPU = """llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 5050 Laptop GPU) (0000:01:00.0) - 7800 MiB free
load_tensors: offloading output layer to GPU
load_tensors: offloading 1 repeating layers to GPU
load_tensors: offloaded 2/2 layers to GPU
load_tensors:        CUDA0 model buffer size =     9.26 MiB
load_tensors:   CPU_Mapped model buffer size =     9.26 MiB
"""


def test_a_server_on_the_card():
    seen = offload.read_log(GPU)
    assert seen["devices"] == [{"backend": "CUDA", "device": "CUDA0", "description": "NVIDIA GeForce RTX 5050 Laptop GPU", "id": "0000:01:00.0"}]
    assert seen["layers"] == [[2, 2]] and seen["buffers_mib"]["CUDA0 model"] == 9.26
    assert offload.faults(seen, 999) == [] and offload.faults(seen, 2) == [] and offload.faults(seen, 1) == []


def test_a_server_that_stayed_on_the_cpu_does_not_count():
    assert offload.faults(offload.read_log("load_tensors: CPU_Mapped model buffer size = 9.26 MiB"), 999)
    assert offload.faults(offload.read_log(GPU.replace("2/2", "0/2")), 999)
    assert offload.faults(offload.read_log(GPU + GPU.replace("2/2", "1/2")), 999)       # a draft model that is only partly there
    assert offload.faults(offload.read_log(""), 0) == []                                # nothing was asked for


def test_a_draft_model_must_be_on_the_card_too():
    one, two = offload.read_log(GPU), offload.read_log(GPU + GPU)
    assert offload.faults(one, 999, models=2) and offload.faults(two, 999, models=2) == []


def test_layers_on_a_card_need_a_log_to_show_it():
    with pytest.raises(RuntimeError, match="without a log"):
        LlamaServer("llama-server", "x.gguf", gpu_layers=999)._check_offload()
    LlamaServer("llama-server", "x.gguf", gpu_layers=0)._check_offload()


def test_the_selftest_says_where_the_layers_were():
    full, part = offload.read_log(GPU), offload.read_log(GPU.replace("2/2", "1/2"))
    said = "\n".join(T.on_the_card({"engine": {"offload": {"dice": full, "walk": full}}}))
    assert "RTX 5050 Laptop GPU (CUDA0)" in said and "every layer" in said and "2 engine starts" in said
    assert "1 of 2 models had only some" in T.on_the_card({"engine": {"offload": {"dice": full, "walk": part}}})[0]
    assert T.on_the_card({"engine": {}}) == []


def test_the_selftest_says_once_that_there_is_no_card(monkeypatch, tmp_path):
    class NoCard:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            raise RuntimeError("the server's log names no graphics card")

        def __exit__(self, *exc):
            pass
    monkeypatch.setattr(T, "LlamaServer", NoCard)
    monkeypatch.setenv("TESTNZORT_GPU_LAYERS", "999")
    with pytest.raises(T.Problem, match="names no graphics card(.|\n)*--llama-server"):
        T.must_use_the_card("llama-server", "dice.gguf", str(tmp_path / "log"))
    monkeypatch.setenv("TESTNZORT_GPU_LAYERS", "0")
    T.must_use_the_card("llama-server", "dice.gguf", str(tmp_path / "log"))
