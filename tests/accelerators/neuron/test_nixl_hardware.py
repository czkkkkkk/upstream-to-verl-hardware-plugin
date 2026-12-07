# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Opt-in native-to-lite HBM prefix writes, repeated payload sizes, and explicit cores."""

import json
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path

import pytest


def probe_process(role, core):
    from verl_hardware_plugin.accelerators.neuron.runtime import public_runtime_env, serving_runtime_env

    shared = public_runtime_env()
    environment = {
        **os.environ,
        **shared.get("env_vars", {}),
        "VERL_PLATFORM": "aws",
        "VERL_NEURON_PROCESS_ROLE": "rollout" if role == "receiver" else "trainer",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "VLLM_PLUGINS": "",
        "VLLM_NEURON_BACKEND": "neuron_native",
        "NEURON_RT_VISIBLE_CORES": core,
        "NEURON_LOGICAL_NC_CONFIG": "2",
        "NEURON_RT_MAP_HBM": "1",
        "NEURON_RT_ENABLE_P2P": "0",
        "FI_EFA_ENABLE_SHM_TRANSFER": "0",
    }
    environment.pop("FI_EFA_IFACE", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(Path(__file__).resolve().parents[3]), environment.get("PYTHONPATH")))
    )
    if not shared:
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(Path(sys.prefix) / "lib"), environment.get("LD_LIBRARY_PATH")))
        )
    runtime = serving_runtime_env(environment) if role == "receiver" else {"env_vars": environment}
    executable = runtime.get("py_executable") or shared.get("py_executable") or shlex.quote(sys.executable)
    return shlex.split(executable), runtime["env_vars"]


@pytest.mark.parametrize("split", [False, True])
def test_probe_selects_role_interpreter_and_libraries(tmp_path, monkeypatch, split):
    trainer = tmp_path / "trainer env" / "bin" / "python"
    rollout = tmp_path / "rollout env" / "bin" / "python"
    for python in (trainer, rollout):
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
    monkeypatch.setenv("VERL_NEURON_PYTHON", str(trainer))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/efa")
    monkeypatch.delenv("VERL_NEURON_ROLLOUT_PYTHON", raising=False)
    if split:
        monkeypatch.setenv("VERL_NEURON_ROLLOUT_PYTHON", str(rollout))
    for role, expected in (("sender", trainer), ("receiver", rollout if split else trainer)):
        command, environment = probe_process(role, "8")
        code = "import os, sys; print(sys.executable); print(os.environ['LD_LIBRARY_PATH'])"
        python, libraries = subprocess.check_output([*command, "-c", code], env=environment, text=True).splitlines()
        assert python == str(expected)
        assert libraries.split(os.pathsep)[0] == str(expected.parent.parent / "lib")
        assert "/efa" in libraries.split(os.pathsep)


@pytest.mark.skipif(os.environ.get("RUN_NEURON_NIXL_TESTS") != "1", reason="Requires two idle Trainium cores and EFA")
def test_native_to_lite_nixl_without_engine_dependency(tmp_path):
    cores = [os.environ.get("TRAINER_CORE", "4"), os.environ.get("ROLLOUT_CORE", "8")]
    assert cores[0] != cores[1], "Trainer and receiver require separate cores"
    devices = json.loads(subprocess.check_output(["/opt/aws/neuron/bin/neuron-ls", "--json-output"]))
    for core in cores:
        device = next(device for device in devices if int(core) in device["neuroncore_ids"])
        assert not device["neuron_processes"], f"Core {core} requires an idle Neuron device"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    children = []
    try:
        for role, core in zip(("sender", "receiver"), cores, strict=True):
            command, environment = probe_process(role, core)
            log_path = tmp_path / f"{role}.log"
            with log_path.open("w") as output:
                child = subprocess.Popen(
                    [*command, str(Path(__file__).resolve()), role, str(port), core],
                    env=environment,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
            children.append((child, log_path))
        for child, log_path in children:
            assert child.wait(timeout=240) == 0, log_path.read_text()
            print(log_path.read_text())
    finally:
        for child, log_path in children:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def run_probe(role, port, core):
    from importlib import import_module
    from importlib.metadata import version
    from importlib.util import find_spec

    print(f"{role}: {sys.executable}, vLLM {version('vllm')}, vLLM-Neuron {version('vllm-neuron')}", flush=True)
    assert find_spec("neuron_rl_core") is None, "Run acceptance with the forbidden dependency uninstalled"
    import_module("libtorch_neuronx_lite" if role == "receiver" else "torch_neuronx")
    import torch

    from verl_hardware_plugin.accelerators.neuron.weight_sync.nixl_transport import (
        NixlEndpoint,
        NixlTopology,
        control_store,
        synchronize,
    )

    sender = role == "sender"
    spec = NixlTopology("127.0.0.1", int(port), 1, 1, 120)
    store = control_store(spec, master=sender)
    endpoint = NixlEndpoint(store, "probe", "neuron:0", int(core), sender=sender, lite=not sender, timeout_s=120)
    try:
        endpoint.register(4 * 1024 * 1024)
        address = endpoint.address
        capacity = endpoint.buffer.numel()
        lengths = (capacity, 0, 17, capacity // 2 + 3, 17, 0, capacity)
        expected = torch.zeros(capacity, dtype=torch.bfloat16)
        if sender:
            from torch_neuronx import metrics

            metrics.set_enabled(True)

        def compilation_counts():
            if not sender:
                return {}
            return {
                name: value["total_samples"] if isinstance(value, dict) else value
                for name, value in metrics.get_metrics_dict().items()
                if "compil" in name.lower()
            }

        baseline_compilations = compilation_counts()
        for update in range(2):
            for index, numel in enumerate(lengths):
                if not numel:
                    continue
                pattern = ((torch.arange(capacity) % 127) - 63 + index + update * len(lengths)).to(torch.bfloat16)
                if sender:
                    # Fixed device copy shape; only the CPU-side NIXL byte count changes.
                    endpoint.buffer.copy_(pattern)
                    endpoint.push(numel)
                else:
                    expected[:numel].copy_(pattern[:numel])
                    endpoint.receive(lambda slot: torch.testing.assert_close(slot.cpu(), expected, rtol=0, atol=0))
                assert endpoint.address == address
        synchronize(lite=not sender)
        assert endpoint.sequence == 2 * sum(numel > 0 for numel in lengths)
        assert compilation_counts() == baseline_compilations, "Transfer lengths triggered native compilation activity"
        if sender:
            assert set(endpoint.transfers) == {numel * 2 for numel in lengths if numel}
            print(f"sender: native compilation counters unchanged: {compilation_counts()}")
        print(
            f"{role}: {endpoint.sequence} NIXL/LIBFABRIC writes passed; "
            f"{2 * sum(lengths) * 2} payload bytes; untouched suffixes verified"
        )
    finally:
        endpoint.close()


if __name__ == "__main__":
    run_probe(*sys.argv[1:])
