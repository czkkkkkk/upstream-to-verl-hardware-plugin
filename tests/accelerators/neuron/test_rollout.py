# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU rollout contract tests using the same scoped server stand-ins as TPU."""

import asyncio
import copy
import importlib
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from hydra.utils import get_class

from verl_hardware_plugin.accelerators.neuron.registration import load_rollout
from verl_hardware_plugin.accelerators.neuron.rollout.worker_extension import NeuronWorkerExtension


class _FakeHttpServer:
    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3"))

    def _preprocess_engine_kwargs(self, engine_kwargs):
        pass


@pytest.fixture
def neuron_vllm():
    """Exercise our server hooks without importing or starting a vLLM engine."""
    server_module = "verl.workers.rollout.vllm_rollout.vllm_async_server"
    target = "verl_hardware_plugin.accelerators.neuron.rollout.vllm_neuron"
    upstream = ModuleType(server_module)
    upstream.vLLMHttpServer = _FakeHttpServer
    upstream.vLLMReplica = type("_FakeReplica", (), {})
    config_module = "vllm_neuron.model.neuron_config"
    native = ModuleType(config_module)
    native.OnDeviceSamplingConfig = SimpleNamespace
    with mock.patch.dict(sys.modules, {server_module: upstream, config_module: native}):
        sys.modules.pop(target, None)
        yield importlib.import_module(target)
        sys.modules.pop(target, None)


def test_rollout_entry_points_resolve(neuron_vllm):
    assert load_rollout() is neuron_vllm.NeuronVLLMReplica
    extension = neuron_vllm.NeuronVLLMHttpServer._get_worker_extension_cls(None)
    assert get_class(extension) is NeuronWorkerExtension


def server(returns):
    return SimpleNamespace(
        _submission_paused=True,
        _sync_connected=True,
        _sync_spec=SimpleNamespace(timeout_s=10),
        _sync_schedule=[],
        _sync_bucket_bytes=1024,
        config=SimpleNamespace(tensor_model_parallel_size=2),
        collective_rpc=AsyncMock(side_effect=returns),
        engine=SimpleNamespace(reset_prefix_cache=AsyncMock()),
        global_steps=0,
    )


def test_rollout_environment_does_not_autoload_training_backend(neuron_vllm):
    environment = neuron_vllm.serving_environment()
    assert environment["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert environment["VERL_NEURON_PROCESS_ROLE"] == "rollout"
    assert environment["VLLM_NEURON_BACKEND"] == "neuron_native"
    assert "VLLM_USE_V2_MODEL_RUNNER" not in environment


def test_server_translates_ray_core_allocation_for_vllm_children(monkeypatch, neuron_vllm):
    from verl.workers.config.rollout import RolloutConfig

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "6,7")
    monkeypatch.setenv("NEURON_VISIBLE_DEVICES", "0,1")
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = RolloutConfig(name="vllm")
    kwargs = {}
    instance._preprocess_engine_kwargs(kwargs)
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert "NEURON_RT_VISIBLE_CORES" not in os.environ
    assert os.environ["NEURON_VISIBLE_DEVICES"] == "6,7"
    assert kwargs["distributed_executor_backend"] == "mp"
    assert kwargs["async_scheduling"] is False
    assert kwargs["worker_cls"] == "verl_hardware_plugin.accelerators.neuron.rollout.worker.NeuronRLWorker"
    assert kwargs["additional_config"]["neuron_config"]["enable_structured_outputs"] is True
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"]["full_vocab_gumbel"] is True


def test_server_rejects_sampling_options_native_generation_cannot_honor(neuron_vllm):
    preprocess = neuron_vllm.NeuronVLLMHttpServer._preprocess_sampling_params
    preprocess(None, {"temperature": 1.0, "top_k": -1, "top_p": 1.0})
    with pytest.raises(ValueError, match="repetition_penalty"):
        preprocess(None, {"repetition_penalty": 1.1})


def test_update_requires_pause(neuron_vllm):
    instance = server([])
    instance._submission_paused = False
    with pytest.raises(RuntimeError, match="paused"):
        asyncio.run(neuron_vllm.NeuronVLLMHttpServer.update_weights(instance, global_steps=1))
    instance.collective_rpc.assert_not_called()


def test_rollout_rejects_missing_sampled_token_logprobs(neuron_vllm):
    output = SimpleNamespace(token_ids=[7, 8], log_probs=[])
    with pytest.raises(RuntimeError, match="each sampled token"):
        neuron_vllm.NeuronVLLMHttpServer._validate_output(output, True)
    output.log_probs = [-0.5, -1.0]
    neuron_vllm.NeuronVLLMHttpServer._validate_output(output, True)


def test_collective_rpc_returns_worker_acknowledgements(neuron_vllm):
    instance = SimpleNamespace(engine=SimpleNamespace(collective_rpc=AsyncMock(return_value=[3, 4])))
    result = asyncio.run(neuron_vllm.NeuronVLLMHttpServer.collective_rpc(instance, "weight_sync_recv", timeout=12))
    assert result == [3, 4]
    instance.engine.collective_rpc.assert_awaited_once_with(method="weight_sync_recv", timeout=12, args=(), kwargs=None)


@pytest.mark.parametrize("config_value", [{"repetition_penalty": 1.2}, {"full_determinism": True}])
def test_generate_validates_configuration_defaults(neuron_vllm, config_value):
    from omegaconf import OmegaConf

    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = OmegaConf.create({"full_determinism": False, "seed": 42, **config_value})
    instance.replica_rank = 0
    with pytest.raises(ValueError, match="Native Neuron sampling"):
        asyncio.run(instance.generate([1], {}, "request"))


@pytest.mark.parametrize("tokens,logprobs", [([2], [-0.4]), ([], None)])
def test_generate_delegates_and_preserves_abort(neuron_vllm, monkeypatch, tokens, logprobs):
    from omegaconf import OmegaConf

    result = SimpleNamespace(token_ids=tokens, log_probs=logprobs)
    generate = AsyncMock(return_value=result)
    monkeypatch.setattr(_FakeHttpServer, "generate", generate, raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = OmegaConf.create({"full_determinism": False})
    params = {"logprobs": True}
    assert asyncio.run(instance.generate([1], params, "request")) is result
    assert params == {"logprobs": True}
    assert generate.call_args.args[1]["detokenize"] is False
    if tokens:
        result.log_probs = []
        with pytest.raises(RuntimeError, match="each sampled token"):
            asyncio.run(instance.generate([1], params, "request"))


@pytest.mark.parametrize("returns", [[[5, 0]], [[5]]])
def test_failed_update_does_not_advance_policy(returns, neuron_vllm):
    instance = server(returns)
    with pytest.raises(RuntimeError):
        asyncio.run(neuron_vllm.NeuronVLLMHttpServer.update_weights(instance, global_steps=1))
    assert instance.global_steps == 0
    assert instance._submission_paused
    instance.engine.reset_prefix_cache.assert_not_called()


def test_update_advances_after_all_workers_apply(neuron_vllm):
    instance = server([[5, 5]])
    result = asyncio.run(neuron_vllm.NeuronVLLMHttpServer.update_weights(instance, global_steps=1))
    assert instance.global_steps == 1
    assert result["timing_s/neuron_nixl/receive"] >= 0
    instance.collective_rpc.assert_awaited_once_with("weight_sync_recv", timeout=None, args=([], 1024))
    instance.engine.reset_prefix_cache.assert_awaited_once()


def test_qwen35_rollout_configures_v2_device_sampling_before_compile(monkeypatch, neuron_vllm):
    from verl.workers.rollout import utils

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.delenv("TORCH_CACHING_PRECOMPILE", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DISABLE_PARALLEL_TRACE", raising=False)

    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5"), tokenizer=list(range(31)), processor=object()
    )
    monkeypatch.setattr(utils, "get_vision_placeholder_token_ids", lambda processor: [17, 18])
    kwargs = {
        "additional_config": {
            "neuron_config": {"num_seqs_buckets": [1, 2], "on_device_sampling_config": {"max_top_k": 128}}
        }
    }
    instance._preprocess_engine_kwargs(kwargs)
    assert kwargs["hf_overrides"] == {
        "architectures": ["Qwen3_5ForCausalLM"],
        "sampling_vocab_size": 31,
        "suppressed_token_ids": [17, 18],
    }
    assert kwargs["additional_config"]["neuron_config"] == {
        "num_seqs_buckets": [1, 2],
        "on_device_sampling_config": {"max_top_k": 128},
    }
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "1"


def speculative_config(**overrides):
    from omegaconf import OmegaConf

    config = {
        "calculate_log_probs": False,
        "temperature": 1.0,
        "top_k": 256,
        "val_kwargs": {"do_sample": True, "temperature": 0.6, "top_k": 20, "top_p": 1.0},
        "mtp": {"enable": False, "enable_rollout": False},
    }
    return OmegaConf.merge(OmegaConf.create(config), OmegaConf.create(overrides))


@pytest.mark.parametrize("method", ["dflash", "eagle3"])
def test_speculative_decoding_selects_the_device_sampler(monkeypatch, neuron_vllm, method):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config()
    kwargs = {"speculative_config": {"method": method, "model": "/draft", "num_speculative_tokens": 15}}
    instance._preprocess_engine_kwargs(kwargs)
    assert instance._speculative_decoding
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"] == {"max_top_k": 256}
    assert kwargs["speculative_config"]["method"] == method


@pytest.mark.parametrize(
    "overrides,method,match",
    [
        ({}, "ngram", "supports methods dflash, eagle3"),
        ({}, None, "supports methods dflash, eagle3"),
        ({"calculate_log_probs": True}, "dflash", "calculate_log_probs=false"),
        ({"top_k": -1}, "dflash", "top_k=-1"),
        ({"top_k": 512}, "dflash", "top_k=512"),
        ({"val_kwargs": {"top_k": -1}}, "dflash", "top_k=-1"),
        ({"mtp": {"enable": True, "enable_rollout": True}}, "dflash", "MTP"),
    ],
)
def test_speculative_decoding_rejects_unsupported_rollout_settings(monkeypatch, neuron_vllm, overrides, method, match):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(**overrides)
    with pytest.raises(ValueError, match=match):
        instance._preprocess_engine_kwargs({"speculative_config": {"method": method}})


def test_speculative_decoding_allows_greedy_validation_without_top_k(monkeypatch, neuron_vllm):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(val_kwargs={"do_sample": False, "top_k": -1})
    instance._preprocess_engine_kwargs({"speculative_config": {"method": "dflash"}})


def test_speculative_decoding_is_rejected_for_the_qwen38_rollout(monkeypatch, neuron_vllm):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config()
    instance.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5"))
    with pytest.raises(ValueError, match="Qwen3.8"):
        instance._preprocess_engine_kwargs({"speculative_config": {"method": "dflash"}})


@pytest.mark.parametrize(
    "params,match",
    [
        ({"temperature": 1.0, "top_k": 256, "logprobs": True}, "token ids only"),
        ({"temperature": 1.0, "top_k": 256, "logprobs": 0}, "token ids only"),
        ({"temperature": 1.0, "top_k": -1}, "at most 256 candidates"),
        ({"temperature": 1.0, "top_k": 0}, "at most 256 candidates"),
        ({"temperature": 0.0, "top_k": -1, "logprobs": False}, None),
        ({"temperature": 1.0, "top_k": 256, "top_p": 0.9, "logprobs": False}, None),
    ],
)
def test_speculative_requests_need_token_ids_only_and_a_bounded_top_k(neuron_vllm, params, match):
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance._speculative_decoding = True
    if match is None:
        instance._preprocess_sampling_params(params)
    else:
        with pytest.raises(ValueError, match=match):
            instance._preprocess_sampling_params(params)
    # The fallback host sampler can serve an unfiltered request and return log-probabilities.
    instance._speculative_decoding = False
    instance._preprocess_sampling_params({"temperature": 1.0, "top_k": -1, "logprobs": True})


FULL_VOCAB = {"additional_config": {"neuron_config": {"on_device_sampling_config": {"full_vocab_gumbel": True}}}}


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("engine_kwargs", [{}, FULL_VOCAB])
def test_full_vocab_sampler_serves_log_probs_and_unfiltered_top_k(monkeypatch, neuron_vllm, speculative, engine_kwargs):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(calculate_log_probs=True, top_k=-1, top_p=1.0, val_kwargs={"top_k": -1})
    kwargs = copy.deepcopy(engine_kwargs)
    if speculative:
        kwargs["speculative_config"] = {"method": "dflash", "model": "/draft", "num_speculative_tokens": 15}
    instance._preprocess_engine_kwargs(kwargs)
    assert instance._full_vocab_sampling
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"] == {
        "max_top_k": 256,
        "full_vocab_gumbel": True,
    }
    instance._preprocess_sampling_params({"temperature": 1.0, "top_k": -1, "top_p": 1.0, "logprobs": 0})


@pytest.mark.parametrize("sampling", [None, {"full_vocab_gumbel": False}, {"full_vocab_gumbel": "false"}])
def test_full_vocab_opt_out_selects_host_or_capped_device_sampler(neuron_vllm, sampling):
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(top_k=-1, val_kwargs={"top_k": -1})
    neuron_config = {"on_device_sampling_config": sampling}
    instance._preprocess_engine_kwargs({"additional_config": {"neuron_config": neuron_config}})
    assert neuron_config["on_device_sampling_config"] is None
    instance._preprocess_sampling_params({"top_k": 20, "logprobs": True})
    with pytest.raises(ValueError, match="at most 256 candidates"):
        instance._preprocess_engine_kwargs(
            {
                "additional_config": {"neuron_config": {"on_device_sampling_config": sampling}},
                "speculative_config": {"method": "dflash"},
            }
        )


def test_older_build_that_ignores_full_vocab_gumbel(neuron_vllm, monkeypatch):
    native = sys.modules["vllm_neuron.model.neuron_config"]
    monkeypatch.setattr(native, "OnDeviceSamplingConfig", lambda **kwargs: SimpleNamespace())
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(top_k=-1, val_kwargs={"top_k": -1})
    kwargs = {}
    instance._preprocess_engine_kwargs(kwargs)
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"] is None
    with pytest.raises(ValueError, match="vLLM-Neuron build"):
        instance._preprocess_engine_kwargs(copy.deepcopy(FULL_VOCAB))


@pytest.mark.parametrize(
    "overrides",
    [
        {"top_k": 20},
        {"top_p": 0.9},
        {"val_kwargs": {"top_k": 20}},
        {"val_kwargs": {"top_p": 0.9}},
        {"val_kwargs": {"do_sample": False, "temperature": 0.6, "top_k": 20}},
    ],
)
def test_filtered_rollout_uses_host_unless_full_vocab_is_required(monkeypatch, neuron_vllm, overrides):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    defaults = {"top_k": -1, "top_p": 1.0, "val_kwargs": {"top_k": -1}}
    instance.config = speculative_config(**defaults)
    instance.config.merge_with(overrides)
    kwargs = {}
    instance._preprocess_engine_kwargs(kwargs)
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"] is None
    with pytest.raises(ValueError, match="top_k=-1 and top_p=1"):
        instance._preprocess_engine_kwargs(copy.deepcopy(FULL_VOCAB))


@pytest.mark.parametrize(
    "params,match",
    [
        ({"temperature": 1.0, "top_k": 50}, "top_k=-1 and top_p=1"),
        ({"temperature": 1.0, "top_p": 0.9}, "top_k=-1 and top_p=1"),
        ({"temperature": 0.0, "top_k": 50}, None),
        ({"temperature": 1.0, "top_k": 0, "logprobs": 0}, None),
    ],
)
def test_full_vocab_requests_must_be_unfiltered(neuron_vllm, params, match):
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance._full_vocab_sampling = True
    instance._speculative_decoding = True
    if match is None:
        instance._preprocess_sampling_params(params)
    else:
        with pytest.raises(ValueError, match=match):
            instance._preprocess_sampling_params(params)


def test_rollout_selects_its_interpreter_only_for_the_server(neuron_vllm, monkeypatch, tmp_path):
    python = tmp_path / "rollout" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o755)
    env = {"LD_LIBRARY_PATH": "/efa", "KEEP": "yes"}
    monkeypatch.delenv("VERL_NEURON_ROLLOUT_PYTHON", raising=False)
    assert neuron_vllm.serving_runtime_env(env) == {"env_vars": env}
    monkeypatch.setenv("VERL_NEURON_ROLLOUT_PYTHON", str(python))
    runtime = neuron_vllm.serving_runtime_env(env)
    assert runtime["py_executable"] == str(python)
    assert runtime["env_vars"]["VIRTUAL_ENV"] == str(python.parent.parent)
    assert runtime["env_vars"]["PATH"].split(os.pathsep)[0] == str(python.parent)
    assert runtime["env_vars"]["LD_LIBRARY_PATH"].split(os.pathsep) == [str(python.parent.parent / "lib"), "/efa"]
    assert env == {"LD_LIBRARY_PATH": "/efa", "KEEP": "yes"}


def test_verl_pause_maps_to_vllm_scheduler_mode(neuron_vllm, monkeypatch):
    class Engine:
        async def pause_generation(self, *, mode="abort", clear_cache=True):
            return mode, clear_cache

    monkeypatch.setattr(_FakeHttpServer, "run_server", AsyncMock(), raising=False)
    server = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    server.engine = Engine()
    asyncio.run(server.run_server(None))
    pause = server.engine.pause_generation
    assert asyncio.run(pause(wait_for_inflight_requests=False)) == ("abort", True)
    assert asyncio.run(pause(wait_for_inflight_requests=True, clear_cache=False)) == ("wait", False)
    assert asyncio.run(pause(mode="keep")) == ("keep", True)
    with pytest.raises(TypeError):
        asyncio.run(pause(mode="keep", wait_for_inflight_requests=True))
