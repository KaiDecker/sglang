"""Opt-in SGLang Qwen3 decode probe for #44855."""
import argparse
import json
import math
import os
from functools import wraps
from importlib.metadata import version
from pathlib import Path

BACKEND = "radix-graph-probe"


def load():
    import torch

    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )
    from sglang.srt.runtime_context import get_memory

    phase = os.environ["RADIX_GRAPH_PROBE_PHASE"]
    original_replay = FullCudaGraphBackend.replay
    witness = None
    captured = False
    forward_calls = 0
    replay_count = 0

    def peak():
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    @wraps(original_replay)
    def replay(self, shape_key, forward_batch, **kwargs):
        nonlocal replay_count
        if not forward_batch.forward_mode.is_decode():
            return original_replay(self, shape_key, forward_batch, **kwargs)
        calls_before = forward_calls
        before = witness.item() if witness is not None else None
        result = original_replay(self, shape_key, forward_batch, **kwargs)
        after = witness.item() if witness is not None else None
        if witness is not None:
            assert captured, "the callback's tensor was never used in capture"
            assert forward_calls == calls_before, "Python forward ran during replay"
            assert after == before + 1, (before, after)
        replay_count += 1
        print(
            "RADIX_PROBE_REPLAY",
            json.dumps({"count": replay_count, "before": before, "after": after, **peak()}),
            flush=True,
        )
        return result

    FullCudaGraphBackend.replay = replay
    if phase == "baseline":
        return

    from sglang.srt.mem_cache.registry import (
        default_radix_cache_factory,
        register_radix_cache_backend,
    )

    def prepare(worker, capture_decode_cuda_graph):
        nonlocal witness, captured, forward_calls
        runner = worker.model_runner
        assert runner.token_to_kv_pool is not None and runner.attn_backend is not None
        if witness is not None:
            return
        assert get_memory().radix_cache_backend == BACKEND
        witness = torch.zeros((), dtype=torch.int64, device=runner.device)
        original_forward = runner.model.forward

        @wraps(original_forward)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            nonlocal captured, forward_calls
            if forward_batch.forward_mode.is_decode():
                forward_calls += 1
                witness.add_(1)
                if torch.cuda.is_current_stream_capturing() and not captured:
                    captured = True
                    print("RADIX_PROBE_CAPTURE", witness.data_ptr(), flush=True)
                elif phase == "eager":
                    print("RADIX_PROBE_EAGER", witness.item(), json.dumps(peak()), flush=True)
            return original_forward(input_ids, positions, forward_batch, *args, **kwargs)

        runner.model.forward = forward
        print("RADIX_PROBE_PREPARE", witness.data_ptr(), capture_decode_cuda_graph, flush=True)

    def factory(ctx):
        assert witness is not None, "cache factory ran without preparation"
        assert captured == (phase == "graph"), (captured, phase)
        print("RADIX_PROBE_FACTORY", json.dumps(peak()), flush=True)
        return default_radix_cache_factory(ctx)

    register_radix_cache_backend(BACKEND, factory, prepare_worker=prepare)


def run(phase, model, result_path):
    os.environ["SGLANG_PLUGINS"] = "radix_graph_probe"
    os.environ["RADIX_GRAPH_PROBE_PHASE"] = phase
    os.environ["SGLANG_LOG_DECODE_GRAPH_KEY"] = "1"
    import sglang
    import torch

    print(
        "RADIX_PROBE_ENV",
        json.dumps(
            {
                "source": sglang.__file__,
                "model": model,
                "gpu": torch.cuda.get_device_name(),
                "cc": torch.cuda.get_device_capability(),
                "torch_cuda": torch.version.cuda,
                "versions": {
                    name: version(name)
                    for name in ("torch", "triton", "sglang-kernel", "flashinfer-python", "transformers")
                },
            }
        ),
        flush=True,
    )
    engine = sglang.Engine(
        model_path=model,
        tp_size=1,
        dtype="float16",
        attention_backend="triton",
        context_length=256,
        max_total_tokens=1024,
        max_running_requests=1,
        mem_fraction_static=0.55,
        disable_overlap_schedule=True,
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=phase == "eager",
        cuda_graph_max_bs_decode=1,
        radix_cache_backend=BACKEND if phase in ("graph", "eager") else None,
    )
    try:
        results = [
            engine.generate(
                input_ids=ids,
                sampling_params={"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
                return_logprob=True,
            )
            for ids in ([9707, 11, 358, 1097], [785, 6722, 315, 9822, 374])
        ]
        compact = [
            {
                "ids": item["output_ids"],
                "logprobs": [row[0] for row in item["meta_info"]["output_token_logprobs"]],
            }
            for item in results
        ]
        for item in compact:
            assert len(item["ids"]) == len(item["logprobs"]) == 8, item
        Path(result_path).write_text(json.dumps(compact, indent=2) + "\n")
        print("RADIX_PROBE_RESULTS", json.dumps(compact), flush=True)
    finally:
        engine.shutdown()


def compare(root):
    outputs = {
        phase: json.loads((root / f"gpu-{phase}.json").read_text())
        for phase in ("baseline", "default", "graph", "eager")
    }
    reference = outputs["eager"]
    for phase, results in outputs.items():
        assert len(results) == len(reference)
        largest_error = 0.0
        for result, expected in zip(results, reference, strict=True):
            assert result["ids"] == expected["ids"], (phase, result, expected)
            for got, want in zip(result["logprobs"], expected["logprobs"], strict=True):
                assert math.isfinite(got) and math.isfinite(want)
                largest_error = max(largest_error, abs(got - want))
        assert largest_error <= 0.03, (phase, largest_error)
        log = (root / f"gpu-{phase}.log").read_text()
        replay_lines = [line for line in log.splitlines() if line.startswith("RADIX_PROBE_REPLAY ")]
        if phase != "eager":
            assert len(replay_lines) >= 14, (phase, len(replay_lines))
        else:
            assert not replay_lines
        if phase == "graph":
            assert log.index("RADIX_PROBE_PREPARE ") < log.index("RADIX_PROBE_CAPTURE ") < log.index("RADIX_PROBE_FACTORY ")
            for line in replay_lines:
                record = json.loads(line.split(" ", 1)[1])
                assert record["after"] == record["before"] + 1
        elif phase in ("baseline", "default"):
            assert "RADIX_PROBE_PREPARE " not in log and "RADIX_PROBE_CAPTURE " not in log
        else:
            assert log.count("RADIX_PROBE_EAGER ") >= 14
        print(phase, "replays", len(replay_lines), "max logprob error vs eager", largest_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("baseline", "default", "graph", "eager", "compare"))
    parser.add_argument("path")
    parser.add_argument("result_path", nargs="?")
    args = parser.parse_args()
    if args.phase == "compare":
        compare(Path(args.path))
    else:
        run(args.phase, args.path, args.result_path)
