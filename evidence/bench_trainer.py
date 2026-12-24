"""Public Qwen3 Trainer benchmark for AReno #588. Run from a single selected checkout."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import torch

from areno import Trainer
from areno.api import CudaConfig, LoraConfig, SamplingParams, TrainSequence
from areno.api.advantages import compute_batch_group_advantages
from areno.api.algorithms import grpo_loss_fn, sft_loss_fn


def observe_worker():
    # The coordinator never owns the training allocator. Measure in the spawned
    # worker around all microbatches, gradient accumulation and optimizer.step.
    from areno.engine import training
    from areno.engine.worker import ArenoWorker

    name = os.environ["AUDIT_SCORER"]
    score = getattr(training, name)
    original = ArenoWorker.train
    calls = 0
    capture = os.environ.get("AUDIT_CAPTURE")
    if capture:
        from safetensors.torch import save_file

        accumulate = training.TrainingManager._accumulate_main_gradients
        state = {}
        replay = {}

        def capture_inputs(module, args):
            from safetensors import safe_open

            with safe_open(Path(os.environ["AUDIT_MODEL"]) / "model.safetensors", framework="pt", device="cpu") as f:
                assert torch.equal(module.weight.detach().cpu(), f.get_tensor("model.embed_tokens.weight"))
            replay["hidden"] = args[0].detach().reshape(-1, module.weight.shape[1]).contiguous().cpu()

        def capture_vjp(grad):
            replay["upstream"] = grad.detach().cpu().contiguous()

        def snapshot(manager):
            accumulate(manager)
            for key, param in manager.worker.adapter_registry.named_parameters():
                state[key] = param.main_grad.detach().cpu().contiguous()
            save_file(state, capture)
            if replay:
                dest = Path(capture).parent / "replay"
                dest.mkdir()
                save_file({**replay, "logp": state["logp"]}, dest / "input.safetensors")

        training.TrainingManager._accumulate_main_gradients = snapshot

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if capture and os.environ["AUDIT_ORACLE"] == "1":
            # Only used in the untimed, single-row calibration run on the original checkout.
            logits, tokens, cu = args
            assert cu.numel() == 2 and logits.shape[0] == 1
            replay["tokens"] = tokens.detach().cpu().contiguous()
            values = logits[0, :-1].float().log_softmax(-1).gather(1, tokens.reshape(-1)[1:, None]).squeeze(1)
            values.register_hook(capture_vjp)
        else:
            values = score(*args, **kwargs)
        if capture:
            state["logp"] = values.detach().cpu().contiguous()
        return values

    def measured(worker, payload):
        nonlocal calls
        calls = 0
        device = worker.device
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        worker_start = time.perf_counter()
        if capture and os.environ["AUDIT_ORACLE"] == "1":
            handle = worker.model.lm_head.register_forward_pre_hook(capture_inputs)
            try:
                stats = original(worker, payload)
            finally:
                handle.remove()
        else:
            stats = original(worker, payload)
        torch.cuda.synchronize(device)
        worker_s = time.perf_counter() - worker_start
        if len(stats) != 1 or not stats[0]["stepped"] or calls != 1:
            raise RuntimeError(f"Expected one update with {name}, got {calls} scorer calls")
        stats[0]["metrics"].update(
            audit_worker_s=worker_s,
            audit_allocated=torch.cuda.max_memory_allocated(device),
            audit_reserved=torch.cuda.max_memory_reserved(device),
            audit_resident=torch.cuda.memory_allocated(device),
            audit_step=stats[0]["global_step"],
            audit_tied=int(worker.model.lm_head.weight.data_ptr() == worker.model.embed_tokens.weight.data_ptr()),
        )
        return stats

    setattr(training, name, counted)
    ArenoWorker.train = measured


def create_trainer(args, logdir, adapter=None):
    torch.manual_seed(args.seed)
    runtime = dict(
        attn_backend="native",
        compile_model=False,
        eager_decode=True,
        activation_checkpointing=True,
        optimizer_state_offload="none",
        keep_rollout_state=True,
    )
    if args.path in ("707", "707off"):
        runtime["cce"] = args.path == "707"
    config = CudaConfig(
        tp_size=1,
        dp_size=1,
        devices=[0],
        runtime=runtime,
        max_running_prompts=4,
        lora=LoraConfig(rank=8, alpha=16, adapter_path=adapter),
        optimizer={"lr": 0.0001, "grad_clip_norm": 1.0},
    )
    trainer = Trainer(world_size=1, model_path=args.model, custom_config=config, metrics_log_dir=str(logdir))
    trainer.init()
    return trainer


def sft_batch(tok, row, context):
    prefix = tok.encode(row["prompt"], add_special_tokens=False)[-(context - 64) :]
    response = tok.encode(row["response"], add_special_tokens=False)[:64]
    assert len(prefix) == context - 64 and len(response) == 64
    return [
        TrainSequence(
            tokens=prefix + response,
            prompt_len=len(prefix),
            scalar_advantage=0.0,
            logprobs=[0.0] * context,
            eos_token_id=tok.eos_token_id,
        )
    ]


async def rollout(trainer, prefix, *, seed, greedy=False):
    params = SamplingParams(max_new_tokens=8, temperature=1.1, ignore_eos=False, seed=seed, greedy=greedy)
    async with trainer.rollout_session(sampling_params=params, proxy=False):
        return trainer.rollout_token_batch([prefix], 1 if greedy else 4, params)[0].sequences


async def grpo_batch(trainer, tok, row, seed):
    prefix = tok.encode(row["prompt"], add_special_tokens=False)
    samples = await rollout(trainer, prefix, seed=seed)
    assert len(prefix) == 48 and len(samples) == 4 and all(1 <= len(s.resp_tokens) <= 8 for s in samples)
    completions = [tok.decode(s.resp_tokens, skip_special_tokens=True) for s in samples]
    rewards = []
    for text in completions:
        first = re.match(r"\s*([0-9]+)", text)
        rewards.append(float(first is not None and int(first.group(1)) == row["answer"]))
    advantages = compute_batch_group_advantages(rewards, [len(samples)])
    batch = [
        TrainSequence(
            tokens=prefix + s.resp_tokens,
            prompt_len=len(prefix),
            reward=r,
            logprobs=[0.0] * len(prefix) + s.resp_logprobs,
            scalar_advantage=a,
            eos_token_id=tok.eos_token_id,
        )
        for s, r, a in zip(samples, rewards, advantages, strict=True)
    ]
    return batch, {"completions": completions, "rewards": rewards}


def checkpoint(trainer, path):
    from safetensors.torch import load_file

    saved = Path(trainer.save_checkpoint(str(path)))
    state = load_file(saved / "adapter_model.safetensors")
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def emit(**row):
    print("AUDIT " + json.dumps(row, allow_nan=False), flush=True)


async def run(args):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    os.environ["ARENO_CCE"] = "1" if args.path == "701" else "0"
    route = {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}.get(args.path, "packed_next_token_logprobs")
    os.environ["AUDIT_SCORER"] = route
    if args.capture:
        os.environ["AUDIT_CAPTURE"] = args.capture
        os.environ["AUDIT_MODEL"] = args.model
        os.environ["AUDIT_ORACLE"] = str(int(args.path == "oracle"))
    data = Path(__file__).with_name(args.algo + ".jsonl")
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    assert len(rows) == 12
    emit(
        path=args.path,
        route=route,
        seed=args.seed,
        algo=args.algo,
        context=56 if args.algo == "grpo" else args.context,
        data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        torch=torch.__version__,
    )
    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=False)
    rl = args.algo == "grpo"
    with tempfile.TemporaryDirectory(dir=logdir) as tmp:
        saved = Path(tmp) / "saved"
        trainer = create_trainer(args, logdir / "train")
        try:
            tok = trainer.get_tokenizer()
            if args.resume:
                initial = checkpoint(trainer, Path(tmp) / "initial")
            for index, row in enumerate(rows[: args.steps]):
                extra = {}
                if rl:
                    batch, extra = await grpo_batch(trainer, tok, row, args.seed + index)
                else:
                    batch = sft_batch(tok, row, args.context)
                start_time = time.time()
                begin = time.perf_counter()
                result = trainer.train(batch, grpo_loss_fn if rl else sft_loss_fn, mini_bs=len(batch))
                seconds = time.perf_counter() - begin
                assert result["audit_step"] == index + 1 and math.isfinite(result["grad_norm"])
                if not rl:
                    assert result["grad_norm"] > 0 and result["sft_target_tokens"] == 64
                tokens = [s.tokens for s in batch]
                emit(
                    phase="warmup" if index < 2 else "measured",
                    start_time=start_time,
                    step=index + 1,
                    wall_s=seconds,
                    tokens=sum(map(len, tokens)),
                    inputs=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                    result=result,
                    **extra,
                )
            if args.resume:
                final = checkpoint(trainer, saved)
                assert final != initial
                prompt = tok.encode("Tell me a fact about rivers.", add_special_tokens=False)
                before = (await rollout(trainer, prompt, seed=args.seed, greedy=True))[0]
        finally:
            trainer.close()

        events = EventAccumulator(str(logdir / "train")).Reload()
        tags = events.Tags()["scalars"]
        emit(scalars=tags)
        if rl:
            for key in ("train/logp_abs_diff_mean", "rollout/rewards_mean"):
                series = [[e.step, e.value] for e in events.Scalars(key)]
                assert len(series) == args.steps and all(math.isfinite(value) for _, value in series)
                emit(tag=key, values=series)
        if args.resume:
            trainer = create_trainer(args, logdir / "restart", str(saved))
            try:
                loaded = checkpoint(trainer, Path(tmp) / "loaded")
                assert final == loaded
                after = (await rollout(trainer, prompt, seed=args.seed, greedy=True))[0]
                assert before.resp_tokens == after.resp_tokens and before.resp_tokens
                error = max(abs(a - b) for a, b in zip(before.resp_logprobs, after.resp_logprobs, strict=True))
                assert error <= 1e-5
                # The first loss after loading is evaluated *before* any restart
                # update. This batch never contributes to the saved adapter.
                heldout = data.with_name("heldout.jsonl")
                validation = [sft_batch(tok, json.loads(line), 256)[0] for line in heldout.read_text().splitlines()]
                assert len(validation) == 8
                result = trainer.train(validation, sft_loss_fn, mini_bs=len(validation))
                assert math.isfinite(result["sft_loss"]) and result["sft_target_tokens"] == 512
                updated = checkpoint(trainer, Path(tmp) / "updated")
                assert updated != loaded and result["audit_step"] == 1 and result["grad_norm"] > 0
                emit(
                    phase="restart",
                    heldout_sha256=hashlib.sha256(heldout.read_bytes()).hexdigest(),
                    initial=initial,
                    saved=final,
                    loaded=loaded,
                    updated=updated,
                    greedy_tokens=before.resp_tokens,
                    reload_logp_max_abs=error,
                    result=result,
                )
            finally:
                trainer.close()


if __name__ == "__mp_main__" and "AUDIT_SCORER" in os.environ:
    observe_worker()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", choices=["base", "fixed", "701", "707", "701off", "707off", "oracle"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--algo", choices=["sft", "grpo"], default="sft")
    parser.add_argument("--context", type=int, choices=[256, 1024, 4096], default=1024)
    parser.add_argument("--steps", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--seed", type=int, default=588)
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--capture", help="Save untimed pre-clip LoRA gradients and selected scores for a single SFT update"
    )
    args = parser.parse_args()
    if args.path == "oracle" and not args.capture:
        parser.error("oracle is for numerical comparisons only")
    if args.capture and (args.steps != 1 or args.resume or args.algo != "sft"):
        parser.error("--capture requires --steps 1 without restart, in SFT mode")
    if args.resume and args.algo != "sft":
        parser.error("--resume is a separate SFT checkpoint check")
    asyncio.run(run(args))
