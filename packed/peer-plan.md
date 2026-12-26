# Cross-check of the December 26 update to #707

The [author of #707](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8089237941) reproduced the [129-logit example](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8016027336) on a 4090 and addressed it in [35b20f3](https://github.com/inclusionAI/AReno/pull/707/commits/35b20f31207a627170a88f9b364219823134ac23). This plan was added after the original 108 trials had started, before any measurements of the new code on the 5070 Ti Laptop. All original #707 data stay pinned to [503e0af](https://github.com/inclusionAI/AReno/pull/707/commits/503e0afb18a58924ba5dbc5990056af4ae367c66), the immediate parent.

1. On each version measure CCE and its dense fallback separately. Include the competition baseline and #737. Use the author's two FP32 tile placements, offsets 0 and ±32, and ten calls per placement per offset. Keep all absolute and relative errors. Use the largest observed value over the ten calls for each metric.
2. Run the updated checkout’s single-device CUDA and CPU CCE tests. Repeat the independent 18-case CUDA projection audit, allocation trace and 84 small-residual cases. Use the same scripts and seeds as before. Also repeat the 252 single-row projections and the 12 independent last-channel controls. Count gradient and logp failures separately. The 129-way regression and the wider probes answer different questions.
3. The change selects a different algorithm for FP32. The public Trainer uses BF16. Test the 6 GiB allocator cap on the four-row pack with each switch setting on the new revision. Also run four new on/off pairs on that same batch sequence with the timed protocol. Alternate which setting runs first. Report separately from the original six pairs. No across-session speed comparisons.
4. Before measuring the updated checkout, extend the [previous integration test](../recheck/joint.py) to this revision. Apply #737 in a detached worktree, exercise its fallback on both target positions, and run the two PRs’ focused test files together. With the switch on and off, compare the unmodified and temporary checkouts on the 121-target update at seed 588. Use fresh FP32 and FP64 scoring controls on the original tree. Check the result against the archived initial weights and reference digests. This compatibility check has no speed claim.

Use the five [pinned checkouts](PROTOCOL.md#five-separate-checkouts) for a replay. Build each in the same CUDA development environment and run `python "$P/peer.py"` after the original six rounds. The two short [standalone commands](PROTOCOL.md#output-head-only) need just the #707 checkouts. Each `peer-shift` row records pairs [reference, observed] for logp and target dW and [reference norm, absolute L2 error] for dX and dW. All norms are computed in double precision. The projection and sweep records reuse the [original schema](../evidence/PROTOCOL.md).

The staged commit was fetched from GitHub. Its tree (`dccf0d2ab90fce671e61404c2fe1bc36c7bfe084`) also matched an independent reconstruction from the old tree and all four changed Git blobs. Changes are confined to the CUDA scorer, its Triton kernels, its tests and its documentation. The native extension source tree is unchanged. All measurements here use one GPU.

## Compatibility check

From the directory containing the five trees, before compiling the extensions, create a **sixth**, temporary checkout. Use the [same commands](PROTOCOL.md#public-trainer) to build that checkout too. This does not move a branch or create a commit.

```bash
git -C artifact worktree add --detach ../pr707joint 35b20f31207a627170a88f9b364219823134ac23
git -C artifact diff --binary 25f5fedd01cddbe34651a5da005ee3da4511b691 46471709393224988d59b121473656d7bcadc0e5 | git -C pr707joint apply --index -
test "$(git -C pr707joint write-tree)" = 8489fa79a3984a8fdc1c2c25a936c0e42dc1427d
```

Applying the four-file #707 update to the earlier combined tree gave the same tree ID. Independent Git merges with `git merge-tree --write-tree` in both orders also matched. The six files from #737 change neither the CCE kernels nor Trainer nor the model. No combined tree enters the speed or memory estimates. In the follow-up records, `patched` denotes the author's 35b20f3 alone. `joint` denotes this temporary composition.
