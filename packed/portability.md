# Adapter portability check

Added before the pressure and timing runs. Sharing weights changes model storage on one of the peer commits. Can a LoRA adapter saved by one checkout be used on another? Use the three pressure configurations below as producers. All have the same 12 optimizer updates and see the same ordered examples. The only additional work on the producer is one public adapter save **after** the last recorded training call. If a producer cannot complete, it cannot contribute an adapter.

| Writer | Pack size | Packs per update |
| ---- | ---- | ---- |
| Dense #737 | 1 | 4 |
| #701 on | 4 | 1 |
| #707 on | 4 | 1 |

Use each available adapter in three new Trainer processes without an artificial allocator limit. The readers are #737, #701 on and #707 on, including the same-checkout controls. Resave immediately and compare the digest of ordered tensor names and contents with the writer’s. Compare an eight-token greedy probe between the fresh readers of a given adapter. Then perform one update on the same fixed eight-row SFT probe, observe the actual scorer, confirm a fresh optimizer step and check that the adapter changed.

This tests adapter interchange on the same pinned Qwen3-0.6B, LoRA targets, rank and architecture. Optimizer state does not move between processes. A digest match does not guarantee identical subsequent training. The eight-row batch is the [earlier evaluation input](../evidence/heldout.jsonl), used here only as a functional probe. Do not infer validation performance or task quality from these scalar values.
