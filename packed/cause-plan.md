# Diagnosing the masked update

This is a follow-up to the first observed uneven-mask discrepancy. It is separate from the prespecified comparisons. The fixed two-logit example on CPU already exhibited cancellation when changing the upstream gradient from −1/128 to −1/121. The experiment below tests how relevant that observation is to real model gradients.

Use the original scorer on the same 4096-token uneven pack and each of the three initializations. Keep the BF16 projection, masks, labels and backbone fixed.

1. Change the incoming gradient on the 121 supervised logits to −1/k, with k = 64, 120, 121, 122, 127, 128, 129 and 256. This is a diagnostic rescaling, not a change to the batch size. Measure erased targets and separate the absolute L2 discrepancies of the target and the other logit gradients. Check the original scorer against the formula that rounds the two terms separately.
2. At k = 121, replay the same retained backward graph. Replace only erased targets, all targets, or all non-target entries of the logit gradient with the corresponding entries from FP32 PyTorch log-softmax backward. Also form the target residual in FP32 with the original scorer’s own probability. This last control requires no oracle gradient. Measure each change against the FP32-normalized reference at all 392 LoRA tensors. The interventions test sensitivity and need not have additive effects.
3. Check the reference and original digests against the uninstrumented first-update comparisons. Check unchanged model state, native incoming gradient, actual logit gradient, and final pre-clip gradients. Only the ordinary training backward is applied to the model. Record no timings for these probes.

The full-model comparison uses BF16 projections and backward propagation in both paths. A match to a particular PyTorch implementation does not establish real-number accuracy. No result on these three initializations is a bound for other batches or models.
