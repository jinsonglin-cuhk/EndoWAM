# Implementation guide

This release implements the Full method from Sections 3.1–3.3 and Appendices A–D. It reconstructs the published specification from the research code. Historical experimental checkpoints may implement a different attention mask, LoRA rank or target ordering. The release loader accepts only its own adapter format.

| Paper reference | Implementation |
|---|---|
| Eq. 3 and Table 7 | [Cosmos.features](../EndoWAM/model/modules/world_model/cosmos.py) captures zero-based block 17 using the current latent, prompt and independent Gaussian future noise. The time labels are 0.0001 for the current frame and 200/201 for the future slots. |
| Eq. 4 and Eq. 10 | The second pass uses the same transformer. Flow time is drawn independently from a 95% logit-normal and 5% uniform [0.98, 1] mixture. The target is noise minus the clean future latent. |
| Eq. 5 | [Action expert](../EndoWAM/model/modules/action_model/action_expert.py) uses 16 learned queries, six 768-wide blocks with 12 heads, bidirectional self-attention, cross-attention and uniformly weighted ternary cross-entropy over valid components. |
| Eq. 6 | [Grounding DiT](../EndoWAM/model/modules/grounding_model/grounding_dit.py) uses three 1024-wide AdaLN-Zero blocks, 16 heads, fixed time/height/width sinusoids, 1,000 cosine steps and four independent noise draws per example. Only valid crop targets enter the loss. An all-missing batch contributes zero. |
| Eq. 7 | [Joint training](../EndoWAM/model/framework/endowam.py) sums the three losses with unit weights. Both heads retain gradients to the first pass. The inference constructor omits the grounding head. |
| Appendix A | One image and instruction yield 16 triples. The paper uses the first eight before replanning. The CLI only returns predictions. |
| Appendices B–C | [EndoMotion](dataset.md) keeps views together and samples frames 0, 2, 4, 6, 8, 10, 12 and 14. The last seven supply ordered grounding targets. |
| Table 8 | [Configuration](../EndoWAM/config/training/endowam.py) and [training](../EndoWAM/training/train_endowam.py) define the optimizer and update budget. |

## Training recipe

The text encoder and VAE are frozen. The Video DiT uses LoRA on query, key, value, output and feed-forward projections with rank 32, alpha 64 and dropout 0.02. AdamW uses betas (0.9, 0.95), epsilon and weight decay 1e-8, gradient clipping at 1.0 and BF16 autocast. Four GPUs each process four anchors per microbatch. Eight accumulation steps yield 128 anchors per optimizer update with ZeRO stage 2.

The learning rate warms up linearly for 500 updates to 5e-6 for LoRA and 1e-4 for each head. Cosine decay ends at 5e-7 at update 100,000. Use the final checkpoint for evaluation.

## Implementation choices

The code uses the frozen VAE posterior mean. The video VAE has temporal stride four, so we repeat the last sampled frame once to fill a nine-frame input. This includes the offset-14 observation without reading any later source frame. The feature pass allocates the corresponding two future latent slots from noise. The seven crops are encoded independently as single-frame inputs. The hidden grid is resampled by trilinear interpolation to condition the crop tokens. The classifier uses a 2,560-wide intermediate layer. These details specify this implementation where the manuscript leaves choices open.

Checkpoints contain LoRA and both heads in safetensors format. Frozen weights are loaded separately. Training writes the effective settings to `recipe.json`, a rolling `latest.safetensors` every 5,000 updates and `final.safetensors` at completion. These files do not contain optimizer state for resuming training. The action output is already discrete and needs no normalization statistics.
