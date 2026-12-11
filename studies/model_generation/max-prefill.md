# MAX matmul in resident Qwen chat prefill

Replacing the three MLP projections in each multi-row decoder call reduced time to first greedy token by 31.6% at 257 prompt tokens and 33.3% at 1,024. Both gains held in every block on the Apple M4 Pro. At 17 tokens the difference was within the 5% noise floor. The candidate remains opt-in.

| Prompt tokens | Chat chunks | Fast (ms) | MAX matmul (ms) | Paired latency change | First token ID |
| ---: | --- | ---: | ---: | ---: | ---: |
| 17 | 17 | 21.65 | 21.47 | −0.5%, inconclusive | 304 |
| 257 | 256 + 1 | 121.57 | 82.89 | −31.6% | 22172 |
| 1,024 | 4 × 256 | 459.58 | 306.24 | −33.3% | 3019 |

The control is the measured Fast chat route. The candidate replaces MLP mapping 7 with mapping 20 while preserving attention, KV layout, head and selection. Route counters verified 24, 24 and 96 MAX MLP invocations respectively. The one-token tail at 257 uses the existing fused decode path. Each pair used the same prefix of the frozen train passage. All 151,936 final BF16 logits matched bit for bit in each of the three captured pairs. The selected token was stable across all repetitions and blocks. These checks cover three prefixes of one passage and the first selected token.

The clock starts at the first pretokenized prompt chunk and stops when the host receives the greedy token. The model and its weights are resident. Reset, tokenization and the diagnostic logit copy sit outside timing. BF16 activations are row-major, with hidden width 896 and intermediate width 4,864. Weights use [output, input] layout. Each of four independently loaded blocks includes Fast/Fast calibration and Fast/MAX comparison, with ten warmups and ten timed prompts per arm. Blocks two and three reverse the order. The table shows medians of the four block medians. Changes use paired block ratios. The gain rule requires the same direction in all four blocks and a median change larger than the greater of 5% and the largest absolute Fast/Fast change.

The run used Metal on an Apple M4 Pro with MAX 26.6.0, Mojo 1.1.0 and macOS 26.7.3. The evidence contains the 480 samples, complete prompt IDs, logit hashes, asset and executable identities, source snapshot and power and thermal observations. [Run evidence](max-prefill.json.gz) · [Isolated MLP measurements](../mlp_sublayer/README.md#max-matmul-for-the-three-projections)

### Reproduction

The measured source is commit `a032b40b5ebe4d136505d13fdd366e9cc9b48f49`.
The archive records SHA-256 hashes for seven files, including the lockfile.

Use the locked environment, verified prepared Qwen weights and matching tokenizer tables. Build the existing model benchmark and run each block once in order. The block number controls prompt order, comparison order and arm order. The output directory holds the two logit vectors per length from the first block.

```sh
mojo build -I src src/llm_mojo/benchmarks/model.mojo -o "$OUT/model"
for block in 1 2 3 4; do
  "$OUT/model" max-prefill "$PREPARED" "$TABLES" "$OUT" "$block" > "$OUT/block-$block.txt"
done
```

To exercise the same route in the synchronous chat executable, build the chat entry point with `-D CHAT_MAX_PREFILL_MLP=1`. The flag selects variant 20 on multi-row M4 Pro calls. The default Fast plan and the one-row decode composition keep their existing selection.
