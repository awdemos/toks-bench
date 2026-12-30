# Archived Spark Qwen4 benchmark runs

Per-run JSON files and aggregate tables behind the Spark Qwen4 example numbers.

- Provider name in JSON: `vllm-qwen4-spark`
- Model in `config.yaml`: `ThinkingCap-Qwen4-35B-A3B-NVFP4` served over an
  OpenAI-compatible HTTP endpoint on an NVIDIA Spark / GB10 system
- Runs per prompt: 5 (`defaults` in `config.yaml` specifies 10, so pass
  `--runs 5` when reproducing these exact counts)
- Prompts: `short`, `medium`, `code`, `long` from `config.yaml`

## Files

- `short.json`, `medium.json`, `code.json`, `long.json`: full `toks-bench`
  `--format json` outputs, including per-run `ttft_ms`, `total_ms`, and
  `token_timestamps`.
- `aggregate.csv`, `aggregate-report.md`: output of `toks-bench-aggregate`
  over these four files.

## Recompute summary statistics

From the repository root (no server needed to recompute the archived stats):

```bash
python -c '
import json, statistics
for name in ["short", "medium", "code", "long"]:
    runs = json.load(open(f"docs/benchmarks/spark-qwen4/{name}.json"))["vllm-qwen4-spark"]["runs"]
    ttft = [r["ttft_ms"] for r in runs]
    tps = [r["output_tokens"] / (r["total_ms"] / 1000) for r in runs]
    print(name, "n=", len(ttft), "ttft mean/med/max ms=", round(statistics.mean(ttft),1), round(statistics.median(ttft),1), round(max(ttft),1), "tok/s std=", round(statistics.stdev(tps),3))
'
```

## Reproduce against your own server

Edit `base_url` and `model` in `config.yaml` to point at your vLLM server, then:

```bash
toks-bench --allow-internal-urls --provider vllm-qwen4-spark --prompt short --runs 5 --format json --output results/my-short.json
```

## Caveats

- Small sample size (5 runs per prompt); TTFT outliers reflect client-side
  end-to-end latency, including network, queueing, and prefill.
- `short` and `medium` runs finish with `stop`; `code` and `long` hit the token
  cap (`length`). Compare throughput only at matched `max_tokens` and prompts.
