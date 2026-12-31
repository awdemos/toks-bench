# toks-bench

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

`toks-bench` sends the same prompts to one or more OpenAI-compatible large language model (LLM) servers and reports client-side throughput and latency numbers. It exists so you can compare `llama.cpp` `llama-server`, Ollama, vLLM, and TensorRT-LLM deployments on identical workloads instead of guessing from marketing numbers.

## Example results

Raw per-run JSON and aggregate tables from a Spark Qwen4 run are archived in
[docs/benchmarks/spark-qwen4/](docs/benchmarks/spark-qwen4/) so the published
numbers can be inspected and recomputed directly.

Dashboard overview:

<a href="docs/assets/dashboard-screenshot.png"><img src="docs/assets/dashboard-screenshot.png" alt="Dashboard screenshot" width="600"></a>

Mean throughput (tok/s) by provider and prompt:

<img src="docs/assets/tok-per-sec-by-prompt.png" alt="Tok per sec by prompt" width="700">

## What it does

For each prompt, the tool issues a configured number of streaming chat-completion requests against each provider and records:

| Metric | Meaning |
|--------|---------|
| **TTFT** (time to first token) | Request start until the first content chunk arrives. |
| **TPOT** (time per output token) | `(total_ms - ttft_ms) / (output_tokens - 1)`. |
| **tok/s** | Throughput: `output_tokens / (total_ms / 1000)`. |
| **Finish reasons** | How each run ended (`stop`, `length`, or `error: ...`). |

These are end-to-end, client-side numbers, so they include network serialization, queueing, prefill, and token generation time. See [METHODOLOGY.md](METHODOLOGY.md) for timeouts, failure handling, and how to run a reproducible sweep.

## Supported backends

- `llama.cpp` `llama-server`
- Ollama (OpenAI compatibility endpoint)
- vLLM (OpenAI API server)
- TensorRT-LLM (NVIDIA's LLM inference library, served through its OpenAI-compatible API server)

## Prerequisites

- Python 3.11 or newer (`pyproject.toml` declares `requires-python = ">=3.11"`).
- At least one running OpenAI-compatible server you can reach over the network. The benchmark only talks HTTP; it does not start or manage servers for you.
- A `config.yaml` that points at your servers. Providers, prompts, and default request parameters all live in that file, so read it and set the base URL, model name, and any credentials your server expects before the first run. If your server requires an API key, keep it out of the committed file and supply it the way your deployment does.

## Install

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The `dev` extra adds `pytest`, `ruff`, `basedpyright`, `bandit`, and `pip-audit`. To run the checks:

```bash
pytest
ruff check .
```

## Quick start

The stock `config.yaml` includes LAN endpoints (such as `192.168.x.x`) that the
SSRF guard blocks by default, so pass `--allow-internal-urls` when using the
stock config. You can omit that flag once all provider `base_url` entries use
`localhost` or loopback addresses.

Run one prompt against one configured provider:

```bash
toks-bench --allow-internal-urls --provider llama-server-qwen --prompt short
```

Sweep every configured provider (endpoints in the stock config that are not
running on your network will fail unless pruned from `config.yaml`):

```bash
toks-bench --allow-internal-urls --prompt short --all
```

Write JSON so you can aggregate or replot it later (parent directories are
created automatically):

```bash
toks-bench --allow-internal-urls --provider llama-server-qwen --prompt short --format json --output results/llama-server-qwen-short.json
```

Change the number of runs or the output length for a quick experiment:

```bash
toks-bench --allow-internal-urls --provider vllm-qwen-fp8 --prompt long --runs 5 --max-tokens 256
```

Prompts that have a `tools` block in `config.yaml` are benchmarked in tool-calling mode automatically; `--mode tool` forces it.

Run `toks-bench --help` for the full flag list, since flags and defaults change between versions.

## Example output

The table below shows the shape of the summary table only. The numbers are placeholders, not measurements from any machine, so do not quote them.

```text
| Provider           | Runs | Tok mean | TTFT mean (ms) | TPOT mean (ms) | tok/s mean | tok/s median | tok/s p95 | tok/s std |
|--------------------|------|----------|----------------|----------------|------------|--------------|-----------|-----------|
| llama-server-qwen  | 10   | 512.0    | 45.2           | 8.1            | 123.4      | 125.0        | 135.0     | 5.2       |
| vllm-qwen-fp8      | 10   | 512.0    | 38.7           | 6.4            | 156.8      | 158.0        | 168.0     | 4.1       |
```

The JSON output also contains every individual run with per-token timestamps, so you can dig into outliers or replot the data yourself.

## Interpreting the results

- **TTFT** is dominated by prompt prefill and queueing; it grows with prompt length and batch size.
- **TPOT** reflects per-token generation latency; improvements come from faster kernels, lower batching, or quantization.
- **tok/s** is the headline throughput metric. Compare it at the same `max_tokens` and prompt, because output length affects the average.
- Many `length` finish reasons means generations hit `max_tokens`; `stop` means the model emitted an end-of-sequence token.

## Running a full sweep and generating reports

From the repository root, with the virtualenv active:

```bash
mkdir -p results/full

for prompt in short medium long code tool; do
  toks-bench --allow-internal-urls --prompt "$prompt" --all --format json \
    --output "results/full/all-${prompt}.json"
done

# Aggregate CSV + markdown table
toks-bench-aggregate results/full

# Profiling report
toks-bench-profile --results-dir results/full --csv results/aggregate.csv

# PNG charts
toks-bench-chart --csv results/aggregate.csv --output-dir results/charts

# HTML dashboard
python scripts/generate_dashboard.py --csv results/aggregate.csv \
  --charts results/charts --output results/dashboard.html
```

Check the exact input and output paths each command expects with its `--help` output; `toks-bench-aggregate` writes its CSV into the directory you point it at. For a long-running sweep, run it inside `tmux` so it survives disconnection.

## Server and sweep helper scripts

The repository ships shell scripts for starting servers and for running sweeps. Read a script before you run it, since the model paths, ports, and GPU assumptions are baked into each one.

| Script | Purpose |
|--------|---------|
| `start-vllm-nematron-8001.sh` | Starts a vLLM server for a Nemotron 3 Nano 30B model on port 8001. |
| `run-live-sweep.sh` | Runs a benchmark sweep against live servers. |
| `run-ollama-sweep.sh` | Runs a sweep against Ollama. |
| `run-lowbit-sweep.sh` | Runs a sweep over low-bit quantized models. |
| `run-sequential-gpu-sweep.sh` | Runs sweeps sequentially so they share one GPU. |
| `run-spark-models-sweep.sh` | Runs a sweep over the models targeted for NVIDIA Spark hardware. |
| `scripts/run-vllm-qwen3-4b.sh`, `scripts/run-trtllm-qwen3-4b.sh`, `scripts/run-triton-vllm-qwen3-4b.sh` | Start Qwen3-4B under vLLM, TensorRT-LLM, and Triton respectively. |
| `scripts/run-vllm-nematron-3-nano-30b.sh` | Starts Nemotron 3 Nano 30B under vLLM. |
| `scripts/download-spark-models.sh`, `scripts/download-all-dgx-models.sh`, `scripts/download-lowbit-2026.sh`, `scripts/download-lowbit-2026-curl.sh` | Download model weights. |
| `scripts/install-trtllm.sh` | Installs TensorRT-LLM. |
| `scripts/manage-default-llama-server.sh` | Manages a default `llama-server` instance. |
| `scripts/generate_dashboard.py` | Builds the HTML dashboard from result CSVs and charts. |

`triton_model_repository/` holds a Triton Inference Server model repository for `qwen3-4b-instruct-2507`, including a chat template.

## Hardware focus

The shipped configuration and helper scripts target single-GPU inference on NVIDIA Spark-class hardware, including the GB10 chip used in NVIDIA's DGX Spark desktop, and models quantized to NVIDIA's 4-bit floating point formats (the `NVFP4` suffix in many model names). The tool itself is not tied to that hardware: any OpenAI-compatible endpoint works, and the provider list is just configuration in `config.yaml`.

## Confirm the results and share yours

Throughput depends on driver, CUDA, server version, GPU clocks, quantization, and serving settings, so reproduce the numbers on your own hardware before trusting them. If you run `toks-bench` on a GB10, another GPU, or a different server build and want to share your numbers, open a pull request with:

- the JSON result files,
- the exact server launch command or script,
- GPU, driver, CUDA, and library versions,
- and any relevant `config.yaml` changes.

## License

Source-available under the **MIT + NO CLAUDE + NO OPENAI License (MITNCOAI-1.0)**.
It is not an OSI-approved open source license. See [LICENSE](LICENSE) for the
controlling terms, including the Excluded Parties restrictions. For security
issues, see [SECURITY.md](SECURITY.md).

---

## Related book

**[vLLM in Production](https://leanpub.com/vllm-in-production)** by Andrew White: 25 chapters on deploying and scaling vLLM: the V1 scheduler, KV cache and PagedAttention, quantization, parallelism, disaggregated serving, and observability.

Read the free sample and details on [Leanpub](https://leanpub.com/vllm-in-production). Launch coupon link ($15, 100 copies): https://leanpub.com/vllm-in-production/c/VLLM15

All 5 of Andrew White's technical books are also available together in the [Systems and AI Engineering Bundle](https://leanpub.com/b/andrew-white-systems-ai-library) ($45, free samples on each book page).
