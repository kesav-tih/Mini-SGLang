<p align="center">
  <img width="380" src="assets/logo.png" alt="Project logo">
</p>

<h1 align="center">Mini-SGLang From Scratch</h1>

<p align="center">
  A from-scratch, readable, high-performance inference framework for Large Language Models.
</p>

<p align="center">
  Built as a ground-up reimplementation of the core ideas behind modern LLM serving systems:
  scheduling, KV-cache management, prefix reuse, chunked prefill, continuous batching,
  and OpenAI-compatible online serving.
</p>

---

## Overview

This project is a **from-scratch reimplementation of Mini-SGLang**, built to deeply understand how modern LLM inference systems actually work under the hood.

The goal was not just to “run a model,” but to reconstruct the full serving stack step by step:

- model loading
- tokenization and detokenization
- prefill vs decode execution
- request scheduling
- KV-cache management
- prefix sharing and cache reuse
- continuous batching
- online API serving
- multi-GPU execution paths
- performance-oriented optimizations

The result is a compact inference framework that is both **usable** and **educational**: small enough to study, but complete enough to serve real models.

---

## Why this project exists

Modern inference systems often feel like black boxes. Production frameworks are powerful, but they can also be difficult to understand because they combine many ideas at once:

- asynchronous scheduling
- memory-aware batching
- kernel selection
- cache-aware decoding
- distributed execution
- API orchestration

This repository was built to make those ideas concrete.

Instead of treating inference as “just call `generate()`,” this project treats inference as a **systems problem**.

---

## What this project implements

### Core runtime
- Decoder-only LLM inference runtime
- Explicit separation between **prefill** and **decode**
- Batched token generation loop
- Sampling pipeline for next-token generation
- Clean engine abstraction for model execution

### Scheduling
- Continuous batching across requests
- Scheduler-driven request admission
- Decode-step orchestration
- Request lifecycle management
- Fairness and throughput-oriented batching policies

### KV-cache system
- Per-request KV-cache tracking
- Cache allocation and reclamation
- Prefix-aware cache reuse
- Shared-prefix execution paths
- Optional radix-style cache design for prefix matching

### Memory/performance optimizations
- Chunked prefill for long contexts
- Reduced peak-memory serving paths
- Static-shape execution paths where applicable
- Optional CUDA graph / graph-friendly decode execution
- Profiling hooks for latency and throughput analysis

### Serving layer
- OpenAI-compatible API endpoint
- Chat/completions-style serving
- Interactive shell mode
- Structured config / CLI interface
- Multi-process or multi-worker serving abstractions

### Scaling
- Single-GPU serving
- Multi-GPU execution paths
- Tensor parallel style support
- Worker-oriented architecture for distributed serving

---

## Design philosophy

This project follows five principles:

1. **Readable first**  
   The codebase is designed to be studied, modified, and extended.

2. **Correct before fast**  
   Each optimization is layered on top of a working baseline.

3. **Minimal abstractions**  
   Only introduce complexity when it buys clarity or performance.

4. **Measure everything**  
   Throughput, latency, memory, and scheduler behavior should be observable.

5. **Build like a systems engineer**  
   Understand where time goes: CPU overhead, GPU launch overhead, memory pressure, and cache reuse.

---

## Architecture

At a high level, the system is organized into the following parts:

```text
Client / API
    |
    v
Server Layer
    |
    v
Tokenizer / Request Processing
    |
    v
Scheduler
    |
    v
Engine
    |
    v
Model Executor + Attention Backend
    |
    v
KV-Cache Manager
````

### Main components

#### 1. Server

Receives requests, validates inputs, manages sessions, and exposes OpenAI-compatible endpoints.

#### 2. Tokenizer / Detokenizer

Handles text ↔ token conversion and decouples CPU-heavy text processing from GPU execution.

#### 3. Scheduler

The heart of the system. Decides:

* which requests enter the batch
* which requests continue decoding
* how prefill and decode are interleaved
* how memory constraints affect admission

#### 4. Engine

Owns the actual model execution loop and coordinates:

* prefill
* decode
* logits extraction
* sampling
* state updates

#### 5. KV-cache manager

Tracks attention cache state across active requests and implements reuse / eviction / prefix-aware serving.

#### 6. Attention backend

Provides optimized attention execution depending on hardware and serving phase.

---

## Features

* **Readable from-scratch codebase**
* **Online serving**
* **Interactive shell mode**
* **Continuous batching**
* **Chunked prefill**
* **Prefix-aware KV-cache reuse**
* **Radix-style cache support**
* **Tensor parallel execution paths**
* **Performance instrumentation**
* **OpenAI-compatible API**
* **Benchmarking scripts**
* **Modular architecture for experimentation**

---

## Quick start

### 1. Create environment

```bash
uv venv --python=3.12
source .venv/bin/activate
```

### 2. Install

```bash
git clone <your-repo-url>
cd <your-repo-name>
uv pip install -e .
```

### 3. Run server

```bash
python -m minisgl_reimpl --model "Qwen/Qwen3-0.6B"
```

### 4. Run shell mode

```bash
python -m minisgl_reimpl --model "Qwen/Qwen3-0.6B" --shell
```

### 5. Multi-GPU example

```bash
python -m minisgl_reimpl --model "meta-llama/Llama-3.1-70B-Instruct" --tp 4 --port 30000
```

---

## Example API usage

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
      {"role": "user", "content": "Explain continuous batching in LLM serving."}
    ],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

---

## Benchmarking

This repository includes benchmarking utilities for:

* offline throughput
* online serving latency
* scheduler behavior under concurrent load
* cache reuse effectiveness
* chunked prefill memory savings
* multi-GPU scaling behavior

Example:

```bash
python benchmark/offline/bench.py --model "Qwen/Qwen3-0.6B"
```

```bash
python benchmark/online/bench_qwen.py --model "Qwen/Qwen3-32B" --tp 4
```

Recommended metrics to track:

* requests / second
* output tokens / second
* time to first token
* inter-token latency
* GPU memory usage
* cache hit rate
* scheduler queue time

---

## What I learned by building this

Reimplementing this system from scratch makes several things obvious:

* LLM inference is not just model execution; it is **scheduling + memory management + systems design**
* **prefill and decode behave very differently**, and good systems optimize them separately
* KV-cache reuse can matter as much as raw kernel speed
* batching policy affects both **throughput** and **tail latency**
* the hardest part is often not the model, but the runtime around it

---

## Repository structure

```text
.
├── minisgl_reimpl/
│   ├── server/
│   ├── scheduler/
│   ├── engine/
│   ├── kvcache/
│   ├── attention/
│   ├── models/
│   ├── sampling/
│   ├── tokenizer/
│   └── utils/
├── benchmark/
│   ├── offline/
│   └── online/
├── docs/
├── tests/
├── scripts/
└── assets/
```

---

## Intended audience

This repository is for:

* ML engineers who want to understand inference deeply
* systems-minded researchers working on LLM serving
* students learning how modern generation runtimes are built
* practitioners who want a hackable serving stack rather than a black box

---

## Limitations

This project is designed to be educational and performant, but it is not intended to replace a mature production serving framework in every setting.

Depending on the current branch, some of the following may still be evolving:

* broader model-family coverage
* advanced speculative decoding
* quantized inference paths
* highly optimized multi-node serving
* production-grade fault tolerance

---

## Future work

* speculative decoding
* better structured output support
* paged attention / more advanced cache managers
* quantization-aware execution
* heterogeneous serving paths
* better admission control
* disaggregated prefill/decode experiments
* more complete observability and tracing

---

## Acknowledgements

This project was inspired by **Mini-SGLang** and the broader **SGLang** ecosystem, which emphasize high-performance serving and transparent runtime design for LLM inference. The original Mini-SGLang presents a compact, readable serving stack with features such as online serving, tensor parallelism, radix cache, chunked prefill, overlap scheduling, CUDA graphs, and optimized attention backends. Please check out the original projects if you want the production-oriented reference implementation.

* Mini-SGLang: [https://github.com/sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)
* SGLang: [https://github.com/sgl-project/sglang](https://github.com/sgl-project/sglang)
* SGLang docs: [https://sgl-project.github.io/](https://sgl-project.github.io/)

---

## Citation

If you use this repository in your work, please cite the original SGLang paper as well as this implementation if relevant.

```bibtex
@article{zheng2023sglang,
  title={SGLang: Efficient Execution of Structured Language Model Programs},
  author={Zheng, Lianmin and Yin, Liangsheng and Xie, Zhiqiang and Sun, Chuyue and Huang, Jeff and Yu, Cody Hao and Cao, Shiyi and Kozyrakis, Christos and Stoica, Ion and Gonzalez, Joseph E. and Barrett, Clark and Sheng, Ying},
  journal={arXiv preprint arXiv:2312.07104},
  year={2023}
}
```

---

## Star this repo

If this project helped you understand LLM inference systems better, consider starring the repo.