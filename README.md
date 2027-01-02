# GDX

Run Qwen3-30B-A3B, a 30-billion-parameter mixture-of-experts model, on an 8 GB NVIDIA GPU at about **94 tokens per second**.

| GPU | Who ran it | tok/s (average) | Draft accept |
|---|---|---:|---:|
| RTX 3050 8 GB (desktop, a 220-dollar card) | GDX author | **93.5** (best 95.0) | 70.6% |
| RTX 5060 Laptop GPU 8 GB | community tester | **131.7** (code 128.1, prose 129.4, list 137.7) | 72.5% |

Both rows use the same benchmark (`gdx bench`): 3 prompts, 512 tokens each, greedy decoding. More results: [docs/RESULTS.md](docs/RESULTS.md).

Same PC, same model file, same prompts (RTX 3050 8 GB, decode tok/s):

| Engine (same UD-Q3_K_XL file, same prompts) | Experts per token | tok/s |
|---|---:|---:|
| **GDX** (default) | 6 | **97.5** |
| llama.cpp b13793, best flags we found (`-cmoe --moe-cache-fit`) | 8 (model default) | 55.5 |
| llama.cpp b13793, same flags, 6 experts | 6 | 65.8 |
| Ollama 0.40.26, default | 8 (model default) | 33.6 |

Measured 2027-01-01 with an idle desktop. GDX is the mean of 3 runs; that is why it is above the 93.5 in the first table.
We tried 13 settings for llama.cpp and 5 for Ollama. All of them: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#32-stock-llamacpp-and-gdx-on-the-same-pc), Section 3.2.

## What it is

GDX is a launcher and a patch for [llama.cpp](https://github.com/ggml-org/llama.cpp).
The model file is 13.8 GB. That does not fit in 8 GB of VRAM.
GDX keeps the whole model in system RAM and keeps the most-used parts (the "hot experts") in a cache on the GPU.
A small draft model, the Leader, guesses the next token, and the big model checks the guess.
You get a local chat and an OpenAI-compatible API on your own PC. Nothing leaves your machine.

It is for you if you have:

- an NVIDIA RTX GPU with 8 GB of VRAM or more (RTX 20 / 30 / 40 / 50),
- 32 GB of system RAM,
- Windows 10 or 11 (Linux: the scripts exist, but we have not tested them end to end),
- one user: you.

It is not for serving many users, for AMD or Apple GPUs, or for GPUs that hold the whole model (24 GB or more: stock llama.cpp is already fast there).

## Install and run

Windows (PowerShell or cmd). You need Git, Python 3.10+ and NVIDIA driver 580 or newer. No compiler.

```sh
git clone https://github.com/nathanpi8/gdx
cd gdx
.\gdx install    # prebuilt server (about 530 MB), model (13.8 GB), Leader (100 MB), system check
.\gdx chat       # web chat in your browser, with a live tok/s counter
```

- `.\gdx serve` starts only the OpenAI-compatible server on http://127.0.0.1:8089/v1.
- `.\gdx tune` (once, about 10-15 minutes) finds the best cache size for your GPU.
- Close games, browsers and other GPU programs first. GDX uses the free VRAM for its expert cache.

Linux: `./gdx install` builds the server from source (CUDA Toolkit 12.4+, CMake, a C++ compiler). This path is not tested end to end yet.

Full install guide: [docs/INSTALL.md](docs/INSTALL.md). Problems: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). All commands: [QUICKSTART.md](QUICKSTART.md).
In the rest of the docs, `gdx` means `.\gdx` on Windows and `./gdx` on Linux.

## Share your speed

```sh
.\gdx bench --share
```

This runs the benchmark (about 2-3 minutes), saves the result in `bench/share/` and prints a markdown block.
The block has your GPU, VRAM, driver, CUDA, OS, GDX version, model file, settings and speed.
It has no host name, user name, file paths or IP address. Nothing is uploaded.
Paste it into a [Benchmark result issue](https://github.com/nathanpi8/gdx/issues/new?template=benchmark-result.yml).
We add results to the [community results table](docs/RESULTS.md). The numbers are posted by users and not checked by the project.

## Quality

GSM8K 94.5, MATH-500 83.3, HumanEval 90.2, ARC-Challenge 90.8, MMLU-Redux 84.5 (reasoning first; Qwen3 report: 84.1), IFEval strict 82.8 (Qwen3 report: 83.7).
These are the same, within noise, as the Q4_K_M model with all 8 experts. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## How it works

- The small, always-used part of the model (attention, router, output head: about 1 GB) stays in VRAM.
- A **cache of the most-used experts** (about 5.3 GB, 44% of all experts on an 8 GB card) stays in VRAM. All experts are in pinned system RAM.
- Every expert is computed on the GPU. Missing experts are copied over PCIe while the cached ones compute.
- A small draft model, the **Leader** (an EAGLE-3 head, 100 MB), guesses the next token. The big model, the **Trailer**, checks the guess in the same pass. On average each pass gives 1.7 tokens, not 1.
- Custom CUDA kernels for small-batch expert math, and fewer CPU stalls per step.

The cache, the kernels and the Leader do not change the output. Two settings make a small, measured quality trade for speed: Q3 quantization and 6 experts per token instead of 8. Both are switches. Details: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Requirements

| | Minimum | Tested |
|---|---|---|
| GPU | NVIDIA, 8 GB VRAM or more. RTX 20 / 30 / 40 / 50 (the prebuilt server has code for all four) | RTX 3050 8 GB; RTX 5060 Laptop GPU 8 GB (community) |
| System RAM | 32 GB recommended. Pinning needs model size + 8 GB (22 GB for Q3); with less RAM, GDX turns pinning off, which is slower. 16 GB does not pass `gdx check` | 32 GB DDR4 |
| Disk | 15 GB for the Q3 model and the server (+19 GB for Q4) | |
| PCIe | 3.0 x16 or 4.0 x8 or better. Misses travel over this link | 4.0 x8 |
| OS | Windows 10/11. Linux: not tested end to end | Windows 11 |
| Software | Windows: Git, Python 3.10+, NVIDIA driver 580 or newer. Linux (or `gdx setup --source`): also CUDA Toolkit 12.4+, CMake and a C++ compiler | Python 3.12, driver 621 |

AMD and Apple GPUs are not supported. The patch has CUDA kernels only.

## Commands

| Command | What it does |
|---|---|
| `gdx install` | Everything in one go: server, model + Leader download, system check. Start here |
| `gdx setup` | Only the server: prebuilt download on Windows without a CUDA Toolkit, else build from source (`--prebuilt` / `--source` to choose) |
| `gdx download [flags]` | Download the Trailer and the Leader |
| `gdx check` | System check: GPU, RAM, disk, files and the planned settings |
| `gdx tune` | Find the best settings for this GPU, save them to `gdx_tuned.json` |
| `gdx serve [flags]` | Start the OpenAI-compatible server on :8089. Plain `gdx [flags]` also serves |
| `gdx bench LABEL [flags]` | Speed bench |
| `gdx bench --share` | Speed bench, then save the result and print a markdown block to paste in a GitHub issue. Nothing is uploaded |
| `gdx chat [flags]` | Start the server and the web chat on http://127.0.0.1:8090, and open the browser |
| `gdx eval fetch\|run\|report ...` | Task evals (MMLU-Redux, ARC-Challenge, GSM8K, MATH-500, HumanEval; IFEval and reasoning-first MMLU-Redux optional) |

## Settings

`gdx.py` picks good defaults from your GPU's free VRAM. Give the flags to `gdx serve`, `gdx chat` or `gdx bench`, for example `gdx serve --ctx 16384` or `gdx serve --experts 8 --kv q8`. The main switches:

| Flag | Default | What it does |
|---|---|---|
| `--quant q3\|q4` | q3 | Model file. Q4 is a little closer to the original model, but our task scores were the same within noise, and it is much slower on 8 GB (fewer experts fit) |
| `--experts N` | 6 | Experts per token. 8 is the model default: about 17% slower, same scores within noise |
| `--leader NAME\|none` | v2-q5 | The draft head. `none` turns speculative decoding off |
| `--draft N` | from `gdx tune`, else 1 | Tokens guessed per step. 1 was fastest on the RTX 3050; try 2 on bigger GPUs |
| `--ctx N` | 4096 | Context length. The KV cache takes VRAM from the expert cache, and speed falls as the context fills. RTX 3050 at `--ctx 32768`: 83 tok/s with an empty context, 65 with 4k tokens in it, 47 with 16k, 38 with 28k |
| `--kv auto\|f16\|q8` | auto | KV cache type. auto: f16 up to `--ctx 16384` (`32768` on RTX 40 and newer), q8 above (half the KV memory; greedy output changes slightly) |
| `--cache-mib N` | auto | Expert cache size. Auto = free VRAM minus a reserve. Too big makes the driver spill to system RAM, which is very slow |
| `--no-pin` | auto | Do not pin the model in RAM. Needed when RAM is small. Slower |
| `--think` | off | Benchmarks with Qwen3 thinking mode (the server itself always allows it) |
| `--no-evict` | (eviction on) | Turns learned eviction off. Learned eviction (on by default): a small open model ([docs/learned-eviction.md](docs/learned-eviction.md)) tells the expert cache which experts to keep. +3.4-4.6% tok/s, same output |
| `--port N` | 8089 | Server port |

`gdx tune` measures cache sizes and draft lengths on your GPU and saves the best to `gdx_tuned.json`. `gdx check` prints GPU, RAM, disk, files and the planned settings.

Other flags go straight to `llama-server`. All flags, environment switches and measured effects: [docs/SETTINGS.md](docs/SETTINGS.md).

## Models

**Ready now** (launcher + trained Leader):

| Model | File | VRAM | Measured tok/s |
|---|---|---|---|
| Qwen3-30B-A3B | UD-Q3_K_XL, 13.8 GB | 8 GB | **94** (RTX 3050), **131.7** (RTX 5060 Laptop GPU, community) |
| Qwen3-30B-A3B | Q4_K_M, 18.6 GB | 8 GB | 31-39 (RTX 3050; only 31% of the Q4 experts fit in 8 GB. Use Q3 on 8 GB) |

GDX runs only Qwen3-30B-A3B today. On a 24 GB or larger GPU the whole model fits in VRAM. Then stock llama.cpp is already fast, and GDX adds only the Leader.

Predictions for other GPUs and for bigger models come from our performance model. They are not measured: see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#5-what-other-hardware-can-expect), Section 5, and [bench/scaling/SCALING.md](bench/scaling/SCALING.md).

## Limits

- **Single user.** Throughput does not grow with more users: each user needs different experts, so misses grow. 1 user: 77-94 tok/s; 4 users: 87 tok/s in total, 24 each.
- **NVIDIA only**, and one GPU.
- Greedy output can differ from decoding without drafts in rare near-tie cases. The cause is the verify batch size (floating-point rounding). For a given setting, output is reproducible.
- Prompt processing is slower than decoding on 8 GB (about 220-280 tok/s), because prompt batches need many experts.

## Repository

| Path | What |
|---|---|
| `gdx.py` | Launcher and CLI: picks settings, starts `llama-server`, runs setup, download, tune, bench, chat and evals |
| `gdx`, `gdx.cmd` | Wrappers: `./gdx <command>` on Linux/macOS, `gdx <command>` on Windows |
| `patches/` | The llama.cpp patch and the upstream commit it applies to |
| `tools/` | Setup, build and download scripts (`gdx setup` and `gdx download` call them) |
| `chat/` | Local web chat with tools and a reliability test suite |
| `bench/` | Speed bench, multi-user bench, task evals, scaling model, comparison with stock llama.cpp and Ollama (`bench/compare/`) |
| `leader/`, `data/` | Leader training code |
| `docs/` | Install, troubleshooting, how it works, settings, benchmarks, community results, research log |

The Leader and evictor weights are on Hugging Face: [gpuslayer/GDX-Qwen3-30B-A3B](https://huggingface.co/gpuslayer/GDX-Qwen3-30B-A3B) (Apache-2.0). Files: `GDX-Leader-Qwen3-30B-A3B-Q5_K_M.gguf` (default, about 100 MB), `GDX-Leader-Qwen3-30B-A3B-BF16.gguf` and `GDX-Evictor-Qwen3-30B-A3B-N8-Q8_0.gpn` (18 MB, learned eviction). `gdx download` gets them.

## Contributing

Results from other GPUs and bug reports help most right now. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0 (see `LICENSE` and `NOTICE`). The patch modifies llama.cpp (MIT, The ggml authors). The vendored IFEval checker in `bench/evals/ifeval/` is Apache-2.0 (Google Research). Models are downloaded from their own repos under their own licenses (Qwen3: Apache-2.0; the GDX Leader: Apache-2.0).

## Credits

[llama.cpp](https://github.com/ggml-org/llama.cpp) and its MoE expert cache and EAGLE-3 support. [Qwen3](https://huggingface.co/Qwen/Qwen3-30B-A3B) by the Qwen team. The GDX Leader is fine-tuned from [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3) (Tencent). [Unsloth](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF) dynamic quants. EAGLE-3 by Li et al.
