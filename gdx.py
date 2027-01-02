"""GDX (Goldilox): run Qwen3-30B-A3B on a small NVIDIA GPU with an expert cache and a draft head (the Leader).

Commands (.\\gdx on Windows, ./gdx on Linux, or `pip install -e .` for `gdx` on PATH; `python gdx.py` also works):
  gdx install                everything in one go: setup + download + check (start here)
  gdx setup                  Windows without CUDA Toolkit: download the prebuilt server; else get llama.cpp,
                             apply the patch and build it (--prebuilt / --source to choose)
  gdx download [flags]       download the Trailer (13.8 GB) and the Leader (100 MB) into models/
  gdx check                  GPU, RAM, disk, files: does this machine meet the minimum?
  gdx tune                   ~10-15 min: find the best cache size and draft count, save gdx_tuned.json
  gdx serve [flags]          serve the best setup -> http://127.0.0.1:8089 (OpenAI API under /v1); plain `gdx [flags]` too
  gdx bench LABEL [flags]    speed bench, logged to bench/serve_results.jsonl
  gdx bench --share          speed bench + a result file and a markdown block to paste in a GitHub issue
  gdx bench --share --long   the same plus a 16k-token long-context case (time to first token, decode tok/s) at --ctx 32768
  gdx chat [flags]           server + web chat on http://127.0.0.1:8090 (opens the browser)
  gdx eval fetch|run|report  task evals (bench/evals/run_evals.py)

Serve flags (all are start-up switches; unknown flags go to llama-server), for example:
  gdx serve --ctx 16384      more context (KV takes VRAM from the expert cache: a bit slower)
  gdx serve --kv q8          KV cache in q8_0: about half the VRAM per token (greedy output changes slightly);
                             the default (--kv auto) takes q8 above --ctx 16384
  gdx serve --leader none    no draft head (slower)
  gdx serve --dry-run        print the command only
  gdx serve -h               all flags

Defaults: Q3 Trailer, 6 experts per token, the v2 Leader with 1 draft per step, expert cache = free VRAM - reserve
(reserve from gdx_tuned.json when `gdx tune` has run on this GPU). Best measured: 95 tok/s on an RTX 3050 8 GB.
"""
import argparse, datetime, hashlib, json, os, platform, shutil, socket, subprocess, sys
from pathlib import Path

G = Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
# how the user types the command in the repo folder (PowerShell does not run .\gdx without the .\)
GDX_CMD = ".\\gdx" if os.name == "nt" else "./gdx"
LLAMA = G / "llama.cpp"  # patched checkout made by tools/setup_llama.sh / .bat
# prebuilt Windows package (llama-server with the GDX patch, CUDA 13 runtime, portable CPU code).
# Newest first: v0.2.0 adds learned eviction; v0.1.0 (no eviction) is the fallback until v0.2.0 is published.
PREBUILT_URLS = ([os.environ["GDX_PREBUILT_URL"]] if os.environ.get("GDX_PREBUILT_URL") else
                 [f"https://github.com/nathanpi8/gdx/releases/download/{v}/gdx-llama-win-x64-cuda13.zip"
                  for v in ("v0.2.0", "v0.1.0")])
PREBUILT_MARK = LLAMA / "build" / "bin" / "GDX_PREBUILT.txt"
MIN_DRIVER_PREBUILT = 580


def find_server():
    """llama-server of the patched build. Env GOLDI_SERVER picks another binary."""
    if os.environ.get("GOLDI_SERVER"):
        return Path(os.environ["GOLDI_SERVER"])
    default = LLAMA / "build" / "bin" / f"llama-server{EXE}"
    for p in (default, LLAMA / "build" / "bin" / "Release" / f"llama-server{EXE}"):  # Ninja / Visual Studio generator
        if p.exists():
            return p
    return default


SERVER = find_server()
TUNED = G / "gdx_tuned.json"
META = G / "models" / ".gdx_meta.json"
QUANTS = {
    "q4": G / "models" / "Qwen3-30B-A3B-Q4_K_M.gguf",
    "q3": G / "models" / "Qwen3-30B-A3B-UD-Q3_K_XL.gguf",
}
NGRAMS = ["none", "simple", "map-k", "map-k4v", "mod"]
LEADERS = {
    "none": None,
    # the shipped Leader: EAGLE-3 head trained on this Trailer, Q5_K_M layers, Q4_K head (tools/get_models.py)
    "v2-q5": G / "models" / "GDX-Leader-Qwen3-30B-A3B-Q5_K_M.gguf",
}
DEFAULT_LEADER = "v2-q5"
# learned eviction (on by default, --no-evict turns it off, needs the Leader): a small MLP that predicts which cached experts are used in the
# next steps; the cache evicts those last. A separate file in the Leader repo (tools/get_models.py), so the Leader file
# and its hash do not change. The file is checked against this sha256 at start-up.
EVICTOR = G / "models" / "GDX-Evictor-Qwen3-30B-A3B-N8-Q8_0.gpn"
EVICTOR_SHA256 = "28c7d5efc9d471bf1a50c613fd7b13d1b6e320aa67c1c72acc9d4759882b37fd"
EVICTOR_LOW = 0.02  # keep the experts with predicted use >= 2%
EVICTOR_MIB = 32    # its weights (18.1 MiB measured) and small feature buffers; the compute buffer does not grow

# VRAM that is not expert cache, measured on an RTX 3050 8 GB (Windows) at -c 4096, f16 KV:
# non-expert weights + KV + compute buffers + CUDA context. Above it the WDDM driver spills to system RAM and speed halves.
RESERVE_LEADER_MIB = 1900
LEADER_MIB = 300          # Leader weights + its compute buffer at --spec-draft-n-ubatch 64
LEADER_KV_PER_TOKEN = 2048  # bytes: one decoder layer, f16
BASE_CTX = 4096
MIN_CACHE_MIB = 1024
# --kv auto: q8_0 KV above this context. RTX 3050, --ctx 32768: f16 KV (3 GiB) leaves a 2.8 GB expert cache, 47 tok/s at 1k
# tokens and 30 at 28k; q8_0 keeps 4.1 GB: 69-72 at 1k and 27 at 28k, 40 at 28k with the fa-tile-q8 patch
KV_Q8_ABOVE_CTX = 16384
KV_Q8_ABOVE_CTX_RTX40 = 32768
LONG_TOKENS = 16000  # gdx bench --long: tokens of context
LONG_CTX = 32768     # and the context it raises --ctx to (the long-context setup a user would run)

# prompt batch (llama.cpp ubatch). A prompt copies the experts that are not in the cache over PCIe once per ubatch, so a
# larger ubatch reads a long prompt much faster (RTX 3050, 16k tokens: 39-67 s at 512, 15-19 s at 4096). Its compute buffer
# grows (measured: 260 MiB at 512, 935 MiB at 4096), and the reserve grows with it so the driver does not spill. During
# generation llama.cpp lends that buffer to the expert cache (it moves layers of the cache into it for ubatches of up to
# 31 tokens), so the decode speed stays. The largest of 4096/2048/1024 that is at most the context and whose extra buffer
# is at most half of the cache; -ub N on the command line is kept (and counted in the reserve).
UBATCH_BASE = 512           # llama.cpp default, what RESERVE_LEADER_MIB was measured with
UBATCH_MAX = 4096
COMPUTE_MIB_PER_UB_TOKEN = 0.19  # compute buffer growth per ubatch token above 512 (Qwen3-30B-A3B: +675 MiB at 4096)


def log(msg):
    print("GDX: " + msg.replace("gdx ", GDX_CMD + " "), flush=True)


# ---------- machine ----------

def gpu_info():
    """First NVIDIA GPU: name, total and free VRAM (MiB), driver. None when nvidia-smi is missing."""
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    name, total, free, driver = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"name": name, "total": int(total), "free": int(free), "driver": driver}

def compute_cap():
    """Generation of the first NVIDIA GPU: 7.5 = RTX 20, 8.6 = RTX 30, 8.9 = RTX 40, 12.0 = RTX 50. 0 when unknown."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return float(out.splitlines()[0])
    except (OSError, ValueError, IndexError):
        return 0.0

def free_vram_mib():
    g = gpu_info()
    if g is None:
        sys.exit("GDX: nvidia-smi not found. An NVIDIA GPU with a current driver is required.")
    return g["free"]


def ram_mib():
    """Total and available system RAM in MiB."""
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        m = MS(); m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total >> 20, m.avail >> 20
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            info[k] = int(v.split()[0]) >> 10
    return info["MemTotal"], info.get("MemAvailable", info["MemFree"])


def model_meta(path):
    """KV bytes per token and expert/total weight size of a GGUF, cached in models/.gdx_meta.json."""
    st = path.stat()
    key = f"{path.name}:{st.st_size}:{int(st.st_mtime)}"
    cache = {}
    if META.exists():
        try:
            cache = json.loads(META.read_text())
        except Exception:
            cache = {}
    if key in cache:
        return cache[key]
    try:
        sys.path.insert(0, str(LLAMA / "gguf-py"))  # pip package "gguf" also works
        from gguf import GGUFReader
        r = GGUFReader(str(path), "r")
        f = r.fields["general.architecture"]
        arch = bytes(f.parts[f.data[0]]).decode()

        def num(k, default=None):
            v = r.fields.get(f"{arch}.{k}")
            return int(v.parts[v.data[0]][0]) if v is not None else default
        n_embd, n_head = num("embedding_length"), num("attention.head_count")
        head = n_embd // n_head
        kv_vals = num("block_count") * num("attention.head_count_kv", n_head) * (num("attention.key_length", head) + num("attention.value_length", head))
        meta = {"kv_values_per_token": kv_vals,
                "experts_mib": sum(int(t.n_bytes) for t in r.tensors if "_exps" in t.name) >> 20,
                "weights_mib": sum(int(t.n_bytes) for t in r.tensors) >> 20}
    except Exception as e:  # no numpy or another layout: Qwen3-30B-A3B values
        log(f"could not read GGUF metadata ({e}); using Qwen3-30B-A3B values")
        meta = {"kv_values_per_token": 48 * 4 * 256, "experts_mib": int((st.st_size >> 20) * 0.93), "weights_mib": st.st_size >> 20}
    cache[key] = meta
    try:
        META.write_text(json.dumps(cache, indent=1))
    except OSError:
        pass
    return meta


def kv_mib(meta, ctx, kv):
    per_value = 2.0 if kv == "f16" else 34 / 32  # q8_0: 34 bytes per 32 values
    return int(meta["kv_values_per_token"] * per_value * ctx) >> 20


def load_tuned():
    if not TUNED.exists():
        return None
    try:
        t = json.loads(TUNED.read_text())
    except Exception:
        return None
    g = gpu_info()
    if g and t.get("gpu") != g["name"]:
        log(f"gdx_tuned.json is for {t.get('gpu')}, this GPU is {g['name']}: ignored (run: gdx tune)")
        return None
    if (t.get("reserve_mib") or 0) <= 0:  # saved while another program held the VRAM: the cache would be bigger than the GPU
        log(f"gdx_tuned.json has an impossible reserve ({t.get('reserve_mib')} MiB): ignored (delete it, or run: gdx tune)")
        return None
    return t


def evictor_ok(quiet=False):
    """True when the evictor file is there and has the expected sha256; else says why learned eviction stays off."""
    why = None
    if not EVICTOR.exists():
        why = f"evictor file not found ({EVICTOR.name}); get it with gdx download"
    else:
        h = hashlib.sha256()
        with open(EVICTOR, "rb") as f:
            for buf in iter(lambda: f.read(1 << 20), b""):
                h.update(buf)
        if h.hexdigest() != EVICTOR_SHA256:
            why = f"evictor file {EVICTOR.name} has the wrong sha256 (delete it and run gdx download)"
    if why and not quiet:
        log(why + ": learned eviction off, the cache uses its default eviction (ClassLRU)")
    return why is None


def parallel_slots(extra):
    """Number of server slots asked for in the extra llama-server flags (-np N / --parallel N); gdx itself uses 1."""
    n = 1
    for i, x in enumerate(extra):
        v = None
        if x in ("-np", "--parallel") and i + 1 < len(extra):
            v = extra[i + 1]
        elif x.startswith("--parallel="):
            v = x.split("=", 1)[1]
        if v is not None:
            try:
                n = int(v)
            except ValueError:
                pass
    return n


def ubatch_extra_mib(ub):
    """Compute buffer VRAM that an ubatch of ub tokens needs beyond the llama.cpp default of 512."""
    return int(max(0, ub - UBATCH_BASE) * COMPUTE_MIB_PER_UB_TOKEN)


def user_ubatch(extra):
    """The -ub / --ubatch-size given in the extra llama-server flags, else None."""
    for i, x in enumerate(extra):
        v = None
        if x in ("-ub", "--ubatch-size") and i + 1 < len(extra):
            v = extra[i + 1]
        elif x.startswith("--ubatch-size="):
            v = x.split("=", 1)[1]
        if v is not None:
            try:
                return int(v)
            except ValueError:
                pass
    return None


def pick_ubatch(meta, leader, ctx, kv, tuned, evict, extra):
    """(ubatch, given by the user): see UBATCH_MAX."""
    ub = user_ubatch(extra)
    if ub is not None:
        return ub, True
    room = auto_cache_mib(meta, leader, ctx, kv, tuned, quiet=True, evict=evict, ubatch=UBATCH_BASE)
    ub = UBATCH_MAX
    while ub > UBATCH_BASE and (ub > ctx or ubatch_extra_mib(ub) > room / 2):
        ub //= 2
    return ub, False


def auto_cache_mib(meta, leader, ctx, kv, tuned, quiet=False, evict=False, ubatch=UBATCH_BASE):
    reserve = tuned["reserve_mib"] if tuned else RESERVE_LEADER_MIB
    # the prompt batch: its compute buffer beyond the one the reserve was measured with (tune measures with its own ubatch)
    reserve += ubatch_extra_mib(ubatch) - ubatch_extra_mib(tuned.get("ubatch", UBATCH_BASE) if tuned else UBATCH_BASE)
    if not leader:
        reserve -= LEADER_MIB
    if evict:
        reserve += EVICTOR_MIB
    reserve += kv_mib(meta, ctx, kv) - kv_mib(meta, BASE_CTX, "f16")
    if leader:
        reserve += (LEADER_KV_PER_TOKEN * (ctx - BASE_CTX)) >> 20
    free = free_vram_mib()
    mib = max(MIN_CACHE_MIB, min(meta["experts_mib"], free - reserve))
    g = gpu_info()
    used = g["total"] - free if g else 0
    # Windows alone holds ~300-500 MiB; more means other programs take VRAM the expert cache could use
    if g and not quiet and used > 768 and mib < meta["experts_mib"]:
        log(f"TIP: other programs use {used} MiB of VRAM. Every 100 MiB you free goes to the expert cache"
            " (about +1 tok/s per 100 MiB on an RTX 3050 8 GB), and programs that draw on the GPU also take GPU time.")
        log("     Close browsers, game launchers (Steam, Epic), chat apps and other AI tools, then start again.")
    if not quiet:
        log(f"{free} MiB VRAM free, reserve {reserve} MiB -> expert cache {mib} MiB"
            + (" (all experts fit)" if mib >= meta["experts_mib"] else ""))
    return mib


def pin_ok(model):
    total, _ = ram_mib()
    return total >= (model.stat().st_size >> 20) + 8192


# ---------- command ----------

def server_args(a, model, leader, cache_mib, draft):
    gen = ["-c", str(a.ctx), "-ngl", "99", "-cmoe", "--moe-cache-mib", str(cache_mib),
           "--moe-cache-cpu-share", str(a.cpu_share), "--cache-ram", "0"]
    if a.kv == "q8":
        gen += ["-ctk", "q8_0", "-ctv", "q8_0"]
    ub = getattr(a, "ubatch", UBATCH_BASE)
    if ub != UBATCH_BASE and not getattr(a, "ubatch_given", False):
        gen += ["-ub", str(ub), "-b", str(max(2048, ub))]  # the batch (-b) caps the ubatch
    if not a.no_pin:
        gen += ["-lm", "none"]  # pinned experts: cache lookup and expert copies run inside the CUDA graph
    if a.experts != 8:
        gen += ["--override-kv", f"qwen3moe.expert_used_count=int:{a.experts}"]
    if leader:
        spec = ("ngram-" + a.ngram + "," if a.ngram != "none" else "") + "draft-eagle3"
        gen += ["-md", str(leader), "-ngld", "99", "--spec-type", spec,
                "--spec-draft-n-max", str(draft),
                "--spec-draft-n-ubatch", "64"]  # the Leader compute buffer drops from ~600 to ~210 MiB
    elif a.ngram != "none":
        gen += ["--spec-type", "ngram-" + a.ngram]
    return gen


BENCH_PORT = 8089  # the port serve_bench.py uses


def port_in_use(port):
    """True when something on this PC already listens on the port."""
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def bench_run(label, model, gen, think=False, long=0):
    """Run bench/serve_bench.py; return its summary dict, or None when the server failed (e.g. out of VRAM)."""
    if port_in_use(BENCH_PORT):  # the bench would time that server, with both of them fighting for VRAM
        sys.exit(f"GDX: port {BENCH_PORT} is already in use (is gdx chat or gdx serve still running?). Stop it, then run this again.")
    env = dict(os.environ, GOLDI_MODEL=str(model), GOLDI_SERVER=str(SERVER))
    if think:
        env["GOLDI_THINK"] = "1"
    if long:
        env["GOLDI_LONG"] = str(long)  # serve_bench.py: also a long-context case with this many tokens
    cmd = [sys.executable, str(G / "bench" / "serve_bench.py"), label, "--"] + gen
    p = subprocess.run(cmd, env=env, cwd=str(G / "bench"), capture_output=True, text=True)
    if p.returncode != 0:
        return None
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return None


# ---------- share a bench result ----------

# sizes of the model files GDX was measured with (tools/get_models.py); a match means "same file as ours"
REFERENCE_BYTES = {"Qwen3-30B-A3B-UD-Q3_K_XL.gguf": 13833048640, "Qwen3-30B-A3B-Q4_K_M.gguf": 18556685824}
SHARE_DIR = G / "bench" / "share"


def cuda_version():
    """Highest CUDA version the driver supports, from the nvidia-smi header. None when unknown."""
    import re
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return None
    m = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", out)
    return m.group(1) if m else None


def gdx_version():
    """(version from pyproject.toml, short git commit or None). '-modified' marks local changes to tracked files."""
    import re
    ver = None
    try:
        m = re.search(r'^version\s*=\s*"([^"]+)"', (G / "pyproject.toml").read_text(), re.M)
        ver = m.group(1) if m else None
    except OSError:
        pass
    commit = None
    if shutil.which("git") and (G / ".git").exists():
        git = ["git", "-C", str(G)]
        commit = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or None
        if commit and subprocess.run(git + ["status", "--porcelain", "--untracked-files=no"],
                                     capture_output=True, text=True).stdout.strip():
            commit += "-modified"
    return ver, commit


def server_build():
    """Short description of the llama-server binary: prebuilt package, source build or a custom binary."""
    mark = SERVER.parent / "GDX_PREBUILT.txt"
    if mark.exists():
        info = dict(x.split(": ", 1) for x in mark.read_text().splitlines() if ": " in x)
        return f"prebuilt {info.get('built', '?')}, CUDA runtime {info.get('CUDA runtime', '?').split()[0]}"
    return "custom (GOLDI_SERVER)" if os.environ.get("GOLDI_SERVER") else "source build"


def share_result(a, model, r, gpu_start, extra):
    """The shareable result. Only hardware, software and speed facts: no host name, user name, paths or addresses."""
    ver, commit = gdx_version()
    g = gpu_info() or gpu_start or {}
    size = model.stat().st_size
    ref = REFERENCE_BYTES.get(model.name)
    return {
        "schema": 1,
        "date": datetime.date.today().isoformat(),
        "gdx_version": ver,
        "gdx_commit": commit,
        "server": server_build(),
        "gpu": g.get("name"),
        "vram_mib": g.get("total"),
        "vram_free_at_start_mib": (gpu_start or {}).get("free"),
        "driver": g.get("driver"),
        "cuda": cuda_version(),
        "os": f"{platform.system()} {platform.release()}",
        "ram_gib": round(ram_mib()[0] / 1024),
        "pinned": not a.no_pin,
        "model_file": model.name,
        "model_bytes": size,
        "model_is_reference_file": (size == ref) if ref else None,  # size check; no hash (hashing 14 GB takes minutes)
        "settings": {"experts": a.experts, "leader": a.leader, "draft": a.draft if a.leader != "none" else 0,
                     "ctx": a.ctx, "kv": a.kv, "cache_mib": a.cache_mib, "ubatch": getattr(a, "ubatch", None), "ngram": a.ngram, "think": a.think,
                     "learned_eviction": bool(os.environ.get("GOLDI_EVICT")),  # set by gdx when learned eviction is on
                     "extra_flags": [x for x in extra if x.startswith("-")]},  # flag names only: values can hold paths
        "tok_s_avg": r["tg_mean"],
        "tok_s": r["tg_by_prompt"],
        "draft_accept": r.get("draft_accept_rate"),
        "peak_vram_mib": r.get("peak_vram_mib"),
        "tokens_per_run": 512,
        "long": r.get("long"),  # gdx bench --long: ctx_tokens, ttft_s, prompt_tok_s, decode_tok_s_fresh / _reused
        "runs_per_prompt": 2,
    }


def share_markdown(s):
    st = s["settings"]
    by_prompt = ", ".join(f"{k} {v:.1f}" for k, v in s["tok_s"].items())
    accept = f"{100 * s['draft_accept']:.1f}%" if s.get("draft_accept") is not None else "- (no Leader)"
    ref = {True: ", same file as the GDX reference", False: ", NOT the GDX reference file", None: ""}[s["model_is_reference_file"]]
    flags = (", extra flags: " + " ".join(st["extra_flags"])) if st["extra_flags"] else ""
    rows = [
        ("GPU", f"{s['gpu']}, {s['vram_mib']} MiB VRAM ({s['vram_free_at_start_mib']} MiB free at start)"),
        ("Driver / CUDA", f"{s['driver']} / {s['cuda'] or '?'}"),
        ("OS / RAM", f"{s['os']} / {s['ram_gib']} GB, experts {'pinned' if s['pinned'] else 'not pinned'}"),
        ("GDX", f"{s['gdx_version']} ({s['gdx_commit'] or 'no git commit'}), server: {s['server']}"),
        ("Model", f"{s['model_file']} ({s['model_bytes']} bytes{ref})"),
        ("Settings", f"{st['experts']} experts, Leader {st['leader']}, {st['draft']} draft, ctx {st['ctx']} {st['kv']} KV, "
                     f"expert cache {st['cache_mib']} MiB, prompt batch {st.get('ubatch')}{', learned eviction' if st.get('learned_eviction') else ''}"
                     f"{', thinking' if st['think'] else ''}{flags}"),
        ("**tok/s, average**", f"**{s['tok_s_avg']:.1f}**"),
        ("tok/s by prompt", by_prompt),
        ("Draft accept", accept),
    ] + ([("**Long context**", f"{s['long']['ctx_tokens']} tokens: first token after **{s['long']['ttft_s']} s** "
                                f"({s['long']['prompt_tok_s']} tok/s prompt), then **{s['long']['decode_tok_s_fresh']} tok/s** "
                                f"({s['long']['decode_tok_s_reused']} tok/s with the prompt reused)")] if s.get("long") else []) + [
        ("Date", s["date"]),
    ]
    out = ["### GDX benchmark result", "", "| Item | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    out += ["", "<details><summary>JSON</summary>", "", "```json", json.dumps(s, indent=1), "```", "", "</details>"]
    return "\n".join(out)


def share(a, model, r, gpu_start, extra):
    """Write bench/share/<date>-<gpu>.json and .md, and print the markdown block. Nothing is uploaded."""
    import re
    s = share_result(a, model, r, gpu_start, extra)
    md = share_markdown(s)
    SHARE_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", (s["gpu"] or "gpu").lower()).strip("-")
    stem = SHARE_DIR / f"{datetime.datetime.now():%Y%m%d-%H%M}-{slug}"
    stem.with_suffix(".json").write_text(json.dumps(s, indent=1) + "\n")
    stem.with_suffix(".md").write_text(md + "\n")
    print("")
    print("---------- copy from here ----------")
    print(md)
    print("---------- to here ----------")
    print("")
    log(f"saved bench/share/{stem.name}.json and .md. Nothing was uploaded.")
    log("to share it, open a 'Benchmark result' issue and paste the block above:")
    log("     https://github.com/nathanpi8/gdx/issues/new?template=benchmark-result.yml")


# ---------- check and tune ----------

def banner(model, meta, a):
    """One block that says what is about to happen: a model bigger than the GPU, and how GDX fits it."""
    g = gpu_info() or {"name": "?", "total": 0}
    size_gb = model.stat().st_size / 1e9
    vram_gb = g["total"] / 1024
    share = min(100, round(100 * a.cache_mib / max(1, meta["experts_mib"])))
    print("")
    print("  GDX (Goldilox)")
    print(f"  {model.stem}: {size_gb:.1f} GB model on {g['name']} with {vram_gb:.0f} GB VRAM")
    print(f"  hot experts in VRAM: {a.cache_mib / 1024:.1f} GB ({share}% of experts), the rest streams from pinned RAM")
    print(f"  {a.experts} experts per token, Leader {a.leader}" + (f", {a.draft} draft per step" if a.leader != "none" else "")
          + f", context {a.ctx} ({a.kv} KV)")
    print("")


def check(a, model, leader):
    ok = True
    g = gpu_info()
    if g is None:
        print("GPU       : no NVIDIA GPU found (nvidia-smi missing). GDX needs an NVIDIA GPU with CUDA.")
        ok = False
    else:
        print(f"GPU       : {g['name']}, {g['total']} MiB VRAM ({g['free']} MiB free), driver {g['driver']}")
        if g["total"] < 4096:
            print("            FAIL: less than 4 GB VRAM"); ok = False
        elif g["total"] < 6144:
            print("            WARN: less than 6 GB VRAM: small expert cache, expect low speed")
        try:
            major = int(g["driver"].split(".")[0])
        except ValueError:
            major = 0
        if PREBUILT_MARK.exists() and major and major < MIN_DRIVER_PREBUILT:
            print(f"            FAIL: the prebuilt package needs NVIDIA driver {MIN_DRIVER_PREBUILT} or newer (CUDA 13): update the driver"); ok = False
    total, avail = ram_mib()
    print(f"RAM       : {total} MiB total, {avail} MiB available")
    disk = shutil.disk_usage(G / "models" if (G / "models").exists() else G).free >> 20
    print(f"Disk      : {disk} MiB free in models/")
    print(f"OS        : {platform.system()} {platform.release()}, Python {platform.python_version()}")
    print(f"Server    : {SERVER} {'OK' if SERVER.exists() else 'MISSING: run ' + GDX_CMD + ' setup'}")
    ok &= SERVER.exists()
    print(f"Trailer   : {model} {'OK' if model.exists() else 'MISSING: run ' + GDX_CMD + ' download'}")
    ok &= model.exists()
    if leader:
        print(f"Leader    : {leader} {'OK' if leader.exists() else 'MISSING: run ' + GDX_CMD + ' download (or use --leader none)'}")
        ok &= leader.exists()
        print(f"Evictor   : {EVICTOR} {'OK' if evictor_ok(quiet=True) else 'not there (optional, learned eviction is off without it): ' + GDX_CMD + ' download'}")
    if model.exists():
        meta = model_meta(model)
        size = model.stat().st_size >> 20
        print(f"Model     : {size} MiB, experts {meta['experts_mib']} MiB, KV {kv_mib(meta, a.ctx, a.kv)} MiB at --ctx {a.ctx} --kv {a.kv}")
        if total < size + 4096:
            print("            FAIL: not enough RAM to hold the model"); ok = False
        elif not pin_ok(model):
            print("            WARN: RAM is tight for pinned experts: gdx will use --no-pin (slower)")
        if g:
            tuned = load_tuned()
            ub, _ = pick_ubatch(meta, leader, a.ctx, a.kv, tuned, False, [])
            print(f"Cache     : {auto_cache_mib(meta, leader, a.ctx, a.kv, tuned, quiet=True, ubatch=ub)} MiB at the current free VRAM, prompt batch {ub}"
                  + (f" (tuned: reserve {tuned['reserve_mib']} MiB, draft {tuned['draft']}, {tuned['tok_s']} tok/s)" if tuned else f" (not tuned: run {GDX_CMD} tune)"))
    print("Result    : " + ("OK, this machine can run GDX" if ok else "NOT READY, see above"))
    return ok


def tune(a, model, leader):
    if not check(a, model, leader):
        sys.exit(1)
    if not leader:
        sys.exit("GDX: tune needs the Leader file (or it would tune a setup nobody runs)")
    meta = model_meta(model)
    free = free_vram_mib()
    # sweep the cache upward from a safe size; stop at the first failure or sharp drop (driver spill)
    # the prompt batch that serve picks; its compute buffer is measured into the reserve saved below
    a.ubatch, a.ubatch_given = pick_ubatch(meta, leader, a.ctx, a.kv, None, False, [])
    need = RESERVE_LEADER_MIB + MIN_CACHE_MIB + ubatch_extra_mib(a.ubatch)
    if free < need:  # the smallest cache would not fit: every run spills, and the saved reserve could even be negative
        sys.exit(f"GDX: only {free} MiB of VRAM is free, tune needs {need} MiB. Close other programs that use the GPU "
                 "(also gdx chat and gdx serve), then run this again.")
    hi = min(meta["experts_mib"], free - 1200 - ubatch_extra_mib(a.ubatch))
    cache = max(MIN_CACHE_MIB, min(hi, free - 2600 - ubatch_extra_mib(a.ubatch)))
    step = 256
    log(f"tune: {free} MiB free; cache sweep from {cache} MiB in {step} MiB steps, then drafts 1-3. One run takes about 1-2 min.")
    log("tune: keep other GPU programs closed while it runs")
    runs = []

    def run(c, d):
        r = bench_run(f"tune_c{c}_d{d}", model, server_args(a, model, leader, c, d))
        tok = r["tg_mean"] if r else None
        runs.append({"cache_mib": c, "draft": d, "tok_s": tok})
        log(f"tune: cache {c} MiB, draft {d}: " + (f"{tok} tok/s" if tok else "failed (out of VRAM?)"))
        return tok

    best_c, best_t = None, 0.0
    while True:
        t = run(cache, 2)
        if t is None or (best_t and t < 0.85 * best_t):
            if best_c is None and cache > MIN_CACHE_MIB:  # the first size already failed: go down
                cache = max(MIN_CACHE_MIB, cache - 2 * step)
                continue
            break
        if t > best_t:
            best_c, best_t = cache, t
        if cache >= hi:
            break
        cache = min(hi, cache + step)
    if best_c is None:
        sys.exit("GDX: tune failed at every cache size; see bench/server_tune_*.log")

    best_d = 2
    for d in (1, 3):
        t = run(best_c, d)
        if t and t > best_t:
            best_d, best_t = d, t

    g = gpu_info()
    out = {"gpu": g["name"], "vram_total_mib": g["total"], "free_at_tune_mib": free,
           "reserve_mib": free - best_c + 128,  # 128 MiB margin: the spill point is sharp
           "ubatch": a.ubatch,
           "draft": best_d, "tok_s": best_t, "quant": a.quant, "experts": a.experts, "leader": a.leader,
           "date": datetime.datetime.now().isoformat(timespec="minutes"), "runs": runs}
    TUNED.write_text(json.dumps(out, indent=1))
    log(f"tune: best {best_t} tok/s at cache {best_c} MiB, draft {best_d}; saved {TUNED.name} (reserve {out['reserve_mib']} MiB)")


# ---------- main ----------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="gdx serve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=QUANTS, default="q3", help="Trailer weights (default q3)")
    ap.add_argument("--experts", type=int, default=6, help="experts per token, 1-8 (default 6; 8 = model default, slower)")
    ap.add_argument("--leader", choices=LEADERS, default=None, help=f"draft head (default {DEFAULT_LEADER} when its file exists)")
    ap.add_argument("--draft", type=int, default=None, help="drafts per pass with a Leader (default: tuned value, else 1)")
    ap.add_argument("--ctx", type=int, default=BASE_CTX, help=f"context tokens (default {BASE_CTX}); the KV cache takes VRAM from the expert cache")
    ap.add_argument("--kv", choices=["auto", "f16", "q8"], default="auto",
                    help=f"KV cache type (q8: about half the VRAM; greedy output changes slightly). auto (default): f16 up to --ctx {KV_Q8_ABOVE_CTX}, q8 above")
    ap.add_argument("--cache-mib", type=int, default=None, help="VRAM for the expert cache (default: free VRAM minus a reserve; too large and the driver spills to system RAM and speed halves)")
    ap.add_argument("--cpu-share", type=float, default=0.0, help="share of misses the CPU computes (0 is best with pinned experts)")
    ap.add_argument("--no-pin", action="store_true", help="mmap the experts instead of pinned RAM (slower; automatic when RAM is tight)")
    ap.add_argument("--ngram", choices=NGRAMS, default="none", help="n-gram drafter tried before the Leader: copies text that repeats in the context (default none)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 8))
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--share", action="store_true", help="with --bench: save the result to bench/share/ and print a markdown block to paste in a GitHub issue (nothing is uploaded)")
    ap.add_argument("--check", action="store_true", help="check GPU, RAM, disk and files, then exit")
    ap.add_argument("--tune", action="store_true", help="benchmark cache sizes and draft counts on this machine, save gdx_tuned.json")
    ap.add_argument("--bench", metavar="LABEL", help="run bench/serve_bench.py with this label instead of serving")
    ap.add_argument("--think", action="store_true", help="bench in thinking mode")
    ap.add_argument("--long", type=int, nargs="?", const=LONG_TOKENS, default=0, metavar="N",
                    help=f"with bench: also a long-context case, N tokens of context (default {LONG_TOKENS}): time to first token "
                         f"and decode tok/s; --ctx is raised to {LONG_CTX} if smaller")
    ap.add_argument("--evict", dest="evict", action="store_true", default=None,
                    help=f"learned eviction, on by default: the evictor ({EVICTOR.name}) picks which cached experts to keep (needs the Leader; +3-5%% tok/s, same output)")
    ap.add_argument("--no-evict", dest="evict", action="store_false", help="turn learned eviction off (the cache uses ClassLRU only)")
    ap.add_argument("--evict-low", type=float, default=EVICTOR_LOW, help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true")
    a, extra = ap.parse_known_args(argv)
    if a.long and not a.bench:
        sys.exit(f"GDX: --long works with the bench only: {GDX_CMD} bench --share --long")
    if a.long and a.ctx < max(LONG_CTX, a.long + 1024):
        a.ctx = max(LONG_CTX, a.long + 1024)
    if a.kv == "auto":
        limit = KV_Q8_ABOVE_CTX
        if compute_cap() >= 8.9:
            limit = KV_Q8_ABOVE_CTX_RTX40
        a.kv = "q8" if a.ctx > limit else "f16"
        if a.kv == "q8":
            log(f"--ctx {a.ctx}: KV cache q8_0 (half the VRAM of f16, so the expert cache keeps more; --kv f16 to change)")
    # run the speculative work on the main thread without the queue hand-off (one user: no task waits for it)
    os.environ.setdefault("GOLDI_NO_YIELD", "1")
    # Leader: encoder output read late, refresh rows in the seed pass, all Leader passes one shape (one CUDA graph)
    os.environ.setdefault("GOLDI_EAGLE_DEFER", "1")

    model = QUANTS[a.quant]
    if a.leader is None:
        a.leader = DEFAULT_LEADER if LEADERS[DEFAULT_LEADER].exists() else "none"
        if a.leader == "none" and not (a.check or a.tune):
            log(f"Leader file not found ({LEADERS[DEFAULT_LEADER].name}): running without it (slower)")
    leader = LEADERS[a.leader]

    if a.check:
        sys.exit(0 if check(a, model, leader) else 1)
    if a.tune:
        tune(a, model, leader)
        return

    if not model.exists():
        sys.exit(f"GDX: Trailer not found: {model}\n  run: {GDX_CMD} download   (or {GDX_CMD} check)")
    if leader and not leader.exists():
        sys.exit(f"GDX: Leader file not found: {leader}")
    if not SERVER.exists() and not a.dry_run:
        sys.exit(f"GDX: llama-server not found: {SERVER}\n  build it first: {GDX_CMD} setup")
    asked = a.evict is True  # typed --evict; None = the default (on), False = --no-evict
    a.evict = a.evict is not False
    if a.evict:
        # the evictor runs in verify passes (token + draft): no Leader, no verify passes
        if not leader:
            if asked:
                log("--evict needs the Leader: learned eviction off")
            a.evict = False
        elif parallel_slots(extra) > 1:
            # several slots share the cache: the evictor predicts for one sequence and keeps the wrong experts
            # (measured at -np 2: 68.1 -> 59.1 tok/s total), so it stays off
            log("learned eviction off: it is for one slot (-np 1); with several slots it is slower")
            a.evict = False
        elif not evictor_ok():
            a.evict = False
        elif PREBUILT_MARK.exists() and "learned-eviction" not in PREBUILT_MARK.read_text(errors="ignore"):
            if asked:
                log(f"this prebuilt server has no learned eviction (made before it): learned eviction off. "
                    f"Update it: delete {PREBUILT_MARK.parent} and run gdx setup --prebuilt (or gdx setup --source)")
            else:
                log("learned eviction off: this prebuilt server was made before it (details: docs/learned-eviction.md)")
            a.evict = False
        else:
            os.environ["GOLDI_EVICT"] = str(EVICTOR)
            os.environ["GOLDI_EVICT_LOW"] = str(a.evict_low)
    if not a.no_pin and not pin_ok(model):
        log("RAM is tight for pinned experts: using --no-pin (slower)")
        a.no_pin = True

    tuned = load_tuned()
    meta = model_meta(model)
    gpu_start = gpu_info()  # free VRAM before the server starts (for --share)
    if a.draft is None:
        a.draft = tuned["draft"] if tuned else 1
    if a.cache_mib is None:
        a.ubatch, a.ubatch_given = pick_ubatch(meta, leader, a.ctx, a.kv, tuned, a.evict, extra)
        a.cache_mib = auto_cache_mib(meta, leader, a.ctx, a.kv, tuned, evict=a.evict, ubatch=a.ubatch)
    else:
        a.ubatch, a.ubatch_given = user_ubatch(extra) or UBATCH_BASE, user_ubatch(extra) is not None
    if a.kv == "q8":
        log("KV cache q8_0: greedy output differs slightly from the f16 KV setup")
        mark = SERVER.parent / "GDX_PREBUILT.txt"  # the server that runs (GOLDI_SERVER may point to another build)
        if mark.exists() and "fa-tile-q8" not in mark.read_text(errors="ignore"):
            # before the fa-tile-q8 patch the verify batch converts the whole q8_0 KV to f16 on every pass (GPUs before RTX 40)
            log("this prebuilt server converts q8_0 KV on every step: long contexts decode slower than with f16 KV on RTX 20/30 GPUs "
                "(RTX 3050, 28k tokens: 27 tok/s vs 40 with the patched server: gdx setup --source, or the next prebuilt release)")
    gen = server_args(a, model, leader, a.cache_mib, a.draft) + extra  # unknown flags go straight to llama-server

    banner(model, meta, a)
    log(f"quant {a.quant}, experts {a.experts}, leader {a.leader}" + (f" x{a.draft}" if leader else "")
        + f", ctx {a.ctx}, kv {a.kv}, prompt batch {a.ubatch}" + (", learned eviction" if a.evict else ""))
    if a.bench:
        print(" ".join(["serve_bench.py", a.bench, "--"] + gen))
        if a.dry_run:
            return
        r = bench_run(a.bench, model, gen, a.think, a.long)
        if r is None:
            sys.exit(f"GDX: bench failed, see bench/server_{a.bench}.log")
        print(json.dumps(r))
        rate = r.get("draft_accept_rate")
        if rate is not None and rate < 0.2:
            log("almost all the Leader's guesses were rejected; model may be damaged, run gdx download --verify")
        if a.share:
            share(a, model, r, gpu_start, extra)
        return
    if a.share:
        sys.exit(f"GDX: --share works with the bench only: {GDX_CMD} bench --share")
    cmd = [str(SERVER), "-m", str(model), "--port", str(a.port), "-np", "1", "-t", str(a.threads), "-fa", "on"] + gen
    print(" ".join(cmd))
    if not a.dry_run:
        log(f"server on http://127.0.0.1:{a.port} (OpenAI API: http://127.0.0.1:{a.port}/v1)")
        sys.exit(subprocess.call(cmd))


# ---------- command line ----------

COMMANDS = ("install", "setup", "download", "check", "tune", "serve", "bench", "chat", "eval", "help")


def run(cmd):
    """Run a helper and return its exit code (Ctrl+C ends it)."""
    try:
        return subprocess.call(cmd, cwd=G)
    except KeyboardInterrupt:
        return 130


def port_of(args, flag, default):
    for i, x in enumerate(args):
        if x == flag and i + 1 < len(args):
            return int(args[i + 1])
        if x.startswith(flag + "="):
            return int(x.split("=", 1)[1])
    return default


def chat(args):
    """Start the model server and the web chat, open the browser, stop both on Ctrl+C."""
    import time, urllib.request, webbrowser
    port = port_of(args, "--port", 8089)
    ui_port = 8090
    srv = subprocess.Popen([sys.executable, str(G / "gdx.py"), "serve"] + args, cwd=G)
    ui = None
    try:
        log("waiting for the model to load (about 20-60 s) ...")
        for _ in range(300):
            if srv.poll() is not None:
                return srv.returncode or 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if b"ok" in r.read():
                        break
            except Exception:
                pass
            time.sleep(1)
        ui = subprocess.Popen([sys.executable, str(G / "chat" / "server.py"), "--port", str(ui_port),
                               "--model-url", f"http://127.0.0.1:{port}"], cwd=G)
        time.sleep(1.5)
        log(f"chat on http://127.0.0.1:{ui_port}  (Ctrl+C stops the chat and the model server)")
        webbrowser.open(f"http://127.0.0.1:{ui_port}")
        srv.wait()
        return srv.returncode
    except KeyboardInterrupt:
        return 0
    finally:
        for p in (ui, srv):
            if p and p.poll() is None:
                p.terminate()


def have_toolchain():
    """True when a CUDA compiler and (on Windows) Visual Studio are installed."""
    nvcc = shutil.which("nvcc") or (os.environ.get("CUDA_PATH") and Path(os.environ["CUDA_PATH"], "bin", f"nvcc{EXE}").exists())
    if os.name != "nt":
        return bool(nvcc)
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft Visual Studio", "Installer", "vswhere.exe")
    return bool(nvcc) and (bool(shutil.which("cl")) or vswhere.exists())


def setup_prebuilt():
    """Download the prebuilt Windows package into llama.cpp/build/bin."""
    import urllib.request, urllib.error, zipfile
    dest = LLAMA / "build" / "bin"
    dest.mkdir(parents=True, exist_ok=True)
    zpath = LLAMA / "gdx-prebuilt.zip"
    try:
        for i, url in enumerate(PREBUILT_URLS):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gdx-setup/1.0"}), timeout=60)
                break
            except urllib.error.HTTPError as e:
                if e.code != 404 or i == len(PREBUILT_URLS) - 1:
                    raise
                log(f"not published yet: {url} - trying the previous package")
        log(f"downloading the prebuilt server package (~530 MB): {url}")
        with r, open(zpath, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if total and (sys.stdout.isatty() or done >= total or (done >> 20) % 50 == 0):
                    # one line per MiB in a terminal; every 50 MiB when the output goes to a log file
                    print(f"\r  {done >> 20} / {total >> 20} MiB", end="" if sys.stdout.isatty() else "\n", flush=True)
        print("")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dest)
    except Exception as e:
        log(f"download failed: {e}")
        return 1
    finally:
        if zpath.exists():
            zpath.unlink()
    log(f"prebuilt server ready: {dest / ('llama-server' + EXE)}")
    log("next: gdx download, then gdx check")
    return 0


def setup(argv):
    """gdx setup: build from source when a toolchain is there, else (Windows) use the prebuilt package.
    --prebuilt forces the download, --source forces the build."""
    prebuilt = "--prebuilt" in argv
    source = "--source" in argv
    argv = [x for x in argv if x not in ("--prebuilt", "--source")]
    if os.name == "nt" and (prebuilt or (not source and not have_toolchain())):
        if not prebuilt:
            log("no CUDA Toolkit + Visual Studio found: using the prebuilt package (gdx setup --source to build anyway)")
        return setup_prebuilt()
    if os.name == "nt":
        return run(["cmd", "/c", str(G / "tools" / "setup_llama.bat")] + argv)
    return run(["bash", str(G / "tools" / "setup_llama.sh")] + argv)


def install(argv):
    """gdx install: everything in one go - server (prebuilt or built), model + Leader download, system check."""
    if sys.version_info < (3, 10):
        sys.exit("GDX: Python 3.10 or newer is needed")
    if gpu_info() is None:
        sys.exit("GDX: no NVIDIA GPU found (nvidia-smi missing). Install the NVIDIA driver first.")
    try:
        import numpy, gguf  # noqa: F401  (read model metadata; without them GDX uses built-in Qwen3 values)
    except ImportError:
        log("installing the small Python packages GDX uses (gguf, numpy)")
        req = [sys.executable, "-m", "pip", "install", "-q", "-r", str(G / "requirements.txt")]
        if run(req) != 0 and run(req + ["--user"]) != 0:
            log("could not install gguf/numpy: not needed, GDX goes on with built-in Qwen3-30B-A3B values")
    log("step 1/3: model server")
    if SERVER.exists():
        log(f"already there: {SERVER}")
    elif setup(argv) != 0:
        sys.exit(f"GDX: server setup failed (see above). Try: {GDX_CMD} setup --prebuilt")
    globals()["SERVER"] = find_server()
    log("step 2/3: model (13.8 GB) and Leader (100 MB); a stopped download resumes when you run this again")
    if run([sys.executable, str(G / "tools" / "get_models.py"), "--verify"]) != 0:
        sys.exit(f"GDX: download failed (see above). Run {GDX_CMD} install again to resume.")
    log("step 3/3: system check")
    try:
        main(["--check"])
    except SystemExit as e:
        if e.code:
            sys.exit("GDX: the check found a problem (see above)")
    print("")
    log("ready. Start chatting:   gdx chat        (API only: gdx serve)")
    log("for the best speed on this GPU, run once:   gdx tune   (about 10-15 min)")
    return 0


def cli(argv=None):
    """Entry point of the `gdx` command."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not (G / "tools").is_dir():
        sys.exit("GDX: run gdx from the repo folder, or install it with `pip install -e .` (not a plain pip install)")
    if argv and argv[0] in ("-h", "--help"):
        argv[0] = "help"
    if argv and not argv[0].startswith("-") and argv[0] not in COMMANDS:
        import difflib
        near = difflib.get_close_matches(argv[0], COMMANDS, n=1)
        sys.exit(f"GDX: unknown command '{argv[0]}'" + (f" - did you mean: {GDX_CMD} {near[0]}" if near else "")
                 + f"\n  commands: {', '.join(COMMANDS)}   (details: {GDX_CMD} help)")
    cmd = argv.pop(0) if argv and argv[0] in COMMANDS else "serve"
    if cmd == "help":
        print(__doc__)
        return 0
    if cmd == "install":
        return install(argv)
    if cmd == "setup":
        return setup(argv)
    if cmd == "download":
        return run([sys.executable, str(G / "tools" / "get_models.py")] + argv)
    if cmd == "eval":
        return run([sys.executable, str(G / "bench" / "evals" / "run_evals.py")] + argv)
    if cmd == "chat":
        return chat(argv)
    if cmd == "check":
        argv = ["--check"] + argv
    elif cmd == "tune":
        argv = ["--tune"] + argv
    elif cmd == "bench":
        if not argv or argv[0].startswith("-"):
            if "--share" not in argv:
                sys.exit(f"GDX: usage: {GDX_CMD} bench LABEL [flags]   (or {GDX_CMD} bench --share to share a result)")
            argv = ["share"] + argv  # label for bench/serve_results.jsonl and the server log
        argv = ["--bench"] + argv
    main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
