# Changelog

All notable changes to Lumen are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once
`0.1.0` is published.

## [Unreleased]

## [0.52.1] — 2026-12-18

### Fixed

- **A server reply no longer stops at the first invalid UTF-8 byte.** When a model produced bytes that are not valid
  UTF-8, `lumen-server` held them and every byte after them, so nothing more of the reply was sent, streamed or not,
  while generation ran on to its end. Each invalid sequence now becomes U+FFFD (`�`) where it stands, as in
  `lumen run`, and the reply continues; a character split across tokens is still held until its last byte arrives.

## [0.52.0] — 2026-11-23

### Changed

- **On CUDA a repeated system block is prefilled once.** A model with recurrent (GDN) layers restarted cold for
  every chat request that was not an exact continuation of the one before, so a fixed system message and tool list
  were prefilled again each time. The CUDA backend now keeps the recurrent state at the end of the prompt's leading
  block (the system turn, tools included, up to the first user text) when a request restarts cold and the request
  before it opened with the same block, and a later request that opens with the same tokens continues from there, in
  any thread. Qwen3.8-27B NVFP4 on an RTX 5090, time to the first streamed piece (median of ten new threads): with
  one tool (prompts of about 390 tokens) 40.8 -> 19.7 ms, with twenty tools (about 1,750 tokens) 139.8 -> 21.6 ms,
  with twenty tools and a 1,100-token thread 236.7 -> 101.5 ms. A short request without such a block takes 20 ms as
  before (19.9 and 20.2 ms) and answers as before; decode is unchanged (81.7 tok/s). A request that keeps the block
  is prefilled in two calls and took 7 to 21 ms longer than before, each time the block is kept. A request sent
  again with the same seed gets the same reply whether its block was kept or restored. On the native NVFP4/FP8
  prefill route that reply can be worded differently from the one the request gets without the kept block, as a
  continued conversation's can: the logits after the two-call prefill were 2.3% to 3.7% (relative L2, three sessions)
  from the one-call prefill's, on the F32 prefill route at most 2.1e-6. The kept state takes device memory at load,
  counted in the load-time plan (about 160 MiB for Qwen3.8-27B). A request that opens with another block ends it, so
  a client that wants the reuse keeps its system text, tool list and reasoning setting the same across requests.
  `LUMEN_PREFILL_TIMING` lines now end with `checkpoint=none`, `captured:N` or `restored:N`.

## [0.51.0] — 2026-10-22

### Changed

- **Image generation is faster.** The CUDA memory pool handed the memory freed during a generation back to the
  driver at every synchronize, several times per denoising step, and mapped it again for the next allocations,
  including the gigabytes the VAE decode takes. The pool now keeps that memory from the first denoising step to the
  end of the decode and is trimmed afterwards, so an idle server holds no more device memory than before.
  Qwen-Image-2.1 on an RTX 5090, 1024x1024, 40 steps: 15.50 -> 15.28 s per image (median of three alternated
  rounds of ten prompts); images are byte-identical.
- **The image decoder runs in bf16 on CUDA, as the reference does when loaded in bf16, about twice as fast.** It
  ran in f32 with TF32 convolutions; its weights and activations are now bf16, every convolution runs on one bf16
  tensor-core kernel, and each operation rounds where the reference's bf16 operation does. Pictures change slightly:
  on twelve test images (1024×1024, 768×1344, 256×256) the decode is 60.4-65.0 dB (1024×1024), 61.2 dB and 56.9 dB
  from the reference's own bf16 decode of the same latents. On each image that is no further from it, and from the
  reference's f32 decode, than bf16 decoders that differ from the reference only in summation order, attention kernel
  or norm reduction are, give or take the spread between those decoders. Qwen-Image-2.1 on an RTX 5090,
  server: decode 0.32 -> 0.16 s at 1024×1024 and 14.9 -> 0.67 s at 2048×2048; 1024×1024, 40 steps: 15.11 -> 14.70 s
  per image (median of three alternated rounds of ten prompts), partly because the smaller decode leaves room for all
  of the text encoder's layers to stay on the GPU.

### Fixed

- **Image generation's startup memory check covers every size a request may ask for.** The minimum was the
  measured peak of a 2048×2048 generation, but a request may ask for 4096×4096, which peaks higher while denoising,
  so a device that passed the check could run out on such a request. It is now the measured peak of that size with
  the longest prompt a request may send, while the server denoises it: 23.6 GiB (24,144 MiB on an RTX 5090), up from
  21.0 GiB.
- **An image request for one denoising step is refused up front.** With one step the schedule's terminal stretch
  divides zero by zero, in the reference too, so the image was computed from NaN latents. `num_inference_steps` and
  `lumen image --steps` now take 2 to 200: the endpoint answers one step with a 400 naming the minimum, `lumen image`
  refuses it before loading anything, and the generation functions refuse it whoever calls them.
- **Image generation no longer reloads the whole text encoder after a slightly longer prompt.** The image server
  keeps the text encoder's first layers on the GPU between generations, but a prompt even one token longer than
  the one it had measured made it free them all, so the next generation uploaded the encoder again. A longer prompt
  now keeps them against the measured memory scaled by its text length and measures the memory again.
  Qwen-Image-2.1 on an RTX 5090, 1024x1024, ten prompts of 32-46 tokens in a row: after the first two generations
  no prompt encoding took longer than 0.33 s, where two re-uploads took 1.18-1.21 s; images are byte-identical.

## [0.50.0] — 2026-10-22

### Changed

- **CUDA decode is faster on dense models.** Each decode token now runs as one replayed CUDA graph, captured
  when the model loads, instead of hundreds of kernel launches from the host (597 on Qwen3.8 27B); the token's id,
  position, attention split and GDN ring values are written into the graph before each replay, and the output is
  byte-identical. Dense models with an F32 or BF16 KV cache take it; MoE models, an F16 KV cache and K-quant weights
  decode as before, and `LUMEN_CUDA_GRAPH=0` turns it off. A `[CUDA] decode graph:` line at load says whether the
  graph is live. Qwen3.8 27B NVFP4 on an RTX 5090 (WSL2, 450 W power limit), BF16 KV, server, 256-token decode after
  a 1,024-token prompt: 71.55 -> 77.08 tok/s (median of three alternated rounds of five requests each); after a
  30,000-token prompt: 64.96 -> 69.95 tok/s.
- **NVFP4 decode is about 2% faster on compute capability 12.0 GPUs (RTX 50-series).** The decode matvecs for
  NVFP4 weights (the projections, the fused FFN kernels and the output head) decode each 4-bit weight with the
  GPU's FP4 conversion instruction instead of bit arithmetic, where the device and NVRTC admit the `compute_120a`
  target the native prefill already uses; the output is byte-identical. Qwen3.8 27B NVFP4 on an RTX 5090 (WSL2,
  450 W power limit), 256-token decode after a 1,024-token prompt: 70.4 -> 72.4 tok/s (median of three alternated
  runs each); after a 30,000-token prompt: 63.9 -> 65.4 tok/s. Other devices build and run the kernels as before.

## [0.49.1] — 2026-10-20

### Fixed

- **On a 16 GB GPU the 27B Q4_0 was downloaded and converted, then failed to load.** The check that refuses a model
  whose weights alone exceed the GPU before downloading it allowed every download the largest conversion
  shrinkage of any model, 2.2 GiB, but the 27B Q4_0 grows when converted: on a Tesla T4 `lumen run qwen3.8-27b`
  downloaded 16 GB, converted it, and ran out of GPU memory after six minutes. A registry download of the size its
  conversion was measured on is now judged by that conversion, for a CUDA GPU and, outside macOS, for a CPU run;
  the T4 refuses the 27B Q4_0 before the first byte and no longer suggests it.

## [0.49.0] — 2026-10-20

### Added

- **`lumen pull --cpu`** checks a model against this machine's memory instead of the GPU's, for a CPU run;
  `lumen-server --backend cpu` pulls with it.

### Fixed

- **The RTX 5090 decode rates in docs/support.md did not say they were measured on Linux.** The page now
  names the platform and adds rates measured on Windows 11 under WSL, with their conditions.

- **The installer said it asks nothing, then asked for a sudo password, and on WSL waited for it forever.**
  For a user without passwordless sudo, `curl -fsSL https://servelumen.com/install.sh | bash` printed "you'll
  be asked for your password" and ran sudo: where a terminal was attached (Ubuntu under WSL) it waited for a
  password and installed nothing, and elsewhere it fell back to `~/.local/bin` after a false heads-up. sudo
  now runs only with `-n`, so the installer never waits: when no directory on `PATH` is writable, it uses
  sudo for `/usr/local/bin` only when sudo needs no password there, and otherwise installs in `~/.local/bin`
  with a `PATH` line; an explicit `--prefix` it cannot write, even with sudo without a password, is refused
  with what to do.

- **A run the arguments ruled out downloaded and converted the model first.** `lumen run` with no prompt,
  an empty `--prompt`, a malformed `--tokens`, `--metal` or `--accelerate` off macOS, `--cuda` on a build
  without CUDA, a KV precision the backend cannot store (`--simd --kv-precision bf16`, Metal with f32),
  sessions on CUDA or with `--accelerate`, or `--async` / `--no-gpu-resident` / `--streaming` on Metal
  (which decodes only from GPU-resident weights) or on CUDA (whose linear-attention layers need them)
  downloaded and converted the model, 11.5 GB for the 9B Q4_0, before failing; the last ones failed only
  after loading. They are now refused before the download, as `lumen-server` now refuses a backend it
  cannot build or a KV precision it cannot store before fetching the model.

- **A model the GPU cannot run was downloaded and converted before it was refused.** On a Tesla T4
  (compute capability 7.5) `lumen pull qwen3.8-27b:q4_k_m` offered the 16.2 GB download, and the
  conversion that follows, although the K-quants need 8.0; the refusal then named a missing kernel,
  not the cause. On an A100-80GB `lumen run qwen3.8-27b:bf16` downloaded 54.7 GB and converted it
  before failing with an out-of-memory error, because below 9.0 the BF16 weights are held as F32 and
  take at least 91 GiB. `lumen run`, `lumen pull` and `lumen-server` (which pulls through it) now refuse
  both before the first byte, or before converting files already downloaded, saying why and listing the
  quantizations not ruled out on that GPU (with its `--cuda-device`), from which the K-quants are now
  dropped on a GPU below 8.0. `lumen-server --backend cpu` has its download checked against this
  machine's memory (`lumen pull --cpu`), not a GPU it will not use. The image commands are also refused on a GPU
  below 8.0 before downloading, and their memory refusal no longer cites a 2048x2048 generation for a
  1024x1024 or 512x512 request.

## [0.48.5] — 2026-10-19

### Fixed

- **A CUDA load that did not fit in GPU memory started anyway.** The KV cache was allocated with no fit check and
  the prompt workspace (about 2 GB on Qwen3.8-27B) was allocated on every request, after every check. Where the
  driver backs GPU memory with system memory once the card is full (Windows under WSL), those allocations
  succeeded past the card: Qwen3.8-27B Q8_0 at a 32768-token context on a 32 GB RTX 5090 decoded at 1.3 tok/s
  and gave no answer to a 16k-token prompt, and at F32 contexts from 22k to 26k tokens a 15.7k-token prompt
  took 111 s or more, or timed out, where it takes 9 s when the memory fits. A CUDA load now reserves
  everything a request uses besides the weights (KV cache, prompt workspace, linear-attention state) and checks
  the total, with a 256 MiB headroom for the driver and libraries, against free memory before allocating it; a
  load that does not fit is refused with each part's size, the largest context that fits and whether
  `--kv-precision bf16` fits. The prompt workspace keeps only the buffers the model's weights use and lets
  values that are never live at the same time share bytes: at a 32768-token context it takes 0.67 GB instead
  of 2.05 GB on Qwen3.8-27B Q8_0, 0.45 GB instead of 1.38 GB on Qwen3.5-9B Q8_0 and 0.65 GB instead of 1.36 GB
  on Qwen3.5-MoE-35B-A3B, its expert scratch included. Qwen3.8-27B Q8_0 on the 32 GB RTX 5090 serves a 16k-token
  F32 context and a 32k-token BF16 one, answering a 15.7k-token prompt in 8.8 s. The decode-layout weight clones
  take what is left beyond that headroom, where they took everything but 2 GB before. On the Qwen3.5, 3.6 and 3.8
  models a request no longer allocates GPU memory: on an RTX 5090, an H100 and a T4 the card's memory in use stays
  within 4 MiB of its after-load level through 30k-token, short and one-token requests, where it grew by 1.3 to
  2.9 GiB before.

- **CUDA prefill on Qwen3.5-MoE-35B-A3B copied each layer's weights on every prompt chunk.** For every MoE
  layer and every 2048-token chunk of the prompt, the prefill allocated a new device buffer and copied the
  layer's whole weight blob into it. It now reads the resident weights in place. Output is unchanged; the
  peak memory of a 30k-token prompt falls by 0.5 GB on Q4_0 (RTX 5090), 0.9 GB on Q8_0 and 1.7 GB on BF16
  (H100), and that prompt's prefill is 2-4% faster.

- **The published Qwen3.5-9B Q4_0 A100 decode record described a route that no longer ships.**
  The 146.6 tok/s (0.979×) row in `docs/support.md` and `bench/RESULTS.md` was measured before the
  0.5.0 quality fix (#29) moved most of the 9B's Q4_0 decode projections to F32 activations; it is
  withdrawn, and `bench/RESULTS.md` gives the shipped route's measured rate. The support page also
  dates its decode-attention scope note to 0.31.0, the release that changed it.

- **Greedy output on Qwen3.5-MoE-35B-A3B BF16 could be corrupted by a token veto.** At temperature 0
  a default-on veto (BF16 MoE only, every backend) rejected the model's top token whenever that token
  had already appeared five or more times in the last 28 tokens, prompt included, and took a lower
  one instead. Structured output repeats tokens that often: a one-tool call asking for the weather in
  Paris was sent with the city `"Paris, France, Paris, France"`, because the newline that ends the
  argument was vetoed. The veto is removed: greedy decoding takes the top-scoring token (after any
  penalties) on every model. `LUMEN_ANTI_RESTATE`, `LUMEN_ANTI_RESTATE_SUBWORD`,
  `LUMEN_ANTI_RESTATE_NGRAM` and `LUMEN_ANTI_RESTATE_LOOP` are no longer read; setting one refuses
  startup.

## [0.48.4] — 2026-10-17

### Fixed

- **An image or other non-text content part was dropped without a trace.** The server reads text
  only, and a request's image, PDF document, search result, audio or file vanished from the prompt:
  the model was not told it had been sent one, and `/v1/messages/count_tokens` counted it as
  nothing. Such a part now reaches the prompt as a note naming it (`[image omitted: this model
  reads text only]`), on `/v1/messages` (in `system`, a message or a `tool_result`) and on
  `/v1/chat/completions`. An OpenAI assistant `refusal` part, which was dropped too, is now read
  as its text.
- **A run of about a million letters, spaces or symbols was dropped with the text after it.** The
  pre-tokenizer's pattern engine ran out of room on a run that long and the rest of that text never
  reached the model: `hi`, a million `a`, then `and` became one token, with no error. The
  pre-tokenizer now uses a linear-time engine with no such limit and splits every other input
  exactly as before.
- **Qwen3.5-MoE-35B-A3B on Metal combined the wrong expert outputs for prompts over 8,192
  tokens.** The step that combines each token's routed expert outputs indexed a buffer longer than
  2^32 elements with 32-bit arithmetic, so past 8,192 tokens in one prefill many tokens read
  another expert's slot or leftover data, and the same prompt could give different answers. The
  index is now 64-bit: a 12,000-token prompt gives identical greedy output on every run, prefilled
  at once or in parts.
- **A Metal prefill ran a whole prompt as one batch.** Its batch-sized scratch grew with the prompt
  (about 96 GiB for a Qwen3.8-27B prompt near its 262,144-token context), and from 246,724 tokens
  in one prompt the 27B's FFN matrix products indexed past 2^32 elements and wrote to the wrong
  rows. Metal now prefills in slices of 2,048 tokens, as CUDA does, so the scratch and these
  indexes are bounded by the slice. A 12,000-token prompt gave identical greedy output to an
  unsliced prefill on the 9B, 27B and 35B-A3B, and its prefill took about 8% less time on the 9B
  and 27B.
- **With `LUMEN_METAL_BF16_GATE_UP_NR=4`, a Metal prefill of a BF16 model could read and write
  32 rows past its batch.** The fused gate/up/SwiGLU kernel works in 64-row tiles, but its variant
  without boundary checks was chosen for any batch that was a multiple of 32, so a batch such as
  544 tokens ran its last tile 32 rows past the batch, past the end of its buffers when they were
  sized for exactly that batch. That variant is now chosen only for batches that fill whole tiles
  of the selected size; the default (NR=2) was not affected.

## [0.48.3] — 2026-10-16

### Fixed

- **Tokenizing a long run of letters, spaces or symbols took time quadratic in its length.** The
  pre-tokenizer keeps an unbroken run of letters (Chinese and Japanese text without punctuation
  among them), of whitespace or of symbols as one piece, and the BPE merge rescanned every pair
  of the piece after each merge. The merge now keeps its candidate pairs in a heap and takes the
  same pair each time: the lowest rank, and the leftmost among equals. Splitting off the special
  tokens was quadratic in their number as well; each occurrence of a special token is now
  searched for once. The tokens are unchanged. Counting tokens on a Qwen3.5-9B server: 16,000
  unbroken Chinese characters took 33 s and now 0.06 s; 16,000 chat turns 48 s and now 0.16 s;
  a 1.6 MB request with 60,000-character runs, which held a Qwen3.8-27B server for more than 13
  minutes, now counts in 0.23 s.

## [0.48.2] — 2026-10-16

### Fixed

- **A request that continued the conversation the server held fed its new tokens one at a
  time.** When a request began with the previous request's prompt and reply, as Claude Code's
  every turn does, the server kept that state but fed the rest through the decode loop on
  every model Lumen serves, so a turn adding a few thousand tokens took about a minute. It now
  prefills the rest in one batch from that state. On an RTX 5090 with Qwen3.8-27B NVFP4
  (140,000-token context, BF16 KV), adding 3,988 tokens to a 35,470-token conversation took
  0.73 s instead of 63.9 s, 46,149 tokens 10.6 s instead of 784 s, and 4,034 tokens to a
  103,183-token conversation 1.4 s instead of 77 s. Three Metal defects the batched route then
  met are fixed with it: a prefill that followed generated tokens started from the recurrent
  state as it was before them (the decode keeps its own half-precision copy) and the next
  token continued from that copy; the prefill's attention scores were sized for the new tokens
  only, so a long continuation wrote past them; and a prefill starting at a position that is
  not a multiple of 32 zeroed part of its queries' scores for the newest keys.
- **On Metal, a prefill holding more than 2^32 attention scores returned garbage.** The batched
  prefill held every query's attention scores at once and indexed them in 32 bits, so past 2^32
  of them (more than 16,384 tokens in one call on Qwen3.5-9B, fewer on wider models or after a
  long prefix) the indices wrapped and queries wrote and read each other's scores. Its
  attention now runs in slices of query rows that share one score buffer of at most 2^28 scores
  (512 MiB) up to these models' full context, so the indices stay in range at any prompt
  length, and the result is the unsliced one bit for bit. The buffer no longer grows with the
  square of the prompt: 16,384 tokens on the 9B used 8.6 GB for it.
- **On Metal, the prefill's rotary embedding wrote past the batch.** Its kernels had no bound on
  the token, and their thread count is rounded up to whole groups of 256, so when the batch held
  more than 256 rotated pairs and not a multiple of 256 (K at an odd batch of 3 or more on
  Qwen3.5-9B and Qwen3.8-27B, at a batch of 5 or more that is not a multiple of 4 on
  Qwen3.5-35B-A3B) they rotated up to three rows past the last token. Those rows could fall past
  the end of the K buffer, which is sized for the largest batch so far, and near the context
  limit their positions lay past the end of the rotation table. They now stop at the batch. Its
  own rows are unchanged bit for bit.
- **The one-line installer could install into Windows folders under WSL2.** When none of
  `~/.local/bin`, `/opt/homebrew/bin` and `/usr/local/bin` was on PATH and writable, it took any
  other writable PATH entry, and WSL2 appends the Windows PATH, whose folders appear writable. Its
  automatic choice is now one of those three, or else `/usr/local/bin` with sudo or
  `~/.local/bin`, and a PATH entry written with a trailing slash counts. A `lumen`,
  `lumen-server` or `lbi-convert` an earlier installer put in a Windows folder stays there:
  delete it, and a `lib/lumen` folder in that folder's parent if the installer made one.

## [0.48.1] — 2026-10-14

### Fixed

- **CUDA is auto-selected under WSL2.** WSL2 exposes an NVIDIA GPU through `/dev/dxg` and the
  Windows driver's `libcuda`, with no `/dev/nvidiaN` node, so `lumen run` and `lumen-server`
  ran the model on the CPU unless given `--cuda` (`--backend cuda` for `lumen-server`), and
  `lumen pull` also checked the download against host memory, as for a CPU run. `/dev/dxg`
  together with `/usr/lib/wsl/lib/libcuda.so.1` now counts as an NVIDIA GPU.

## [0.48.0] — 2026-10-14

### Changed

- **Library API.** `Session::save_to_disk` takes the weights, and `ComputeBackend` has a
  `decode_token_greedy_logits` method (a save on the GPU-argmax greedy route uses it; the
  default refuses as unsupported).

### Fixed

- **CUDA quantizes activations to Q8_1 correctly whichever ptxas compiles the kernels.** The
  kernels that quantize an activation to Q8_1 for the int8 matvecs (Q8_0, Q4_0, the K-quants,
  INT4, the MoE experts) and in the GDN layers wrote each block's f16 scale and sum one byte at
  a time, and ptxas from CUDA 12.2 through 13.0 turned those byte stores into a float-to-integer
  conversion that replaced the low byte of every scale and sum. That ptxas is the driver's when
  it compiles Lumen's PTX (seen with driver 580.95) and NVRTC's when NVRTC 12.9 compiles for the
  GPU because the driver is older. Measured on Qwen3.5-9B Q8_0 on an L4 with driver 580.95, the
  CPU fed CUDA's tokens agreed with CUDA's top token at 121 of 128 positions (logits cosine at
  least 0.925); with the fix, at 127 of 128 (at least 0.9998), as with driver 610.

- **A saved session resumes from its last generated token.** A session saved after generation
  (`--session-save`, `Session::save_to_disk`) dropped its last generated token, so a loaded
  session asked for its next token fed the token before it a second time; on Metal the file
  also held the GDN state from before the first generated token. A save now feeds the last
  token, keeps the next token's logits and, on Metal, the GDN state decode actually updates; a
  session loaded on the backend that saved it, with the same sampling settings, then continues
  token for token like one that never stopped (temperature 0, on the CPU backends and Metal),
  and a sampled one restarts its random numbers from its seed. A save is refused when the last
  generated token no longer fits in the context, or when every token the session holds has
  already been fed and no logits were kept for the next one (as after `truncate_to`); a file an
  earlier version saved after generation is refused on load.

## [0.47.0] — 2026-10-12

### Added

- **The CPU backends run the registry models.** On a machine without a GPU (or with
  `--simd`), `lumen run` now runs Qwen3.5-9B, Qwen3.8-27B and Qwen3.5-MoE — GatedDeltaNet,
  gated full attention, dense and MoE FFNs — from every stored format except NVFP4, FP8 and
  INT4; it used to panic on the first layer. `lumen-server --backend cpu` (and a server with
  no GPU) runs them on the threaded SIMD backend instead of the single-threaded scalar one.
  A CPU run is refused, with both numbers, when the memory it needs is more than the machine
  has available (on Linux, within its cgroup limits), before the weights load; a download whose
  weights alone would not fit is refused before it starts. Without `--max-tokens` or
  `--context-len`, a CPU answer stops at 8192 tokens, as on CUDA. A CPU session saves and
  restores its recurrent state in Metal's layout. A resumed session keeps the cache size it was
  saved with, so a follow-up prompt of another length loads instead of failing with a shape
  mismatch. A server request whose forward pass fails now leaves the next request a fresh
  session.
  `qwen3.5-9b` Q8_0 decodes 8.5 tok/s on an M3 Ultra (28 threads) and 0.98 tok/s on a 32-vCPU
  x86-64 Linux machine.

### Changed

- **`lumen run` prints its answer as it is generated.** Each piece of text is written and
  flushed the moment the model produces it, instead of all at once at the end; the printed
  answer is the same. Reasoning (with thinking on) and tool calls still go to stderr, now as
  they arrive. `--stop` now cuts the answer at the first stop sequence to complete, as the
  server does; it used to cut at the earliest-starting one, which differs only when one stop
  sequence ends inside another. A failure writing the answer, such as a full disk, now ends
  the run with an error and exit status 1 instead of a panic, and a reader that closes early,
  as with `| head -1`, ends it quietly with exit status 0.
- **On NVIDIA the installer needs only the driver.** When the machine has no CUDA libraries,
  the installer fetches NVIDIA's NVRTC and cuBLAS 12.9 wheels from PyPI (670 MB, pinned and
  checked) into `lib/lumen` beside the binaries; it used to warn that inference would fail
  without a CUDA toolkit. It refuses a driver older than 535 (RTX 50 cards need 570 or
  newer). A machine whose loader already finds NVRTC and cuBLAS downloads nothing.
- **NVIDIA support is stated from compute capability 7.5 (Turing).** The docs and the
  installer used to say 8.0. The 9B at Q8_0 and Q4_0 is verified on a Tesla T4; Q4_K_M,
  Q5_K_M and compressed-tensors INT4 still need 8.0 and are refused at load on a 7.5 GPU,
  and image generation still needs 8.0.

## [0.46.0] — 2026-10-09

### Changed

- **The Linux binaries also load NVRTC and cuBLAS from `lib/lumen` beside them.** `lumen`
  and `lumen-server` look for the CUDA libraries they load in `../lib/lumen` next to
  themselves, before the system's library paths; `LD_LIBRARY_PATH` still comes first.
- **The installer's `--model` uses the model's default quant.** `--model qwen3.8-27b` and
  `--model qwen3.5-moe` now download Q4_0, their default, as `lumen pull` does; they used to
  download Q8_0. `--quant` or `name:quant` still names one. The installer's closing hint reads
  `lumen run qwen3.5-9b`.

## [0.45.0] — 2026-10-09

### Changed

- **`lumen-server` downloads a model it does not have.** `lumen-server <model>` with a
  registry model not downloaded yet fetches and converts it at start with the `lumen` installed
  beside it (`lumen pull <model> --yes`, with every check that makes), then loads it; it used to
  refuse and say to run `lumen pull` first. The port opens once the model is loaded. Stopping
  the server stops the download on Linux, and with Ctrl-C or the service manager on macOS;
  the next start continues it. An `.lbc` path is never fetched. `lumen pull --cuda-device <n>`
  sets the GPU a text model's download is checked against, which a server on
  `--backend-device <n>` passes on. The server looks for models in the cache `lumen` uses in
  every case: with `HOME` unset it now finds the home folder as `lumen` does, and on macOS
  it no longer uses `~/.cache/lumen` while `~/Library/Caches/lumen` does not exist.
- **The installer asks nothing and downloads no model by default.** Models download on
  first use; `--model <name>` still downloads one during the install, and now accepts
  `qwen-image` (NVIDIA only). The interactive model menu is gone.
- **A bare model name means that model's default quant.** `lumen run qwen3.8-27b "…"`,
  `lumen pull qwen3.8-27b` and `lumen-server qwen3.8-27b` use the model's default from the
  registry: Q8_0 for `qwen3.5-9b` (unchanged), Q4_0 for `qwen3.8-27b` and `qwen3.5-moe`
  (was Q8_0 for `lumen-server`). `lumen run` downloads it on first use, like any
  `model:quant`. With `lumen-server` on an RTX 5090 at the default 8192-token context and
  a 7019-token prompt they peaked at 17.3, 21.5 and 23.5 GiB of device memory.
  `lumen models` marks each default. A bare `lumen-server qwen3.8-27b` or
  `lumen-server qwen3.5-moe` deployment that has only the Q8_0 artifact cached now fetches
  the default, Q4_0, at start; naming `:q8_0` keeps it on Q8_0. `lumen run`
  no longer picks a sole cached quant for a bare name; when another quant is downloaded it
  says so before downloading the default.
- **A download whose weights the GPU surely cannot hold is refused.** On a CUDA
  build, `lumen pull` and `lumen run` refuse a text model whose weights alone are bigger than
  the memory of the GPU their `--cuda-device` names (device 0 by default), judged from its
  download size, before the first byte. The refusal names the model's quantizations this
  does not rule out. `lumen run` skips the check when it runs on another backend (`--simd`,
  `--metal`, or `--async` without `--cuda`), and so does a machine without a CUDA device.
  `lumen pull qwen-image` refuses a machine whose first visible CUDA device lacks the
  21.0 GiB the model needs before it downloads, as `lumen image` does.

### Fixed

- **A conversion stopped by a signal no longer leaves its temp file for good.** A
  conversion to `.lbc` writes into `<name>.lbc.tmp.<pid>` beside it, which it could not
  remove when killed, as a stopped `lumen-server` start or `lumen pull` is; a model's
  temp file is as large as the model. The next conversion to the same file now removes
  the temp files of conversions that are no longer running.

## [0.44.0] — 2026-10-07

### Added

- **The image model in the registry.** `lumen pull qwen-image` downloads the
  Qwen-Image-2.1 checkpoint from Hugging Face, pinned to one commit with every file it
  downloads or reuses checked against its size and SHA-256, converts it to `.lbi` and
  removes the checkpoint's other files from the cache, keeping its tokenizer files;
  `lumen-server qwen-image` then serves it with no environment variables. The model's
  directory in the cache must be the user's alone, with real directories rather than
  symbolic links; `LUMEN_CACHE_DIR` puts the cache elsewhere. A download the disk has no
  room for is refused before its first byte. `LUMEN_IMAGE_LBI` and
  `LUMEN_IMAGE_CKPT` remain for a checkpoint converted by hand.
- **`lumen image "<prompt>"`.** One picture from the cached image model without a server,
  written as a PNG (`-o`, `--size`, `--steps`, `--seed`; the same request gives the same
  bytes as the server). Its first run downloads and converts the model, without asking,
  when the first visible CUDA device has at least 21.0 GiB of memory, the peak of a
  2048×2048 generation; otherwise it is refused before the download. CUDA builds only.

### Changed

- **A download prompt with no answer declines.** When standard input is closed, `lumen
  pull` no longer takes the end of input as yes; it stops and asks for `--yes`. This
  applies to text models as well.
- **`lumen-server` finds models under `XDG_CACHE_HOME`.** On Linux, with
  `LUMEN_CACHE_DIR` unset and `XDG_CACHE_HOME` set to an absolute path, the server looks
  in `$XDG_CACHE_HOME/lumen`, where `lumen pull` stores them, instead of `~/.cache/lumen`.
- **`lbi-convert` cleans up after a failed or interrupted conversion.** It removes a
  file that does not read back whole and the staging files an interrupted conversion
  left, and never writes through a symbolic link at a staging file's name.

## [0.43.0] — 2026-10-03

### Added

- **Image-only serving mode.** Start `lumen-server` with `LUMEN_IMAGE_LBI` and
  `LUMEN_IMAGE_CKPT` and no `--model` to serve `/v1/images/generations` and `/v1/models`
  for the image model without loading a text model. The transformer and VAE stay resident
  on the device between generations.

### Changed

- **One model per process.** A `lumen-server` process serves either a text model
  (`--model`) or the image endpoint, not both, and the text engine builds once for its
  lifetime. Text and image output are unchanged from the previous release.

### Removed

- **The combined text-and-image process.** A text model and the image endpoint exceed a
  single GPU, so they now run as separate servers; passing `--model` together with the
  image environment variables is refused with guidance to start two. The in-process
  hand-off that swapped the text model out for each image generation is gone.

## [0.42.0] — 2026-10-02

### Changed

- **Streaming tool calls deliver their arguments incrementally.** On both the Anthropic
  (`/v1/messages`) and OpenAI (`/v1/chat/completions`) streaming endpoints, a tool call's
  arguments now stream to the client as they are generated — Anthropic `input_json_delta`,
  OpenAI `function.arguments` deltas — instead of a single frame when the call closes, and
  assistant text keeps its position relative to tool calls. Periodic keepalive pings keep the
  connection active during a long prefill or a buffered argument, and a tool call cut off
  mid-body is surfaced with a truncation reason rather than silently dropped. The streamed
  argument bytes are identical to the non-streaming path.
- **Requests that set `temperature` 0 decode pure greedy.** The server no longer applies an
  internal repetition penalty on a `temperature` 0 request, so temperature-0 output is exactly
  greedy. An omitted `temperature` is unchanged. Because greedy decoding has no repetition
  damping, a very long temperature-0 generation can repeat; set `LUMEN_REPETITION_PENALTY` or
  use a `temperature` greater than 0 to restore it.

## [0.41.0] — 2026-10-01

### Changed

- **CUDA NVFP4 models load weights through the memory-mapped provider.** Weight planes upload
  to the device straight from the mapped file instead of being read into a host buffer first,
  the path the Metal backend already uses. Image generation on the shared image-and-text GPU
  path — where the text backend is rebuilt around each image — is faster, with lower resident
  host memory and faster cold start. The device bytes are unchanged, so model output is
  identical, and `--sync` still selects the read-into-host provider. An F32 tensor stored at a
  file offset that is not four-byte aligned is now rejected with a clear error instead of being
  read through a misaligned pointer; artifacts produced by the converter are always aligned and
  unaffected.

## [0.40.0] — 2026-10-01

### Changed

- `lumen-server` reports the served model on `/v1/models` (and in response `model` fields) by name. A server
  started with a model file path now reports the file's name without its directory, rather than the full path,
  which previously exposed the directory it was launched from.

### Fixed

- **The CUDA backend held tens of GiB of host memory it never used.** The live KV cache lives in device memory and
  the quantized weight planes are uploaded directly to the GPU, but the serving path still allocated the F32
  dequantized embedding and output-projection copies and a per-layer host key/value mirror that the CUDA backend
  never reads. Both were re-created on every session reset — such as the eviction and restore around image
  generation — and retained by the allocator, so resident host memory grew by tens of GiB and stayed there for the
  whole awake period. CUDA now skips both; model output and decode, prefill, and image timings are unchanged. CPU,
  SIMD, and Metal keep the host-side buffers they read.

## [0.39.0] — 2026-09-30

### Security

- **Web pages could make `lumen-server` generate.** Any site open in a browser on the machine could send the server
  a request it would run, including by DNS rebinding. The server now refuses a request that carries an `Origin`
  header unless that origin is allowed with the new `--allow-origin` flag (repeatable).
  Clients that are not web pages, such as curl, the SDKs and editor extensions, send no `Origin` and are unaffected.
  A web app (behind a proxy that adds CORS headers, or served from the same site as the API), a browser extension, or
  an app built on a web view, such as a Tauri app, now needs its origin allowed; the refusal names it.

## [0.38.0] — 2026-09-30

### Changed

- **An interrupted model download continues where it stopped.** `lumen pull`, and so `lumen run`
  and the one-line installer, retry a dropped or stalled connection from the byte already
  reached, and a download that stops, whether by Ctrl-C or after its retries run out, keeps its
  bytes: running the same command again picks up from there. Two downloads of the same file at
  once by the same user on the same machine no longer both fetch it: the second waits for the
  first.

## [0.37.1] — 2026-09-30

### Fixed

- **`lumen pull` ignored proxy settings.** On a network that reaches the internet only through
  a proxy, model downloads, and so the one-line installer, failed. Downloads now use the HTTP or
  SOCKS proxy that `https_proxy` or `all_proxy` names, read as curl reads them, and go direct
  when `no_proxy` lists Hugging Face's host.

- **The Linux download's README named the wrong driver and image.** It gave driver 525 for
  CUDA 12, which Lumen cannot load, and a Docker image name the registry rejects. It now names
  driver 535 or newer with CUDA 12, 580 or newer with CUDA 13, the GPU's minimum compute
  capability, and the image as published.

## [0.37.0] — 2026-09-29

### Added

- **`POST /v1/images/generations` returns the PNG itself to a request that sends
  `Accept: image/png`**, so `curl -o image.png` saves the image without JSON tools. JSON stays
  the default.

### Changed

- **The one-line installer's closing lines no longer repeat or contradict each other.** It no
  longer echoes `lumen pull`'s own summary, says "ready" rather than "ready (cached)" after a
  fresh download and names the folder that holds the model, and suggests the same first prompt as
  the site, as do the README, the docs and the command help.

- **`lumen` and `lumen-server` print far fewer CUDA start-up lines by default.** The memory
  receipts, kernel routes and autotune results that preceded every answer now print only with
  `LUMEN_CUDA_VERBOSE=1`; warnings and errors still print, as does a K-quant model's
  quantized-planes summary. One line says when kernels are compiled rather than loaded from the
  cache, or NVFP4/FP8 prefill plans are measured, and a kernel cache that cannot be written is
  reported.

### Fixed

- **Converting a model with multi-token-prediction layers printed a false warning.** Such a GGUF
  counts those layers in `block_count` and records how many in `nextn_predict_layers`, so
  `lumen pull qwen3.8-27b:q4_0` warned that the metadata disagreed with the model. The converter
  now accounts for them and warns only about a real mismatch.

- **CUDA kernels failed to load when the CUDA toolkit was newer than the driver.** A driver
  refuses PTX from a newer toolkit, so installing the latest CUDA 12 or 13 toolkit on an older
  driver of the same major version stopped `lumen` and `lumen-server` at start-up. Kernels are
  now compiled for the GPU's own architecture in that case, which the driver loads.

## [0.36.1] — 2026-09-29

### Fixed

- **A missing CUDA library crashed `lumen` and `lumen-server`.** Without the NVIDIA driver,
  cuBLAS or NVRTC on the loader path they panicked on the first CUDA call. They now stop with
  an error that names the missing libraries and what to install.
- **`lumen-server` did not find a model pulled under a registry alias.** `lumen pull
  qwen3.5-moe:q4_0` caches it under its registry key, but the server looked for the alias's
  own name. The server now resolves names through the model registry, as `lumen` does.
- **The one-line installer suggested a CPU build on Linux without an NVIDIA GPU.** It now
  states the requirement instead: an NVIDIA GPU with compute capability 8.0 or newer.
- **`lumen run` and `lumen-server` ran on the CPU in a container given one GPU of a multi-GPU
  host.** CUDA was auto-selected only when `/dev/nvidia0` existed, and such a container sees
  only its own GPU's node (`/dev/nvidia1`, ...). Any `/dev/nvidiaN` now selects CUDA.
- **The one-line installer hid `~/.bashrc` from bash login shells.** When it had to add
  `~/.local/bin` to PATH it could create `~/.bash_profile`, which bash then reads instead of
  `~/.profile`. It now writes to the login file bash already reads.
- **The one-line installer reported installed CUDA libraries as missing.** When cuBLAS and
  NVRTC were found only through the system loader cache (CUDA 13 in `/opt/cuda`, for
  example), its check died of SIGPIPE under `pipefail` and it warned that inference would
  fail. It now finds them there, and when they are really missing it names what the binary
  needs: cuBLAS and NVRTC from CUDA 12, or a full CUDA 13 toolkit. It also no longer says it
  is using a default model when `--model` was given.

## [0.36.0] — 2026-09-28

### Added

- **`tool_choice` on `/v1/chat/completions` and `/v1/messages`.** `none` leaves the tools
  out of the prompt and returns any tool-call markup as text; `required` (Anthropic `any`)
  and a named tool force a call by ending the prompt with the model's tool-call opener, and
  a named choice returns only calls to that tool. `parallel_tool_calls: false` (Anthropic
  `disable_parallel_tool_use: true`) keeps a reply's first tool call only. A forced call is
  refused while thinking is on, with no tools, for a tool not offered or with an invalid
  name, and for a model without an embedded chat template.
- **A request's reasoning effort.** `output_config.effort` on `/v1/messages` and
  `reasoning_effort` on `/v1/chat/completions` reach the chat template: `low` and `medium`
  pass through (Qwen3.8 instructs brief reasoning at `low`), and `high`, `xhigh` and `max`
  keep its default.
  On `/v1/chat/completions` an effort also asks for reasoning, `none` turns it off, and
  `minimal` runs as `low`, unless `enable_thinking` is given, which wins.
- **`/v1/messages/count_tokens`.** It returns the prompt tokens `/v1/messages` would run for
  the same request, the number that endpoint reports as `usage.input_tokens`.
- **A system message partway through a conversation.** It stays where it was sent, on both
  chat APIs: as the chat template renders it, or, for a template that only accepts one at
  the start (Qwen3.5, Qwen3.8), as a system turn in that template's framing.

### Changed

- **`max_tokens` includes reasoning.** `max_tokens` and `max_completion_tokens` limit every
  generated token, reasoning included, as both APIs define them; the reasoning budget caps
  the trace within that limit. Without a limit, `/v1/chat/completions` is bounded only by
  the context window rather than stopping at 256 tokens.
- **One rule for request fields on every endpoint.** A field the server does not use is
  ignored on `/v1/chat/completions` and `/v1/completions` too, instead of refused; a field
  asking for output the server cannot produce (several choices, log probabilities,
  structured output, audio, and the like) is refused with a 400 naming it on all three
  endpoints. `/v1/chat/completions` accepts `max_completion_tokens`, and
  `/v1/completions` honours `stream_options.include_usage`.
- **Library API.** `chat_template::render_chat_prompt` takes a reasoning effort,
  `JobRequest` carries a `response_prefix`, the chat collectors and streams take a
  `ReplyTools` (the tool calls a reply may carry) in place of the tool schemas, and
  `SseSafeEmitter::with_schemas` is `with_tools`.

### Fixed

- **`lumen run` ran out of memory on a 32 GB CUDA GPU.** With neither `--max-tokens` nor
  `--context-len` the answer was unlimited, so the KV cache was sized to the model's whole
  window, 32 GB for Qwen3.8-27B. On CUDA such an answer now stops at 8192 tokens and the
  cache is sized to match. Metal and CPU are unchanged.
- The one-line installer also installs `lbi-convert`, the Qwen-Image-2.1 checkpoint
  converter the Linux/CUDA release ships, so image generation needs no extra download.
- **`thinking.type: "adaptive"` was read as thinking off.** It now turns thinking on; an
  unknown type is refused instead of read as off.
- **An earlier turn's reasoning was dropped from the prompt.** Reasoning sent back
  (`reasoning_content`, or a `thinking` block) now reaches the model's chat template, which
  decides which turns keep it (Qwen3.8 every earlier turn, Qwen3.5 those after the last
  user message).
- **A reasoning close that no longer fit the context ended the reply with an error.** It
  now ends with `length`, like any reply that reaches the context window.

## [0.35.0] — 2026-09-28

### Added

- **A BF16 KV cache on CUDA.** `--kv-precision bf16` (or `LUMEN_KV_PRECISION=bf16`) stores
  keys and values as bfloat16: half the F32 cache's memory at F32's range. The native
  NVFP4/FP8 prefill writes the cache directly and attends to it in place, with no staging
  copy and no widening buffers, and its output is bit for bit the F32 cache's. On a 32 GB
  RTX 5090, Qwen3.8-27B NVFP4 keeps the native prefill with a 140,000-position BF16 cache
  (31.2 GB in use) and served a 95,000-token request with it; an F32 cache of 65,536
  positions already takes 30.9 GB. The CPU backends and Metal refuse `bf16`.

### Fixed

- **Tool-call ids repeated across responses.** `/v1/messages` tool-use ids and
  `/v1/chat/completions` tool-call ids were numbered within each response, so every turn
  reused the ids of the turns before it, and a client that keeps its history treated the
  later calls as ones it had already seen (an agent client looped). Each id is now a
  64-bit namespace drawn at random once per server process followed by a per-call count.

## [0.34.0] — 2026-09-27

### Added

- **NVFP4 and FP8 checkpoints on CUDA.** `lumen convert --from-hf` imports an NVIDIA
  ModelOpt mixed-precision checkpoint whose quantized layers are each NVFP4 (4-bit E2M1
  weights, an E4M3 scale per 16 weights and one F32 scale per tensor) or FP8 E4M3 (one
  F32 scale per tensor), as the checkpoint declares per layer, and stores each tensor's
  planes without re-quantizing them, with the GDN projections' rows or column blocks
  reordered to the GGUF head order. The attention and MLP projections and the GDN
  `in_proj_qkv` / `in_proj_z` may be either scheme or BF16, the GDN output projection FP8
  or BF16, and the output head NVFP4 or BF16; the embedding must be BF16 and the GDN
  `in_proj_a` / `in_proj_b` unquantized. A NaN E4M3 block scale or FP8 weight, a
  `pre_quant_scale`, and a declared module outside the text model (a
  multi-token-prediction layer, say) are refused by name. Each module's activation scale
  (`input_scale`) is kept after its planes when the checkpoint carries one, and one that
  is malformed or belongs to no converted NVFP4 or FP8 module is refused by name; an
  artifact converted without them loads and serves as before. The CUDA backend serves them
  with dedicated decode and prefill kernels; the other backends refuse such an artifact
  at load and name the scheme. With `LUMEN_CUDA_NVFP4=0`, `lumen` and `lumen-server` refuse
  them on CUDA as well.
- **Native NVFP4/FP8 prefill on CUDA.** An NVFP4/FP8 artifact of the supported 27B
  hybrid structure, converted with its activation scales, is prefilled with FP4 and FP8
  activations on cuBLASLt's tensor-core GEMMs (block-scaled FP4, per-tensor-scaled FP8) and dedicated kernels, on a GPU
  of compute capability 12.0 with NVRTC and cuBLASLt 12.8 or newer and an F32 KV store,
  when its kernels pass a self-check at load and every GEMM has a verified plan (measured
  and verified once, then cached per library, device model and driver). The GDN and
  attention kernels' reference outputs were recorded with NVRTC 13.3 and driver 610;
  another toolchain whose build changes their outputs fails the check.
  Decode is unchanged and continues from the state the prefill leaves. The native prefill
  rounds differently from the F32 one, and its output is reproducible while the measured
  plan table stays the same and a request does not continue the one the server ran before
  it, prompt and reply (see `docs/troubleshooting.md`). The route is chosen
  once at load and the load log names it (`[CUDA] prefill route: ...`), with the libraries
  and their versions, or, when the F32 prefill is used instead, the first condition that
  was not met. Artifacts converted before activation scales were kept are prefilled by the
  F32 route; re-convert them to use the native one. `LUMEN_CUDA_NATIVE_PREFILL=0` selects
  the F32 prefill, as does `LUMEN_CUDA_PREFILL_F32`.
- **Token-id prompts on `/v1/completions`.** `prompt` may be an array of token ids, which
  reach the model unchanged, as in the OpenAI completions API. An id outside the model's
  vocabulary is refused with a 400, as is an array mixing strings with ids or holding any
  other value; such elements were previously dropped without notice.

### Changed

- **An empty `/v1/completions` prompt is refused** with a 400. After an earlier request it
  was served, continuing from what that request had left loaded; on a fresh server it
  failed with an error.
- The CUDA RMSNorm, used by every model, keeps each thread's first eight values in
  registers between its two passes instead of reading them again for the store; its
  output is bit-identical.
- The CUDA load-time line `[CUDA] K-quant planes: ...` is now
  `[CUDA] quantized planes: ...` and also counts `Nvfp4` and `Fp8E4M3` planes.
- The compressed-tensors import also reads a `rope_theta` nested under
  `rope_parameters` when comparing the checkpoint with the donor GGUF, and refuses a
  `rope_theta` or `rms_norm_eps` that is present but not a number instead of skipping
  the comparison.

### Fixed

- The CUDA backend's startup check of the BF16 cuBLAS path uploaded 4 weight values for
  the 4 x 4 GEMM it runs, so cuBLAS read 12 values past the allocation; under
  compute-sanitizer the backend could not start. The probe now uploads the whole weight.
- Resetting a CUDA session zeroes the GDN recurrent state and conv rings in place.
  The reset allocated a zeroed buffer for each and skipped the clear when that allocation
  failed, which could leave the previous sequence's state behind without an error.
- `docs/environment-variables.md` described `LUMEN_SUFFIX_THRESHOLD` as the shared-prefix
  length before suffix reuse engages. It is the suffix length at which a resumed session
  would switch from the decode loop to the batched prefill, and no current backend makes
  that switch; the reference and the `--session-save` help now say so.

## [0.33.0] — 2026-09-25

### Added

- **Image generation in the Linux/CUDA release.** The release tarball and Docker image
  ship a `lumen-server` built with the `image` feature and the `lbi-convert` checkpoint
  converter, so Qwen-Image-2.1 serving needs no source build; see
  `docs/image-generation.md`.
- **Text-to-image serving.** `lumen-server --features image` exposes
  `POST /v1/images/generations` for Qwen-Image-2.1, converted to three `.lbi` containers
  by the new `lumen-image` crate's `lbi-convert`. On a CUDA device shared with the text
  model, each generation takes the device exclusively — the text model is evicted for
  its duration and restored before the image is returned; text requests meanwhile get a
  retryable `503`. A generation whose client disconnects, or that is running when the
  server is stopped, ends at its next denoising step. Configured by `LUMEN_IMAGE_LBI`,
  `LUMEN_IMAGE_CKPT`, `LUMEN_IMAGE_MODEL_ID` and `LUMEN_IMAGE_DEVICE`; see
  `docs/image-generation.md`.
- **`ignore_eos` request field** on `/v1/chat/completions` and `/v1/completions`: `true`
  keeps decoding past the model's end-of-sequence tokens, which then render nothing;
  `max_tokens`, `stop` strings and the context limit still end the answer. Off by default.
- **Device-memory check for the image endpoint.** At startup the server refuses a CUDA
  device whose total memory is below the 21.0 GiB a 2048×2048 generation reaches, naming
  the device's memory and the requirement, instead of failing the first request.
- **Resident image weights.** When the text model runs on the CPU or another device, the
  image endpoint keeps its transformer and VAE on CUDA device 0 between generations, and
  only the text encoder loads per image; a step that does not fit beside the resident
  transformer releases it and retries. On an RTX 5090 a 1024×1024 generation takes
  17.07 s instead of 18.42 s (median of 5 interleaved runs each), with identical images.
- **Image prompt encoding in bf16 with the flash attention kernel.** The CUDA text
  encoder rounds each operation to bf16 as the checkpoint's reference does and runs its
  attention through the fused kernel: on an RTX 5090 the encoder's forward pass for an
  8,212-token prompt takes 0.87 s instead of 367–392 s (three runs each), and an image
  generated from the reference's starting noise is closer to the reference's (41.6 dB
  PSNR instead of 40.4 dB). A text encoder the GPU path cannot load (a matrix not stored
  as bf16, or a head width other than 128) is refused at startup.
- **Image model files stay mapped between generations.** The CUDA image path opens its
  three containers once at startup, so a component loaded for a generation reuses the
  mapping's page tables instead of faulting its weights in again: on an RTX 5090 a
  1024×1024 generation takes 15.80 s instead of 16.40 s with the transformer resident,
  and 23.53 s instead of 24.87 s when the text model shares the card (medians of 6
  interleaved runs each), with identical images. `lbi-convert` writes each file
  beside its destination and renames it into place, so re-converting leaves a running
  server on the files it opened until it is restarted.
- **Image transformer in bf16.** The CUDA transformer and the denoising loop round each
  operation to bf16 as the checkpoint's reference does: an image generated from the
  reference's starting noise is closer to the reference's (46.0 dB PSNR instead of
  41.6 dB), and on an RTX 5090 a 1024×1024 generation takes 15.39 s instead of 15.78 s
  with the transformer resident (medians of 6 interleaved runs each).
- **Faster image attention.** The CUDA attention kernel copies its key and value tiles in
  the background while the tensor cores work, and skips the masking and rescaling steps
  that cannot change a result: on an RTX 5090 a 1024×1024 generation takes 14.76 s
  instead of 15.12 s with the transformer resident (medians of 8 interleaved runs each),
  with identical images.
- **`LUMEN_IMAGE_PIN_TEXT_ENCODER=1`** keeps the image text encoder's weights in
  page-locked host memory (12.9 GiB, copied at startup) and loads the encoder from there
  for each generation, at the host link's full rate instead of the mapped file's, with
  identical output. Off by default.
- **Image decoding in TF32.** The CUDA VAE runs its convolutions as TF32 tensor-core
  products, as the reference's convolutions run under torch's defaults: the decode lands
  closer to the reference's own output (rel-L2 5.7e-5 instead of 3.6e-4) and, on an RTX
  5090, takes 0.37 s instead of 0.52 s at 1024×1024 (decode phase of one profiled
  generation each).
- **Faster image denoising steps.** Each transformer block's residual update and the
  norm that follows it run as one kernel that reads the row once, and SwiGLU moves eight
  values per thread; the output is unchanged bit for bit. On an RTX 5090 these kernels
  take 8.8 ms per step instead of 15.4 ms, and a 1024×1024 generation 14.37 s instead of
  14.60 s (medians of 12, alternating builds).
- **Smaller image text-encoder load.** The text encoder no longer uploads its 1.16 GiB
  embedding table: the prompt's rows are read from the container and only they reach the
  device. Each generation moves 12.9 GiB instead of 14.1 GiB and the page-locked copy
  is as much smaller, with identical images.
- **Image text-encoder layers kept between generations.** With the transformer and VAE
  resident, the text encoder's first layers also stay on the device when there is room:
  each image size's device-memory need is measured on a generation that keeps the
  transformer loaded, and later generations of that size keep as many layers as leave
  that room plus 512 MiB, loading only the rest; a denoising or decoding step that runs
  out of memory anyway drops them and retries. On an RTX 5090, repeated 1024×1024 generations settle at a
  2.9 GiB encoder upload instead of 12.9 GiB, and the time from the first upload to the
  first denoising step falls from 538 ms to 133 ms, with identical images.
- **Images up to 4096×4096.** The image endpoint accepts sides up to 4096 (was 2048). A
  decode that does not fit on the device even without the transformer runs in horizontal
  bands, each with the neighbouring rows its convolutions reach, and gives the same image
  as a one-pass decode bit for bit; the VAE's attention takes its queries in chunks of at
  most 1 GiB of scores. On an RTX 5090 a 3840×2176 generation takes 216 s and a
  4096×4096 one 718 s. The VAE's convolution products now have a
  fixed number of rows and write the same buffer, which is what makes banded and one-pass
  decodes identical: images differ from earlier builds in the last bits, with the same
  distance to the reference (PSNR 46.02 dB against 46.01).
- **Faster image attention.** The attention kernel shared by the image transformer and its
  text encoder lays out its shared-memory tiles with swizzled 16-byte chunks instead of
  padded rows. The smaller tiles and fewer registers let three blocks run on each
  multiprocessor of an RTX 5090 instead of two; the output is unchanged bit for bit. Between
  the transformer's matrix products one attention call takes 1.50 ms instead of 1.59 ms at
  1024×1024 and 93.6 ms instead of 99.7 ms at 3840×2176, and a 40-step 1024×1024 image
  takes 13.78 s instead of 13.90 s on average.
- **Faster image decoding.** The VAE decoder's 3x3 convolutions over at most 288 input
  channels — its first convolution and its highest-resolution layers — run on a TF32
  tensor-core kernel that reads a channels-last copy of their input instead of an im2col
  column matrix and a cuBLAS product; the other convolutions stay on cuBLAS. Each layer
  runs on the path whose summation order lands closer to the reference's output for it,
  so the decode is slightly closer to the reference (rel-L2 6.67e-5 instead of 6.72e-5,
  averaged over 12 latents) and images differ from earlier builds in the last bits. On an
  RTX 5090 a decode takes 315 ms instead of 384 ms at 1024×1024, 1.30 s instead of
  1.56 s at 2048×2048 and 4.02 s instead of 4.86 s at 3840×2176; decodes in bands still
  match one-pass decodes bit for bit.
- **`fault-injection` build feature** for `lumen-server`: `LUMEN_FAULT_PANIC_AT` panics
  the worker at a chosen prefill or decode point once, and `LUMEN_FAULT_PERTURB_US` adds
  random delays at the worker's synchronisation points; see `docs/server.md`.

## [0.32.0] — 2026-09-20

### Added

- **K-quant artifacts are served natively on CUDA.** A `Q4_K_M` or `Q5_K_M` source (a
  file with K-quant dense FFN projections) carries every Q4_K / Q5_K / Q6_K FFN plane
  verbatim on the generic target — a K-quant embedding stored as the plane the header's
  `vocab x hidden` needs, a kept `ssm_out` and a preserved Q6_K head with it — and the
  CUDA runtime serves the planes as stored: per-scheme decode matvecs, prefill dequant
  tiles, an embedding gather and a Q6_K head. The registry gains `qwen3.8-27b:Q4_K_M`
  and `:Q5_K_M`. Kill switches `LUMEN_CUDA_KQUANT` and `LUMEN_CUDA_Q8_SPLIT_KEEP_RAW`
  (`docs/environment-variables.md`). An artifact whose embedding is an as-stored
  K-quant plane is LBC version 5 (`docs/lbc-format.md`): the default generic conversion
  of a K-quant source whose `token_embd` is the Q4_K, Q5_K or Q6_K plane the header's
  `vocab x hidden` needs produces one (both registry cells; `--dequantize`, a source
  that ties its head to the embedding, and an embedding stored as some other plane — a
  header `vocab x hidden` that is not whole superblocks, or a stored plane of another
  length — each leave no such plane, and those artifacts keep version 4). A Lumen before
  this release refuses a version-5 file with `UnsupportedVersion`. Every other artifact
  keeps version 4, an artifact from a source that is not a K-quant source converts byte
  for byte as in 0.31.0, and so does every `--target metal` conversion, K-quant source
  included: Metal has no K-quant kernel, so the Metal target upcasts or re-quantises
  those planes exactly as before.

### Changed

- CUDA keeps a K-quant artifact's Q8_0 planes resident once, in the split layout,
  their raw copies released after the split clone (0.86 GB on the 27B Q4_K_M);
  `LUMEN_CUDA_Q8_SPLIT_KEEP_RAW=1` keeps the raw copies.

### Fixed

- The host dequantiser decoded a Q3_K block's six-bit scales from the wrong bytes and
  bit positions, so a Q3_K plane converted for CUDA was served from wrong weights.
- The loader refuses an output head plane shorter than the header declares, or not a
  multiple of four bytes, instead of reading it as F32 and dropping the raw bytes —
  which skipped the CUDA length check and read past the end of the plane.
- A converted artifact is written through a process-unique temp file, flushed and
  synced, then renamed into place; an interrupted or failed conversion no longer leaves
  a truncated artifact that the cache reports as present.
- `pull --help` no longer promises a quantization default the CLI does not implement.
- Quantization listings print in a stable order.
- The bench name split parses multi-part quant suffixes such as `q4_k_m`.
- `LUMEN_CUDA_Q6K_HEAD` is documented in `docs/environment-variables.md`.
- The converter moves the output head plane instead of copying it (1.04 GB on the
  27B path).

## [0.31.0] — 2026-09-11

### Removed

- **Qwen3.6-27B is retired from the model registry.** Qwen3.8-27B is the
  same architecture and shapes with retrained weights and supersedes it;
  `qwen3.6-27b` / `qwen3-6-27b` no longer resolve (`lumen pull` and `lumen run`
  report an unsupported model), the quickstart catalog, the macOS installer
  menu and the docs list Qwen3.8-27B in its place. An `.lbc` converted from a
  Qwen3.6-27B GGUF still loads by path. The historical A100/H100 rows for it
  leave `docs/support.md`; `bench/RESULTS.md` keeps its 2026-07-16 record as
  history.

### Added

- **One decode-attention kernel for every model and every context.** The
  CUDA backend's four decode-attention routes (the single-block kernel, the
  tiled streaming-softmax kernel, the per-query-head split-K pair and the
  GQA-shared pair, chosen per model, per capability and per context by a
  dispatcher with ten environment switches) are replaced by one split-K
  flash-decoding pair, `attention_decode_partial_f32` / `_f16` +
  `attention_decode_merge`, compiled at load for the model's group size
  (query heads per KV head, 1 to 8) and head dimension (128 or 256). One CTA
  per (KV head, chunk) reads each K and V row once for the whole group with
  16-byte loads on the F32 store (on the half store the K rows are read as
  8-byte loads, Q and V stay 16-byte); up to a one-tile bound each CTA takes one 16-key tile, above
  it the split count is held at a fixed target and each CTA walks a balanced
  run of whole tiles with a running-max recurrence, so the scratch is sized
  once per model (4.2 MiB on Qwen3.8-27B, either store) and a generation never
  changes route as it grows. The one-tile bound is a CTA budget shared by
  every model (704 one-tile CTAs across the KV heads: 176 tiles per KV head
  at 4 KV heads, 352 at 2); the target is 128 chunks per KV head on every
  model (at 4 KV heads within 3 % of the best measured count on the F32 store
  and 6 % on the half store from 6,144 to 32,768 keys; at 2 KV heads equal to
  the budget-derived 256 at 3,072 and 6,144 keys and 1.5 % faster at 12,288); set by `LUMEN_CUDA_ATTN_ONE_TILE`
  and `LUMEN_CUDA_ATTN_TARGET`; `LUMEN_CUDA_ATTN_CODEGEN` selects the NVRTC
  target as an A/B knob. A model outside the kernel's shape domain is refused
  at CUDA init with the shape named, rather than served by a slower route.
  At the shape the GQA-shared pair served (group 6, head dimension 256) the
  kernel is that pair's partial and merge with the shape made a compile-time
  parameter: its output is bit-identical to the pair's as it stood before the
  consolidation (the eight-lane merge included, so this is a stricter baseline
  than v0.30.0, whose merge was serial), at every context and on both stores (a 224-entry reference
  fixture of hashed partials
  and outputs, `crates/lumen-runtime/tests/fixtures/attention_decode_reference.json`,
  is checked by `cuda_attention_decode_fixture_test`); every other (group,
  head dimension) in the domain is checked against a float64 reference at nine
  contexts on both stores (`cuda_attention_decode_shapes_test`, tolerance 2e-6;
  the recorded maximum on the RTX 5090 is 2.45e-7). Per attention layer on the RTX 5090
  against one tile per CTA at every context: F32 −7.6 % at 2,600 keys, −19
  to −21 % at 6,144, −27 % at 16,384, never slower at any measured context;
  half store −10 % at 2,600, −3 to −8 % at 3,600, −8 to −15 % at 4,096,
  −17 % at 6,144, −29 % at 16,384, equal at 2,816 and 3,200, and slower in one
  cell, +17 % at 3,968 keys in every run (the 128 CTAs per KV head each walk
  two tiles in series where 992 one-tile CTAs fit one wave at six per SM; the
  harness timer is quantised near 2 µs, so these are coarse), the sole
  exception elsewhere one timer tick (+0.2 %) at 1,152 keys in one run of
  four; 24,576 and 32,768 keys served. The merge sums its numerator in eight
  lanes (chunk `c` into lane `c mod 8`, then a fixed tree) instead of one
  serial chain: deterministic, and on real activations the worst coordinate
  error against a float64 reference drops from 8.7e-5 to 7.0e-6 at 5k keys
  and from 5.2e-5 to 2.2e-5 at 11k. On the models the other routes served,
  paired gates on the RTX 5090 against the route each took before: Qwen3.5-9B
  Q4_0 +3.8 / +5.9 / +10.9 % at 3,072 / 6,144 / 12,288 tokens of context (two
  runs); Qwen3.5-MoE-35B-A3B Q4_0 +166 / +318 / +599 % (80.2 / 49.8 / 28.3
  to 213.5 / 208.1 / 197.8 tok/s in that gate, whose kernel arm ran the
  budget-derived target of 256; at the shipped target of 128 the same
  contexts measured 213.6 / 208.3 / 200.6 tok/s: the tiled kernel's one CTA
  per query head was that model's wall at any long context); the 50-completion greedy
  determinism run on each model, on both KV stores, reproduces the previous
  route's digest, and the long-context quality records against the previous
  build are on file with their adjudicated partings. Against v0.30.0 the output is therefore
  not byte-identical on any model: every parting in the 27B record and in the
  9B's F32 record is inside the declared near-tie margin; the 9B's 16-bit
  store parts from the previous build's 16-bit route once outside it (at 12k
  keys, margins 0.034 / 0.015); the MoE record fails that strict rule on one
  F32 prompt and on two half-store prompts against its own F32 store; each of
  those partings is adjudicated as within the kernel's numerical envelope by a
  float64 replay of the real activations (the models the per-query-head pair and the
  tiled kernel served now take this kernel).
- **A 16-bit KV cache on CUDA, opt-in with `--kv-precision f16` /
  `LUMEN_KV_PRECISION=f16`** (the server takes the same flag). Every
  attention layer's K and V cache is stored as IEEE half: the writers round
  to nearest even on the way in and count every value that does not fit,
  and the engine refuses the generation at the next readback rather than
  emitting an output computed over the poisoned slot; the decode
  reader is the half entry point of the one decode-attention kernel, which
  widens on load and keeps the F32 arithmetic and order, and the half store
  takes the same split geometry as the F32 store at every context, so on
  half-representable inputs the half store's output is bit-identical to the
  F32 store's; the prefill readers work on the cache
  widened to F32 into one shared buffer pair. The storage rounding is the
  only numerical change:
  on real Qwen3.8-27B activations at 5k and 11k keys the half-stored
  attention output differs from the F32-stored one by a relative L2 of
  about 2e-4 (7.5e-4 worst per call). The cache takes half the bytes
  (1.07 GB instead of 2.15 GB at 16,384 positions on Qwen3.8-27B; the prefill
  widening pair the half store allocates at start-up adds 128 MiB at that
  capacity, so the net saving there is 0.94 GB) and the
  decode-attention kernels' KV-cache reads halve. Off unless set; the F32
  store is unchanged.

- **`LUMEN_CUDA_ATTN_DUMP=<dir>:<seq_len>[,...]`**, a diagnostic that writes one
  decode-attention call's inputs (Q, the live K/V cache region — raw F32 on
  an F32 store, raw half on a half store, named in the header's `kv_dtype`)
  and the serving route's output as raw F32 beside a JSON header, at the listed
  sequence lengths, so real activations can be replayed through a float64
  reference. Off unless set.

### Changed

- The verbose metrics block prints the decode rate and the time per output
  token with three decimals instead of one, so a paired measurement that reads
  it is not quantised to 0.1 tok/s (at 80 tok/s that was a 0.125 % step, wider
  than the intervals such a measurement reports).
- **KV caches are allocated for the attention layers only.** The CUDA backend
  allocated a full F32 K and V cache for every layer, GDN layers included,
  which never read one; the caches are now allocated at weight load, once the
  layer types are known, for the layers that use them. On Qwen3.8-27B (64
  layers, 16 of them attention) at a 16,384-token context that is 2.1 GB
  instead of 8.6 GB, and the F16 dequant-cache and clone budgets see the
  memory freed. The per-layer capacity and `LUMEN_CUDA_MAX_SEQ_LEN` are
  unchanged.



### Removed

- The single-block, tiled and per-query-head split-K decode-attention kernels
  (`attention.cu`, `attention_f16.cu`, `attention_decode_tiled.cu`,
  `attention_decode_splitk.cu`) and the previous GQA-shared pair
  (`attention_decode_splitk_gqa6.cu`), with the dispatcher that chose
  between them, are deleted; `attention_decode.cu` is the one source.
- The switches that chose between those routes are gone, and setting one
  refuses startup with the variable named and its replacement:
  `LUMEN_CUDA_ATTN_SPLITK`, `LUMEN_CUDA_ATTN_SPLITK_GQA6`,
  `LUMEN_CUDA_DECODE_TILED` (no replacement: there is one route);
  `LUMEN_CUDA_ATTN_SPLITK_CHUNK`, `LUMEN_CUDA_ATTN_SPLITK_SCALE`,
  `LUMEN_CUDA_ATTN_SPLITK_GQA6_MAX_CHUNKS`, `LUMEN_CUDA_DECODE_TILED_THRESHOLD`
  (the partition is set by `LUMEN_CUDA_ATTN_ONE_TILE` and
  `LUMEN_CUDA_ATTN_TARGET`); `LUMEN_CUDA_ATTN_SPLITK_GQA6_ONE_TILE` and
  `LUMEN_CUDA_ATTN_SPLITK_GQA6_TARGET` (renamed to those two, same meaning
  and default); `LUMEN_CUDA_ATTN_TILED_CODEGEN` (`LUMEN_CUDA_ATTN_CODEGEN`).
  `LUMEN_CUDA_LEGACY_DEFAULTS` no longer touches decode attention.
- A model outside the kernel's domain (1 to 8 query heads per KV head at head
  dimension 128 or 256) is refused at CUDA init with the shape named; the
  tiled kernel that served other head dimensions is gone with the route. Every
  model in the registry is inside the domain.
- The `ACTIVE` route line and the `LUMEN_CUDA_ATTN_DUMP` header name the one
  kernel with its split count, partition, policy and codegen; the route names
  `attention_decode_tiled`, `attention_decode_splitk_partial` and
  `attention_decode_splitk_partial_gqa6*` no longer appear.

## [0.30.0] — 2026-09-10

### Changed

- **The GQA-shared decode-attention pair is the default for a Q4_0 dense body
  on compute capability 12.x** — `LUMEN_CUDA_ATTN_SPLITK_GQA6` now resolves
  like the other capability-keyed defaults: ON for that cell (the one it is
  measured on: source-fidelity Qwen3.8-27B Q4_0 on the RTX 5090), OFF on every
  other capability and body class, `=0` a kill-switch that leaves the pair
  unloaded and the split-K scratch at its smaller size, `=1` an opt-in
  wherever the pair is eligible. The startup capability line now reports the
  resolution in force for every capability-keyed route (default, legacy switch
  and override folded in) instead of the bare defaults. On the promoted build,
  Qwen3.8-27B Q4_0 on an RTX 5090 at 1,024 in / 128 out: 82.59 → 85.56 tok/s.
  The greedy stream is a near-tie with the per-query-head pair rather than
  byte-identical (see the 0.29.0 entry), so the release quality record now
  compares against the previous default under the near-tie rule.

## [0.29.0] — 2026-09-10

### Added

- **`LUMEN_CUDA_ATTN_SPLITK_GQA6`, a GQA-shared decode-attention pair
  (default off)** — `attention_decode_splitk_partial_gqa6_f32` and
  `attention_decode_splitk_merge_gqa6_f32` serve the split-K decode selection
  on models whose query heads come in groups of six per KV head at `head_dim`
  256, at contexts up to 4,096. The shipping split-K partial pass runs one CTA
  per (query head, chunk), so it fetches every K and V row once per query head
  — six times over for such a group — and reads V one scalar at a time. The
  new pair runs one CTA per (KV head, chunk): a warp owns a position while
  lanes own dimensions, the K row stays in registers while all six of the
  group's scores are formed from it, the V tile is staged once in shared, and
  every Q, K and V read is a 16-byte load. The merge computes each chunk's
  rescale once rather than once per output dimension, which matters because
  this decomposition splits the context far more finely.

  Whole-token, Qwen3.8-27B Q4_0 on an RTX 5090 with the SM clock pinned:
  **82.5 → 85.4 tok/s** at 1,024 in / 128 out (three sessions on successive
  builds of this change: 82.48–82.56 → 85.40–85.50, five runs each leg, CV
  within 0.04 %), and **+3.5 to +3.6 %** at a 1,300-token context
  (86.6 tok/s), +3.3 % at 330 and +3.7 % at 2,600, on two gated sessions.

  Per layer, partial plus merge at 1,100 keys, median of 200 launches:
  **10.0 µs against 26.3 µs** with the working set warm in L2 and **16.4 µs
  against 49.2–50.8 µs** with it evicted to DRAM, the two states that bracket live
  decode. Achieved bandwidth over the useful K and V rises from 0.18 to
  0.55 TB/s evicted, and the partial pass's theoretical L2 sector demand falls
  from 77.8 to 11.9 MiB — 78.2 to 13.6 MiB counting the merge — against
  8.6 MiB of useful K and V. Averaged over the partial pass's global loads,
  sectors per request rise from 9.5 to 16.0, 16.0 being one fully coalesced
  128-bit load per warp; the incumbent's compiled partial pass has 280
  scalar-load instruction sites and the new one has none. The partial pass
  uses 72 registers per thread and the merge 40, neither spilling.

  Largest absolute error against an F64 reference over contexts from 1 to
  4,096 is 4.3e-7 — bound by the wide-score-spread inputs at 4,096 keys;
  uniform inputs peak at 9.6e-8 — below the 8.2e-7 of the pair it replaces on
  the same input set. The reduction order nonetheless differs, and the outputs
  are a near-tie rather than byte-identical: at a 1,300-token context the
  48-token greedy output is byte-identical to the route it replaces, while on
  the 1,024-token board prompt the two diverge at the third token, on a
  mutual-runner-up flip with margins of 0.028 and 0.035 logits. **The flag is
  off for that reason** — because the output is a near-tie, not because the
  speed is unproven.

  Under the flag the split count is `ceil(seq_len / 16)`, not the count
  `LUMEN_CUDA_ATTN_SPLITK_CHUNK` and `LUMEN_CUDA_ATTN_SPLITK_SCALE` derive;
  those two still decide whether the split-K route is entered at all. The
  split-K scratch grows with the finer split — about 0.75 to 6 MiB at 24 heads
  and `head_dim` 256 — allocated once at init when the flag is set.

  Every other geometry, and any context past the chunk cap, keeps the existing
  pair; with `LUMEN_CUDA_VERBOSE=1` a dispatch that declines the new route says
  once, per distinct reason, why.

## [0.28.0] — 2026-09-10

### Removed

- **The F16 tensor-core prefill attention kernels and `LUMEN_CUDA_ATTN_PRECISE`**
  — prefill full attention on CUDA is computed in exact F32 only: the tiled
  cuBLAS route for prefills of 16 tokens or more on the fused Q+gate layers,
  the scalar kernel otherwise. The mode switch (`LUMEN_CUDA_ATTN_PRECISE`,
  `LUMEN_CUDA_ATTN_PRECISE_DBG`) and the four F16 tensor-core kernels behind
  its other modes are deleted, and with them the resolver that sent a caller
  to the F16 kernel when the model's layer count was never set (a library
  caller, not the CLI or server) or when a 27B-class model's body scheme was
  not Q4_0, Q8_0 or BF16 (a locally converted F16 or K-quant artifact). Every
  registry model already took the exact route, and its output is unchanged.
  The F16 kernels built their `m16n8k16` A fragments from a layout table that
  swaps two of the four registers, at every tensor-core product of all four
  kernels (both products of the default and split kernels, the one product
  each half-exact kernel kept on tensor cores); with equal scores, query 0 of
  a 16-row tile at position 0 read the value stored at position 8, a key from
  its future. The callers named above now get exact attention, allocate the
  tiled route's score block when that route is selected (group × min(prompt,
  512) × keys × 4 bytes, refused gracefully to the scalar kernel), and lose
  the tensor-core prefill; an environment that sets
  either variable now sets an unknown one, which the CLI and server report at
  startup. Tests hold the scalar kernel to exact causality at tile edges
  under grouped-query attention, and to a reference across key tiles.

### Fixed

- **The scalar prefill attention kernel synchronises its warps, not its
  block** — the block barrier after its query load sat in code the warps
  without a query row had already left; each warp reads back only its own
  rows, so it is a warp barrier now. The key-tile loop ends with another: a
  lane that had finished a tile's weighted sum could write the next tile's
  score or padding into a slot a slower lane was still reading. The
  sanitizer's race check reported ten such hazards on the kernel and reports
  none now. Output is unchanged.

## [0.27.0] — 2026-09-09

### Fixed

- **Prefill's per-token scratch no longer grows with the prompt** — the
  batched prefill allocated every per-token scratch buffer for the whole
  prompt at once (about 0.55 MiB per token over a fixed 0.6 GiB on the 27B dense
  model), so on a 32 GB card the longest prompt it could take fell with the
  context length: at a 12k context a 7.5k-token prompt passed and an 11.5k one
  failed in prefill with `CUDA_ERROR_OUT_OF_MEMORY`; at 16k, 3.8k passed and
  5k failed. The prompt now runs through the layers in slices of at most
  2,048 tokens, every slice through one scratch sized for the slice; the KV
  caches and the GDN recurrent state carry across slices as they do across
  tokens. On the RTX 5090 at a 16k context a 15k-token prompt prefills in
  about 1.9 GiB of scratch (the tiled attention's score block still grows with
  the prompt, about 190 MiB at 16k tokens). A prompt up to 2,048 tokens runs
  exactly as before; a longer one is computed in the same arithmetic with
  different launch shapes, and the GDN recurrence rounds its F64 state to F32
  at each slice boundary instead of once, so its logits differ a little from
  the single-launch result: on 36 prompts of 2.1k–7.6k tokens the first
  generated token kept the same argmax on every one with its top-1 logit
  within 0.03 of the single-launch value, and a long greedy continuation can
  resolve a later near-tie differently. A prompt that would overrun the
  device KV cache is now refused before any slice writes.

## [0.26.0] — 2026-09-09

### Removed

- **Three opt-in arms retired after the Blackwell promotion** — the levers
  measured and not promoted in the round that shipped 0.25.0 go, with their
  kernels and flags: the 160-thread exact-K launch of the raw Q4_0 dp4a matvec
  (`LUMEN_CUDA_Q4_RAW_EXACTK`, `matvec_q4_0_dp4a_t160`; measured inside the
  round's noise band),
  the explicit NVRTC target for the split-K decode-attention pair
  (`LUMEN_CUDA_ATTN_SPLITK_CODEGEN`; measured slower at `compute_120`, the
  pair keeps NVRTC's default target), and the separate switch for the multi-CTA
  fused norm (`LUMEN_CUDA_RMSNORM_Q8_CTA5`; the multi-CTA route ships with the
  dual-output norm route and follows `LUMEN_CUDA_NORM_CTA5_DUAL`). The split-K
  dispatch announcement no longer carries a `target=` field. Every default is
  unchanged; an environment that set one of the three flags now sets an
  unknown variable, which the startup registry check reports.

### Fixed

- **Strict suffix validation ties resolve like generation** — the argmax the
  `--strict-suffix-validation` path computed kept the last maximal logit while
  the sampler, the device argmax kernel and the top-2 bench record keep the
  first, so a tied logit vector could validate against a token that generation
  would not have produced. One convention now.
- **The single-block attention kernel's shared-memory notice says what it
  caps** — when the driver declines the dynamic shared-memory opt-in the line no
  longer reads as a decode ceiling: it names the single-block kernel and says
  the tiled and split-K routes, which serve decode by default, are unaffected.

## [0.25.0] — 2026-09-09

### Added

- **`LUMEN_BENCH_TOP2=1`** — a bench surface: non-streaming responses carry
  `lumen_bench.top2`, per generated token the argmax of the logits as the session received
  them and the runner-up with both logits, before host-side masking, penalties
  and sampling (the selected token is the token-id record's entry; they coincide
  under greedy decode with penalties off, the configuration the surface is for).
  It exists so a greedy flip between two decode routes can be judged in the
  engine's own numbers (a near-tie when each route's runner-up is the other's
  choice within the routes' numerical spread) instead of against another
  engine's distribution. Implies `LUMEN_BENCH_TOKEN_IDS`; greedy decode takes
  the host-logits route while it is on.

### Changed

- **Three Blackwell decode defaults promoted for the dense Q4_0 cell** — on a
  compute-capability-12.x device (RTX 5090) a Q4_0 dense model now takes, by
  default: the context-scaled split-K decode-attention pair
  (`LUMEN_CUDA_ATTN_SPLITK`, previously Q8_0/BF16 bodies only — on the 5090
  the one-CTA-per-head tiled kernel collapses at context and the pair is the
  difference between 60.7 and 79.4 tok/s at 1,024 tokens in / 128 out); the
  multi-CTA fused norm route with the dual-output launch at the GDN input norm
  (`LUMEN_CUDA_NORM_CTA5_DUAL`, +4.10 % decode, byte-identical); and, for that same body class, the tiled
  decode-attention kernel compiled for `compute_120` when NVRTC can emit it
  (`LUMEN_CUDA_ATTN_TILED_CODEGEN`, +9.6 % at 1,300 tokens on the tiled route,
  byte-identical; the same source is 2,520 instructions at compute_120 against
  3,632 at NVRTC's default target). Every other capability and body class is
  unchanged: the defaults key on the one cell each was gated on, and each
  keeps its kill-switch (`=0`) and follows
  `LUMEN_CUDA_LEGACY_DEFAULTS`. The defaults key on the capability's major
  (12.x, measured on 12.0). A compute_120 build the toolkit or driver refuses
  falls back to NVRTC's default target and says so. The backend records the device capability
  before it compiles the decode kernels, so a capability-keyed default is
  already resolved when the split-K pair decides whether to load. The
  split-K pair compiled for compute_120 (`LUMEN_CUDA_ATTN_SPLITK_CODEGEN`)
  stays an experiment: measured −0.36 %.

- **The dense decode matvec routes name themselves under
  `LUMEN_CUDA_VERBOSE`**: on CUDA, every place a dense model's single-token
  decode path picks a matvec kernel and launches it now writes one
  `[CUDA] <kernel>: ACTIVE (first at <site>, out=<rows>, in=<cols>)` line to
  stderr the first time that choice is taken — the Q4/Q8/Q5_K/Q4_1/CT4/F16/BF16
  projection ladders, their split-layout and banked variants, the fused gate+up
  GLU kernels, the fused-norm F32 projections, the F32 GDN gate and Q5_K
  `ssm_out` launches, and the cuBLAS routes that stand in for a kernel. Which
  kernel served a decode matvec can now be read off the run instead of inferred
  from the environment; before, only the decode-attention and output-head
  routes said anything, so a change to a decode matvec kernel left no trace in
  the log at all. The MoE expert dispatches (gate/up/down in `moe.rs`)
  announce nothing yet; a mixture-of-experts run names the attention, GDN and
  output-head routes it shares with dense models and nothing of its experts.

  The name is the CUDA symbol the loader resolved, not the field the handle
  is stored in: several fields load one symbol from differently-configured
  sources (the locked Q4 banked and residual kernels), and a few load under a
  name of their own (`matvec_q5k_split_q8_1`, `matvec_q4_1_q8_1`,
  `matvec_ct4_q8_1`). Most dispatches name their kernel off the same
  condition that resolved the handle. Four do not, because no single condition
  names them: the banked-Q4 selection whose candidate handles share one loaded
  symbol, the Q4 split residual selection that tells the locked symbol from the
  unlocked one, and the two `.or().unwrap_or()` walks down the Q8 aligned
  fallbacks. Those read the name back off the handle that launched by pointer
  identity, and a handle matching no known slot is named `..._unmapped` rather
  than guessed at. A cuBLAS-backed route has no device symbol to name, so it
  names the host-side route and says as much in the name itself —
  `matvec_f16_cublas_gemm_ex`, `matvec_f32_cublas_gemv`,
  `matvec_f16_cublas_gemm_batched_ex` — leaving the bare `hgemv_q8_0` and
  `hgemv_q4_0` shapes to the kernels of those names that really exist. Codegen
  variants of one symbol keep their own existing markers (`[B160]`,
  `[V4LOAD]`, `Q4_DOWN_NR1`).

  Numerical computation and dispatch parameters are unchanged. Each site has
  its own latch: with the flag off nothing is formatted, and after a site's
  first visit a dispatch pays one atomic load — which matters here, because a
  decode token launches on the order of a thousand kernels. The line's format
  lives in `runtime_defaults` rather than the feature-gated `cuda` module, so
  the test that pins it runs in the default `cargo test` and not only under
  `--features cuda`.

- **The three env-gated output-head routes join the announcement**: the
  `mul_mat_vec_q_q4_0`, `mul_mat_vec_q_q8_0` and `mul_mat_vec_f_bf16` head
  dispatches each printed a one-shot line of their own shape, before the
  launch and outside the `ACTIVE` grammar the other head routes use, so a run
  taking one of them carried no readable head route at all. They now announce
  through the same helper as every other head route, after the launch that
  proves the route ran. `cuda_log_force`, which existed only for those three
  lines, is gone.

- **The decode-attention and output-head routes name themselves under
  `LUMEN_CUDA_VERBOSE`**: on CUDA, the decode-attention variant that was
  dispatched (split-K partial + merge, with its chunk count and whether the
  count is context-scaled or fixed; tiled; or single-block) and the output-head
  kernel that computed the logits each write one `ACTIVE` line to stderr the
  first time that route dispatches, naming the kernel the branch launched
  rather than the handle it was reached through. The cuBLAS-backed head
  routes — `matvec_f32_cublas_gemv`, `hgemv_f16`, `hgemv_f16_preconverted`
  and `hgemv_bf16` — name the host-side route that ran rather than a device
  kernel symbol, because cuBLAS selects its own kernels; every other name is a
  kernel symbol in the tree. A route that only shows up later — the output head
  falling back to `matvec_bf16` after a cuBLAS failure, say — carries its own
  line and its own latch, so it announces itself when it happens instead of
  being suppressed by an earlier one. Which route a run took
  can now be read off the run rather than inferred from the environment.
  Numerical computation and dispatch parameters are unchanged; each line is a
  one-time log write per process, and with the flag off a dispatch formats
  nothing: after each route's first visit it pays one atomic load, and that
  first visit also reads the verbosity flag once.

- **Exact-F32 prefill attention is computed as tiled cuBLAS SGEMM**: on CUDA,
  `LUMEN_CUDA_ATTN_PRECISE=3` — exact-F32 Q·Kᵀ and P·V, the default for every
  supported production class — is now evaluated as two strided-batched F32
  SGEMMs (S = Q·Kᵀ over each KV head's query group, then O = P·V) around an
  exact-F32 causal row softmax, in query blocks of at most 512 rows, instead
  of the one-warp-per-row scalar kernel. It applies to prefills of 16 tokens
  or more on the fused Q+gate full-attention layers; shorter prefills, the
  other precision modes, the non-fused attention dispatch and every non-CUDA
  backend are unchanged. Arithmetic stays exact F32 with no F16 carrier, but the evaluation
  order differs from the scalar kernel — the softmax row is
  normalised before P·V and reduced over the whole row rather than online — so
  greedy output can differ where two candidates sit within rounding of each
  other. `LUMEN_CUDA_ATTN_PREFILL_SGEMM=0` selects the scalar kernel again,
  and `LUMEN_CUDA_LEGACY_DEFAULTS=1` rolls it back along with every other CUDA
  default. The score block is sized and allocated once per prefill before the
  layer loop; when it cannot be allocated, or the softmax kernel did not
  build, the prefill runs on the scalar kernel rather than failing.

  Measured on an RTX 5090. Qwen3.8-27B Q4_0, one artifact with identical
  bytes across arms, on a build that also carried the F16 prefill-cache and
  context-scaled split-K changes: 515 ms against 713 to first token at a
  1.3k-token context and 1013 ms against 1820 at 2.6k, generated text
  md5-identical to the scalar kernel at 30, 1.3k and 2.6k tokens.
  Qwen3.5-9B, this route against the scalar kernel of the release before it,
  default environment: time to
  first token 237.9 → 172.6 ms at 1.3k and 608.4 → 343.4 ms at 2.6k on Q4_0,
  234.2 → 168.4 ms at 1.3k on a Q8_0 body, decode throughput unchanged;
  generated text md5-identical at 25, 1.3k and 2.6k tokens of context, and
  different at 330, where one token of 48 flips on a near-tie (both
  continuations coherent, both arms internally reproducible).

  Every class that takes exact-F32 prefill attention by default — MoE at any
  quantization and the dense 9B and 27B classes at Q4_0, Q8_0 and BF16 —
  changes evaluation order here; the cells above are the ones measured, and
  MoE and BF16 are not among them. Their generated text may differ from
  0.24.0 at a near-tie, so the recorded goldens and the model-quality and
  determinism results banked for the scalar kernel are superseded pending a
  re-gate of the affected cells.

### Added

- **Fixed-horizon bench surfaces**, both off unless set. `LUMEN_BENCH_MASK_EOG`
  names end-of-generation token ids that greedy decoding may never select, so a
  run does not stop at an end-of-generation token before `max_tokens`. CUDA
  masks the logits on the device before the argmax and every host-side
  selection masks before sampling, from one parsed id set; the Metal backend
  refuses to construct while it is set. A malformed, duplicate or
  out-of-vocabulary value makes `lumen-server` refuse to start rather than run
  unmasked. `LUMEN_BENCH_TOKEN_IDS=1` makes non-streaming server responses
  carry a `lumen_bench` object with the raw generated token ids, terminator
  included, their count, the finish reason and the request's EOS set; while
  set, streaming requests and requests with stop sequences are rejected before
  decoding.

### Changed

- **Split-K decode attention scales its split count with the context**: the
  count is the context length divided by 128 KV positions
  (`LUMEN_CUDA_ATTN_SPLITK_CHUNK` sets the divisor), rounded up and capped at
  32, instead of a fixed 4; where that count is 1 the tiled kernel runs (when
  it loaded) and the pair's merge launch is not paid. The context is then split evenly into
  that many chunks, so a chunk walks the divisor or less until the cap binds
  (above a 4096-token context at the default), and the context divided by 32
  beyond it. A fixed count left a 1.3k-token context to 96 blocks on a
  170-SM card, each walking a quarter of the context serially.

  Which models take the pair at all is unchanged (`LUMEN_CUDA_ATTN_SPLITK`),
  and for a Q4-body model the pair is off by default — the measurements below
  needed `LUMEN_CUDA_ATTN_SPLITK=1`. For the classes that take it by default
  (dense Q8_0 and BF16 bodies) the split count changes from a fixed 4 to the
  context-scaled count at most context lengths, so their greedy output can
  differ from 0.24.0 where the merge lands on a near-tie: the cross-chunk
  merge sums in an order that follows the count, which the kernel has always
  documented as a near-tie against the tiled route rather than
  byte-identical. Those defaults ship with the scaled count: on Qwen3.5-9B
  Q8_0 (RTX 5090, default settings) generated text was md5-identical to
  0.24.0 at 30, 330 and 1.3k tokens of context and decode gained 5.1 % at
  1.3k, so the DET/GQ banking recorded at the fixed count is superseded
  pending a re-gate of the default-on classes. `LUMEN_CUDA_ATTN_SPLITK_SCALE=0`
  restores the fixed 4 at every context for that comparison.

  Measured on an RTX 5090 with Qwen3.8-27B Q4_0 (one artifact, identical
  bytes across arms, split-K forced on): at a 1.3k-token context 79.3 tok/s
  against 75.6 at the fixed 4 and 60.0 on the tiled route; at 2.6k, 77.1
  against 47.4 tiled; on a short prompt 80.7. Generated text was md5-identical
  to the tiled route at 660, 1.3k and 2.6k tokens of context, and differed at
  330. The build measured did not materialise F16 dequant caches for the
  artifact's quantised projections; with them it does not fit a 2048-token
  context on a 32 GB card.

- **No F16 dequant caches for quantised projections**: a full-attention
  layer's Q/K/V/O and FFN gate/up/down projections no longer get an F16 copy
  when they are Q8_0 or Q4_0. F32 projections keep theirs, which is the copy
  decode's HGEMV reads, and so does a quantised K/V beside an F32 Q, or a
  quantised up beside an F32 gate, because decode's batched HGEMV reads those
  too. Batched prefill never read the quantised copies — it dequantises each
  weight into scratch per matmul so its arithmetic matches decode's — so the
  only other reader was a decode fallback for input dimensions above 24576
  or for a matvec kernel that failed to load, neither of which the shipping
  models reach. Measured on one card and one
  model (RTX 5090, Qwen3.8-27B Q4_0, 2048-token context): 11.9 GB less device
  memory, byte-identical output, time to first token 92.8 ms at 30 prompt
  tokens and 720 ms at ~1,300, decode 77.8 tok/s — each within run-to-run
  noise of the same load with the copies. At a 4096-token context that load
  admitted the copies and then died out of memory in its first prefill; it
  runs without them. The memory this frees also lets the memory-aware
  split-kernel clones be admitted where they were not before; the
  byte-identical output above was measured with them in.
  `LUMEN_CUDA_F16_CACHE=1` builds the copies as before.

### Fixed

- **Aligned output heads no longer dispatch the raw-layout dp4a kernels**: the
  padded Q4/Q8 head arms could hand 20/36-byte blocks to `mul_mat_vec_q_*`,
  which read 18/34-byte raw blocks, producing wrong logits. No artifact the
  converter produces today builds an aligned head (every supported
  architecture is a GDN model); a legacy non-GDN artifact would.
- **dp4a kernels load on CUDA 13**: fourteen kernels written against inline-PTX
  `dp4a` were compiled for a fixed `compute_61`, a target CUDA 13's NVRTC no
  longer accepts, so on such toolkits none of them loaded and their routes
  silently fell back (the Q5_K ssm_out route to an F16 image). The target now
  comes from the toolkit's own supported list: `compute_61` wherever it is still
  listed, otherwise the highest target the device can run; the choice is logged
  under `LUMEN_CUDA_VERBOSE=1`.

## [0.24.0] — 2026-09-06

### Changed

- **Locked Q4 kernel gated by measured capability**: the codegen-locked Q4
  split kernel defaults on only for compute capabilities 8.x and 9.x, where it
  was measured; Blackwell (12.x), 10.x, and a device whose capability query
  failed default it off, and the Q4 split dispatch goes with it (it was only
  ever enabled through this lever or `LUMEN_CUDA_Q4_SPLIT=1`).
  `LUMEN_CUDA_SOA_LOCKED=1` still forces it on. On an RTX 5090, in a
  configuration that fits, forcing the lever on does not reproduce the
  1.1 tok/s once attributed to it (75.4–75.5 tok/s either way, five fresh
  processes per arm); no difference was observed there, and whether the
  locked kernel executed in the forced arm is not shown by that probe's
  logs.
- **F16 dequant caches refused when they cannot fit**: the caches are sized
  with the allocator's own arithmetic before any is built; when the bytes
  needed plus a 128 MiB margin (the sizing's measured spread) exceed free
  memory the load is refused with the bytes needed, the bytes free, the
  context length and the KV bytes. The margin reserves nothing for the
  allocations that follow: a Tesla T4 that serves Qwen3.5-9B Q8_0 with
  0.45 GB left after the caches is accepted.
  Nothing to build, a failed free-memory query, or
  `LUMEN_CUDA_F16_CACHE_FORCE=1` skip the check.
- **Split-clone budget is free memory minus the slack**: the free figure is
  read after the KV caches exist, so the KV reserve the budget used to
  subtract was counted twice; the 5.1 GB minimum it used to raise itself to is
  removed. A 32 GB card at 2.76 GB free now resolves 0.76 GB where it resolved
  5.1 GB and, with the clones that followed, was left at 0.14 GB.
- **Output-projection clone charged against free memory**: the split clone
  of the output projection ran between the two budgeted sibling clone passes
  and outside any budget; on a 32 GB card at a 4096-token context the first
  inference failed with `CUDA_ERROR_OUT_OF_MEMORY` when it and the sibling
  clones were both made, and completed when either was skipped. It is now
  made only when it leaves the 2 GB decode slack free; otherwise, or when
  the free-memory query fails, it is skipped with a message and the packed
  output projection is used. `LUMEN_CUDA_F16_CACHE_FORCE=1` makes it anyway.

### Removed

- **Unreached CUDA kernels**: the Q4_0 MMQ batched matmul pair
  (`mmq_q4_0_batched`, `mmq_q4_0_batched_residual`) and the two fused
  residual-add RMSNorm kernels (`fused_residual_rmsnorm_f16`,
  `fused_residual_rmsnorm_q8_1`) were compiled and loaded at start-up but
  never dispatched; they are gone with their shader source, along with a
  pre-converted HGEMV helper nothing called.

### Fixed

- **The Metal determinism script no longer kills its caller**: its
  one-process discipline matched `target/release/lumen` anywhere in a
  command line, so a shell that named the binary in its own arguments
  (`LUMEN_BIN=.../target/release/lumen bash scripts/...`) was killed along
  with any stale engine. The match is now anchored to the start of the
  command line; the Metal matrix runner's per-port kill is anchored the
  same way.
- **The startup typo check knows the repository's own tooling names**: every
  `LUMEN_*` variable not on the engine's allowlist drew an "unknown env var"
  warning, including the names Lumen's own scripts, installer and release
  workflow define (`LUMEN_BIN`, `LUMEN_SERVER_BIN`, the installer's
  `LUMEN_MODEL` and `LUMEN_QUANT`, the determinism script's `LUMEN_DET_*`,
  the quickstart's `LUMEN_QS_*`), which the shell that sets them passes on to
  the binary. Those names are now a second, script-derived allowlist; a test
  reads the scripts and fails when a name is added or dropped on either side.
- **Driver-reject markers written only for a refused PTX**: the PTX cache
  records a marker when the driver refuses an image (unsupported PTX version,
  invalid PTX, no binary for the GPU, invalid image, invalid source) so later
  launches skip a doomed reload. A load that fails for any other reason (out
  of memory, a lost context, an ECC event, a PTX JIT compiler that is missing
  or disabled on the host) now writes no marker, a cached image the driver
  cannot load is reported instead of discarded silently, and a successful
  store clears any marker for the key. The two JIT-compiler codes are named
  as a condition of the host rather than as a refusal of the PTX.
- **Downloads refuse three more malformed responses**: a readable `identity`
  beside an unreadable second `Content-Encoding` value (the value count is now
  held against the header-line count), a header line with no colon (ureq's
  parser accepts it and its value accessors then index past the line, which
  aborted the process; the request call and every value read are now fenced,
  and the parser's one panic line is followed by a clean refusal), and an
  unsolicited partial response (only a complete 200 is stored). Two
  `Content-Length` lines must agree. The HEAD hop stores nothing, so a HEAD the
  origin answers oddly (no content, an error, an encoding, a line ureq cannot
  slice) now only loses its advisory size instead of failing the download.
  Out of reach: a header line whose name holds a non-token byte, which ureq
  drops before any header is visible.
- **Version stamps follow commits, tags and packing**: the build scripts
  watched only the repository's `HEAD`, a symbolic ref that a commit on the
  same branch never rewrites, so `lumen --version` went stale silently. They
  now watch the refs directory of the git common dir (so linked worktrees,
  tags and refs re-created after `git pack-refs` count), `packed-refs` when it
  exists, and the crate's own sources so its `-dirty` marker is right; a no-op
  rebuild stays a no-op. The sources and manifest are watched whether or not
  git is present, so a source edit re-stamps in a source tarball as it does
  in a checkout. Edits in other crates do not re-stamp.

## [0.23.0] — 2026-09-03

### Fixed

- **Downloads take the bytes as stored, or refuse**: the HEAD and GET requests
  send `Accept-Encoding: identity`, the CLI is built without ureq's transparent
  decompression (its `gzip` and unused `json` features are off), and either
  response is refused before a byte is staged [superseded 2026-09-04: the GET is
  refused; the HEAD only loses its advisory size — see Unreleased] unless every `Content-Encoding`
  value it carries is a bare `identity` and every `Transfer-Encoding` value is
  `chunked` — lists and values that cannot be read count as encoded. Before,
  ureq asked for gzip by default: had the CDN
  compressed both legs, it would have dropped `Content-Length` and the
  completion check would have refused every download; an encoding ureq did not
  decode (brotli, zstd) would have been stored and published as the model.
  Hugging Face served the GGUF checked uncompressed whatever encodings were
  offered, so both were latent. The same requests now give up after 60 s
  without progress instead of waiting forever, and never follow a redirect
  from https to plaintext http.
- **Sub-tensor field lists cannot drift**: every consumer that enumerates
  the sub-tensor fields — quant use, bounds, presence, Metal quant dispatch and
  Metal byte extent — derives from one `SubtensorOffsets::slice_fields`
  (Correction 2026-09-04: every VALIDATION consumer; the LBC writer and reader
  enumerate the wire format by hand — tracker `R10-RESIDUAL-WRITER-ENUM`)
  registry built on an exhaustive destructure, so a new field fails to compile
  until it is named there instead of silently escaping a hand-copied list.

## [0.22.0] — 2026-09-02

### Fixed

- **Hostile-header hardening**: every model geometry field is bounds-checked
  at parse (`validate_bounds`), GGUF tensor element-count products are capped
  before any size arithmetic, and the converter's tensor reader reserves once
  and reads in fixed chunks — no quadratic growth or 2x over-allocation under
  the production allocator.
- **Load-time validation parity across backends**: Metal now enforces the same
  output-projection presence/geometry, Q/K-norm pairing, and norm/bias-extent
  rules as CUDA. `LayerIndex::validate` runs at parse for every consumer and is
  derived from the canonical slice list, so no sub-tensor field can be missed.
  (Correction 2026-09-03: at this version that list was one of five hand-copied
  validation-side enumerations of the 19 optional sub-tensor fields — the writer
  and reader enumerate the wire format separately; a field added with a
  mechanical `None` in every constructor compiled clean and escaped all five.
  The next release derives all five from one exhaustive-destructure registry.)
- **Convert gate**: the GDN pair-force rejects non-32-aligned tensors with a
  clean error instead of a quantizer panic (all four planner sites), and
  `ssm_out` geometry is validated for every target (previously Metal-only), so
  a malformed source can no longer yield a wrong-geometry generic artifact.
- **Metal K-quant load guard** pinned by an end-to-end test: a `--target
  generic` K-quant artifact is refused on Metal with a re-convert hint instead
  of being dispatched to an F32-reading kernel and producing gibberish.
- **CUDA preload** validates expert count and attention-vector extents before
  building the MoE metadata tables, so a rejected header leaves no partial
  state behind.
- **Model download**: the staging file's cleanup guard is armed from the
  exclusive-create file descriptor (no unguarded path delete), and a transfer
  that reports no length is refused rather than published unverified.
- **Server**: the KV-disk budget message names the real configuration knob.

## [0.21.0] — 2026-08-31

### Fixed

- **Model-download staging is concurrency-safe across processes, users,
  and PID namespaces**: the `.part` staging file is created exclusively
  (`O_EXCL`) as `{filename}.{pid}-{nonce}.part` with collision-retried
  nonces, so two containers that are both namespace-local PID 1 on a
  shared cache volume can no longer truncate each other's staging and
  publish a silently partial final file. Hashing reads the download's own
  descriptor (a pathname reopen could read a reused name's bytes), the
  path's device+inode identity is verified against the held descriptor
  before the atomic rename, and every error path after the cleanup
  guard is armed (one fallible `fstat` sits between the exclusive open
  and arming) — rename failure and panic unwind included — removes the
  staging file only after re-checking it is still ours. Residual,
  recorded in the tracker: the identity re-checks on the rename and
  cleanup paths each leave a microsecond-class check-to-act window,
  reachable only through a same-PID-same-nonce staging-name reuse.
- **Stale staging is reclaimed without touching a download it observes
  live** (a transfer stalled beyond the 60-second mtime grace can be
  reclaimed — by a foreign-namespace scanner, or by any scanner if the
  writer resumes only after the staleness sample, since the sample and
  the unlink are separate steps — in which case that download fails
  rather than publishing (an explicit retry message when the pre-rename
  identity check observes the reclamation, else a plain rename error),
  the sole exceptions being the check-to-rename name-reuse window
  ledgered above and concurrently running pre-0.21 binaries, which
  hash and rename by pathname and carry no such guarantee):
  reclamation runs on every invocation (including cache hits) and
  deletes a PID-named staging file only when the file's mtime is stale
  (a live writer in any PID
  namespace refreshes mtime on every chunk) and its recorded process is
  locally dead or the file is over a day old; a process alive under
  another user is kept. The liveness check is a silent `kill(pid, 0)` — no subprocess, no
  console noise — and treats permission errors (`EPERM`) as "alive"
  (until the file passes the one-day threshold, which reclaims
  regardless of liveness). Legacy fixed-name `.part` litter from older
  versions carries no PID and is reclaimed on age alone, when over an
  hour stale.
- **The bench model cache publishes atomically**: `bench_{size}.lbc`
  generation stages to an exclusive temp file and renames, so a
  concurrent process can no longer accept a partially generated model;
  the model generators also flush explicitly after finishing
  (`BufWriter`'s drop swallows I/O errors).
- **Test temp paths are process-unique everywhere**: the two fixtures the
  round-7 report reproduced failing under concurrent test runs (30/40
  and 22/40), five counter-only source-crate siblings, and twenty-one
  integration-test directories now carry the process id — verified with
  retained per-process exit records under 4-way contention: 0 failures
  on the fixed binary vs 14/100 and 13/100 on the released pre-fix
  binary. (Correction 2026-08-31: this bullet originally cited a
  same-session control that was never retained; the retained replacement
  control runs the released v0.20.0 test binary vs the fixed one under
  4-way contention — 14/100 and 13/100 failures vs 0/100 and 0/100,
  per-process exit records kept in the evidence tree. Round-8 addendum:
  the earlier bare "forty runs, zero failures" figure is superseded by a
  retained 0/200 re-run on the current binary via the same harness, per-
  process records in the evidence tree.)

## [0.20.0] — 2026-08-31

### Fixed

- **A missing GDN conv-weight length check was an out-of-bounds read**:
  both backends index `qkv_rows x conv_kernel` F32 values from
  `ssm_conv1d` without consulting the slice length — a short tensor was
  an out-of-bounds device read on CUDA and a silent read of adjacent
  tensor bytes on Metal. An exact-length rule is now enforced at both
  loaders and at conversion. Real sources carry exactly `qkv_rows` conv
  channels — 9B and 27B verified end-to-end by conversion and serving
  under the new rule, MoE from GGUF header dims; the rule immediately
  caught incoherent test fixtures, including this campaign's own earlier
  probe artifacts.
- **GGUF conversion no longer emits artifacts the target backend's
  loader would refuse** (scope correction 2026-08-31: for the covered
  layer-plan rule classes listed below — backend-local rules such as
  CUDA's CtInt4G32 geometry and F32-only norm/bias checks, and all
  global-tensor rules, still run only at load): the loaders' shared
  validation rules moved to a shared
  module (`lumen_format::serving_rules`) that both backends call, and
  conversion now runs the same rules over every planned layer — on the
  planned quantization schemes, after requant/upcast decisions — before
  any byte is written. Sources that would produce a loader-refused
  artifact fail at conversion with the loader's own message. Covered
  classes: mandatory tensor presence, attention/FFN/conv geometry,
  zero-length optional and expert tensors, missing FFN pre-norms,
  expert-bank uniformity, Q+gate bias sets, and (Metal target) the
  scheme allowlist and pairing rules. Known limits: the Hugging Face
  import path does not run the gate; `--target generic` applies only the
  CUDA rule set, so such artifacts can still be refused by the Metal
  loader; the gate validates the planned layout rather than the written
  bytes; and `CtInt4G32` slices skip geometry validation.
- **One QKV-bias policy on both backends**: Q+gate attention layers
  (per-head Q/K norms) reject bias sets everywhere — previously CUDA
  served them through an unfused path while Metal refused the same file.
  Biased attention without per-head norms remains served.
- **The GDN quantization pair force covers F16 and F32-split sources**
  (the Metal prefill has no F16 arm; a lone F32 gate reads a buffer only
  the F32 QKV route writes), and one load-error message recommended a
  flag that does not exist (`--quant bf16`) — it now names the real
  command.
## [0.19.0] — 2026-08-31

### Fixed

- **Attention projections are validated dimensionally at load** (both
  backends): the v0.18.0 guard checked quant uniformity and contiguity but
  never dimensions, so a uniform, contiguous `wq` with fused-Q+gate
  geometry on a full-attention layer without per-head norms was still
  loaded and generated rather than being rejected — and a zero-length
  `wk` suppressed
  the guard entirely. Loaders now require the exact packed byte length the
  dispatch implies: `wq` = GDN in-projection rows on GDN layers (Metal
  additionally requires `wk`/`wv` empty there), else `2*q_dim` with
  per-head norms, else `q_dim`; `wk`/`wv` = exactly `kv_dim` rows on
  full attention. Kernels derive dimensions from hyperparams, so byte
  length is the load-time observable for this class of wrong-geometry
  artifact.
- **CUDA projection geometry covers every fixed-layout scheme** — the
  enforcement its doc contract already claimed: Q5_0 and all five
  K-quants (which reach CUDA verbatim under `--target cuda`) now get
  exact row checks; non-block-multiple widths and `in_dim 0` fail closed
  instead of skipping.
- **Zero-length mandatory tensors are rejected** (CUDA): `wq` on every
  layer, `wk`/`wv`/`wo` on full attention, and the dense FFN trio on
  non-MoE layers — where MoE means router AND a non-empty expert bank;
  a half-declared MoE layer is rejected rather than silently exempted.
- **A missing FFN pre-norm is a load error, not a silent misread** (both
  backends): `ffn_norm` zero-sentinel with `attn_post_norm` absent
  previously produced a present zero-length norm buffer on CUDA and an
  offset-0 F32 misread on Metal. The rejection keys on `attn_post_norm`'s
  absence — never on the zero sentinel, which is legitimate on every
  shipped GDN/MoE layer.
- **GDN validation honors the documented compatibility default**:
  declared header dims when present, else the QWEN35_9B default the
  kernels already dispatch on; a defaulted mismatch errors with a NOTE
  naming the missing `ssm.*` keys.
- The Q8_0 GDN test-model generator violated the converter contract
  (separate non-empty `wk`/`wv`/`wo` on its GDN layer, no declared GDN
  dims); its attention geometry now mirrors the contract.

## [0.18.0] — 2026-08-30

### Fixed

- **The single-launch fused QKV path is guarded at load** (Metal): full
  attention layers without per-head Q/K norms dispatch one uniform-width
  kernel over wq/wk/wv, which requires uniform quantization and
  byte-contiguity — a converted model violating either would previously
  load and generate silently wrong output. That the unguarded path is
  reachable at all was reproduced: a `qwen35`-declared GGUF omitting
  `attn_q_norm` converts cleanly onto it. The loader now rejects such
  layouts with a reconversion remedy.
- **Float shared experts are served correctly end-to-end** (Metal): the
  load guard now admits gate/up pairs uniform in {Q8_0, Q4_0, F16, Bf16,
  F32} with the down projection independent — matching what the kernels
  dispatch — instead of over-rejecting float trios; the fused fallback
  gained its missing Bf16 arm and a memory barrier before SwiGLU
  (numerics checked against a CPU reference; the test encodes on a
  concurrent compute encoder so the barrier is load-bearing there); the
  single-encoder MoE selector routes float gate/up pairs to the non-fused
  fallback instead of an error arm; the raw encoder's float-gate fallback
  gained the full down-quant dispatch (Q8_0/Q4_0 down weights were
  previously read as raw f32 bytes); and the shared-expert down scratch
  buffer is sized `max(hidden_dim, shared_expert_inter_dim)` so the float
  fallback's gate/up intermediate cannot overrun it.
- **GDN load validation closes two silent-corruption classes** (Metal):
  F16 weights on the GDN prefill projections (attn_qkv, attn_gate,
  ssm_out) — which have no F16 kernel arm and were read as f32 — are
  rejected at load, as is an F32 attn_gate next to a non-F32 QKV route
  (the F32-gate decode fallback reads a normalization buffer only the F32
  QKV route writes). The F32 QKV route itself gained the memory barrier
  its concurrent projection cluster was missing.
- **Output-head raw weights are validated per row, not just in total**
  (both backends): the head matvec kernels lay quantization blocks out per
  row, so `hidden_dim` itself must be block-aligned — a total-aligned but
  row-misaligned head previously uploaded cleanly and misindexed every row
  past the first. CUDA additionally validates this for Q6_K heads.
- **Global tensors are capped to the kernels' 32-bit indexing** (both
  backends): embedding and output-head kernels compute element and byte
  offsets in 32-bit; element counts or packed byte lengths past 2^32 are
  now rejected at load instead of wrapping on the raw quantized global
  paths (the plain-F32 upload path is outside these checks — tracked). Metal additionally validates
  raw globals against the scheme's exact packed length (CUDA already did).
- **CUDA per-layer slice validation runs before any GPU work**: the
  zero-length checks run above MoE metadata table construction at
  preload (correction 2026-08-31: this bullet originally said "hoisted
  above", implying a pre-existing call was moved — `validate_layer_slices`
  and both its call sites were new in this release; the ordering claim
  stands, the repair narrative was false); the output head and embedding
  raw-length validation rejects
  non-block-multiple element counts with checked arithmetic for the
  fixed-block-layout schemes it covers (Q8_0/Q4_0/F16/Bf16, plus Q6_K
  heads); other schemes are not length-checked here — raw globals
  handed over via the direct raw setters are rejected for unsupported
  schemes during backend initialization, while on the ordinary provider
  path a four-byte-aligned, non-colliding unsupported buffer is read
  with unknown formats reinterpreted as F32 — a tracked residual, and a
  non-aligned one currently panics — and the backend uploads the
  resulting F32 copy. One behavior-changing detector collision is
  tracked: Q4_K's
  packed size equals Q4_0's (144 bytes per 256 elements), so a
  hand-built Q4_K global would be misclassified as Q4_0 and forwarded
  raw; the converter never emits a colliding K-quant global (heads
  requantize by default; fidelity mode may preserve a non-colliding
  Q6_K head).
- **Session temp files are process-unique**: five session/provider staging
  paths gained `std::process::id()` suffixes, so concurrent processes no
  longer clobber each other's session staging files (model-download
  staging still uses fixed names; tracked separately).

## [0.17.0] — 2026-08-29

### Fixed

- **CUDA MoE loading validates the expert bank** the way Metal already does:
  a within-expert gate/up quant split, or any expert whose schemes diverge
  from expert 0's (including the up projection, which was previously never
  checked at all), is rejected at load with the reconversion remedy instead
  of being decoded at the wrong stride.
- **Metal load validation closes the remaining malformed-input classes**:
  zero-length optional tensors (which previously passed every check as
  "absent" and then crashed or misread at dispatch), incomplete QKV bias
  sets on quantized projections (the fused bias kernels silently dropped
  partial sets; F32 projections keep applying partial sets independently),
  and non-F32 biases. CUDA gains the matching non-F32 bias rejection
  instead of silently dropping the tensor.
- **GDN state bookkeeping is atomic**: the layer-to-state map is committed
  only after every allocation succeeds, on both the resident and streaming
  paths, and a mapped-but-unbacked index reports a clean error instead of
  indexing out of bounds.
- **`--metal --no-gpu-resident` no longer crashes on GDN models.** The
  batched prefill path never allocated the GDN recurrent state (index
  panic); allocation now happens on first touch via one shared, idempotent
  path also used by streaming decode, and the resident preload records the
  layer-to-state mapping it always implied. Resident output is
  byte-identical; streaming prefill now works, with decode reporting the
  pre-existing GPU-resident requirement as a clean error. Also cures the
  same crash under `--metal --async`.
- **Metal's shared-expert fused dispatch can no longer silently drop the
  up-projection.** The float arms selected plain matvec shaders while
  binding a fused-kernel buffer; those arms now error instead (such
  shared-expert schemes are rejected at load anyway).
- **CUDA `init` validates raw embedding/head byte lengths** against the
  scheme's block layout, and **prefill rejects out-of-range token ids**
  before any GPU work (previously an out-of-bounds device read via
  `--tokens` or a library caller).
- Malformed GDN hyperparams (`conv_kernel = 0`) are rejected on both the
  resident and streaming allocation paths.

### Changed

- The Metal Qwen3.8-27B Q8_0 decode claim (1.15× llama.cpp) is withdrawn
  pending re-measurement: bracketed audited batteries reproduce a
  Q8-specific deficit with machine state and file paging both excluded.
  The 9B BF16 ratio is corrected to 0.726× (rounding).
- The converter's six SSM tensors are planned and written from one shared
  decision (`SsmForm`), removing the triple-mirrored planner/writer logic
  that had desynced twice. Output is byte-identical (448-case differential
  vs the previous release).

## [0.16.0] — 2026-08-28

### Fixed

- **The converter no longer produces Metal-target files its own loader
  rejects.** Norm tensors are always written F32 (both backends read norm
  weights as F32 and refuse anything else at load; a non-F32-norm source
  GGUF previously converted silently and then failed to load). On the Metal
  target, a GDN layer's `attn_qkv`/`attn_gate` pair is written uniformly:
  when a per-tensor upcast (or a mixed source, including Q8_1) would split
  the pair on the Q8_0 axis, both tensors are written Q8_0, with a notice
  printed. The loader's mismatch remedy now recommends the plain
  re-conversion that actually works for dense and MoE models.
- The registry no longer advertises an F16 quantization no model ships;
  `lumen pull` help text matches.

### Changed

- Metal validation suite metadata records the tested binary's path, sha256,
  and engine commit; the release-gates harness stamps the correct release
  tag inside its cloud container.

## [0.15.0] — 2026-08-28

### Fixed

- **Metal load validation now runs on every execution path and covers the
  tensor classes the dispatch reads with a hardcoded scheme.** The
  layer-quant checks moved into one validator that also runs on streaming /
  non-resident loading (previously unguarded), and gained new checks:
  `ssm_alpha`/`ssm_beta` must be Q8_0 (the Metal GDN gate pipelines read
  them as Q8_0 only); expert banks must share one quant scheme (dispatch
  applies expert 0's schemes to all); shared-expert tensors must form a
  complete gate/up/down set on the fused-kernel quants; and
  norm/router/SSM-scalar tensors must be F32 (every Metal shader reads
  them as F32; CUDA already rejected these at load).
- **Weight-tied models load correctly on Metal's staged (non-mmap) path
  when the output head and embedding are stored in different
  representations.** The tied-head alias now applies only when the two
  representations match; previously a tied BF16 model computed wrong
  logits on that path (the BF16-typed head shader read F32 bytes).
- **`--dequantize` works on dense GDN models again.** The converter's
  planner and writer disagreed on `ssm_alpha`/`ssm_beta` under
  `--dequantize`, aborting the conversion for every real Qwen3.5/3.8 GGUF.
  Non-Metal targets now write true F32 gates (CUDA serves them); the Metal
  target keeps the Q8_0 force so the output stays loadable. Dequantized
  MoE expert banks are served by Metal's per-expert float path.
  **Disclosure:** before v0.15.0, an LBC whose `ssm_alpha`/`ssm_beta` were
  stored F32 loaded and computed **silently wrong output** on Metal (F32
  gate bytes read as Q8_0 blocks). Two conversion paths produced such
  files: `--dequantize --target metal` on a GGUF whose gates were already
  Q8_0, and `LUMEN_CONVERT_SOURCE_FIDELITY=1` on a non-Metal target with
  the F32-source gates real GGUFs ship (most `--dequantize` combinations
  instead aborted at conversion). If you ran either output on Metal with
  an earlier release, re-convert with `--target metal`.

### Changed

- Benchmark and capacity documentation scopes each provenance claim to what
  its artifact records: BF16 battery cells are separate same-GPU H100
  batteries (not co-located), the llama.cpp build/protocol attestation
  applies to the co-located A100 cells only, the A100-80GB BF16-MoE fit is
  stated as unverified (conflicting unretained records), and the
  Qwen3.6-27B CUDA rows carry the retained record (0.891×/0.820×).

## [0.14.0] — 2026-08-27

### Fixed

- **Metal rejects converter-producible mixed-quant tensor pairs at load**
  instead of computing silently wrong output: dense `ffn_gate`/`ffn_up`,
  per-expert gate/up, and (on GDN layers) `attn_qkv`/`attn_gate` splits in
  either direction. All were reachable through the converter's per-tensor
  K-quant upcasts; every rejection names the remedy.
- **`--requant` on MoE models is refused with a clear error.** It previously
  did nothing to layer tensors while stamping the requested scheme into the
  LBC header and printing a success line.
- Stale comments, wrong flag-default claims, and dead rationales corrected
  across the CUDA and converter code.

### Added

- **CUDA raw-BF16 embedding path** (decode + batched prefill, new
  `embed_batch_bf16` kernel): BF16 models no longer pay an F32-materialized
  embedding on CUDA (~2 GB less GPU memory). A100-validated byte-identical
  to the previous path. Metal's two catch-all embed sites gained the
  F16/BF16 arms the other dispatch sites already had.

### Changed

- **Published benchmark and capacity documentation now carries only
  retained-artifact provenance.** The unretained 2026-06-02 dataset is
  marked as such, and the retained 2026-07-16 battery (co-located A100
  quant cells; separate same-GPU H100 BF16 batteries) is the
  published record — notably dense-9B Q8 0.970× / Q4 0.979× vs llama.cpp
  (better than the withdrawn figures) and MoE BF16 0.575× on H100 (the
  earlier 0.902× "production-recommended" claim is withdrawn). VRAM figures
  are restated in MiB with sources.
- CI compile-checks all CUDA test targets, including `lumen-server`'s.

## [0.13.0] — 2026-08-26

### Fixed

- **Accelerate prefill (`--accelerate`) no longer crashes or reads out of
  bounds**: the backend refuses models whose position encoding it cannot
  compute (NeoX-layout, partial-RoPE, RoPE-scaled) at construction, and
  validates every weight plane's quant scheme, byte length, and alignment
  before any `f32` reinterpret. What used to panic (or silently compute on
  out-of-bounds memory) is now a clean, actionable error.
- **CUDA Q5_0 host dequantization** used the wrong nibble/high-bit layout
  (30 of every 32 values corrupted on that path). Fixed to the GGML
  reference layout; latent — no shipped conversion produced Q5_0 CUDA LBCs.
- **`--target metal` conversions of Q5_0 GGUFs** produced files the Metal
  backend then refused to load. Q5_0 layer tensors now upcast to Q8_0 at
  convert time, like the K-quants.
- **Metal resident load rejects dense Q4_1 layer tensors** (only reachable
  from `--target generic` source-fidelity files) instead of silently
  misreading them; the error names the reconversion remedy.
- **Metal-target conversions no longer keep a Q6_K output head** under
  `LUMEN_CONVERT_SOURCE_FIDELITY=1` / `LUMEN_CONVERT_KEEP_Q6K_OUTPUT=1`
  (Metal would serve it through the slow F32-dequant fallback); the head
  is requantized to the fast Q8_0 path, matching every other fidelity gate.
- A racy provider test and a cross-module environment-variable race in the
  test suite (per-module locks replaced by one crate-wide env test lock).

### Changed

- **`lumen run <model>` with a bare registry name** now selects the registry
  default quant when its LBC is cached, or the sole cached quant when
  exactly one exists, instead of always exiting with a list. A bare name
  never starts a download.
- **The installer probes the CUDA userland** (libcuda/libnvrtc/libcublas)
  on NVIDIA hosts and prints an actionable warning when libraries are
  missing, instead of installing binaries that fail on first inference.
- **`THIRD_PARTY_NOTICES.md`** (MLX, llama.cpp/ggml kernel-port notices,
  Qwen chat-template attribution, crate license families) now ships in the
  release tarballs, the Homebrew keg, the installer's `share/doc/lumen`,
  and the Docker image; release staging fails if the file is missing.
- Comments and documentation describing removed machinery (CUDA-graph
  capture, stale K-quant/MXFP4 conversion claims, 30B→35B MoE naming) were
  corrected tree-wide; dead graph-era fields and the phantom
  `LUMEN_GRAPH_DIAGNOSTIC` env var were removed.
- CI now executes the `lumen-runtime` test suite (it was compiled but
  never run) and compile-checks every CUDA test target.

## [0.12.1] — 2026-08-25

### Changed

- `LUMEN_CUDA_CT4_EXACTK` is now **on by default** — the exact-K CtInt4G32
  decode launch (bit-identical, measured +11.3% decode on Qwen3.8-27B ct4)
  ships as the standard route. An explicit `LUMEN_CUDA_CT4_EXACTK=0` restores
  the fixed-256 launch.

## [0.12.0] — 2026-08-25

### Added

- **`LUMEN_CUDA_CT4_EXACTK`** (default OFF): exact-K launch geometry for the
  CtInt4G32 decode matvec. The K=5120 / K=6144 projection shapes carry only
  160 / 192 g32 blocks per row, so the fixed 256-thread kernel idled 37.5% /
  25% of every CTA's warps; with the flag set those shapes launch 160- /
  192-thread kernels whose reduction folds a zero-padded 8-slot array —
  bit-identical output (greedy decode byte-identical to the v0.11.0 release
  anchor), measured **+11.3% decode** on Qwen3.8-27B CtInt4G32 (A100,
  50.5 → 56.7 tok/s). K=17408 keeps the 256-thread kernel.

## [0.11.1] — 2026-08-24

### Fixed

- Merged GGUFs produced by `llama-gguf-split --merge` (which retain the
  `split.*` metadata keys with `split.count = 0`) are now accepted: a zero
  declaration is the merge tool's "no longer split" marker, not a claim of
  zero shards. The authoritative declared count is the first non-zero
  declaration across the set, so a zeroed shard 0 cannot disable the
  sibling-count checks on multi-file shard sets.

## [0.11.0] — 2026-08-21

### Added

- **Hugging Face compressed-tensors import** (`lumen convert --from-hf <dir>`):
  converts pack-quantized INT4 group-32 checkpoints (dense qwen35-family
  models, indexed sharded safetensors) to LBC as the new `CtInt4G32` scheme,
  preserving every quantized value exactly. Served by new CUDA W4A8 dp4a
  decode kernels (SM80+) with an F16-dequant prefill path;
  `LUMEN_CUDA_CT4_DP4A=0` selects an F16 reference route. A donor GGUF of the
  same model supplies tokenizer and hyperparameter metadata only.

### Fixed

- First token after prefill could be wrong for models whose output head is
  served from a raw BF16 buffer (the host finalizer lacked a BF16 arm).
- `<|endoftext|>` is now honored as an alternate end-of-sequence token when
  the vocabulary marks it special, matching the model's declared generation
  config.

## [0.10.0] — 2026-08-20

### Added

- **Split-K decode attention** (`LUMEN_CUDA_ATTN_SPLITK`). A sequence-parallel
  kernel pair (per-head KV walk split across 4 partial CTAs plus an
  online-softmax merge) that lifts the one-CTA-per-head occupancy ceiling of
  the tiled decode-attention kernel on few-head models. Model-aware default:
  ON for Q8_0- and BF16-body dense models; other models keep the tiled route.
- **Q8 split-clone attention coverage** (`LUMEN_CUDA_Q8_SPLIT_ATTN`). The Q8
  raw+split clone pass now also builds SoA siblings for the GDN qkv/gate and
  full-attention Wq/Wk/Wv projections on wide-GDN models, serving them through
  the existing split mmvq kernel family.
- **BF16 decode kernels.** Four new default-ON routes for BF16-body dense
  models, each with a documented kill-switch: a one-row-per-CTA GEMV
  (`LUMEN_CUDA_BF16_NR1`, byte-identical to the previous blocking), a fused
  gate+up+SwiGLU FFN kernel (`LUMEN_CUDA_BF16_FUSED_GLU`, byte-identical to
  the separate sequence), a banked route for the Q8-converted GDN alpha/beta
  projections (`LUMEN_CUDA_BF16_AB_Q8BANK`), and a one-launch residual matvec
  for the attention output projection (`LUMEN_CUDA_BF16_WO_NR1`) that keeps
  the activation in F32. The Q8 split-clone pass also serves the
  converter-forced Q8 GDN `ssm_out` tensors on BF16 models.
- **Fused GDN phase-1/2/3 under F64 recurrence.** A twin of the fused
  conv+gates+L2-norm decode kernel whose normalization accumulates in F64,
  bit-identical to the previous three-launch chain, re-enabling the fusion in
  F64-recurrence mode.
- `LUMEN_CUDA_PROFILE_ATTN_LEAF` diagnostic: per-sub-stage bracketing of the
  full-attention block under the existing profiler.

Quality, sampling, determinism, and tool-calling gates pass on this build for
Q4/Q8/BF16; the Q4 route is byte-identical to the v0.9.0 certified baseline.

## [0.9.0] — 2026-08-18

### Added

- **Source-fidelity conversion** (`LUMEN_CONVERT_SOURCE_FIDELITY=1`). The
  converter preserves tensors in the exact format the source GGUF stores —
  Q6_K output head, K-quant `ssm_out` (Q5_K in Q4_0-preset files), Q4_1
  layer tensors, and F32 GDN `ssm_alpha`/`ssm_beta` gates — instead of
  requantizing them, and the CUDA runtime serves each of these formats
  natively (dedicated split-plane dp4a kernels for the Q6_K head and Q5_K
  `ssm_out`, a Q4_1 dp4a kernel with exact min-term handling, and a banked
  F32 gates kernel that keeps the fused GDN projection route). Per-route
  fall-back switches are documented in `docs/environment-variables.md`.
  Artifacts without these formats dispatch byte-identically to v0.8.0; the
  keeps are excluded on the Metal target.

### Fixed

- **Q6_K dequantization band order.** Both host Q6_K dequant
  implementations read two of the four bands per 128-element half in the
  wrong order relative to the ggml reference — every artifact whose
  `output.weight` was requantized from a Q6_K source (all Q4_0-preset
  conversions, CUDA and Metal targets) shipped an output head with
  misassembled weights. Fixed in both copies with new permutation-sensitive
  reference tests (the prior uniform-block tests could not detect ordering
  errors). **Affected artifacts should be reconverted**; greedy
  determinism baselines for those cells are re-established.
- The CLI and server raw-head allow-lists now admit a Q6_K output head on
  the CUDA backend, and the weight providers recognize it by header quant
  (previously the raw head was silently dropped and misinterpreted).
- The Q4_1 host dequantization used pairwise nibble order instead of ggml's
  de-interleaved layout (dormant until source fidelity made it
  load-bearing).

### Validation

- Full production checklist on the release build: unit suites, quality,
  sampling, determinism (50/50 byte-identical greedy), GQ-014 multi-turn,
  and tool-calling gates pass for the new and existing artifacts; decode
  throughput at parity with v0.8.0.

## [0.8.0] — 2026-08-17

### Changed

- **CUDA FFN decode tail restructuring** (dense GDN models). The down
  projection folds its residual into its own store and writes the layer
  output buffer directly — eliding the separate residual-add launch and the
  per-layer commit copy — and the gate/up projections issue as one banked
  launch off their shared quantized input. ≈ +4% decode wall on
  Qwen3.8-27B Q4_0 and ≈ +2% on Q8_0 (A100). Byte-identical to the v0.7.0
  certified baselines (determinism-hash equality at n=50 on both 27B
  quants; Qwen3.5-9B and the MoE model verified byte-identical end to end;
  quality, sampling, tool-calling and KV-cache-equivalence gates pass; 1-hour
  server soak clean). Both changes carry documented `=0` kill-switches
  respecting `LUMEN_CUDA_LEGACY_DEFAULTS` (see
  `docs/environment-variables.md`).
- Layer-output placement on the CUDA decode path is now a typed contract
  shared by all callers, fixing a pre-existing stale-read on the public
  layer-compute path (dense layers whose result had not been committed could
  be read back one layer stale).
- A one-shot verbose route census names the FFN down-projection dispatch
  branch actually taken (`LUMEN_CUDA_VERBOSE=1`), making dispatch-level
  changes verifiable against the live route.

## [0.7.0] — 2026-08-17

### Changed

- **CUDA decode performance round for the dense GDN models** (Qwen3.8-27B /
  Qwen3.6-27B; Qwen3.5-9B unaffected and verified byte-identical). The
  per-token launch chain shrinks on both the GDN and full-attention
  sections: the GDN prep launches fuse into one kernel, the norm-gate emits
  its own quantized blocks, the residual add folds into the output
  projection, the qkv+gate / alpha+beta / attention wq+wk+wv projections
  each issue as one banked launch off their shared quantized input, the
  six-launch attention prep chain (deinterleave, per-head norms, RoPE, K/V
  appends) fuses into one kernel, and the greedy argmax goes two-phase.
  ≈ +3% decode wall on 27B Q4/Q8. Every route is byte-identical to the
  v0.6.0 certified baselines (determinism-hash equality at n=50, golden
  continuity, quality gates on all five validated cells) and each
  optimization has a documented `=0` kill-switch respecting
  `LUMEN_CUDA_LEGACY_DEFAULTS` (see `docs/environment-variables.md`).
- The full-attention sigmoid gate runs in place unconditionally, removing a
  temp-buffer write and a device copy per full-attention layer.

### Removed

- Experimental probe surface that measured flat or negative (kernel
  variants, an unreachable dispatch path, and instrumentation hooks whose
  target kernels no longer run under shipping defaults), after an
  adversarial two-reviewer evaluation. Implementations remain available
  under `probe/*` git tags.

## [0.6.0] — 2026-08-15

### Added

- **Qwen3.8-27B day-zero support** (`qwen3.8-27b`, Q8_0 / Q4_0 / BF16). The
  model ships the same `qwen35` (GatedDeltaNet, dense) GGUF architecture and
  shapes as Qwen3.6-27B, so all existing 27B kernels and optimizations apply
  directly. The revised Qwen3.8 chat template (`reasoning_effort` system
  preamble, `preserve_thinking`, tojson argument serialization) renders
  byte-identical to HuggingFace's `render_jinja_template` across a 58-shape
  conformance corpus (fixtures + test included). Validated end-to-end on both
  backends: quality suites, DET-001 byte-determinism (50/50 on all five
  runnable cells), multi-turn GQ-014 (8/8 with replay determinism and
  cold-respawn cache-equivalence), and the native tool-calling battery.
  Decode vs llama.cpp b10032 on identical weights: Metal Q4 1.30× / Q8 1.15×
  (M3 Ultra), CUDA Q4 0.93× / Q8 1.02× (A100), BF16 0.87× (H100).
  *(2026-08-29 correction: the Metal Q8 1.15× is withdrawn pending
  re-measurement — see docs/support.md.)*
- `ComputeBackend::reconcile_speculative_tail`: lets the session detect that
  a pipelined decode path already processed the trailing token device-side
  (Metal's lean greedy pipeline keeps one speculative command buffer in
  flight) so warm continuations advance the KV cursor instead of feeding the
  token twice.

### Fixed

- **Warm-session KV lag (all backends).** A completed generation left the
  final sampled token in the transcript without its forward pass
  (`kv.seq_len() == tokens.len() - 1`). A follow-up request that extended
  the session's exact token history then either failed with an HTTP 500
  (`prefill_from` start-position assert, batched path) or silently wrote
  every appended token one KV slot early, producing wrong output
  (short-suffix path). The session now reconciles the un-fed tail at every
  append entry — suffix prefill, warm `extend` (including the server's
  forced-`</think>` injection), and the macOS external-prefill path — and
  reports the repair in `processed_tokens` / prefill timing.
- GDN warm appends now advance token-by-token: the batched prefill resume
  does not continue live recurrent state (h_state / conv_state) mid-stream.
- A sampling-route switch over a live speculative pipeline (e.g. a greedy
  request followed by a temperature request reusing the same session) now
  cold-rebuilds instead of double-advancing GDN recurrent state.
- Quickstart accepted neither `qwen3.6-27b` nor `qwen3.8-27b`; both are now
  in the model catalog, name validation, and help text.

### Quality gates

- DD-SPAM assesses raw units first (unchanged strictness) and applies a
  bounded markdown-table-line exemption — 2–16 pipes per line with
  Unicode-aware cell content or an alignment row — only when the dominant
  unit is table scaffolding, fixing a false FAIL on a legitimate
  table-closing answer while adversarial glyph streams still fire.
- `window_detectors` windows keep their original 256/128 word membership but
  are sliced from the source text by character spans, preserving line
  structure for line-aware detectors.

## [0.5.0] — 2026-07-25

### Added

- **Native Qwen3.5 tool-calling.** The server renders the model's embedded chat
  template and parses its native `<function=…><parameter=…>` tool-call protocol
  (the legacy JSON-in-`<tool_call>` form is still accepted), on both the OpenAI
  (`/v1/chat/completions`) and Anthropic (`/v1/messages`) wire APIs, in default
  and thinking modes.
- OpenAI `stream_options.include_usage`: streaming chat completions emit a final
  usage chunk (prompt/completion token counts) before `[DONE]` when requested.

### Fixed

- Corrected a wrong long-prompt answer caused by low-precision attention scores:
  prefill attention now defaults to exact-F32 (QK^T and P@V). The change is
  decode-neutral — its cost is confined to prefill.
- Anthropic streaming now reports `stop_reason: "tool_use"` on tool-call turns.
- `/v1/completions` returns the decoded model text verbatim (it no longer strips
  tool-call blocks from the raw stream).
- `top_k=1` sampling breaks exact ties to the lowest-index token, matching greedy
  argmax.

### Performance

- CUDA and Metal decode-throughput optimizations across the dense, quantized, and
  MoE paths, plus a byte-identical duplicate-QKV-projection elimination.

### Removed

- Retired dead/no-op diagnostic environment flags and their unused kernels
  (env-flag surface cleanup).

## [0.4.0] — 2026-07-08

### Performance
- Metal decode fast-paths, now unconditional (no flags): two-pass tiled GPU argmax,
  fused attention bookend (deinterleave + norm + RoPE + KV-write in one dispatch),
  fused attention-output glue (gate + output projection + residual), row-interleaved
  dense-FFN gate/up kernel, and a vectorized BF16 decode matvec.
  Measured on M3 Ultra (Qwen3.5-9B): **+7% Q4_0 decode, +13% BF16 decode**,
  +8% long-context decode via a corrected flash-decode threshold (K ≤ 512 now uses
  the exact-MHA kernel, which is faster in that band).

### Fixed
- ThreadPool teardown lost-wakeup race that could hang process exit (and a latent
  use-after-free path when a worker raced a dying pool); test suite now runs with
  zero skips.
- Flash-decode threshold mistune that routed K ∈ [257, 512] contexts to the slower
  kernel.

## [0.3.0] — 2026-06-27

### Added

- `lumen-server` accepts the model as a positional `model:quant` argument (e.g. `lumen-server qwen3.5-9b:q4_0`).

### Changed

- CUDA Q4_0 single-stream decode is ~45% faster — Qwen3.5-9B Q4_0 reaches ~148 tok/s on A100 (**0.97× llama.cpp**, up from 0.64×). The Q4_0 split matvec uses a codegen-locked structure-of-arrays layout (word-load nibble streaming + load-hoist) that stays byte-identical to the reference path, and greedy decode computes the argmax on the GPU. Both are default-on; validated across all supported models × quants on greedy and sampling.
- The one-command installer UX was overhauled for smoother cross-platform setup.

## [0.2.0] — 2026-06-22

### Changed

- Metal Q4_0 decode is unified onto a single, sampling-correct path with the optimized matvec stack as the default (qmv projections, Q4_0 lm_head, projection fusion, concurrent dispatch, and a lean single-queue async pipeline). Greedy decode is byte-deterministic; temperature > 0 runs a GPU temperature sampler, falling back to the CPU sampler for sampling options it does not implement.

### Fixed

- Sampled (temperature > 0) Metal Q4_0 decode could produce degraded output under the previous experimental fast path. The matvec kernels now accumulate in f32 per block and the sampled path uses correct scale-type wiring, so sampled output is fluent and matches the CPU sampler.

### Removed

- The experimental `LUMEN_METAL_Q4_FAST_DECODE` flag (its optimized stack is now the default) and the superseded decode pipeline variants, plus unused feature getters and unreachable shaders.

## [0.1.0] — 2026-06-15

### Production-ready (2026-06-02)

CUDA (NVIDIA, compute capability 8.0+ — Ampere / Hopper; benchmarked on A100-80GB):

- Qwen3.5-9B dense at Q8_0 (**0.91× llama.cpp** decode), Q4_0 (0.64× llama.cpp), BF16 (**0.93–0.94× llama.cpp** decode) *(2026-08-26 correction: artifacts not retained; retained record — Q8 0.970×, Q4 0.979× on A100 co-located, BF16 0.726× on H100 in separate per-engine batteries)*
- Qwen3.5-MoE-35B-A3B at Q8_0 (0.584× llama.cpp), Q4_0 (0.674× llama.cpp), and **BF16 (0.902× llama.cpp, production-recommended)** *(2026-08-26 correction: these ratios have no retained measurement artifacts and the production recommendation is withdrawn — under the retained record BF16 is the lowest MoE ratio; the retained record is 0.567×/0.598× on A100 co-located and BF16 0.575× on H100 in separate per-engine batteries — see bench/RESULTS.md)*
- Validated end-to-end on the full models × quants matrix against llama.cpp

Metal (Apple Silicon, M-series; benchmarked on M3 Ultra):

- Qwen3.5-9B dense at Q8_0 (**0.98× llama.cpp** decode), Q4_0 (**1.17× llama.cpp** decode — beats llama.cpp), BF16 (0.83× llama.cpp decode)
- Qwen3.5-MoE-35B-A3B at Q8_0 + Q4_0 functional (sole provider on Apple Silicon — llama.cpp build 8680 cannot load this architecture; requires `LUMEN_METAL_MMAP_ONLY=1`)
- Validated end-to-end on the full models × quants matrix against llama.cpp

### Features

- Hybrid GDN linear-attention + dense FFN forward pass (L=32 layers, 24 GDN + 8 full-attention)
- MoE forward pass with top-K expert dispatch
- Flash Attention 2 prefill (CUDA, `LUMEN_CUDA_FA2_BLOCKSKIP=1`)
- Long-context decode beyond 40,950 tokens via tiled streaming-softmax (default-on as of `ATTN_DECODE_TILED_DEFAULT_THRESHOLD=0`)
- F16 KV cache (Metal); F32 KV cache (CUDA, CPU)
- Disk-persistent KV cache with eviction policy (`--kv-disk-dir`, `--kv-disk-space-mb`)
- Session save/resume with suffix-prefill cache (a cache-hit turn skips reprocessing the shared prefix; cache-reuse throughput is not part of the published benchmark suite)
- HTTP server (`lumen-server`) with OpenAI + Anthropic wire formats, SSE streaming, template-driven tool-call parser (v1 ships the Qwen3.5 `<tool_call>` marker pattern)
- Per-request reasoning / extended-thinking control (default OFF): OpenAI `enable_thinking` (+ vLLM `chat_template_kwargs.enable_thinking`) with `delta.reasoning_content`, Anthropic `thinking.type` with a `thinking` content block, CLI `--think`, and a separate `reasoning_budget` (distinct from `max_tokens`); `LUMEN_CHAT_ENABLE_THINKING` overrides the default (see `docs/server.md`)
- BPE tokenizer embedded in LBC v3 (no Python at runtime)
- GGUF → LBC converter supporting K-quants (Q4_K, Q5_K, Q6_K, Q2_K, Q3_K) and MXFP4 via dequant on import
- `Configuration precedence: CLI flag > env var > built-in default` documented end-to-end

### Known limitations

- Concurrent CLI bursts (≥4) per GPU are unsupported by design — use `lumen-server`
- Q8 / Q4 prefill × llama.cpp ratios are structurally below 1.0 on the current NVRTC compute_61 stack
- PURE-greedy long-form generation (≥512 tokens) deterministically loops — use `--temperature 0.7` or, on DENSE models, `--repetition-penalty 1.05 --repeat-last-n 64` (when omitted the server/CLI apply a model-aware penalty: 1.05 dense / 1.03 MoE — MoE must stay ≤ 1.03 or arithmetic corrupts)
- BF16 MoE-35B-A3B requires a dedicated 80 GB+ GPU (peak VRAM 72,475 MiB, measured on H100)
- `lumen-server` Authorization / CORS / per-request timeout are not implemented; deploy behind a reverse proxy
- BF16-dense / Q8-MoE / Q4-MoE on Metal require `LUMEN_METAL_MMAP_ONLY=1` (M3 Ultra 96 GB residency budget)

### History

For pre-`0.1.0` commit-level history see the git log. Notable cumulative work:

- Extensive optimization across the CUDA and Metal kernel paths
- Removed 1385 LoC of non-Qwen3.5 architecture support to focus the v1 surface
- Ten-configuration CUDA gold-standard validation against llama.cpp
- Production-readiness audit across 10 operational dimensions (2026-05-29)
- CUDA final validation (2026-06-02): full models × quants matrix verified on A100-80GB
- Metal final validation (2026-06-02): full models × quants matrix verified on M3 Ultra, head-to-head vs llama-bench build 8680

### Documentation

- Documentation pass (2026-06-02): added the `docs/` tree, `CONTRIBUTING.md`, `SECURITY.md`, and `CHANGELOG.md`; fixed README hero numbers and the vLLM prefill ratio (2.29× → 2.62×).

[unreleased]: https://github.com/faisalmumtaz89/Lumen/compare/v0.52.1...HEAD
[0.52.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.52.0...v0.52.1
[0.52.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.51.0...v0.52.0
[0.51.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.50.0...v0.51.0
[0.50.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.49.1...v0.50.0
[0.49.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.49.0...v0.49.1
[0.49.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.48.5...v0.49.0
[0.48.5]: https://github.com/faisalmumtaz89/Lumen/compare/v0.48.4...v0.48.5
[0.48.4]: https://github.com/faisalmumtaz89/Lumen/compare/v0.48.3...v0.48.4
[0.48.3]: https://github.com/faisalmumtaz89/Lumen/compare/v0.48.2...v0.48.3
[0.48.2]: https://github.com/faisalmumtaz89/Lumen/compare/v0.48.1...v0.48.2
[0.48.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.48.0...v0.48.1
[0.48.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.47.0...v0.48.0
[0.47.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.46.0...v0.47.0
[0.46.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.45.0...v0.46.0
[0.45.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.44.0...v0.45.0
[0.44.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.43.0...v0.44.0
[0.43.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.42.0...v0.43.0
[0.42.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.41.0...v0.42.0
[0.41.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.40.0...v0.41.0
[0.40.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.39.0...v0.40.0
[0.39.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.38.0...v0.39.0
[0.38.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.37.1...v0.38.0
[0.37.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.37.0...v0.37.1
[0.37.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.36.1...v0.37.0
[0.36.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.36.0...v0.36.1
[0.36.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.35.0...v0.36.0
[0.35.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.34.0...v0.35.0
[0.34.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.29.0...v0.30.0
[0.29.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/faisalmumtaz89/Lumen/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/faisalmumtaz89/Lumen/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/faisalmumtaz89/Lumen/releases/tag/v0.1.0
