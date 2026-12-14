# KV-state handoff between servers (Mac M2 Max ⇄ Linux RX 9070 XT)

Branch `kv-handoff` (on `vk-apple-decode`). A long context prefilled on one server is moved to another as a file
and the next chat request there starts from it, so the second server skips the prefill. The use case is a Mac that
builds a compacted context while the Linux box serves agents: the Linux box gets the context without spending its
GPU on the prefill.

Model: Qwen4-35B-A3B UD-Q3_K_XL (Gated DeltaNet + full attention, MoE, MTP head), `--k q8 --v q4` on both machines.

## What was built

### A state file that refuses what it cannot load

The prompt-state file (`--prompt-cache`, `POST /slots/{id}?action=save|restore`, and the new `/v1/state` routes) is
format 2: `STRATAPC`, `u32 2`, a length-prefixed JSON header, then the states as before. The header names
(`src/gpu_model/state_file.rs`):

- `kv_k`, `kv_v`: the KV cache types. q4 and turbo4 rows are the same size, so a format 1 file of one loaded into
  the other as garbage.
- `build`: crate version + git commit (`build.rs`, `-dirty` for a modified tree).
- `weights`: a fingerprint of the GGUF (every tensor's name, type, shape, offset, and its first 256 bytes; it catches
  a same-size re-upload).
- `parts`: each model part's buffers by role (`delta.conv.N`, `delta.rec.N`, `attn.N.k`, `mtp.x`, `ple`, `qsa`, ...)
  with their sizes: whole bytes for the recurrent/conv/ring buffers, bytes per token for KV rows, so the header does
  not depend on `--ctx`.
- Each state keeps its token ids, as before.

Refused with a message that says why (unit tests in `state_file.rs` for each, and an end-to-end test
`gpu_model::tests::state_handoff_round_trip`):

| Mismatch | Error starts with |
|---|---|
| format 1 file (no KV types or build; two builds wrote different layouts as "version 1") | `a format 1 state file: ...` |
| another format | `state file format N, this build reads format 2` |
| KV types | `KV cache types differ: the file was written with --k q4 --v q4, this server runs --k q8 --v q4` |
| weights | `model weights differ: ...` |
| build | `written by build 1.8.2+abc, this is build 1.8.2+def ...` (`STRATA_STATE_ANY_BUILD=1` accepts another build whose layout matches) |
| part count, a missing/extra/resized layer buffer | `part 0 buffer attn.3.k: 272 bytes per token in the file, 136 here ...` |
| truncated / not a state file | `state file cut off in buffer ...` / `not a prompt state file` |

The backend is not checked, on purpose: a HIP state loads on Vulkan/MoltenVK and the other way round.

The draft head is the one tolerated difference, because the Mac runs `--mtp 1` and the Linux box `--mtp 0`
(`--parallel 4` rules MTP out). A file written without the head loads into a model with one with the head's buffers
(`mtp.x`, `mtp.k`, `mtp.v`) zeroed: MTP drafts for that prefix start cold and are verified as always, so the output
is unaffected. A file with the head loads into a model without one with those buffers dropped (lossless for the main
model). The server logs `state file: 3 draft-head buffer(s) zeroed or dropped`.

The build is part of the header, so a new binary refuses the previous binary's `--prompt-cache` file. A file whose
only difference is the build is renamed to `<file>.build-<old build>` at start and the cache starts empty (else warm
start would stay off until someone moved it); a file of another model is still left alone. Format 1 files (every
build before this one) are refused and were moved aside by hand on both boxes. Both ends of a handoff must run
binaries built from the same commit, docs-only commits included.

### HTTP API (same API key as the chat routes)

A key sees and imports only its own states (the owner is the key, as for cached prompts); the admin key
(`--api-key`) sees all of them. Both boxes run `--api-key Password1`, so everything below is owner 0.

| Route | What it does |
|---|---|
| `POST /v1/state/prefill` | Body: a chat request (`messages`, `tools`, `reasoning_effort`, ...) or `{"tokens": [...]}`. Prefills without generating, parks the state, returns `id`, `tokens`, `reused`, `bytes`, timings. While every slot is held it waits in the queue (behind the chats queued before it, prefills oldest first) rather than being refused; a client that disconnects while waiting is dropped. Under `--parallel` `timings.total_ms` includes the wait; with one slot requests are served one at a time and the wait is not timed. |
| `GET /v1/state` | The parked states: `id`, `tokens`, `bytes`, `owner`, `shared`, plus `cache_ram` and `used`. |
| `GET /v1/state/{id}` | Streams the state as a file (`application/octet-stream`, `X-Strata-Tokens`). |
| `POST /v1/state/import` | Body: a state file (`Content-Type: application/octet-stream`). Checks the header and parks the state; no slot is touched. 409 with the reason when refused. Up to 8 GB and an hour per upload with a valid key (other routes keep the 8 MiB / 120 s limits). |
| `POST /v1/state/{id}/push` | `{"to": "http://host:8088", "api_key": "..."}`: sends the state straight to another server's import and returns its answer and the transfer time. |

Downloads and pushes run on their own thread once the file is written (~250 ms for 400 MB), so a one-slot server
keeps answering chats during a long transfer.

An imported or prefilled state is parked as a shared prefix: the next chat request whose history starts with exactly
its tokens takes a copy of it (the existing full-match reuse in `cache_begin`; no partial reuse on hybrids), so it
keeps serving every conversation that continues it until it is evicted.

### The prefix `/prefill` parks is the one the next request repeats

`/v1/chat/completions` keeps the state after its history (the messages rendered without the generation prompt) and
only if the prompt starts with it. `/prefill` renders the messages the same way and also renders them plus one more
user turn (`Template::handoff_texts`), tokenises both, and parks the longest common prefix. Where they differ it says
so (`trimmed`, `note` in the answer). Two things to know, both covered by `chat::qwen4_tests::qwen4_handoff_prefix_is_the_next_request_prefix`:

- **Reasoning effort** goes into Qwen4's first system line: prefill with the `reasoning_effort` the chat requests
  will use, or nothing matches.
- **A final assistant reply with reasoning** loses that reasoning once a user turn follows (without
  `preserve_thinking`), so the parked prefix stops at that reply's `<think>`. End a compacted context with a user
  turn, or an assistant turn without reasoning, and everything is reused.

The demo checks the token level end to end: the warm request's `cached_tokens` equals the parked token count.

### Histories with images (branch `kv-handoff-images`)

`/v1/state/prefill` takes a chat request whose messages hold images (a Pi session with screenshots). It expands them as
`/v1/chat/completions` does (`build_image_prompt`, the projector's grid per image), encodes the images in the parked
prefix (the answer has `images` and `timings.encode_ms`) and prefills through `prefill_image_with`, the image chat path,
with `keep` at the prefix. The parked state's ids are the image prompt's cache keys (`Prompt::cache_keys`: each image's
first row carries a hash of its source), so the chat request that continues the history with the same images starts
from it. Two things changed for that to hold across servers:

- **Image keys no longer depend on the machine.** They hashed the projector's path with `DefaultHasher`; the boxes
  keep the same `mmproj-F16.gguf` in different places (and build with different Rust versions), so an imported state
  never matched. A key is now FNV-1a of the projector's weights fingerprint (as the state header fingerprints the
  model) and the image source (the data URL). The state format stays 2: a file whose keys another build computed
  differently can only miss, never match the wrong image.
- **A state parked with the draft head aside** (an image prompt sets MTP aside, so on the Mac its state has no head
  buffers) is written under a header without the head's roles even after the head is back (`header_for`); the
  importer zeroes them where the model has a head, as for a Linux file. The prompt cache file holds the newest states
  of one shape, so an image state beside head states no longer makes the file unreadable.

M-RoPE positions are not stored: they follow from the ids and the grids, and each text run's RoPE offset is set from
the request's own positions after the parked rows are restored.

Measured on the Mac (4c88c1d, synthetic history: system, a ~1,000-token summary with a 1280x800 screenshot, an
acknowledgement; `reasoning_effort` off):

| | |
|---|---:|
| Parked prefix | 2,012 tokens, of them 1,000 image rows (40x25) |
| Encode the screenshot (mmproj F16, MoltenVK) | 5.9 s (4.6 s in a second process) |
| Prefill and park (`--mtp 1`) | 13.4 s; state file 82.4 MB, no MTP buffers |
| Import into a `--parallel 4 --mtp 0` instance (the Linux settings) | 42 ms |
| Continuation there (same image, one more user turn) | 2,012 of 2,036 tokens cached; same reply as on the source |
| Continuation on the source itself | 2,012 of 2,036 cached, TTFT 0.69 s |

Under `--parallel` the continuation still encodes the image once (the slot runner does not ask the parked states which
image rows it holds, so `encode_images_for` only skips images already in its own image cache): 4.6 s on the Mac, and
the first continuation's `prompt_ms` includes it.

### Memory and eviction

Imported and prefilled states are ordinary parked states under `--cache-ram` (Linux 32 GB, Mac 8 GB):

- Parking one evicts the least recently parked states until the total fits; the import answer reports `evicted`.
  Each reuse of a shared prefix moves it to the front.
- A state larger than all of `--cache-ram` is refused (409 `the state needs N MB, more than all of --cache-ram`),
  rather than evicting everything.
- With `--prompt-cache`, the four most recent parked states (imports included) are written to the cache file, so an
  imported context survives a restart of the same build.
- Size: a fixed ~67 MB (the DeltaNet recurrent and conv states, rings) plus ~9.6 KB per token on Linux and ~10.4 KB
  on the Mac (its MTP layer's KV rows). 34k tokens = 377-404 MiB; a full 131k context would be about 1.3 GB.

## Results

`tools/kv_handoff_demo.py --src <prefills> --dst <answers>`: a cold reference on the destination (context A), then
the source prefills context B (the same text with another nonce), pushes it, and the destination answers context B
plus the same new user turn. Greedy, `reasoning_effort` off, 60 tokens. The context is the repo's docs as a
"compacted summary" (system + user summary + short assistant acknowledgement).

| | Mac → Linux | Linux → Mac |
|---|---:|---:|
| Context (prefix parked) | 34,218 tokens (90k characters) | 27,509 tokens (70k characters) |
| Source prefill (`/v1/state/prefill`) | 137.2 s on the Mac (249 tok/s) | 15.2 s on Linux (1811 tok/s) |
| State file | 424 MB (with the MTP buffers) | 331 MB (no MTP buffers) |
| Transfer (push over the Mac's Wi-Fi) | 499 s (0.8 MB/s) | 548 s (0.6 MB/s) |
| Import on the destination | 593 ms (MTP buffers dropped) | 181 ms (MTP buffers zeroed) |
| **Destination TTFT, cold** | **19.74 s** (34,255 tokens, 13 cached) | **103.82 s** (27,547 tokens, 13 cached) |
| **Destination TTFT, from the import** | **1.34 s** (34,218 of 34,254 cached) | **2.38 s** (27,509 of 27,547 cached) |
| Reply | coherent, the same answer as the cold run | coherent, the same facts as the cold run |
| Destination decode | 86.7 tok/s (cold 86.8) | 31.2 tok/s, MTP 71% accepted (cold 31.8, 77%) |

- The handoff works in both directions across backends (HIP with host KV ⇄ Vulkan/MoltenVK), with the DeltaNet
  states carried over; the warm replies are coherent and match the cold ones in substance.
- The destination's prompt work drops to the new turn: 19.7 s → 1.3 s on Linux for 34k tokens, 104 s → 2.4 s on
  the Mac for 27.5k. What is left is copying the parked state into a slot and the ~40 new tokens.
- Zeroed MTP buffers on the Mac (the Linux state has none) cost little: 71% of drafts accepted against 77% cold, and
  the same decode speed. The head's own recent rows refill as it decodes.
- The Mac → Linux question asked about a doc that was cut off from the context; both the cold and the warm reply
  said so in the same words, which is the coherence check. The demo now asks about text it sends.
- Over this Wi-Fi link the transfer, not the prefill, is the cost: 0.8 MB/s here (1.3 MB/s in the earlier manual
  test). A Mac → Linux handoff only pays when the Linux box's GPU time matters more than the minutes of transfer, or
  on a wired link (at 100 MB/s, 424 MB is about 4 s).

## Using it

```sh
K='Authorization: Bearer Password1'
# On the Mac: prefill a compacted context (same messages and reasoning_effort the chat will send)
curl -s http://192.168.137.111:8088/v1/state/prefill -H "$K" -H 'Content-Type: application/json' \
  -d '{"messages": [...], "reasoning_effort": "high"}'          # -> {"id": "86e3f7df2749b56c", "tokens": 34218, ...}
# Ship it to the Linux box (server to server)
curl -s http://192.168.137.111:8088/v1/state/86e3f7df2749b56c/push -H "$K" -H 'Content-Type: application/json' \
  -d '{"to": "http://192.168.11.128:8088", "api_key": "Password1"}'
# Or by hand: download, then import
curl -s http://192.168.137.111:8088/v1/state/86e3f7df2749b56c -H "$K" -o ctx.strata
curl -s http://192.168.11.128:8088/v1/state/import -H "$K" -H 'Content-Type: application/octet-stream' --data-binary @ctx.strata
# What is parked where
curl -s http://192.168.11.128:8088/v1/state -H "$K"
```

Then send the same messages plus the new user turn to `/v1/chat/completions` on the destination: the log shows
`prompt=N tok (M cached)` with M the parked token count.

## Deployed (13 Dec)

Both live servers run `a64dd50` (`1.8.2+a64dd50d54` in the state headers) with their usual flags; a 3k-token
Mac → Linux handoff on these binaries hit in full (3,023 of 3,023, TTFT 0.49 s).

- **Linux** (tmux `0:0.2`, `~/Projects/Home/rustingstrata/run-rustingstrata.sh`, `target/release/rustingstrata` of
  `~/src/RustingStrata` on `kv-handoff`). Rollback: `STRATA_BIN=~/.local/share/rusting_strata/bin/rustingstrata.02ca289`
  (the previous binary) and `prompt-cache.v1-02ca289` back to `prompt-cache`, or `run-rustingstrata.sh.bak-02ca289`.
- **Mac** (tmux session `rustingstrata`, now `~/rustingstrata-live/run-rustingstrata.sh`, binary
  `~/.local/share/rusting_strata/bin/rustingstrata.a64dd50`). Rollback:
  `STRATA_BIN=~/.local/share/rusting_strata/bin/rustingstrata.eddc2d5` and `prompt-cache.v1-eddc2d5` back to
  `prompt-cache`, or `run-rustingstrata.sh.bak-eddc2d5`.

## Not done

- Partial-prefix reuse on hybrids (unsound; the recurrent state is only valid at its exact position).
- Deciding when to compact and ship (the agent-side extension).
- Compressing the transfer: the KV rows are already quantised; a pull mode for a destination that can reach the
  source but not the other way round.
