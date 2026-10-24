# MiniMax-M3.1-Flash on TensorFold Metal (M5 Ultra): state for the next session

Updated 2026-10-24 ~04:45 CDT. Local only: nothing pushed, no PR, no harness target, no public recipe yet.
Ornith is down on purpose (the user said leave it down); :8888 is empty. No server is running.

## Where things are
- **Engine:** `~/tf-checks/minimax`, branch `minimax-m3-main` (on origin/main 1705bf54 + Flint's moe_route commit).
  Family `zig/src/families/minimax_m3/` (config, weights, model, state, forward, backend, snapshot, dspark, dflash2),
  kernels `zig/kernels/metal/minimax_m3/` (glue, attention_nax, index_nax, experts, dspark, dflash2), host
  `zig/src/native/minimax_m3.zig`, test tool `tf-minimax-run` (`zig/tests/minimax_m3/run.zig`).
  Server changes: `zig/src/server/{reply_text,server,prompt,chat}.zig` (`<mm:think>` markers, thinking off appends
  `</mm:think>`) and `tool_minimax.zig` (MiniMax `]<]minimax[>[` tool calls rewritten as DSML). All commits are WIP.
- **Recipe (this folder):** `tools/convert.py` (nvfp4/mxfp8 to affine; per-layer widths; `--only dspark|dflash2`),
  `tools/requant_dense.py`, `tools/requant_study.py`, `tools/slice.py`, `tools/compare.py`, `tools/hf_check.py`
  (transformers' own model, N layers on CPU), `ref/model.py` (MLX reference; `MM_F32=1`, `MM_NVFP4=HF_DIR`,
  `MM_LAYERS`), `ref/dspark.py`. Venv `.venv` (mlx 0.32.4, torch, transformers dev). `logs/` is git-ignored.
- **Checkpoints:** source `~/models/MiniMax-M3.1-Flash-src` (rev 54e4e69d). Served:
  `~/models/MiniMax-M3.1-Flash-TF-mix34` (experts 4-bit g128 on layers 19-31,33,40,42-44,48-50,52,53,57-59, the rest
  3-bit g64 refit; attention/shared/dense/head 8-bit; DSpark and DFlash2 shards; 201.5 GiB). Faster variant
  `...-mix34-d4` (attention/shared/dense 4-bit). Older `...-TF-q3` (all 3-bit). DFlash2 source
  `~/models/MiniMax-M3.1-Flash-DFlash2` (incoai, rev ac07a7c1).

## Serve
```
cd ~/tf-checks/minimax && ~/tools/zig-0.17.0/zig build native -Dcpu=native   # libtfgrammar already in zig-out/native/lib
MINIMAX_LOAD_LIMIT_GB=226 ./zig-out/native/bin/tensorfold-native serve ~/models/MiniMax-M3.1-Flash-TF-mix34 \
  --host 127.0.0.1 --port 8897 --parallel 1 --context 16384 --prompt-cache-gib 4 --vision
```
Long context (256k): `MINIMAX_KV_CACHE=int8 ... serve ~/models/MiniMax-M3.1-Flash-TF-mix256k --context 262144 --vision`
(19.6 GiB of caches; mix256k = q3 shards + mix34's 4-bit experts on layers 22, 24, 59, symlinks, 189.2 GiB on disk).
DFlash2 drafts by default; `MINIMAX_DRAFTER=dspark` uses the release's DSpark head; `MM_DRAFT_TRACE=1` traces rounds.
One model copy at a time on this Mac (the reference in MLX also holds ~200 GiB: never run it beside a server).

## Verified
- Engine = transformers' math (4-layer HF check KL <= 0.005); full model native vs MLX ref KL 0.015 (the ref's own
  bf16 noise is larger). This release predicts raw text poorly in every implementation (HF, ref, engine agree).
- Drafted == plain token for token (DSpark and DFlash2), windows == one-row steps bit for bit, 2 streams == solo,
  29k needle found, tools (plain/stream/required), json_schema, thinking on/off.
- Images (--vision, commit 7ea084f6): tower = transformers' (tools/vision_ref.py vs tf-minimax-vision: rel err 0.030
  to fp32, torch bf16 0.039), 86 ms for 540 tokens; chat API reads shapes/colours/text, two images a prompt work;
  replies identical cache on/off and drafted/plain. 576 tokens an image (672x672, the release processor's cap); each
  image its own tower pass. JPEG/WebP refused here until libjpeg-turbo 3.1.4.1 / libwebp 1.6.0 are built on the Mac.
- int8 cache (commit 81475db3, MINIMAX_KV_CACHE=int8; bf16 stays the default and byte-identical): 1312 B a token a
  layer vs 2304; windows == one-row steps under it. 1024-row check vs the NVFP4 reference (c-nv.npy, p1kc.json), today's
  engine: mix34 bf16 0.246 KL / 81.1% top-1, mix34 int8 0.250 / 80.0%, mix256k bf16 0.301 / 78.3%, mix256k int8
  0.284 / 78.2%, q3 int8 0.300 / 77.3% (the kept 0.279/0.304 are an older engine's).
- 256k served (mix256k, int8, images, DFlash2): needle found at 103,770 tokens (156 s prompt) and 251,713 tokens (545 s,
  462 tok/s; decode 45 tok/s drafted). At 251k the Mac showed 212 GiB wired, ~4 GiB free: the 226 GB limit's edge.
- Prompt path: tiled router reverted (changed picks); prompt chunks vs 16-row windows agree as closely as either does
  with the reference over 46 rows (one near-flat row, 1663 of logs/chk/p3kc, differs).
- Quality vs NVFP4 reference (KL, top-1): q3 0.304/76.8%, mix34 0.279/81.1%, mix34-d4 0.360/76.7%.

## Speed (single stream, greedy, served)
mix34: plain 43 tok/s, drafted code ~49-52, prose ~48. mix34-d4: plain 53, drafted code 66, prose 53.
Prompt ~1150 tok/s at 16k warm (14.2 s); 29k cold 33 s. Per extra verify row ~7.5 ms (4 new experts), draft pass ~8 ms.

## Shipping (user: "ship both, make int8 the default"; "publish both" and quality runs approved, thinking off)
- int8 cache is the default (c32d30c4); MINIMAX_KV_CACHE=bf16 opts out (byte-identical to before). mix34 + images at
  int8: 68,352-token window under the 226 GB limit; mix256k: 262,144.
- Review branch `minimax-m3` (squashed: moe_route 2e7ec04a, server 847c060d, family da75eb49; tree == minimax-m3-main,
  WIP history kept as minimax-m3-wip). CI steps pass locally (fmt, test, kernel contract, golden, security, lean 0 new).
  Not pushed. Flint's PR #1177 (moe_route) still open.
- HF: BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34 and -mix256k are PUBLIC (private storage limit forced it) with cards
  from cards/*.md; upload-large-folder running (log logs/hf-upload.log). Pin their revisions in mac/config.py VARIANTS.
- Recipe launcher: mac/ (download, build incl. libjpeg-turbo 3.1.4.1 + libwebp 1.6.0, up/down, launchd), recipe.toml.
  JPEG/WebP built in ~/src and copied to zig-out/native/lib (PNG, JPEG, WebP answers verified).
- Harness targets minimax-m31-mix34-m5 / minimax-m31-mix256k-m5 (+ .local.toml). Leaderboard build ~/tf-checks/minimax-suite.
  HF uploads done (revisions pinned in mac/config.py). mix34 runs so far (runs/minimax-m31-mix34-m5/): speed
  20261023-205238 (drafted: 1 stream 42.1/65.9/47.5/56.8, 2 streams 49.7/65.8/53.9/76.1; turns resumed == again),
  plain mlx-speed (1: 43.4/43.3/43.4/43.5, 2: 62.2/61.6/61.8/62.1; the 4-stream row queues past parallel 2: not
  quoted), structured 18/18 + drafted == plain 12/12, tools 5/5 after 39746b53 (named tool_choice repeated calls in
  the generic JSON form: now MiniMax's own markup via xgrammar minimax_m3_xml). Next: dsv41-quality-off (running),
  prefill-64k (new plan), then all of it on mix256k, leaderboard x2, README, stats commit, review report.
  Never start a server while another is shutting down (wait for no tensorfold-native process).

Tried and dropped: wide-MB dense row kernels (register spill, 236 ms at 8 rows), SwiGLU folded into down projections
(recomputed per tile, slower), concurrent encoder with barriers (encode cost cancels the GPU gain).

## 2026-10-24: everything measured, waiting on the user's go
- Engine rebased: branch `minimax-m3-rebased` at 904432fc (4 commits on origin/main 1715ccee; tip amended for a
  lean comment). `minimax-m3` (f4657d5d) is the same on the old base. CI steps pass on both. Not pushed.
- Harness runs (all kept, raw in evidence/): mix34 + mix256k speed, mlx-speed, structured, quality-off, prefill
  (mix256k) / prefill-64k (mix34); quick on the rebased build (all pass but `urls`: image URLs are off without
  --vision-urls; README says data URLs only). IFEval 86/150 on both is the model (long replies + format misses).
- README written (no PENDING but the PR link and leaderboard lines). `python3 -m mac build/up/chat/down` checked from a
  clean cache. recipe.toml pins 904432fc. Leaderboard build ~/tf-checks/minimax-suite = 904432fc + suite commit.
- Waiting on the user: push engine branch + PR, publish recipe (fresh history without AGENTS.md), leaderboard x2,
  harness stats commit, HF card status line.
