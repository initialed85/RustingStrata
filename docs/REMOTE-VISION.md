# Remote still-image encoding

Use the same RustingStrata commit on the chat host and the encoder host. The
encoder accepts image bytes and returns projector features as little-endian
fp16 with a 12-byte header containing grid width, grid height, and row width
as little-endian u32 values. Chat and state-prefill use those same grid
dimensions for image prompt layout and RoPE positions.

On the encoder host, set `STRATA_VISION_KEY` from a local secret source and
run `rustingstrata vision-fingerprint --projector <file>` to obtain the
projector ID. Run `rustingstrata vision-encode --listen <LAN-address>:8089
--projector <file> --vulkan` under a service supervisor. The separate process
has its own request queue and competes with concurrent chat or compaction for
the Mac's GPU and unified memory. Protect the LAN listener and authenticate
every request. Use HTTPS through a trusted proxy if the link requires
transport encryption.

On the chat host, set `STRATA_VISION_REMOTE` to the encoder's base URL,
`STRATA_VISION_FINGERPRINT` to the projector ID and `STRATA_VISION_KEY` to
the matching secret. Set matching `STRATA_IMAGE_MIN_TOKENS` and
`STRATA_IMAGE_MAX_TOKENS` overrides on both hosts if used. A mismatch returns
HTTP 409 from the encoder. The chat host's ordinary 512 MiB embedding cache
reuses results across turns. Image keys use the same projector ID and source
string as local encoding, so image-bearing state can still transfer.

Remote mode disables local projector discovery and accepts still images.
An uncached image produces an error if the encoder is unavailable.
`STRATA_VISION_TIMEOUT_SECS` controls the overall encoder HTTP request
timeout (default 45 seconds). The connection timeout is two seconds.

Before cutover, verify a real image through the normal client path, compare
prompt tokens and positions against local encoding, and compare embedding
values within fp16 tolerance. Verify image state handoff and repeat the encode
timing during a compaction. Keep the prior binaries and launcher configurations
paired for rollback.
