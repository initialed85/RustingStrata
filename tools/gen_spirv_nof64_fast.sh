#!/bin/sh
# Fast f32 variants of the kernels that use double, for Apple GPUs through MoltenVK (which have no shaderFloat64).
# Same push-constant layout as the accurate *_nofp64.spv pair (TS_T stays vec2), but trig/rcp run in plain f32.
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/src/vulkan/shaders"
out="$root/src/vulkan/spv_nof64"
mkdir -p "$out"
for n in attn_merge hc_mix ink_clip kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rope_neox situ_q vit_rope; do
    glslc --target-env=vulkan1.3 -O -DNO_FP64 -DNO_FP64_FAST -o "$out/$n.spv" "$n.comp"
    ! spirv-dis "$out/$n.spv" | grep -q "OpCapability Float64" || { echo "$n still uses Float64"; exit 1; }
done
