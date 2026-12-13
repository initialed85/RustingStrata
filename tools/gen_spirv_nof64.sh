#!/bin/sh
# Spike (macOS / MoltenVK): Apple GPUs have no shaderFloat64. Rebuild the kernels that use double with f32 instead
# (RoPE angles in f32, as llama.cpp Metal does; rcp_d as fdiv), keeping the push-constant layout: a `double ts`
# push constant is read as its uint64_t bits and converted. Output: src/vulkan/spv_nof64/<kernel>.spv.
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
cp "$root"/src/vulkan/shaders/* "$tmp/"
cd "$tmp"
out="$root/src/vulkan/spv_nof64"; rm -rf "$out"; mkdir -p "$out"
# common.glsl: rcp_d without double, plus the f64-bits -> f32 conversion.
sed -i "" -e "s|^float rcp_d(float a, float b) {.*|float rcp_d(float a, float b) { return fdiv(a, b); }\\
float f64_to_f32(uint64_t b) { int e = int((b >> 52) \& 0x7ffUL); if (e == 0) return 0.0; float r = ldexp(float((b \& 0xfffffffffffffUL) \| (1UL << 52)), e - 1075); return (b >> 63) != 0UL ? -r : r; }|" common.glsl
for f in qsa_pool.comp rms_norm.comp rope_neox.comp; do perl -pi -e "s/double ts;/uint64_t ts;/; s/\\bp\\.ts\\b/f64_to_f32(p.ts)/g" $f; done
perl -pi -e "s/\\bdouble\\b/float/g; s/([0-9])LF\\b/\\1/g" *.comp *.glsl
for spv in "$root"/src/vulkan/spv/*.spv; do
  n=$(basename "$spv" .spv)
  spirv-dis "$spv" | grep -q "OpCapability Float64" || continue
  glslc --target-env=vulkan1.3 -O -o "$out/$n.spv" "$n.comp"
  ! spirv-dis "$out/$n.spv" | grep -q "OpCapability Float64" || { echo "$n still uses Float64"; exit 1; }
  echo "$n"
done
