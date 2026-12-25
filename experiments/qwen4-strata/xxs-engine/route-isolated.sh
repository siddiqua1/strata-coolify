set -eu
s=upstream/engine/src/kernels/bf16_gemv_parity.cpp
{ head -72 "$s"; echo 'int main() { int bad=0; cudaStream_t st1=nullptr; check(cudaStreamCreate(&st1), "stream"); if (!strata::kernels::route_and_plan_256x8_supported()) return 77;'; sed -n '405,556p' "$s"; echo 'cudaStreamDestroy(st1); return bad != 0; }'; } > route-only.cpp
sed -i "s/32, 33, 48, 63, 64/32/; s/max_wdiff > 1e-5f/std::memcmp(hwr.data(), hwg.data(), hwr.size() * sizeof(float)) != 0/" route-only.cpp
cd hip-build
ninja -t commands bf16_gemv_parity | grep -E ' -c .*/bf16_gemv_parity.cpp$| -o bf16_gemv_parity ' | sed -E 's@CMakeFiles/bf16_gemv_parity.dir/src/kernels/bf16_gemv_parity.cpp.o@../route-only.o@g;s@ -c .*/bf16_gemv_parity.cpp$@ -c ../route-only.cpp@;s@ -o bf16_gemv_parity @ -o ../route-only @' > ../route-link.sh
bash -e ../route-link.sh
cd ..
ROCR_VISIBLE_DEVICES=0 STRATA_GFX1100_ROUTE_PLAN=1 ./route-only
