#!/usr/bin/env bash
# Checks that the testbenches catch real bugs: each mutant of the RTL must FAIL its test.
# Run from the tb folder: bash mutation_check.sh   (a mutant that hangs is stopped after 20 min and counts as caught)
set -uo pipefail
cd "$(dirname "$0")"
cp ../rtl/dmm_core.v /tmp/dmm_core.orig.v
cp ../rtl/quant_mlp.v /tmp/quant_mlp.orig.v
caught=0; total=0
try() {  # file sed-expression makefile
  local f=$1 expr=$2 mk=$3
  cp /tmp/$(basename $f .v).orig.v ../rtl/$f
  sed -i "$expr" ../rtl/$f
  if cmp -s /tmp/$(basename $f .v).orig.v ../rtl/$f; then echo "  mutant not applied: $expr"; return; fi
  total=$((total + 1))
  rm -rf sim_build_dmm sim_build_mlp
  if DMM_RESULTS=/tmp/mut_dmm.json MLP_RESULTS=/tmp/mut_mlp.json DMM_N_RANDOM=2 DMM_CHUNKS=2 DMM_CHUNK_STEPS=20 MLP_MAX_VECTORS=200 timeout 1200 make -f $mk > /tmp/mut.log 2>&1 \
     && grep -q "FAIL=0" /tmp/mut.log; then echo "  NOT caught: $f  $expr"; else echo "  caught:     $f  $expr"; caught=$((caught + 1)); fi
}
try dmm_core.v  's/(!unit \&\& (Tb <= Ta))/(!unit \&\& (Tb < Ta))/' Makefile.dmm
try dmm_core.v  's/(XL_INT + XF)) - 64.sd1;/(XL_INT + XF)) - 64'"'"'sd2;/' Makefile.dmm
try dmm_core.v  's/mx > (DVMAX <<< k)/mx >= (DVMAX <<< k)/' Makefile.dmm
try dmm_core.v  's/(cbm - GAMMA)/(cbm - GAMMA - 64'"'"'sd1)/' Makefile.dmm
try quant_mlp.v 's/>>> S;/>>> (S + 1);/' Makefile.mlp
try quant_mlp.v 's/acc <= sat(B2\[0\])/acc <= sat(B1[0])/' Makefile.mlp
try quant_mlp.v 's/(x > LIM - 1) ? (LIM - 1)/(x > LIM - 2) ? (LIM - 2)/' Makefile.mlp
cp /tmp/dmm_core.orig.v ../rtl/dmm_core.v
cp /tmp/quant_mlp.orig.v ../rtl/quant_mlp.v
rm -rf sim_build_dmm sim_build_mlp
echo "Mutants caught: $caught of $total"
