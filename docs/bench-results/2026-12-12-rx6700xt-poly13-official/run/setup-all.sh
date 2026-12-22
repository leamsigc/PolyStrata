#!/bin/bash
# Phase 1 (no GPU, production untouched): data dirs + every setup.py run, poly.13 then poly.12. Downloads happen here, never during measured runs.
set -u
J=<job-dir>; P13=<poly13-dir>; P12=<poly12-dir>
mkdir -p $J/setup
lnk() { local dst=$1 src=$2; mkdir -p $dst; for f in $src/*.gguf; do b=$(basename $f); [ -e $dst/$b ] || ln -s "$(readlink -f $f)" $dst/$b; [ -e $f.done ] && [ ! -e $dst/$b.done ] && cp -p "$(readlink -f $f.done)" $dst/$b.done; done; }
# poly.13: qwen36/groot/inkling linked (pins match recorded hashes); qwen4: shard 2 linked (pin matches), shard 1 NOT linked (old file; setup downloads the pinned 12-07 file).
lnk $P13/data/models/qwen36-UD-Q4_K_M <path>
lnk $P13/data/models/groot-Q4_K_M <path>
rm -f $P13/data/models/groot-Q4_K_M/mmproj-*      # text only on AMD; setup decides
lnk $P13/data/models/inkling-UD-Q4_K_XL <path>
S2=<older-qwen4-files>/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
mkdir -p $P13/data/models/qwen4-UD-Q4_K_XL; ln -sfn $S2 $P13/data/models/qwen4-UD-Q4_K_XL/$(basename $S2); cp -p $S2.done $P13/data/models/qwen4-UD-Q4_K_XL/
# poly.12: add groot and inkling (qwen4 old file + qwen36 already linked)
lnk $P12/data/models/groot-Q4_K_M <path>; rm -f $P12/data/models/groot-Q4_K_M/mmproj-*
lnk $P12/data/models/inkling-UD-Q4_K_XL <path>
ls -laR $P13/data/models $P12/data/models > $J/setup/data-dirs-before.txt
sha256sum <older-qwen4-files>/*.done <older-qwen4-files>/*.gguf.done > $J/setup/prod-qwen4-marks.txt
for V in 13 12; do P=$(eval echo \$P$V); T=$P/upstream/terminal
  extra=""; [ $V = 12 ] && extra="STRATA_POLY_PREBUILT_URL=$P/pkg"
  for fm in qwen36:UD-Q4_K_M groot:Q4_K_M inkling:UD-Q4_K_XL qwen4:UD-Q4_K_XL; do f=${fm%%:*}; m=${fm#*:}; L=$J/setup/p$V-$f-$m.log
    echo "######## poly.$V $f $m $(date -u +%T)"
    (cd $T && env HOME=$P/home XDG_CONFIG_HOME=$P<path> XDG_DATA_HOME=$P<path> XDG_CACHE_HOME=$P<path> PYTHONDONTWRITEBYTECODE=1 $extra \
      .venv/bin/python -u setup.py --family $f --model $m --yes --no-start --data-dir $P/data --host 127.0.0.1 --port 8099) > $L 2>&1
    echo "exit $? $(date -u +%T)"; grep -E "\[ok\]|\[!\]|rror|refus|ownload|deleted|wrong" $L | head -14 | cut -c1-220
  done
  ls $T | grep -E "^(run|strata)-" > $J/setup/p$V-written.txt
done
ls -laR $P13/data/models $P12/data/models > $J/setup/data-dirs-after.txt
sha256sum <older-qwen4-files>/*.done | diff - <(sed -n 1,2p $J/setup/prod-qwen4-marks.txt) >/dev/null; ls -la <older-qwen4-files>/
df -h / | tail -1; echo "== setup-all done $(date -u +%T)"
