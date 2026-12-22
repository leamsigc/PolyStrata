#!/bin/bash
# REPEAT loads (Qwen4, strata_bench only) for: PolyStrata poly.12 vs poly.11 on the RX 6700 XT (gfx1031, 12 GB), Linux HIP rdna2 packages. Bench mode; production stays down (not restored here).
# Brief: the owner via the coordinator, 2026-12-07 ("bring it to poly 12, run the official check on the AMD package and the standard speed test").
# Order: P12-qwen4-q4kxl (with card-level package check), P12-qwen36-q4km, P11-qwen4-q4kxl, P11-qwen36-q4km.
# Per config: that version's setup.py (unedited, defaults only, no opt-in flags) writes the config; fresh load on 127.0.0.1:8099 with setup's run-*.sh;
# the expert profile is reset to the same saved snapshot (the #505 start copies) for both versions.
# Method (#505): A/ strata_bench --runs 3 --clients 2 --long; mirror x3 (2000,8000) + x3 24000; needle 32K 10/50/90; demo (5 fixed prompts, temp 0);
# needle ladder 8k,16k,32k,48k,60k at 10/50/90.
# Stop rules: crash (not loaded after a tool), OOM/HIP/segfault lines, MemAvailable < 4 GiB, garbage/empty output, disk guard.
# A load failure ends only that config. A tool timeout (90 min) or error ends only that tool.
set -u
J=<job-dir>; R=$J/results; U=<bench-unit>
P12=<poly12-dir>; P11=<poly11-dir>
W=<mirror-dir>   # mirror.py lives here (sha256 a78f4fe1..., same file as #505)
export PYTHONDONTWRITEBYTECODE=1
STOP=0; mkdir -p $R
log() { echo "$* $(date -u +%T)"; }
fail() { echo "$1" >> $R/FAILURES-raw.txt; log "$1"; }
memwatch() { ( while sleep 5; do m=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); echo "$(date -u +%T) $m" >> $1/memavail.txt
    if [ $m -lt 4096 ]; then echo "$(date -u +%T) MemAvailable $m MiB < 4096" > $1/LOWMEM.txt; systemctl stop $U 2>/dev/null; break; fi; done ) & MW=$!
  ( while sleep 2; do for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo "$(date -u +%T) $(cat $f)"; done >> $1/vram.txt; done ) & VW=$!; }
unwatch() { kill $MW $VW 2>/dev/null; }
tool() { local d=$1 name=$2 out=$3 url=$4; shift 4; log "== $(basename $d) $name"
  (cd $PT && timeout 5400 "$@") > $out 2>&1; local rc=$?; log "$name exit $rc"; echo "$name,$rc" >> $d/tools-index.csv
  [ $rc = 124 ] && fail "TIMEOUT $(basename $d): $name over 90 min (that tool stopped; job continues)"
  [ $rc != 0 ] && [ $rc != 124 ] && fail "NOTE $(basename $d): $name exit $rc (recorded; job continues)"
  curl -s -m 5 $url/health | grep -q '"loaded": true' || { fail "FAILED $(basename $d): server not loaded after $name (crash) (stop rule)"; STOP=1; return 1; }
  [ -f $d/LOWMEM.txt ] && { fail "FAILED $(basename $d): $(cat $d/LOWMEM.txt) (stop rule)"; STOP=1; return 1; }; return 0; }
methods() { local d=$1 url=$2
  tool $d strata_bench $d/A/strata_bench.txt $url $PPY -u tools/strata_bench.py --url $url --runs 3 --clients 2 --long --out $d/A || return
  for k in 1 2 3; do tool $d mirror-default-run$k $d/mirror/mirror-default-run$k.txt $url $PPY -u $W/mirror.py --url $url --mode bench --prompt-tokens 2000,8000 --json $d/mirror/mirror-default-run$k.json || return; done
  for k in 1 2 3; do tool $d mirror-24000-run$k $d/mirror/mirror-24000-run$k.txt $url $PPY -u $W/mirror.py --url $url --mode bench --prompt-tokens 24000 --json $d/mirror/mirror-24000-run$k.json || return; done
  tool $d needle $d/needle/needle.txt $url $PPY -u tools/needle_bench.py --url $url --out $d/needle/needle.json || return
  tool $d demo $d/demo/demo.txt $url $PPY -I $J/demo.py --url $url --prompts $J/demo/prompts.json --out $d/demo || return
  grep -q "^EMPTY_OR_ERROR: none" $d/demo/demo.txt || { fail "FAILED $(basename $d): demo replies empty/error ($(grep EMPTY_OR_ERROR $d/demo/demo.txt)) (garbage-output stop rule; check by hand)"; STOP=1; return; }
  tool $d needle-ladder $d/needle/ladder.txt $url $PPY -u tools/needle_bench.py --url $url --lengths 8k,16k,32k,48k,60k --depths 10,50,90 --out $d/needle/ladder.json || return; }
newd() { local d=$R/$1; mkdir -p $d/setup $d/A $d/mirror $d/needle $d/demo $d/journal $d/metrics; touch $d/.start; echo "$2" > $d/LABEL.txt; echo $d; }
errscan() { local d=$1; grep -i -E "out of memory|hipError|HIP error|segmentation|core dumped|oom-kill" $d/engine.log $d/setup/*.log $d/setup/*.txt $d/journal/*.txt 2>/dev/null | grep -v -i "no out of memory" | head -8 > $d/error-scan.txt
  [ -s $d/error-scan.txt ] && { fail "FAILED $(basename $d): OOM/HIP/crash line in logs (see error-scan.txt) (stop rule)"; STOP=1; }; }
pkgcheck() { local d=$1 E=$PT/engine-poly; mkdir -p $d/verify
  { echo "# poly.12 package verification after setup (no GPU use): $(date -u +%FT%TZ)"
    echo "BUILD.json: $(tr -d '\n ' < $E/BUILD.json)"
    echo "strata-poly sha256: $(sha256sum $E/strata-poly | cut -c1-64)"
    timeout 30 env LD_LIBRARY_PATH=$E/rocm/lib $E/strata-poly --help > /dev/null 2>&1; echo "strata-poly --help exit: $? (setup's poly_will_not_start accepts 0 or 2; that function is for the CUDA tarball, same check by hand for HIP)"
    echo "ldd missing libraries: $(LD_LIBRARY_PATH=$E/rocm/lib ldd $E/strata-poly | grep -c 'not found')"
    echo "strata-vision present: $([ -e $E/strata-vision ] && echo yes || echo no)"
    echo "glibc: $(ldd --version | head -1)"; } > $d/verify/package-check.txt 2>&1
  local X=$(mktemp -d); tar -xzf $P12/pkg/*.tar.gz -C $X; local top=$X; [ $(ls $X | wc -l) = 1 ] && [ -d $X/$(ls $X) ] && top=$X/$(ls $X)
  ( cd $top && find . -type f | sort | xargs sha256sum ) > $d/verify/asset-files.sha256
  ( cd $E && find . -type f | sort | xargs sha256sum ) > $d/verify/installed-files.sha256
  { echo "# installed engine-poly/ vs the verified tarball, file by file: $(date -u +%FT%TZ)"
    echo "tarball files: $(wc -l < $d/verify/asset-files.sha256)  installed files: $(wc -l < $d/verify/installed-files.sha256)"
    diff $d/verify/asset-files.sha256 $d/verify/installed-files.sha256 && echo "IDENTICAL" || echo "DIFFERENT (lines above)"; } > $d/verify/engine-vs-asset.txt 2>&1
  rm -rf $X; log "package check: $(tail -1 $d/verify/engine-vs-asset.txt)"; }
smoke() { local d=$1 url=$2 EL=$3; mkdir -p $d/verify
  { echo "# card-level package check, $(date -u +%FT%TZ), first load of the poly.12 rdna2 engine on a physical RX 6700 XT (gfx1031)"
    echo "engine: $(tr -d '\n ' < $PT/engine-poly/BUILD.json)"
    echo "health: $(curl -s -m5 $url/health)"
    echo "--- engine log, load lines:"; grep -E "engine started|loaded in|routed experts|HIP|hip|gfx|ROCm|device|VRAM pressure|expert cache|conversation cache" $EL | head -20
    echo "--- short chat (temperature 0, max_tokens 64, thinking off):"
    curl -s -m 120 $url/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
    echo; echo "--- error scan of the engine log so far:"; grep -i -E "out of memory|hipError|HIP error|segmentation|abort|fatal" $EL | head -5 || true
    echo "--- vision: $(grep -o '"vision":"[a-z]*"' $PT/engine-poly/BUILD.json)"; } > $d/verify/card-check.txt 2>&1
  grep -q '"content"' $d/verify/card-check.txt && log "card check: chat answered" || { fail "FAILED $(basename $d): card check chat gave no content (stop rule)"; STOP=1; }; }

# pconf VERSION-DIR NAME PACK LABEL setup-args...
pconf() { P=$1; local N=$2 PK=$3 L=$4; shift 4; PT=$P/upstream/terminal; PPY=$PT/.venv/bin/python
  [ $STOP = 1 ] && { log "skip $N (job stopped)"; return; }
  local d=$(newd $N "$L"); rm -f $PT/strata-*.json $PT/run-*.sh $PT/strata-*.log
  log "######## $N: $(basename $P) setup.py $*"
  (cd $PT && env HOME=$P/home XDG_CONFIG_HOME=$P<path> XDG_DATA_HOME=$P<path> XDG_CACHE_HOME=$P<path> STRATA_POLY_PREBUILT_URL=$P/pkg \
     $PPY -u setup.py "$@" --yes --no-start --data-dir $P/data --host 127.0.0.1 --port 8099) > $d/setup/setup-console.txt 2>&1
  log "setup exit $?"; cp $PT/strata-*.json $PT/run-*.sh $d/setup/ 2>/dev/null
  local CFG=$(ls $PT/run-*.sh 2>/dev/null | head -1); [ -z "$CFG" ] && { fail "FAILED $N: setup wrote no run script (no load)"; STOP=1; return; }
  [ "${PKG:-0}" = 1 ] && pkgcheck $d
  local PROF=$P/data/packs/$PK/expert-profile.txt; cp $J/profiles/$PK.txt $PROF; echo "$(date -u +%T) $N $(sha256sum $PROF | cut -c1-64)" >> $R/profile-resets.txt
  memwatch $d
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no -p Environment=HOME=$P/home -p Environment=PYTHONDONTWRITEBYTECODE=1 $CFG
  local ok=0; for i in $(seq 1 600); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && { ok=1; break; }; systemctl is-active -q $U || break; sleep 2; done
  if [ $ok = 0 ]; then fail "FAILED $N: did not reach health loaded (no load)"; STOP=1; else
    curl -s -m5 http://127.0.0.1:8099/health > $d/metrics/health.json; curl -s -m10 http://127.0.0.1:8099/metrics > $d/metrics/before.json
    cp $d/metrics/before.json $d/experts-at-load.txt
    [ "${SMOKE:-0}" = 1 ] && smoke $d http://127.0.0.1:8099 $(ls $PT/strata-*.log | head -1)
    [ $STOP = 0 ] && methods $d http://127.0.0.1:8099
    curl -s -m10 http://127.0.0.1:8099/metrics > $d/metrics/after.json; fi
  unwatch; local INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U
  journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $d/journal/server.txt 2>/dev/null
  journalctl --since "@$(stat -c %Y $d/.start)" -o short-iso --no-pager 2>/dev/null | grep -i -E "amdgpu|oom|hip|killed" > $d/journal/system.txt
  cp $PT/strata-*.log $d/engine.log 2>/dev/null; cp $PROF $d/setup/expert-profile-after.txt; rm -f $PT/strata-*.json $PT/run-*.sh $PT/strata-*.log
  errscan $d; log "== $N done (stop=$STOP)"; }
loadfail_ok() { local d=$1
  if [ $STOP = 1 ] && [ ! -s $d/tools-index.csv ] && [ ! -f $d/LOWMEM.txt ] && [ ! -f $d/verify/card-check.txt ]; then
    { echo "== engine.log tail"; tail -40 $d/engine.log 2>/dev/null; echo "== server journal tail"; tail -40 $d/journal/server.txt 2>/dev/null; } > $d/FAILURE-log-tail.txt
    fail "RESULT $(basename $d): did not load (load failure ends only this config; see FAILURE-log-tail.txt); job continues"; STOP=0; fi; }
gpuidle() { local v=0; for i in $(seq 1 90); do v=$(cat /sys/class/drm/card*/device/mem_info_vram_used | sort -n | tail -1)
    [ $v -lt 1073741824 ] && { log "GPU idle check: VRAM used $((v/1048576)) MiB"; echo "$(date -u +%T) $((v/1048576)) MiB" >> $R/gpu-idle-checks.txt; return 0; }; sleep 2; done
  fail "NOTE: VRAM not back to idle ($((v/1048576)) MiB after 180 s) before the next load"; }

# ---- start

# ---- repeat (coordinator, after the first export): Qwen4 only, strata_bench only, 2 more loads per version, alternating P11, P12, P11, P12.
# Same setup defaults, same #505 profile snapshot copied fresh before each load, VRAM back to idle before each load. Nothing else runs alongside.
methods() { local d=$1 url=$2
  tool $d strata_bench $d/A/strata_bench.txt $url $PPY -u tools/strata_bench.py --url $url --runs 3 --clients 2 --long --out $d/A || return; }
log "== repeat start"
gpuidle
L="setup.py --family qwen4 --model UD-Q4_K_XL --context 65536 (official, unedited, setup defaults); REPEAT load, strata_bench only"
pconf $P11 P11-qwen4-rep1 qwen4-ud-q4_k_xl "PolyStrata poly.11 $L (1 of 2)" --family qwen4 --model UD-Q4_K_XL --context 65536; loadfail_ok $R/P11-qwen4-rep1; gpuidle
pconf $P12 P12-qwen4-rep1 qwen4-ud-q4_k_xl "PolyStrata poly.12 $L (1 of 2)" --family qwen4 --model UD-Q4_K_XL --context 65536; loadfail_ok $R/P12-qwen4-rep1; gpuidle
pconf $P11 P11-qwen4-rep2 qwen4-ud-q4_k_xl "PolyStrata poly.11 $L (2 of 2)" --family qwen4 --model UD-Q4_K_XL --context 65536; loadfail_ok $R/P11-qwen4-rep2; gpuidle
pconf $P12 P12-qwen4-rep2 qwen4-ud-q4_k_xl "PolyStrata poly.12 $L (2 of 2)" --family qwen4 --model UD-Q4_K_XL --context 65536; loadfail_ok $R/P12-qwen4-rep2; gpuidle
cp $J/p11-packs-before/qwen4-ud-q4_k_xl-expert-profile.txt $P11/data/packs/qwen4-ud-q4_k_xl/expert-profile.txt
log "poly.11 qwen4 pack expert profile restored to its pre-job state"
log "== repeat finished (stop=$STOP); production NOT restored (Bench mode)"
