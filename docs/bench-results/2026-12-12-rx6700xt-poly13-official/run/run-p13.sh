#!/bin/bash
# PolyStrata poly.13 official baseline on the RX 6700 XT (gfx1031, 12 GB), Linux HIP rdna2 package, Bench mode.
# Brief: owner via coordinator 2026-12-12. Production stopped at start, NOT restored here.
# OFFICIAL (#452 method) per model on poly.13: setup.py's own run-<cfg>.sh, unedited; polystrata.py benchmark x3 (defaults)
#   + x3 --prompt-tokens 24000; tools/strata_bench.py --runs 3 --clients 2 --long x1; fresh load each (7 loads).
# COMPARISON per model (strata_bench only): P12 then P13, both from the same profile snapshot (P13's pack profile after
#   the official loads). If any B row differs by more than 5%: two more pairs P12,P13,P12,P13. Qwen4 also gets one
#   labelled P13 load on the old (pre-12-07 MTP update) shard 1 (path-edited copy of setup's config; UNOFFICIAL arm).
# Stop rules: load failure, crash after a tool, OOM/HIP/segfault lines, MemAvailable < 4 GiB, junction >= 105 C,
#   disk free < 15 GiB. A stop rule ends that model's remaining loads (no reruns); the job moves to the next model.
# Tool timeouts (hang guards only): A 30 min, B 90 min; recorded as failures.
set -u
J=<job-dir>; R=$J/results; U=<bench-unit>
P13=<poly13-dir>; P12=<poly12-dir>
OLD1=<older-qwen4-files>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $R; touch $R/FAILURES-raw.txt
log() { echo "$* $(date -u +%T)"; }
fail() { echo "$(date -u +%T) $1" >> $R/FAILURES-raw.txt; log "$1"; }

watch_on() { local d=$1; rm -f $d/.stoprule
  ( while sleep 5; do m=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      t=$(cat /sys/class/drm/card0/device/hwmon/hwmon*/temp2_input 2>/dev/null | head -1); fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
      echo "$(date -u +%T) memavail_mib=$m junction_mC=$t disk_free_g=$fr" >> $d/watch.txt
      r=""; [ "$m" -lt 4096 ] && r="MemAvailable $m MiB < 4096"; [ -n "$t" ] && [ "$t" -ge 105000 ] && r="junction $t mC >= 105 C"; [ "$fr" -lt 15 ] && r="disk free ${fr}G < 15G"
      [ -n "$r" ] && { echo "$(date -u +%T) $r" > $d/.stoprule; systemctl stop $U 2>/dev/null; break; }; done ) & WP=$!
  ( while sleep 2; do echo "$(date -u +%T) $(cat /sys/class/drm/card0/device/mem_info_vram_used)" >> $d/vram.txt; done ) & VP=$!; }
watch_off() { kill $WP $VP 2>/dev/null; wait $WP $VP 2>/dev/null; }

start() { local run=$1 home=$2; systemctl stop $U 2>/dev/null; sleep 2
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no -p Environment=PYTHONDONTWRITEBYTECODE=1 -p Environment=HOME=$home $run
  for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && return 0; systemctl is-active -q $U || return 1; sleep 2; done; return 1; }
stopit() { local d=$1 n=$2; INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U 2>/dev/null
  journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $d/journal/load$n.txt 2>/dev/null; }
errscan() { local d=$1 n=$2; grep -i -E "out of memory|hipError|HIP error|segmentation|core dumped|oom-kill|illegal|abort" $d/journal/load$n.txt 2>/dev/null | grep -v -i "no out of memory" | head -5; }
met() { curl -s -m 10 http://127.0.0.1:8099/metrics > $1/metrics/load$2-$3.json; }

# oneload DIR N LABEL RUNSCRIPT HOME TERMINAL KIND(A-default|A-24000|B) MODELNAME -> 0 ok, 1 stop rule
oneload() { local d=$1 n=$2 L=$3 run=$4 home=$5 T=$6 kind=$7 name=$8 rc
  mkdir -p $d/A $d/B $d/metrics $d/journal; log "== $(basename $d) load $n $L start"; echo "$n,$L,$(date -u +%FT%TZ)" >> $d/loads-start.csv
  watch_on $d
  if ! start $run $home; then fail "FAILED $(basename $d) load $n ($L): server did not reach loaded (stop rule)"; stopit $d $n; watch_off; return 1; fi
  curl -s -m 5 http://127.0.0.1:8099/health > $d/metrics/load$n-health.json; met $d $n before
  case $kind in
    A-default) (cd $T && timeout 1800 .venv/bin/python -u polystrata.py benchmark --model $name --port 8099 --json $d/A/$L.json) > $d/A/$L.txt 2>&1; rc=$?;;
    A-24000)   (cd $T && timeout 1800 .venv/bin/python -u polystrata.py benchmark --model $name --port 8099 --prompt-tokens 24000 --json $d/A/$L.json) > $d/A/$L.txt 2>&1; rc=$?;;
    B) mkdir -p $d/B/$L; (cd $T && timeout 5400 .venv/bin/python -u tools/strata_bench.py --url http://127.0.0.1:8099 --runs 3 --clients 2 --long --out $d/B/$L) > $d/B/$L/strata_bench.txt 2>&1; rc=$?;;
  esac
  log "$L exit $rc"; echo "$n,$L,$rc,$(date -u +%FT%TZ)" >> $d/tools-index.csv
  [ $rc = 124 ] && fail "TIMEOUT $(basename $d) load $n ($L) (tool stopped; recorded)"
  [ $rc != 0 ] && [ $rc != 124 ] && fail "NOTE $(basename $d) load $n ($L): tool exit $rc"
  local alive=1; curl -s -m 5 http://127.0.0.1:8099/health | grep -q '"loaded": true' || alive=0
  met $d $n after; stopit $d $n; watch_off
  local e; e=$(errscan $d $n); [ -n "$e" ] && { echo "$e" > $d/error-scan-load$n.txt; fail "FAILED $(basename $d) load $n ($L): OOM/HIP/crash line (stop rule; see error-scan-load$n.txt)"; return 1; }
  [ -f $d/.stoprule ] && { fail "FAILED $(basename $d) load $n ($L): $(cat $d/.stoprule) (stop rule)"; return 1; }
  [ $alive = 0 ] && { fail "FAILED $(basename $d) load $n ($L): server not loaded after the tool (crash) (stop rule)"; return 1; }
  return 0; }

profpath() { python3 -c "import json,sys;a=json.load(open(sys.argv[1]))['args'];print(a[a.index('--expert-profile')+1])" $1; }
mname() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['model_name'])" $1; }
bdiff() { python3 - "$@" <<'PY'
import json,sys
def rows(p):
    R=json.load(open(p))["results"]; o={"chat_decode":R["chat"]["decode_tps"]["median"],"agent_decode":R["agent"]["turn_decode_tps"]["median"],"clients_total":R["clients"]["total_tps"]["median"]}
    for k,v in R["prompts"].items():
        if v.get("prompt_tps"): o[f"prompt_{k}"]=v["prompt_tps"]["median"]
    return o
a,b=rows(sys.argv[1]),rows(sys.argv[2]); worst=0
for k in a:
    if k in b and a[k] and b[k]: d=(b[k]-a[k])/a[k]*100; worst=max(worst,abs(d)); print(f"{k}: p12 {a[k]:.1f} p13 {b[k]:.1f} {d:+.1f}%")
print(f"WORST {worst:.1f}")
PY
}

model() { local N=$1 T=$P13/upstream/terminal; local d=$R/$N; mkdir -p $d/setup
  cp $T/strata-$N.json $T/run-$N.sh $d/setup/; local name=$(mname $T/strata-$N.json) prof=$(profpath $T/strata-$N.json)
  [ -f $prof ] && sha256sum $prof > $d/setup/profile-at-start.sha256 || echo "none (starts empty)" > $d/setup/profile-at-start.sha256
  log "######## $N official (poly.13), model_name $name"
  local n=0 ok=1
  for set in default 24000; do for k in 1 2 3; do n=$((n+1)); [ $ok = 1 ] || continue
    oneload $d $n A-$set-run$k $T/run-$N.sh $P13/home $T A-$set $name || ok=0; done; done
  n=7; [ $ok = 1 ] && { oneload $d 7 B-official $T/run-$N.sh $P13/home $T B $name || ok=0; }
  cp $T/strata-$N.log $d/engine.log 2>/dev/null
  [ $ok = 1 ] || { log "######## $N stopped by a stop rule; comparison skipped"; return; }
  # comparison
  local c=$R/$N-compare T12=$P12/upstream/terminal; mkdir -p $c/setup; cp $T12/strata-$N.json $T12/run-$N.sh $c/setup/
  local snap=$c/profile-snapshot.txt prof12=$(profpath $T12/strata-$N.json); cp $prof $snap; sha256sum $snap > $c/profile-snapshot.sha256
  local m=0 pair=0 worst=0
  cmp_pair() { pair=$((pair+1))
    cp $snap $prof12; m=$((m+1)); oneload $c $m P12-pair$pair $T12/run-$N.sh $P12/home $T12 B $name || return 1
    cp $snap $prof;   m=$((m+1)); oneload $c $m P13-pair$pair $T/run-$N.sh $P13/home $T B $name || return 1
    bdiff $c/B/P12-pair$pair/results.json $c/B/P13-pair$pair/results.json > $c/diff-pair$pair.txt; cat $c/diff-pair$pair.txt
    worst=$(tail -1 $c/diff-pair$pair.txt | awk '{print $2}'); return 0; }
  cmp_pair || return
  if python3 -c "import sys;sys.exit(0 if float('$worst')>5 else 1)"; then log "$N pair 1 worst gap $worst% > 5%: two more pairs"; cmp_pair && cmp_pair; fi
  if [ $N = qwen4-ud-q4_k_xl ]; then
    python3 - $T/strata-$N.json $c/setup/strata-qwen4-oldfile.json $OLD1 <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); a=c["args"]; a[a.index("--model")+1]=sys.argv[3]; c["args_written"]=list(a)
c["log"]=c["log"].replace("strata-qwen4-ud-q4_k_xl.log","strata-qwen4-oldfile.log"); json.dump(c,open(sys.argv[2],"w"),indent=1)
PY
    cp $c/setup/strata-qwen4-oldfile.json $T/strata-qwen4-oldfile.json
    sed "s#strata-qwen4-ud-q4_k_xl.json#strata-qwen4-oldfile.json#" $T/run-$N.sh > $T/run-qwen4-oldfile.sh; chmod +x $T/run-qwen4-oldfile.sh; cp $T/run-qwen4-oldfile.sh $c/setup/
    diff $T/strata-$N.json $T/strata-qwen4-oldfile.json > $c/setup/oldfile-config.diff
    cp $snap $prof; m=$((m+1)); oneload $c $m P13-oldfile $T/run-qwen4-oldfile.sh $P13/home $T B $name
    cp $T/strata-qwen4-oldfile.log $c/engine-oldfile.log 2>/dev/null
  fi
  cp $T12/strata-$N.log $c/engine-p12.log 2>/dev/null; cp $T/strata-$N.log $c/engine-p13.log 2>/dev/null
  log "######## $N done"; }

log "== job start"
systemctl is-active -q <production-service> && { systemctl stop <production-service>; log "== production <production-service> stopped"; }
for N in ${MODELS:-qwen36-ud-q4_k_m groot-q4_k_m inkling-ud-q4_k_xl qwen4-ud-q4_k_xl}; do model $N; done
systemctl stop $U 2>/dev/null
log "== all done (production NOT restored; Bench mode)"
