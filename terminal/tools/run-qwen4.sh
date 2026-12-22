#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${POLYSTRATA_PKG_DIR:-}" ]; then
  PKG_DIR="$POLYSTRATA_PKG_DIR"
else
  PKG_DIR="$SCRIPT_DIR"
fi

# Detect portable package layout (<pkg>/terminal + <pkg>/bin/strata-poly) vs repo checkout (terminal/tools/run-qwen4.sh)
if [ -d "$PKG_DIR/terminal" ] && [ -f "$PKG_DIR/terminal/serve/server.py" ]; then
  TERMINAL_DIR="$PKG_DIR/terminal"
elif [ -f "$(cd "$SCRIPT_DIR/.." && pwd)/serve/server.py" ]; then
  TERMINAL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  TERMINAL_DIR="$PKG_DIR/terminal"
fi

if [ -n "${POLYSTRATA_BIN:-}" ]; then
  EXE_PATH="$POLYSTRATA_BIN"
elif [ -x "$PKG_DIR/bin/strata-poly" ]; then
  EXE_PATH="$PKG_DIR/bin/strata-poly"
elif [ -x "$(cd "$TERMINAL_DIR/.." && pwd)/engine/build-metal/strata-poly" ]; then
  EXE_PATH="$(cd "$TERMINAL_DIR/.." && pwd)/engine/build-metal/strata-poly"
else
  EXE_PATH="$PKG_DIR/bin/strata-poly"
fi
TOKENIZER_DIR="${POLYSTRATA_TOKENIZER:-$PKG_DIR/tokenizer}"
CACHE_DIR="$PKG_DIR/.cache"
PREFIX_DIR=""
PIN_DIR=""

MODE="multi"
MODEL_INPUT=""
PORT="8080"
HOST="127.0.0.1"
API_KEY=""
CTX_OVERRIDE=""
BATCH_OVERRIDE=""
CONV_CACHE_MIB_OVERRIDE=""
SHARED_PREFIX_MIB_OVERRIDE=""
PREFILL_BIAS_MAX="2048"
EFFORT_POSITION="start"
REASONING_BUDGET_OVERRIDE=""
SNAP_DTYPE_OVERRIDE=""
PLE_MODE_OVERRIDE=""
PROMPT_BATCH_OVERRIDE=""
USE_RADIX_PREFIX=""
STAGE_MIB_OVERRIDE=""
STAGE_FIT_FLAG=""
MOE_AGG_FLAG=""
WINDOW_OVERRIDE=""
DFLASH2_INPUT=""
MMPROJ_INPUT=""
SAVE_PROFILE=""
USE_DRAFT_VOCAB="${USE_DRAFT_VOCAB:-}"
USE_QSA="1"
USE_PROFILE="1"
USE_SWAP_ADAPTIVE="1"
USE_TRACE_EVENTS="0"
USE_API_MONITOR="0"
FORCE_BASINKV="0"
DISABLE_BASINKV="0"
BASINKV_ACTIVE="0"
FORCE_LOSSLESS="0"
FORCE_FAST="0"
DRY_RUN="0"
MODEL_NAME="qwen4-35b-a3b"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
用法: ./run-qwen4.sh --model <模型目录或00001.gguf> [选项] [-- 额外透传给 strata-poly 的参数]

内置模式 (--mode):
  multi            [默认] 32K 多路长上下文最佳参数（<48 GB 自动启用原生 --kv nvfp4 + fp16 快照，可用 --basinkv 切回 BasinKV 或 --no-basinkv 强制 q8_0；>=48 GB 保持无损 --kv-whole --kv q8_0 + 2路并发 + 共享前缀持久化 + 对话缓存）
  linger           Linger 按内存自动分档模式（全档位默认真多路并发，推荐一键启动；可用 --batch/--context/--lossless/--force-fast 显式覆盖）:
                     - <=18 GB Mac (16/18 GB): 24K 轻量 2 路原生 NVFP4 KV（--kv nvfp4 + fp16 快照 + 512 MiB 对话缓存 + 512 MiB 共享前缀 + batch-mtp auto + consensus-bias 0.8；加 --batch 1 回退 24K 单路极速 Q8_0 KV + 1024 MiB 对话缓存）
                     - 19–47 GB Mac (24/32/36 GB): 32K 2 路原生 NVFP4 KV（--kv nvfp4 + fp16 快照 + 1024 MiB 对话缓存 + batch-mtp auto + consensus-bias 0.8，后台调用不阻塞前台）
                     - 48–95 GB Mac (48/64 GB): 64K 4 路 100% 无损（--kv-whole --kv q8_0 + 无近似项 + FP32 快照 + 2048 MiB 对话缓存 + 2048 MiB 共享前缀）
                     - >=96 GB Mac (96/128/256 GB): 128K 8 路旗舰 100% 无损（--kv-whole --kv q8_0 + 无近似项 + FP32 快照 + 8192 MiB 对话缓存 + 8192 MiB 共享前缀 + decode_quantum=16 + 思考预算默认不限）
  linger-batch2    强制 32K 双路防阻塞模式（<48 GB 用原生 --kv nvfp4 + fp16 快照；>=48 GB 用无损 --kv-whole --kv q8_0）
  single           16K 单路极速模式（同样开启 1024 MiB 对话缓存 + 512 MiB 共享前缀持久化，避免后台调用冲掉主会话）
  single-lossless  16K 100% 无损单路模式（关闭 requant/剪枝/偏置，严格零近似损失；仍保留无损 KV 缓存与默认 answer_room 动态回答预留）

常用选项:
  --model <PATH>             必填。模型目录（如 ~/models/qwen4-gsq-rco-iq3_xxs）或 *-00001-of-00002.gguf 路径
  --mode <MODE>              模式：multi | linger | linger-batch2 | single | single-lossless（默认 multi）
  --port <PORT>              监听端口（默认 8080；若与本机 Linger TeamHub 8080 同机运行，建议传 --port 18080）
  --host <ADDR>              监听地址（默认 127.0.0.1；对外监听 0.0.0.0 时强烈建议同时传 --api-key）
  --api-key <KEY>            可选 API Key（Bearer token）
  --context <N>              覆盖上下文窗口（如 24576 / 32768 / 65536 / 131072）
  --batch <N>                覆盖并发槽数（0 或 1 为单路无 batch；--mode linger 48–95 GB 默认 4、>=96 GB 默认 8、其余默认 2）
  --model-name <ID>          OpenAI /v1/models 暴露的模型名（默认 qwen4-35b-a3b）
  --cache-dir <DIR>          运行配置、日志与共享前缀缓存目录（默认 <PKG_DIR>/.cache）
  --prefix-dir <DIR>         覆盖共享前缀持久化目录（默认 <CACHE_DIR>/shared-prefix）
  --pin-dir <DIR>            指定 RAM 和 SSD 前缀 pin 的持久化目录，也支持在 -- 后传入 --pin-dir=<DIR>
  --conv-cache-mib <N>       覆盖 --conversation-cache-mib（<=18 GB 轻量 2 路默认 512，48–95 GB linger 默认 2048，>=96 GB linger 默认 8192，其余默认 1024；0 关闭）
  --shared-prefix-mib <N>    覆盖 --shared-prefix-mib（48–95 GB linger 默认 2048，>=96 GB linger 默认 8192，>=48 GB linger-batch2 默认 1024，其余默认 512；0 关闭）
  --prefill-bias-max <N>     覆盖 --prefill-cache-bias-max（32..4096，默认 2048，避免 256 token 断崖）
  --snap-dtype <FMT>         覆盖 --snap-dtype（f32 | fp16 | bf16；<=24 GB 开启缓存或 <48 GB 多路默认 fp16；>=48 GB 无损默认 f32）
  --ple-direct               显式启用 --ple-direct（<32 GB 默认开启，>=32 GB 默认使用 --ple-mmap）
  --ple-mmap                 显式启用 --ple-mmap（>=32 GB 默认开启）
  --prompt-batch <N>         覆盖 --prompt-batch（<32 GB M1–M4 默认 256、M5+ 默认 512，>=32 GB 默认省略由引擎决定：1024，Apple10 >=64 GiB 自动 4096）
  --radix-prefix             启用动态 Radix 前缀复用（linger/linger-batch2/multi 默认开启，single/single-lossless 默认关闭）
  --no-radix-prefix          关闭动态 Radix 前缀复用（所有模式均可用）
  --stage-mib <N>            固定专家暂存缓冲区大小（正整数 MiB，不可与 --stage-fit 同用）
  --stage-fit / --no-stage-fit  启用或关闭专家暂存缓冲区自动定容（默认由引擎自动调优）
  --moe-agg / --no-moe-agg      启用或关闭跨批次专家聚合（默认由引擎自动调优）
  --window <N>               覆盖 --window（<32 GB 默认 2，>=32 GB 默认省略以使用引擎默认 8）
  --basinkv                  显式启用 BasinKV 稀疏 KV 卸载（覆盖 <48 GB 默认的 --kv nvfp4，也可在 >=48 GB Mac 上启用）
  --no-basinkv               强制使用稠密 Q8_0 KV（在 <48 GB 多路或 >=32K 上下文下跳过默认的 --kv nvfp4 / BasinKV）
  --dflash2 <PATH>           启用 DFlash2 草稿模型（透传 --dflash2 <PATH>；未显式指定 --batch 或 --batch 0 时自动切为单路以释放 7-draft 窗口）
  --mmproj <PATH>            启用视觉编码器（写入 server.py vision 配置；默认自动查找同目录 strata-vision，可用 POLYSTRATA_VISION_BIN 覆盖）
  --save-profile <PATH>      指定并持续记录热点专家统计文件（透传给 strata-poly --expert-profile，如 expert-profile-linger.txt）
  --effort-position <POS>    server JSON effort_position：Qwen4 仅支持 start（默认，使用原生模板 Turn-0 思考强度头；不支持 end，#913）
  --reasoning-budget <N>     覆盖未指定预算时的默认思考上限 reasoning_budget_tokens（默认 0，交由 server answer_room 动态为回答预留 25% max_tokens；可显式指定正整数硬上限如 2048）
  --draft-vocab              启用零拷贝 106K 中英草稿词表（--draft-vocab-file，MTP/DFlash2 草稿只在其中猜词；<=24 GB 默认开启，>=32 GB 默认关闭以保留 131K 英文/代码命中率，仅占 0.41 MB）
  --no-draft-vocab           关闭草稿词表（也可用环境变量 USE_DRAFT_VOCAB=0 覆盖）
  --no-qsa                   关闭 --basinkv-qsa（默认在 BasinKV 模式下开启）
  --no-swap-adaptive         关闭 <=24 GB Linger 模式自动开启的 --swap-adaptive 内存水位限流
  --trace                    开启轻量 TTRACE 事件采集（透传 --trace-events，可在 Monitor http://127.0.0.1:<PORT>/#ttrace 查看）
  --api-monitor              开启 API 请求监控面板 /api-monitor（在内存中保留最近 100 条请求的提示词与回答；默认关闭）
  --no-profile               不加载 expert-profile.txt（若同时传 --save-profile 则以 --save-profile 为准）
  --lossless                 即使在 16–36 GB Mac 上也关闭提速近似项（dense-requant/skip-weight/cache-bias/consensus-bias）
  --force-fast               即使在 >=48 GB Mac 上也强开提速近似项
  --dry-run                  仅打印自动识别的分档、配置 JSON 与启动命令，不写入缓存目录也不启动服务
  -h, --help                 显示帮助

说明:
  * 脚本在所有模式下默认开启 Apple Silicon 加速内核环境变量：STRATA_METAL_IQ3S_K1=1、STRATA_NEON_DOT_ROWS=1、STRATA_METAL_GR_FUSED=1（均可通过外部环境变量覆盖为 0）。
  * >=32 GB Mac 自动解除小内存限制：启用 --ple-mmap，并省略 --prompt-batch、--defer-rank 0 与 --window 2（由引擎自动选择 prompt batch 与默认 8 窗口供 3-draft MTP / 7-draft DFlash2 使用）。
  * --stage-fit 和 --moe-agg 未指定时由引擎选择，可设 STRATA_METAL_AUTOTUNE=0 关闭自动调优。暂存环默认跟随 --metal-optimize，可用 -- --stage-ring 0 关闭。
  * 仅 Apple M5 Ultra 在未设置且未关闭 STRATA_METAL_AUTOTUNE 时使用 STRATA_METAL_DENSE_I8_MIN_N=256、STRATA_METAL_DENSE_I8_MIN_K=512、STRATA_POLY_MTP_WINDOW=4、STRATA_METAL_MOE_DQ_MIN_ROWS=640。INT8 计算默认关闭。
  * 所有模式默认使用 effort_position="start"（Qwen4 原生 Turn-0 思考强度头，不支持 end）、reasoning_budget_tokens=0（交由 server answer_room 动态为回答预留 25% max_tokens，仍支持 --reasoning-budget <N> 显式设限）与 3-bit 退化工具调用循环保护（STRATA_DEGENERATE_LOOP_GUARD=1）；客户端显式传参始终优先。
  * 启动前若本机存在 C 编译器将自动增量编译 terminal/serve/_fast_stream 加速扩展（缺失编译器时自动无缝回退纯 Python）。
  * 启动后 OpenAI/Anthropic API 地址：http://127.0.0.1:<PORT>/v1 ，Monitor 实时监控面板：http://127.0.0.1:<PORT> （瓶颈分析：/#ttrace）
EOF
}

need_val() {
  if [ "$#" -lt 2 ] || [ -z "$2" ]; then
    echo "错误: 选项 '$1' 需要参数值（运行 --help 查看用法）" >&2
    exit 2
  fi
}

# Accept both spellings before and after --. Only a non-empty value replaces an earlier path.
PASSTHROUGH=0
while [ $# -gt 0 ]; do
  if [[ "$1" == --pin-dir || "$1" == --pin-dir=* ]]; then
    if [ "$1" = "--pin-dir" ]; then
      shift
      if [ "$#" -eq 0 ]; then break; fi
      pin_value="$1"
    else
      pin_value="${1#--pin-dir=}"
    fi
    if [ -n "${pin_value//[[:space:]]/}" ]; then
      PIN_DIR="$pin_value"
    fi
    shift
    continue
  elif [ "$PASSTHROUGH" = "1" ]; then
    EXTRA_ARGS+=("$1")
    shift
    continue
  fi
  case "$1" in
    --model) need_val "$@"; MODEL_INPUT="$2"; shift 2;;
    --mode) need_val "$@"; MODE="$2"; shift 2;;
    --port) need_val "$@"; PORT="$2"; shift 2;;
    --host) need_val "$@"; HOST="$2"; shift 2;;
    --api-key) need_val "$@"; API_KEY="$2"; shift 2;;
    --context) need_val "$@"; CTX_OVERRIDE="$2"; shift 2;;
    --batch) need_val "$@"; BATCH_OVERRIDE="$2"; shift 2;;
    --model-name) need_val "$@"; MODEL_NAME="$2"; shift 2;;
    --cache-dir) need_val "$@"; CACHE_DIR="$2"; shift 2;;
    --prefix-dir) need_val "$@"; PREFIX_DIR="$2"; shift 2;;
    --conv-cache-mib) need_val "$@"; CONV_CACHE_MIB_OVERRIDE="$2"; shift 2;;
    --shared-prefix-mib) need_val "$@"; SHARED_PREFIX_MIB_OVERRIDE="$2"; shift 2;;
    --prefill-bias-max) need_val "$@"; PREFILL_BIAS_MAX="$2"; shift 2;;
    --snap-dtype) need_val "$@"; SNAP_DTYPE_OVERRIDE="$2"; shift 2;;
    --ple-direct) PLE_MODE_OVERRIDE="direct"; shift;;
    --ple-mmap) PLE_MODE_OVERRIDE="mmap"; shift;;
    --prompt-batch) need_val "$@"; PROMPT_BATCH_OVERRIDE="$2"; shift 2;;
    --radix-prefix) USE_RADIX_PREFIX="1"; shift;;
    --no-radix-prefix) USE_RADIX_PREFIX="0"; shift;;
    --stage-mib) need_val "$@"; STAGE_MIB_OVERRIDE="$2"; shift 2;;
    --stage-fit|--no-stage-fit) STAGE_FIT_FLAG="$1"; shift;;
    --moe-agg|--no-moe-agg) MOE_AGG_FLAG="$1"; shift;;
    --window) need_val "$@"; WINDOW_OVERRIDE="$2"; shift 2;;
    --basinkv) FORCE_BASINKV="1"; DISABLE_BASINKV="0"; shift;;
    --no-basinkv) DISABLE_BASINKV="1"; FORCE_BASINKV="0"; shift;;
    --dflash2) need_val "$@"; DFLASH2_INPUT="$2"; shift 2;;
    --mmproj) need_val "$@"; MMPROJ_INPUT="$2"; shift 2;;
    --save-profile) need_val "$@"; SAVE_PROFILE="$2"; shift 2;;
    --effort-position) need_val "$@"; EFFORT_POSITION="$2"; shift 2;;
    --reasoning-budget) need_val "$@"; REASONING_BUDGET_OVERRIDE="$2"; shift 2;;
    --draft-vocab) USE_DRAFT_VOCAB="1"; shift;;
    --no-draft-vocab) USE_DRAFT_VOCAB="0"; shift;;
    --no-qsa) USE_QSA="0"; shift;;
    --no-swap-adaptive) USE_SWAP_ADAPTIVE="0"; shift;;
    --trace|--trace-events) USE_TRACE_EVENTS="1"; shift;;
    --api-monitor) USE_API_MONITOR="1"; shift;;
    --no-profile) USE_PROFILE="0"; shift;;
    --lossless) FORCE_LOSSLESS="1"; shift;;
    --force-fast) FORCE_FAST="1"; shift;;
    --dry-run) DRY_RUN="1"; shift;;
    -h|--help) usage; exit 0;;
    --) PASSTHROUGH=1; shift;;
    *) echo "错误: 未知参数 '$1'（运行 --help 查看用法）" >&2; exit 2;;
  esac
done

[ -n "$MODEL_INPUT" ] || { echo "错误: 请通过 --model 指定模型目录或 00001.gguf 文件路径" >&2; usage >&2; exit 2; }

case "$MODE" in
  multi|linger|linger-batch2|single|single-lossless) ;;
  *) echo "错误: --mode 仅支持 multi | linger | linger-batch2 | single | single-lossless，收到 '$MODE'" >&2; exit 2;;
esac

if [ -n "$BATCH_OVERRIDE" ]; then
  case "$BATCH_OVERRIDE" in
    *[!0-9]*) echo "错误: --batch 必须是非负整数，收到 '$BATCH_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$PROMPT_BATCH_OVERRIDE" ]; then
  case "$PROMPT_BATCH_OVERRIDE" in
    *[!0-9]*|0) echo "错误: --prompt-batch 必须是正整数，收到 '$PROMPT_BATCH_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$STAGE_MIB_OVERRIDE" ]; then
  if ! [[ "$STAGE_MIB_OVERRIDE" =~ ^[0-9]*[1-9][0-9]*$ ]]; then
    echo "错误: --stage-mib 必须是正整数，收到 '$STAGE_MIB_OVERRIDE'" >&2
    exit 2
  fi
  if [ "$STAGE_FIT_FLAG" = "--stage-fit" ]; then
    echo "错误: --stage-mib 与 --stage-fit 互斥，不能同时指定" >&2
    exit 2
  fi
fi

if [ -n "$WINDOW_OVERRIDE" ]; then
  case "$WINDOW_OVERRIDE" in
    *[!0-9]*|0) echo "错误: --window 必须是正整数，收到 '$WINDOW_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$SNAP_DTYPE_OVERRIDE" ]; then
  case "$SNAP_DTYPE_OVERRIDE" in
    f32|fp16|bf16) ;;
    *) echo "错误: --snap-dtype 仅支持 f32 | fp16 | bf16，收到 '$SNAP_DTYPE_OVERRIDE'" >&2; exit 2;;
  esac
fi

case "$EFFORT_POSITION" in
  start) ;;
  *) echo "错误: Qwen4 的 --effort-position 仅支持 start（不支持 end，#913），收到 '$EFFORT_POSITION'" >&2; exit 2;;
esac

case "$PREFILL_BIAS_MAX" in
  ''|*[!0-9]*) echo "错误: --prefill-bias-max 必须是 32..4096 的整数，收到 '$PREFILL_BIAS_MAX'" >&2; exit 2;;
  *)
    if [ "$PREFILL_BIAS_MAX" -lt 32 ] || [ "$PREFILL_BIAS_MAX" -gt 4096 ]; then
      echo "错误: --prefill-bias-max 必须在 32..4096 之间，收到 '$PREFILL_BIAS_MAX'" >&2; exit 2
    fi
    ;;
esac

if [ -n "$CONV_CACHE_MIB_OVERRIDE" ]; then
  case "$CONV_CACHE_MIB_OVERRIDE" in
    *[!0-9]*) echo "错误: --conv-cache-mib 必须是非负整数，收到 '$CONV_CACHE_MIB_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$REASONING_BUDGET_OVERRIDE" ]; then
  case "$REASONING_BUDGET_OVERRIDE" in
    *[!0-9]*) echo "错误: --reasoning-budget 必须是非负整数，收到 '$REASONING_BUDGET_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$SHARED_PREFIX_MIB_OVERRIDE" ]; then
  case "$SHARED_PREFIX_MIB_OVERRIDE" in
    *[!0-9]*) echo "错误: --shared-prefix-mib 必须是非负整数，收到 '$SHARED_PREFIX_MIB_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -z "$PREFIX_DIR" ]; then
  PREFIX_DIR="$CACHE_DIR/shared-prefix"
fi

if [ -n "$PIN_DIR" ]; then
  # Resolve from the caller's directory before changing to TERMINAL_DIR.
  PIN_DIR="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1].strip()))' "$PIN_DIR")"
fi

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ -z "$API_KEY" ]; then
  echo "警告: 监听非本机地址 ($HOST) 且未设置 --api-key，存在未授权访问风险，建议补充 --api-key！" >&2
fi

# Resolve model GGUF path & expert-profile.txt
if [ -d "$MODEL_INPUT" ]; then
  MODEL_DIR="$(cd "$MODEL_INPUT" && pwd)"
  MODEL_FILE="$(find "$MODEL_DIR" -maxdepth 1 -type f -name '*-00001-of-*.gguf' | head -n 1 || true)"
  if [ -z "$MODEL_FILE" ]; then
    MODEL_FILE="$(find "$MODEL_DIR" -maxdepth 1 -type f -name '*.gguf' | sort | head -n 1 || true)"
  fi
  [ -n "$MODEL_FILE" ] || { echo "错误: 目录 '$MODEL_DIR' 下未找到 .gguf 模型文件" >&2; exit 2; }
else
  [ -f "$MODEL_INPUT" ] || { echo "错误: 模型文件不存在: '$MODEL_INPUT'" >&2; exit 2; }
  MODEL_DIR="$(cd "$(dirname "$MODEL_INPUT")" && pwd)"
  MODEL_FILE="$MODEL_DIR/$(basename "$MODEL_INPUT")"
fi

PROFILE_FILE=""
if [ -n "$SAVE_PROFILE" ]; then
  PROFILE_FILE="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$SAVE_PROFILE")"
elif [ "$USE_PROFILE" = "1" ]; then
  if [ -f "$MODEL_DIR/expert-profile.txt" ]; then
    PROFILE_FILE="$MODEL_DIR/expert-profile.txt"
  elif [ -f "$PKG_DIR/profiles/qwen4-expert-profile.txt" ]; then
    PROFILE_FILE="$PKG_DIR/profiles/qwen4-expert-profile.txt"
  fi
fi

# Resolve optional --dflash2 and --mmproj paths
DFLASH2_PATH=""
if [ -n "$DFLASH2_INPUT" ]; then
  DFLASH2_PATH="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$DFLASH2_INPUT")"
  if [ "$DRY_RUN" != "1" ] && [ ! -e "$DFLASH2_PATH" ]; then
    echo "错误: --dflash2 路径不存在: '$DFLASH2_PATH'" >&2
    exit 2
  fi
fi

MMPROJ_PATH=""
VISION_EXE=""
if [ -n "$MMPROJ_INPUT" ]; then
  MMPROJ_PATH="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$MMPROJ_INPUT")"
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$MMPROJ_PATH" ]; then
    echo "错误: --mmproj 文件不存在: '$MMPROJ_PATH'" >&2
    exit 2
  fi
  if [ -n "${POLYSTRATA_VISION_BIN:-}" ]; then
    VISION_EXE="$POLYSTRATA_VISION_BIN"
  elif [ -x "$(dirname "$EXE_PATH")/strata-vision" ]; then
    VISION_EXE="$(dirname "$EXE_PATH")/strata-vision"
  else
    VISION_EXE="$PKG_DIR/bin/strata-vision"
  fi
fi

# Detect Apple Silicon unified memory (GiB); allow POLYSTRATA_TEST_RAM_GB override for dry-run testing
if [ -n "${POLYSTRATA_TEST_RAM_GB:-}" ]; then
  RAM_GB="$POLYSTRATA_TEST_RAM_GB"
else
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)"
  RAM_GB="$(( (MEM_BYTES + 536870912) / 1073741824 ))"
fi

if [ "${POLYSTRATA_TEST_CHIP+x}" = "x" ]; then
  CHIP_BRAND="$POLYSTRATA_TEST_CHIP"
else
  CHIP_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
fi
AUTOTUNE_DISABLED=0
case "${STRATA_METAL_AUTOTUNE:-}" in
  0|[Oo][Ff][Ff]|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]) AUTOTUNE_DISABLED=1 ;;
esac

if [ -z "$USE_DRAFT_VOCAB" ]; then
  if [ "$RAM_GB" -le 24 ]; then
    USE_DRAFT_VOCAB="1"
  else
    USE_DRAFT_VOCAB="0"
  fi
fi

USE_PARTIAL_OPT="1"
if [ "$MODE" = "single-lossless" ] || [ "$FORCE_LOSSLESS" = "1" ]; then
  USE_PARTIAL_OPT="0"
elif [ "$RAM_GB" -ge 48 ] && [ "$FORCE_FAST" != "1" ]; then
  USE_PARTIAL_OPT="0"
fi

# Match the engine's unified-memory floor for every sub-32 GiB tier.
MIN_FREE_MIB="2560"
if [ "$RAM_GB" -gt 0 ] && [ "$RAM_GB" -lt 32 ]; then
  MIN_FREE_MIB=$(( RAM_GB * 1024 / 16 ))
  if [ "$MIN_FREE_MIB" -lt 512 ]; then MIN_FREE_MIB="512"; fi
fi

# Omit --prompt-batch on >= 32 GiB Macs unless explicitly overridden so strata-poly's
# hw_topo + STRATA_METAL_AUTOTUNE selects 1024 (or 4096 on >= 64 GiB Apple10).
# Below 32 GiB, promote Apple M5+ to 512 when autotune is active; keep M1-M4 / unknown at 256.
M5_PLUS_RE='^Apple M([5-9]|[1-9][0-9]+)([^0-9]|$)'
PROMPT_BATCH=""
if [ -n "$PROMPT_BATCH_OVERRIDE" ]; then
  PROMPT_BATCH="$PROMPT_BATCH_OVERRIDE"
elif [ "$RAM_GB" -lt 32 ]; then
  if [ "$AUTOTUNE_DISABLED" = "0" ] && [[ "$CHIP_BRAND" =~ $M5_PLUS_RE ]]; then
    PROMPT_BATCH="512"
  else
    PROMPT_BATCH="256"
  fi
fi

if [ "$PLE_MODE_OVERRIDE" = "direct" ]; then
  PLE_FLAG="--ple-direct"
elif [ "$PLE_MODE_OVERRIDE" = "mmap" ]; then
  PLE_FLAG="--ple-mmap"
elif [ "$RAM_GB" -ge 32 ]; then
  PLE_FLAG="--ple-mmap"
else
  PLE_FLAG="--ple-direct"
fi

# Build strata-poly args
ARGS=(
  "--model" "$MODEL_FILE"
  "--metal-optimize"
  "--metal-memory" "balanced"
  "$PLE_FLAG"
  "--conversation-cache-min-free-mib" "$MIN_FREE_MIB"
)
if [ -n "$PROMPT_BATCH" ]; then
  ARGS+=("--prompt-batch" "$PROMPT_BATCH")
fi

# Leave omitted switches to the engine, including STRATA_METAL_AUTOTUNE=0.
if [ -n "$STAGE_MIB_OVERRIDE" ]; then ARGS+=("--stage-mib" "$STAGE_MIB_OVERRIDE"); fi
if [ -n "$STAGE_FIT_FLAG" ]; then ARGS+=("$STAGE_FIT_FLAG"); fi
if [ -n "$MOE_AGG_FLAG" ]; then ARGS+=("$MOE_AGG_FLAG"); fi

if [ "$RAM_GB" -lt 32 ]; then
  ARGS+=("--defer-rank" "0")
fi

if [ -n "$WINDOW_OVERRIDE" ]; then
  ARGS+=("--window" "$WINDOW_OVERRIDE")
elif [ "$USE_PARTIAL_OPT" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ] || [ "$MODE" = "multi" ]; }; then
  ARGS+=("--partial-window" "4")
elif [ "$RAM_GB" -lt 32 ]; then
  ARGS+=("--window" "2")
fi
if [ -n "$PROFILE_FILE" ]; then
  ARGS+=("--expert-profile" "$PROFILE_FILE")
fi

if [ "$USE_DRAFT_VOCAB" = "1" ] && [ -f "$TERMINAL_DIR/data/draft_vocab.bin" ]; then
  ARGS+=("--draft-vocab-file" "$TERMINAL_DIR/data/draft_vocab.bin")
fi

DFLASH2_SOLO="0"
if [ -n "$DFLASH2_PATH" ]; then
  ARGS+=("--dflash2" "$DFLASH2_PATH")
  if [ -z "$BATCH_OVERRIDE" ] || [ "$BATCH_OVERRIDE" -eq 0 ]; then
    DFLASH2_SOLO="1"
  else
    echo "注意: --dflash2 仅在单路解码（solo window）生效；当前同时指定了 --batch ${BATCH_OVERRIDE}，并发多槽位不会使用 DFlash2（如需纯 DFlash2 加速请省略 --batch 或传 --batch 0）。" >&2
  fi
fi

SOLO_REQUESTED="0"
if [ "$DFLASH2_SOLO" = "1" ] || { [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -le 1 ]; }; then
  SOLO_REQUESTED="1"
fi

PARALLEL="0"
DECODE_QUANTUM="8"
EFFECTIVE_MODE="$MODE"
LINGER_TIER=""

TIER_KV_LABEL="NVFP4"
if [ "$FORCE_BASINKV" = "1" ]; then
  TIER_KV_LABEL="BasinKV"
elif [ "$DISABLE_BASINKV" = "1" ]; then
  TIER_KV_LABEL="Q8_0"
fi

if [ "$MODE" = "linger" ]; then
  if [ "$RAM_GB" -ge 96 ]; then
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER=">=96GB (128K 1-slot flagship lossless, --dflash2)"
      else
        LINGER_TIER=">=96GB (128K 1-slot flagship lossless, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-flagship-batch8"
      DECODE_QUANTUM="16"
      if [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -ne 8 ]; then
        LINGER_TIER=">=96GB (128K ${BATCH_OVERRIDE}-slot flagship lossless, --batch ${BATCH_OVERRIDE} override)"
      else
        LINGER_TIER=">=96GB (128K 8-slot flagship lossless)"
      fi
    fi
  elif [ "$RAM_GB" -ge 48 ]; then
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER="48-95GB (64K 1-slot lossless, --dflash2)"
      else
        LINGER_TIER="48-95GB (64K 1-slot lossless, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-lossless-batch4"
      if [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -ne 4 ]; then
        LINGER_TIER="48-95GB (64K ${BATCH_OVERRIDE}-slot lossless, --batch ${BATCH_OVERRIDE} override)"
      else
        LINGER_TIER="48-95GB (64K 4-slot lossless)"
      fi
    fi
  elif [ "$RAM_GB" -gt 18 ]; then
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER="24-36GB (24K 1-slot fast, --dflash2)"
      else
        LINGER_TIER="24-36GB (24K 1-slot fast, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-batch2"
      LINGER_TIER="24-36GB (32K 2-slot ${TIER_KV_LABEL})"
    fi
  else
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER="<=18GB (24K 1-slot fast, --dflash2)"
      else
        LINGER_TIER="<=18GB (24K 1-slot fast, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-compact-batch2"
      if [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -gt 2 ]; then
        LINGER_TIER="<=18GB (24K ${BATCH_OVERRIDE}-slot ${TIER_KV_LABEL} compact, --batch ${BATCH_OVERRIDE} override)"
      else
        LINGER_TIER="<=18GB (24K 2-slot ${TIER_KV_LABEL} compact)"
      fi
    fi
  fi
elif [ "$MODE" = "linger-batch2" ]; then
  if [ "$SOLO_REQUESTED" = "1" ]; then
    EFFECTIVE_MODE="linger"
    if [ "$RAM_GB" -ge 48 ]; then
      LINGER_TIER=">=48GB (32K 1-slot lossless, solo override)"
    elif [ "$RAM_GB" -gt 18 ]; then
      LINGER_TIER="24-36GB (24K 1-slot fast, solo override)"
    else
      LINGER_TIER="<=18GB (24K 1-slot fast, solo override)"
    fi
  elif [ "$RAM_GB" -ge 48 ]; then
    EFFECTIVE_MODE="linger-lossless-batch2"
    LINGER_TIER=">=48GB (32K 2-slot lossless)"
  elif [ "$RAM_GB" -gt 18 ]; then
    LINGER_TIER="24-36GB (32K 2-slot ${TIER_KV_LABEL})"
  else
    LINGER_TIER="<=18GB (32K 2-slot ${TIER_KV_LABEL})"
  fi
fi

if [ -n "$CONV_CACHE_MIB_OVERRIDE" ]; then
  CONV_CACHE_MIB="$CONV_CACHE_MIB_OVERRIDE"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 96 ]; then
  CONV_CACHE_MIB="8192"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 48 ]; then
  CONV_CACHE_MIB="2048"
elif [ "$EFFECTIVE_MODE" = "linger-compact-batch2" ]; then
  CONV_CACHE_MIB="512"
else
  CONV_CACHE_MIB="1024"
fi

CONV_DISK_DIR=""
if [ "$CONV_CACHE_MIB" -gt 0 ]; then
  ARGS+=("--conversation-cache-mib" "$CONV_CACHE_MIB")
  if [ "$USE_PARTIAL_OPT" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ] || [ "$MODE" = "multi" ]; }; then
    CONV_DISK_DIR="$CACHE_DIR/conv-disk"
    ARGS+=(
      "--checkpoint-dtype" "bf16"
      "--park-checkpoints" "2"
      "--conversation-cache-dir" "$CONV_DISK_DIR"
      "--conversation-cache-disk-mib" "512"
    )
  fi
fi

if [ -n "$SHARED_PREFIX_MIB_OVERRIDE" ]; then
  SHARED_PREFIX_MIB="$SHARED_PREFIX_MIB_OVERRIDE"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 96 ]; then
  SHARED_PREFIX_MIB="8192"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 48 ]; then
  SHARED_PREFIX_MIB="2048"
elif [ "$MODE" = "linger-batch2" ] && [ "$RAM_GB" -ge 48 ]; then
  SHARED_PREFIX_MIB="1024"
else
  SHARED_PREFIX_MIB="512"
fi

REASONING_BUDGET="${REASONING_BUDGET_OVERRIDE:-0}"

append_basinkv_args() {
  local pool_mib="$1"
  BASINKV_ACTIVE="1"
  ARGS+=(
    "--basinkv"
    "--basinkv-index" "sphere"
    "--basinkv-kv-quant" "wht_int4"
    "--basinkv-pool-mib" "$pool_mib"
    "--basinkv-hot-quant" "q8_0"
  )
  if [ "$USE_QSA" = "1" ]; then
    ARGS+=("--basinkv-qsa")
  fi
}

default_basinkv_pool_mib() {
  if [ "$RAM_GB" -le 18 ]; then
    echo "384"
  elif [ "$RAM_GB" -le 24 ]; then
    echo "512"
  elif [ "$RAM_GB" -le 48 ]; then
    echo "768"
  else
    echo "1024"
  fi
}

append_partial_opt_args() {
  local with_consensus="$1"
  ARGS+=(
    "--dense-requant" "q4_k"
    "--skip-weight" "0.06"
    "--tail-renorm"
    "--cache-bias" "1.0"
    "--cache-bias-from-rank" "2"
    "--prefill-cache-bias" "1.0"
    "--prefill-cache-bias-max" "$PREFILL_BIAS_MAX"
    "--prefill-skip-weight" "0.04"
    "--prefill-prefetch"
  )
  if [ "$with_consensus" = "1" ]; then
    ARGS+=("--consensus-bias" "0.8")
  fi
}

if [ "$EFFECTIVE_MODE" = "linger-compact-batch2" ]; then
  CTX="${CTX_OVERRIDE:-24576}"
  PARALLEL="${BATCH_OVERRIDE:-2}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  elif [ "$DISABLE_BASINKV" = "1" ]; then
    ARGS+=("--kv" "q8_0")
  else
    ARGS+=("--kv" "nvfp4")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "multi" ] || [ "$EFFECTIVE_MODE" = "linger-batch2" ]; then
  CTX="${CTX_OVERRIDE:-32768}"
  if [ "$SOLO_REQUESTED" = "1" ]; then
    PARALLEL="0"
  else
    PARALLEL="${BATCH_OVERRIDE:-2}"
  fi
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  elif [ "$RAM_GB" -ge 48 ]; then
    ARGS+=("--kv-whole" "--kv" "q8_0")
  elif [ "$DISABLE_BASINKV" = "1" ]; then
    ARGS+=("--kv" "q8_0")
  else
    ARGS+=("--kv" "nvfp4")
  fi
  if [ "$PARALLEL" -gt 0 ]; then
    ARGS+=("--batch-mtp" "auto")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "$([ "$PARALLEL" -gt 0 ] && echo 1 || echo 0)"
  fi
elif [ "$EFFECTIVE_MODE" = "linger-flagship-batch8" ]; then
  CTX="${CTX_OVERRIDE:-131072}"
  PARALLEL="${BATCH_OVERRIDE:-8}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "1024"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "linger-lossless-batch4" ]; then
  CTX="${CTX_OVERRIDE:-65536}"
  PARALLEL="${BATCH_OVERRIDE:-4}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "1024"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "linger-lossless-batch2" ]; then
  CTX="${CTX_OVERRIDE:-32768}"
  PARALLEL="${BATCH_OVERRIDE:-2}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "1024"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "linger" ]; then
  if [ "$RAM_GB" -ge 96 ]; then
    CTX="${CTX_OVERRIDE:-131072}"
  elif [ "$RAM_GB" -ge 48 ]; then
    CTX="${CTX_OVERRIDE:-65536}"
  else
    CTX="${CTX_OVERRIDE:-24576}"
  fi
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  elif [ "$RAM_GB" -ge 48 ]; then
    ARGS+=("--kv-whole" "--kv" "q8_0")
  elif [ "$DISABLE_BASINKV" != "1" ] && [ "$CTX" -ge 32768 ]; then
    ARGS+=("--kv" "nvfp4")
  else
    ARGS+=("--kv" "q8_0")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "0"
  fi
else
  # single | single-lossless
  CTX="${CTX_OVERRIDE:-16384}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  elif [ "$RAM_GB" -ge 48 ]; then
    ARGS+=("--kv-whole" "--kv" "q8_0")
  elif [ "$DISABLE_BASINKV" != "1" ] && [ "$CTX" -ge 32768 ]; then
    ARGS+=("--kv" "nvfp4")
  else
    ARGS+=("--kv" "q8_0")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "0"
  fi
fi

# Enable --snap-dtype fp16 on <=24 GB Macs whenever shared-prefix or conversation caching is active,
# and in <48 GB multi/linger-batch2 modes or explicit --basinkv (>=48 GB lossless stays on FP32 snapshots)
SNAP_DTYPE="$SNAP_DTYPE_OVERRIDE"
if [ -z "$SNAP_DTYPE" ]; then
  if [ "$EFFECTIVE_MODE" = "linger-batch2" ] || [ "$EFFECTIVE_MODE" = "linger-compact-batch2" ]; then
    SNAP_DTYPE="fp16"
  elif [ "$EFFECTIVE_MODE" = "multi" ] && { [ "$RAM_GB" -lt 48 ] || [ "$FORCE_BASINKV" = "1" ]; }; then
    SNAP_DTYPE="fp16"
  elif [ "$RAM_GB" -le 24 ] && { [ "$SHARED_PREFIX_MIB" -gt 0 ] || [ "$CONV_CACHE_MIB" -gt 0 ]; }; then
    SNAP_DTYPE="fp16"
  fi
fi
if [ -n "$SNAP_DTYPE" ]; then
  ARGS+=("--snap-dtype" "$SNAP_DTYPE")
fi

# Enable --swap-adaptive for <=24 GB Macs in linger / linger-batch2 modes (engine CLI stays opt-in by default)
if [ "$USE_SWAP_ADAPTIVE" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ]; }; then
  ARGS+=("--swap-adaptive")
fi

if [ -z "$USE_RADIX_PREFIX" ]; then
  case "$MODE" in
    linger|linger-batch2|multi) USE_RADIX_PREFIX="1" ;;
    *) USE_RADIX_PREFIX="0" ;;
  esac
fi
if [ "$USE_RADIX_PREFIX" = "1" ]; then
  ARGS+=("--radix-prefix")
fi

# Opt-in lightweight TTRACE control lines for GET /v1/trace and Monitor #ttrace
if [ "$USE_TRACE_EVENTS" = "1" ]; then
  ARGS+=("--trace-events")
fi

# Check binary compatibility for newer engine flags (--basinkv-pool-mib and Metal --kv nvfp4).
# Older strata-poly builds would reject them at startup, so fall back gracefully with a warning.
if [ -x "$EXE_PATH" ]; then
  ENGINE_HELP=""
  for i in "${!ARGS[@]}"; do
    if [ "${ARGS[$i]}" = "--basinkv-pool-mib" ]; then
      [ -n "$ENGINE_HELP" ] || ENGINE_HELP="$("$EXE_PATH" --help 2>&1 || true)"  # --help exits 2; pipefail must not see that
      if ! grep -q -- "--basinkv-pool-mib" <<<"$ENGINE_HELP"; then
        echo "注意: 这个 strata-poly 不支持 --basinkv-pool-mib，改用 BasinKV 静态冷块池（内存占用更高）" >&2
        ARGS=("${ARGS[@]:0:$i}" "${ARGS[@]:$((i + 2))}")
      fi
      break
    fi
  done
  for i in "${!ARGS[@]}"; do
    if [ "${ARGS[$i]}" = "--kv" ] && [ $((i + 1)) -lt "${#ARGS[@]}" ] && [ "${ARGS[$((i + 1))]}" = "nvfp4" ]; then
      [ -n "$ENGINE_HELP" ] || ENGINE_HELP="$("$EXE_PATH" --help 2>&1 || true)"  # --help exits 2; pipefail must not see that
      if ! grep -q -- "nvfp4.*Apple Silicon Metal" <<<"$ENGINE_HELP"; then
        echo "注意: 这个 strata-poly 不支持 Metal 原生 --kv nvfp4，自动回退到 --kv q8_0" >&2
        ARGS[$((i + 1))]="q8_0"
        LINGER_TIER="${LINGER_TIER/NVFP4/Q8_0}"
      fi
      break
    fi
  done
fi

# Enable shared-prefix persistence across ALL modes (multi, linger, linger-batch2, single, single-lossless)
if [ "$SHARED_PREFIX_MIB" -gt 0 ]; then
  ARGS+=(
    "--shared-prefix-mib" "$SHARED_PREFIX_MIB"
    "--shared-prefix-dir" "$PREFIX_DIR"
  )
fi

if [ -n "$PIN_DIR" ]; then
  ARGS+=("--pin-dir" "$PIN_DIR")
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  ARGS+=("${EXTRA_ARGS[@]}")
fi

CFG_FILE="$CACHE_DIR/runtime-${EFFECTIVE_MODE}-${PORT}.json"
LOG_FILE="$CACHE_DIR/engine-${EFFECTIVE_MODE}-${PORT}.log"

render_config_json() {
  python3 - "$EXE_PATH" "$TERMINAL_DIR" "$TOKENIZER_DIR" "$MODEL_NAME" "$EFFECTIVE_MODE" "$RAM_GB" "$PORT" \
    "$PARALLEL" "$DECODE_QUANTUM" "$SHARED_PREFIX_MIB" "$PREFIX_DIR" "$PIN_DIR" "$USE_API_MONITOR" "$LOG_FILE" "$EFFORT_POSITION" \
    "$REASONING_BUDGET" "$DFLASH2_PATH" "$MMPROJ_PATH" "$VISION_EXE" "$MODEL_FILE" \
    "${ARGS[@]}" <<'PY'
import json, sys
(exe_path, term_dir, tok_dir, model_name, mode, ram_gb, port,
 parallel, decode_quantum, sp_mib, sp_dir, pin_dir, api_monitor, log_file, effort_pos,
 budget_toks, dflash2_path, mmproj_path, vision_exe, model_file, *args) = sys.argv[1:]
cfg = {
    "exe": exe_path,
    "args": args,
    "cwd": term_dir,
    "tokenizer": tok_dir,
    "model_name": model_name,
    "display_name": f"Qwen4-35B-A3B ({mode}, {ram_gb}GB Mac, Linger-Opt)",
    "arch": "qwen4exp",
    "effort_position": effort_pos,
    "reasoning_budget_tokens": int(budget_toks),
    "log": log_file,
    "lib_dirs": [],
    "port": int(port),
    "backend": "metal",
    "open_browser": False,
}
if int(parallel) > 0:
    cfg["parallel"] = int(parallel)
    cfg["max_active_decode"] = min(int(parallel), 2) if int(ram_gb) < 48 else int(parallel)
    cfg["decode_quantum"] = int(decode_quantum)
if int(sp_mib) > 0:
    cfg["shared_prefix_mib"] = int(sp_mib)
    cfg["shared_prefix_dir"] = sp_dir
if int(api_monitor) > 0:
    cfg["api_monitor"] = True
if "--radix-prefix" in args:
    cfg["radix_prefix"] = True
if dflash2_path:
    cfg["drafting"] = "dflash2"
if pin_dir:
    cfg["pin_dir"] = pin_dir
if mmproj_path:
    cfg["vision"] = {
        "exe": vision_exe,
        "mmproj": mmproj_path,
        "model": model_file,
        "gpu": True,
        "max_tokens": 1024,
    }
print(json.dumps(cfg, indent=2, ensure_ascii=False))
PY
}

export STRATA_METAL_IQ3S_K1="${STRATA_METAL_IQ3S_K1:-1}"
export STRATA_NEON_DOT_ROWS="${STRATA_NEON_DOT_ROWS:-1}"
export STRATA_METAL_GR_FUSED="${STRATA_METAL_GR_FUSED:-1}"
if [ -n "${STRATA_METAL_BASINKV_QSA_PREFILL:-}" ]; then
  export STRATA_METAL_BASINKV_QSA_PREFILL
fi
if [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ]; then
  export STRATA_METAL_STAGE_SORT="${STRATA_METAL_STAGE_SORT:-1}"
  export STRATA_METAL_STAGERS="${STRATA_METAL_STAGERS:-8}"
fi

if [ "$CHIP_BRAND" = "Apple M5 Ultra" ] && [ "$AUTOTUNE_DISABLED" = "0" ]; then
  # Preserve explicit values (including zero). Thresholds alone do not enable INT8.
  export STRATA_METAL_DENSE_I8_MIN_N="${STRATA_METAL_DENSE_I8_MIN_N-256}"
  export STRATA_METAL_DENSE_I8_MIN_K="${STRATA_METAL_DENSE_I8_MIN_K-512}"
  export STRATA_POLY_MTP_WINDOW="${STRATA_POLY_MTP_WINDOW-4}"
  export STRATA_METAL_MOE_DQ_MIN_ROWS="${STRATA_METAL_MOE_DQ_MIN_ROWS-640}"
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "=== DRY RUN ==="
  echo "Detected RAM: ${RAM_GB} GiB | Mode: ${EFFECTIVE_MODE}${LINGER_TIER:+ | Tier: ${LINGER_TIER}} | Ctx: ${CTX} | Slots: ${PARALLEL:-1} | BasinKV: ${BASINKV_ACTIVE} | Partial-Cache Opts: ${USE_PARTIAL_OPT} | Profile: ${PROFILE_FILE:-none}${DFLASH2_PATH:+ | DFlash2: ${DFLASH2_PATH}}${MMPROJ_PATH:+ | MMProj: ${MMPROJ_PATH}}"
  printf 'ENV:'
  for name in STRATA_METAL_IQ3S_K1 STRATA_NEON_DOT_ROWS STRATA_METAL_GR_FUSED \
              STRATA_METAL_STAGE_SORT STRATA_METAL_STAGERS STRATA_METAL_AUTOTUNE \
              STRATA_METAL_SERVE_WARMUP STRATA_METAL_BELL_DIRECT \
              STRATA_METAL_DENSE_I8_MIN_N STRATA_METAL_DENSE_I8_MIN_K STRATA_POLY_MTP_WINDOW \
              STRATA_METAL_MOE_DQ_MIN_ROWS STRATA_METAL_DENSE_I8 STRATA_METAL_MOE_I8 \
              STRATA_TRACE_EVENTS STRATA_METAL_BASINKV_QSA_PREFILL; do
    if [ -n "${!name-}" ]; then printf ' %s=%s' "$name" "${!name}"; fi
  done
  printf '\n'
  echo "Config JSON ($CFG_FILE):"
  render_config_json
  exit 0
fi

mkdir -p "$CACHE_DIR"
if [ -n "$PIN_DIR" ]; then
  mkdir -p "$PIN_DIR"
fi
if [ "$SHARED_PREFIX_MIB" -gt 0 ]; then
  mkdir -p "$PREFIX_DIR"
fi
if [ -n "$CONV_DISK_DIR" ]; then
  mkdir -p "$CONV_DISK_DIR"
fi
if [ -n "$SAVE_PROFILE" ] && [ -n "$PROFILE_FILE" ]; then
  mkdir -p "$(dirname "$PROFILE_FILE")"
fi
render_config_json > "$CFG_FILE"

# Bootstrap lightweight Python venv once for serve.server + Monitor UI
VENV_PY="$PKG_DIR/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "== 首次启动：初始化轻量 Python 运行环境 (.venv) =="
  PY_SYS=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY_SYS="$(command -v "$c")"
      break
    fi
  done
  if [ -n "$PY_SYS" ]; then
    "$PY_SYS" -m venv "$PKG_DIR/.venv"
    "$VENV_PY" -m pip install -q --upgrade pip
    "$VENV_PY" -m pip install -q -r "$TERMINAL_DIR/requirements.txt"
  elif command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$PKG_DIR/.venv"
    uv pip install --python "$VENV_PY" -r "$TERMINAL_DIR/requirements.txt"
  else
    echo "错误: 需要 Python >= 3.10（或 uv）来运行 HTTP API 与 Monitor 面板；可用 'brew install python@3.12' 或 'brew install uv' 安装一次。" >&2
    exit 1
  fi
fi

# Best-effort build of optional CPython streaming SSE accelerator (_fast_stream.c); falls back to pure Python cleanly
if [ -f "$TERMINAL_DIR/serve/build_fast_stream.py" ]; then
  "$VENV_PY" "$TERMINAL_DIR/serve/build_fast_stream.py" --best-effort || true
fi

echo "============================================================"
echo " PolyStrata Apple Silicon Qwen4 (Linger-Opt) 正在启动"
echo " 模式: $EFFECTIVE_MODE${LINGER_TIER:+ [$LINGER_TIER]} | 内存识别: ${RAM_GB} GiB | 上下文: ${CTX} | 并发槽: ${PARALLEL:-1} | BasinKV: ${BASINKV_ACTIVE} | 提速近似项: ${USE_PARTIAL_OPT}"
echo " 缓存: conv=${CONV_CACHE_MIB} MiB | prefix=${SHARED_PREFIX_MIB} MiB | snap=${SNAP_DTYPE:-f32} | effort=${EFFORT_POSITION} | budget=${REASONING_BUDGET}"
echo " 画像: ${PROFILE_FILE:-未加载（传 --save-profile PATH 可自动学习并保存）}"
echo " 模型: $MODEL_FILE"
echo " API : http://${HOST}:${PORT}/v1"
echo " 监控: http://${HOST}:${PORT}"
echo " 日志: $LOG_FILE"
echo "============================================================"

cd "$TERMINAL_DIR"
SRV_ARGS=(-m serve.server --engine strata --config "$CFG_FILE" --host "$HOST" --port "$PORT")
if [ -n "$API_KEY" ]; then
  SRV_ARGS+=(--api-key "$API_KEY")
fi
exec "$VENV_PY" "${SRV_ARGS[@]}"
