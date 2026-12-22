<h1 align="center">PolyStrata</h1>

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Türkçe](README.tr.md) · **한국어** · [Magyar](README.hu.md)

<p align="center"><b>내 PC에서 대형 AI 모델 실행하기</b><br>
Qwen3.8-Flash-Next, Hy4-Flash, GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Qwen3.6, Clover, Ornith 1.5, Gemma 4, Tiel Coder, MiniCPM-V, Kolibri 1 · 무료 오픈 소스</p>

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img height="28" alt="Used by Linger" src="docs/media/used-by-linger.svg"></a></p>

<p align="center"><img src="docs/media/speed.svg" width="820" alt="답변 작성 시 초당 토큰 수: Qwen3.6-35B-A3B는 8 GB 카드 탑재 노트북에서 106, RTX 4090 D에서 374"></p>

<p align="center"><img src="docs/media/claude-code-demo.gif" width="820" alt="터미널의 Claude Code와 옆에 띄운 PolyStrata API Monitor"><br>
<sub>8 GB 카드 탑재 노트북에서 Qwen3.6-35B-A3B UD-Q3_K_M으로 실행한 Claude Code 실시간 데모: 작은 프로그램에 <code>--json</code> 옵션을 추가하고 테스트를 작성해 실행합니다. 서버는 시작할 때 Claude Code의 시스템 프롬프트를 미리 읽어 두었습니다(<code>"warm_start": true</code>).</sub></p>

<p align="center"><img src="docs/media/linger-inkling-3d.gif" width="820" alt="PolyStrata 위에서 Linger가 3D 마을을 작성하는 모습"><br>
<sub>PolyStrata 위에서 동작하는 <a href="https://github.com/simplexai-labs/linger">Linger</a>: 8 GB 카드 탑재 노트북에서 Inkling 2 Mini UD-Q3_K_XL이 초당 약 33토큰 속도로 three.js 기반 로우 폴리 마을을 three.js 파일 하나에 작성하고, Linger가 바로 열어 줍니다.</sub></p>

PolyStrata는 보통 서버가 필요한 대형 AI 모델을 일반 PC에서 실행합니다. 대화하고, 코드를 작성하며,
앱이나 코딩 에이전트와 함께 동작합니다. 모든 데이터는 PC 밖으로 나가지 않습니다.

두 개의 엔진으로 14개 모델을 실행할 수 있습니다.

- **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**: Windows 또는 Linux 환경의
  12 GB 이상 NVIDIA 또는 AMD 그래픽카드에서 실행됩니다. 이미지도 읽을 수 있습니다. 엔진은
  [Strata](https://github.com/Niko1221/Strata) 프로젝트의 엔진을 수정 없이 그대로 사용합니다.

나머지 13개는 PolyStrata용으로 작성한 엔진에서 NVIDIA 카드 1장 또는 [2장](docs/MULTI_GPU.md#the-strata-poly-models)으로 실행됩니다.
모두 Linux에서 동작하며, GLM 5.3 Flash와 DeepSeek V4 Flash를 제외한 모델은 Windows에서도 동작합니다. 실험적 지원 단계이며,
32 GB 카드가 장착된 PC 1대에서 실행을 확인했고, 그중 작은 모델 9종은 8 GB 카드 탑재 노트북 1대에서도, Groot는 8 GB RTX 5060 탑재 PC에서 동작을 확인했습니다.

- **[GLM 5.3 Flash](docs/models/glm.md)**: 가장 큰 모델로 파일 크기가 79~114 GB이며 대부분이 RAM에 머뭅니다.
- **[DeepSeek V4 Flash](docs/models/deepseek.md)**: 91 GB 파일로, 마찬가지로 대부분이 RAM에 머뭅니다. 대화를 기억하는 데
  메모리를 적게 사용해 128K 컨텍스트가 32K보다 VRAM을 0.7 GB만 더 씁니다.
- **[LFM2.5-24B-A2B](docs/models/lfm25.md)**: Liquid AI 모델로 파일 크기는 11~25 GB입니다. 대부분의 레이어에 어텐션이 없어
  긴 대화에도 VRAM을 적게 사용하며, 128K 컨텍스트가 32K보다 VRAM을 2 GB만 더 씁니다. 라이선스상 상업적 이용은
  연 매출 1,000만 달러 미만 기업에만 허용됩니다.
- **[Flint 40B-A2.5B](docs/models/flint.md)**: Recursive가 코딩 에이전트용으로 만든 모델로 파일 크기는 18~42 GB입니다.
  대부분의 레이어가 직전 513토큰만 참조하므로 긴 대화에도 VRAM을 적게 써서 128K 컨텍스트가 32K보다 2.6 GB만 더 씁니다.
- **[Qwen3.6-35B-A3B](docs/models/qwen36.md)**: 13~23 GB 파일이며 이미지도 읽을 수 있습니다.
- **[Groot 19B-A3B 261023](docs/models/groot.md)**: 설치 프로그램에 실험적으로 통합된 모델로, Bartowski 양자화 3종(Q4_K_M, Q6_K, Q8_0, 12.5~20.2 GB)과
  MTP 및 선택형 이미지 프로젝터를 지원합니다. Q4_K_M 텍스트는 8 GB RTX 5060과 Linux 환경 RTX 5090에서
  실행했으며, 이미지 및 Q6_K·Q8_0은 아직 확인 전입니다.
- **[Inkling 2 Mini](docs/models/inkling.md)**: Thinking Machines 모델(실험적), 9~18 GB 파일입니다.
  Linux의 32 GB NVIDIA 카드와 Windows의 8 GB 노트북 카드에서 실행했습니다. 이미지도 한 번에 요청 1건씩 읽을 수 있습니다.
- **[Clover-35B-A3B-Preview](docs/models/clover.md)**: DiffuSpace가 Qwen3.6-35B-A3B를 추가 학습해 한 번에
  토큰 블록 단위로 작성할 수 있게 만든 모델로 13~21 GB 파일입니다. 텍스트만 읽습니다.
- **[Ornith 1.5](docs/models/ornith.md)**: Qwen3.6-35B-A3B와 같은 구조에 가중치가 다른 모델로 14~24 GB 파일입니다.
  이미지도 읽을 수 있습니다.
- **[Gemma 4 26B-A4B](docs/models/gemma4.md)**: 11~17 GB 파일이며 이미지도 읽을 수 있습니다.
- **[Tiel Coder 35B-A3B](docs/models/tiel.md)**: peculiar-ragdoll이 코딩 에이전트용으로 양자화한 Ornith 1.5로
  14~23 GB 파일입니다. 이미지도 읽을 수 있습니다.
- **[MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md)**: OpenBMB가 이미지 인식을 위해 만든 모델로 Qwen3.6-35B-A3B와 같은 구조에
  고유 가중치를 사용하며 파일 크기는 16~29 GB입니다.
- **[Kolibri 1](docs/models/kolibri.md)**: Aleph Alpha 모델로 영어와 독일어를 모두 작성하며 파일 크기는 29~48 GB입니다.
  작은 그래픽카드와 함께 사용할 때 대부분이 RAM에 머뭅니다.
- **[Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)**: Tencent의 220B-A12B 모델로 [Strata](https://github.com/Niko1221/Strata) 프로젝트의 자체 엔진(`strata-hy4`)에서 동작합니다.
  파일 크기는 130~181 GB이며 8 GB 카드와 64 GB RAM부터 실행할 수 있습니다. 이미지도 읽을 수 있습니다.
- **[Qwen4-35B-A3B](docs/models/qwen4.md)**: Qwen의 35B-A3B 모델(40개 레이어 + PLE n-gram 테이블)로 `strata-poly`(`--family qwen4`, Windows/Linux CUDA 및 HIP, macOS Apple Silicon Metal)에서 동작합니다.
  Unsloth의 Dynamic GGUF 기준 파일 크기는 24.5~62.3 GB(RAM 16~48 GB)이며, 간결한 추론(compact thinking), 도구 호출, 비전, 내장 MTP, DFlash2를 지원합니다(RTX PRO 6000 Blackwell `UD-Q4_K_XL`에서 최대 305 tokens/s, RTX 4090 D `UD-IQ2_XS`에서 314 tokens/s, RTX 5060 Laptop 8 GB에서 72 tokens/s, Apple M5 Ultra Metal에서 158 tokens/s 측정; AMD HIP은 소스 이식 완료, 하드웨어 실행 확인 대기 중).
  같은 모델의 ISTA-DASLab 2~3비트 GSQ-RCO 빌드는 `--family qwen4-gsq`(IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S)입니다(크기는 고정된 헤더에서 읽은 값이며 프로젝트 하드웨어에서는 아직 측정하지 않았습니다).
  같은 모델의 UkisAI Swift 파인튜닝 버전(동일한 2~3비트 빌드)은 `--family qwen4-gsq-swift`(IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S)입니다(크기는 고정된 헤더에서 읽은 값이며 프로젝트 하드웨어에서는 아직 측정하지 않았습니다).

서버는 실행 중에도 설치된 모델 간에 전환할 수 있습니다([방법](docs/BACKENDS.md#changing-the-model)).

PolyStrata는 [VecSzn](https://github.com/VecSzn)이 만들었습니다.
PolyStrata는 Niko1221의 [Strata](https://github.com/Niko1221/Strata)를 바탕으로 만들어졌습니다.
별도 저장소로 분리된 이유, AMD 및 소용량 카드 지원, 파인튜닝 등의 질문은 [FAQ](docs/FAQ.md)를 참고하세요.

> 이 페이지에서 연결하는 문서(모델별 페이지와 `docs/` 폴더)는 영어로 되어 있습니다.

## 얼마나 빠른가요?

1토큰은 영단어 약 ¾개 분량입니다.

- **답변 작성(Writes answers):** 짧은 대화에서 응답이 화면에 나타나는 속도입니다. 초당 60토큰이면 사람이 읽는 속도보다 빠릅니다.
- **프롬프트 읽기(Reads your prompt):** 보낸 입력(문서, 코드 또는 대화 기록)을 읽어 들이는 속도입니다.

아래 표는 설치 프로그램이 각 모델에 대해 기본 선택하는 크기 기준 초당 토큰 수입니다. 모든 양자화 크기의 수치와 llama.cpp 비교, 측정 방법은 각 모델 페이지에 있습니다.

| 모델 | 8 GB 카드 탑재 노트북<br>작성 / 읽기 | RTX 4090 D<br>작성 / 읽기 | 모든 크기 |
| --- | ---: | ---: | --- |
| LFM2.5-24B-A2B | 86 / 4,035 | 365 / 16,669 | [LFM2.5](docs/models/lfm25.md) |
| Flint 40B-A2.5B | 64 / 2,643 | 166 / 6,301 | [Flint](docs/models/flint.md) |
| Qwen3.6-35B-A3B | 106 / 2,483 | 374 / 10,672 | [Qwen3.6](docs/models/qwen36.md) |
| Clover-35B-A3B-Preview | 83 / 2,242 | 250 / 9,891 | [Clover](docs/models/clover.md) |
| Ornith 1.5 | 87 / 2,362 | 273 / 10,038 | [Ornith](docs/models/ornith.md) |
| Gemma 4 26B-A4B | 92 / 2,187 | 281 / 7,575 | [Gemma 4](docs/models/gemma4.md) |
| Tiel Coder 35B-A3B | 89 / 2,517 | 311 / 10,774 | [Tiel Coder](docs/models/tiel.md) |
| MiniCPM-V 4.7 35B-A3B | 79 / 2,263 | 263 / 10,121 | [MiniCPM-V](docs/models/minicpmv.md) |
| Kolibri 1 | 66 / 851 | 157 / 3,276 | [Kolibri 1](docs/models/kolibri.md) |
| GLM 5.3 Flash | 실행 불가: 32 GB 카드 필요 | 실행 불가: 68 GB RAM 필요 | [GLM](docs/models/glm.md) |
| DeepSeek V4 Flash | 실행 불가: 32 GB 카드 필요 | 실행 불가: 80 GB RAM 필요 | [DeepSeek](docs/models/deepseek.md) |
| Inkling 2 Mini | 53 / 892 | 221 / 3,106 | [Inkling 2 Mini](docs/models/inkling.md) |
| Groot 19B-A3B 261023 | 97 / 2,785 | 330 / 10,919 | [Groot](docs/models/groot.md) |
| Hy4-Flash | 실행 불가: 64 GB RAM 필요 | 실행 불가: 64 GB RAM 필요 | [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) |

노트북: RTX 4070 Laptop (8 GB), Core i7-14700HX, 32 GB RAM. 워크스테이션: RTX 4090 D (24 GB), Xeon Gold 6330, 62 GB RAM. Flint는 노트북에서 UD-Q3_K_XL(32 GB RAM에서 설치 프로그램이 고르는 크기), 워크스테이션에서 UD-Q4_K_XL입니다. Kolibri 1은 두 환경 모두 Q2_K입니다.

Qwen3.8-Flash-Next와 Hy4-Flash는 [Strata](https://github.com/Niko1221/Strata) 프로젝트의 엔진에서 동작하며 해당 프로젝트에서 측정했습니다. Qwen3.8-Flash-Next는 RTX 5070(12 GB), 64 GB RAM PC에서 IQ2_XS 기준 작성 79 tokens/s, 32K 프롬프트 읽기 2,090 tokens/s입니다([모든 크기](docs/models/qwen38.md)). Hy4-Flash는 RTX 5090에서 작성 90~111 tokens/s, 128K 프롬프트 읽기 1,694 tokens/s입니다([릴리스](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)).

PolyStrata 자체 엔진으로 동작하는 13개 모델은 내장 벤치마크로 측정했으며 내 PC에서도 직접 실행해 볼 수 있습니다:
`python polystrata.py benchmark --model <name> --prompt-tokens 24000`
([전송 내용 및 출력 설명](docs/BACKENDS.md#benchmark)).
다른 사용자들이 각자의 카드에서 측정한 결과와 내 PC에서 llama.cpp와 비교하는 방법:
[커뮤니티 측정 결과](docs/COMMUNITY_BENCHMARKS.md#the-models-polystrata-adds).
노트북에서 PolyStrata는 Qwen3.6 및 Tiel Coder 기준으로 llama.cpp b11540보다 프롬프트 읽기는 2.7~3.5배, 답변 작성은 1.5~1.8배 빠르게 동작했습니다([두 모델 비교 결과](docs/COMMUNITY_BENCHMARKS.md#comparing-with-llamacpp)).

## RAM을 얼마나 사용하나요?

0.1.45-poly.7부터 13개 모델의 엔진은 그래픽카드에 이미 올라간 모델 파일 부분을 RAM에 중복 보관하지 않아 RAM 사용량이 줄었습니다. 노트북에서 32,000토큰 프롬프트 후 Qwen3.6-35B-A3B의 RAM 점유량은 0.1.45-poly.6에서 17.9 GiB였으나 지금은 13.1 GiB이며 답변 속도도 그대로입니다. Linux에서는 17.8 GiB에서 12.6 GiB로 줄었습니다.

더 적게 사용하려면 `strata-<model>.json`([파일 위치](docs/INSTALL.md#where-things-are-stored))의 `"args"` 목록에 `"--ram-experts-mib", "6144"`를 추가하고 재시작하세요. 그러면 엔진은 답변을 생성하는 동안에도 VRAM 밖에 남는 expert용으로 지정된 MiB만큼만 RAM을 점유하고 시작 로그에 이를 표시합니다. 나머지는 시스템 파일 캐시에 남아 다른 프로그램이 해당 메모리를 회수해 쓸 수 있으며, 토큰이 필요할 때만 다시 읽어 옵니다. 여유 RAM에 expert가 전부 들어갈 때는 작성 속도가 다소 느려지므로 기본값이 꺼짐이며(계속 개선 중), 들어가지 않을 때는 엔진이 자동으로 켭니다(아래 설명 참고). 노트북(RTX 4070 Laptop 8 GB, 32 GB RAM, Windows 11), Qwen3.6-35B-A3B UD-Q3_K_M 기준:

| | 기본값 | `--ram-experts-mib 6144` |
| --- | ---: | ---: |
| 로드 후 엔진이 점유하는 RAM | 11.7 GiB | **6.5 GiB** |
| 작성 중 최대 점유량: 짧은 대화 / 32K 프롬프트 후 | 14.3 / 14.0 GiB | **6.7 / 7.3 GiB** |
| 요청 사이 유휴 상태 | 12.8 GiB | **7.1 GiB** |
| 작성 속도(토큰/초): 첫 짧은 대화 | 71.6 | 69.4 (3% 느림) |
| 32K 프롬프트 후 | 65.4 | 63.7 (3% 느림) |
| 이어진 짧은 대화 | 84.2 | 72.9 (13% 느림) |
| 긴 답변(짧은 대화에서 1,024토큰) | 90.6 | 78.3 (14% 느림) |

이 측정 당시에는 다른 프로그램이 카드의 VRAM 일부를 점유하고 있어 두 열 모두 카드가 비어 있을 때보다 느렸습니다. 다른 두 번의 실행에서는 32K 프롬프트 후 6~8%, 이어진 대화에서 8~10% 느렸습니다. Linux(약 8 GB로 제한한 RTX PRO 6000)에서는 기본 12.3~14.3 GiB에서 7.0~7.7 GiB로 줄었고 작성 속도는 7~14% 느려졌습니다. 릴리스 검증과 같이 expert 캐시를 고정한 상태에서는 토큰 단위까지 동일한 답변을 생성합니다.

VRAM 밖에 남은 expert가 여유 RAM에 다 들어가지 않으면, 엔진은 여유 RAM에서 4 GiB를 뺀 용량만큼을 예산으로 잡아 가장 자주 쓰이는 expert만 RAM에 유지하고 나머지는 토큰에 필요할 때 SSD에서 읽어 옵니다(시작 시 안내 출력). 이전에는 전부를 매핑해 시스템이 페이지 폴트 단위로 다시 읽어야 했습니다. 컨테이너 메모리 제한도 함께 계산에 반영합니다. Linux에서 약 8 GB로 제한한 RTX PRO 6000을 대상으로 측정했습니다. 16 GB PC에서 엔진에 남는 수준인 12 GB와 10 GB RAM 제한을 걸고, 매 시작 시 파일 캐시를 비운 상태에서의 Qwen3.6-35B-A3B UD-Q3_K_M 속도입니다(첫 짧은 대화 / 24,000토큰 프롬프트 후 / 이어진 짧은 대화, 토큰/초):

| 엔진용 RAM | 전체 매핑(이전) | 현재 예산 방식 |
| --- | ---: | ---: |
| 12 GB | 51 / 75-78 / 94-98 | **57-60 / 77-85 / 131-139** |
| 10 GB | 39 / 48 / 69 | **51 / 64 / 92** |

제한이 없을 때 같은 머신은 63 / 169 / 203을 기록합니다. Windows에서는 측정하지 않았지만 같은 코드가 동작합니다. `"--ram-experts-mib", "-1"`을 주면 예전처럼 전체를 매핑합니다.

반대로 `"--lock-experts"`를 추가하면 VRAM 밖의 expert를 RAM에 잠금 유지해 OS가 다른 프로그램에 메모리를 넘겨 나중에 SSD에서 다시 읽지 않도록 합니다. NVIDIA 단일 카드에서는 로드 시 시스템이 페이지아웃하지 않고 `ulimit -l` 제한도 받지 않는 고정(pinned) 메모리에 복사하며, 이후 VRAM에서 내려온 expert는 요청 사이에 모델 파일에서 복사해 넣습니다. 이러한 복사본을 만들지 않는 경우(AMD 카드, Mac, 다중 카드 레이어 분할, 여유 RAM 부족)에는 대신 모델 파일의 페이지를 잠그며, Linux에서는 `ulimit -l` 한도에서 멈추고 시작 줄에 해당 한도와 상향 방법이 출력됩니다.

프롬프트 읽기에 필요한 VRAM도 350~400 MiB 줄었습니다. 줄어든 만큼을 expert 캐시가 더 활용하거나(Qwen3.6은 VRAM 내 expert 수가 2,444개에서 2,712개로 증가) `--vram-reserve-mib`로 다른 프로그램에 남겨 둘 수 있습니다.
동작 원리와 측정 방법: [docs/BACKENDS.md](docs/BACKENDS.md#less-of-the-pcs-ram-and-vram).

## 필요한 사양

| 모델 | 그래픽카드 | RAM(설치 프로그램 선택 크기 기준) | 디스크 | 운영체제 |
| --- | --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | NVIDIA RTX 20~50 시리즈 또는 AMD RX 6800 / 6900, RX 7700 XT / 7800 XT / 7900 XT / XTX, RX 9060 XT / 9070 / 9070 XT, Radeon AI PRO R9700; 12 GB 이상 | 32 GB 이상; 64 GB면 모든 크기 실행 가능 | 약 80 GB | Windows, Linux |
| [GLM 5.3 Flash](docs/models/glm.md) | NVIDIA RTX 20 시리즈 이상; 32 GB 카드에서만 실행 확인 | 32 GB 카드와 함께 96 GB | 79~114 GB (SSD) | Linux |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | 위와 같음 | 32 GB 카드와 함께 72 GB | 91 GB (SSD) | Linux |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | NVIDIA RTX 20 시리즈 이상, 8 GB 이상 | 8 GB 카드와 함께 약 20 GB | 11~25 GB | Windows, Linux, Mac (베타) |
| [Flint 40B-A2.5B](docs/models/flint.md) | 위와 같음 | 8 GB 카드와 함께 약 22 GB | 18~42 GB | Windows, Linux |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | 위와 같음; AMD 베타 지원 | 8 GB 카드와 함께 약 21 GB | 13~23 GB | Windows, Linux, Mac (베타) |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | NVIDIA RTX 20 시리즈 이상, 8 GB 이상 | 8 GB 카드와 함께 약 20 GB | 13~21 GB | Windows, Linux |
| [Ornith 1.5](docs/models/ornith.md) | 위와 같음; AMD 베타 지원 | 8 GB 카드와 함께 약 22 GB | 14~24 GB | Windows, Linux |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | 위와 같음; AMD 베타 지원 | 8 GB 카드와 함께 약 18 GB | 11~17 GB | Windows, Linux |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | 위와 같음; AMD 베타 지원 | 8 GB 카드와 함께 약 21 GB | 14~23 GB | Windows, Linux |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | 위와 같음; AMD 베타 지원 | 8 GB 카드와 함께 약 25 GB | 16~29 GB | Windows, Linux |
| [Kolibri 1](docs/models/kolibri.md) | NVIDIA RTX 20 시리즈 이상, 8 GB 이상 | 8 GB 카드와 함께 약 33 GB | 29~48 GB | Windows, Linux |
| [Groot 19B-A3B 261023](docs/models/groot.md) (실험적) | 공용 CUDA/HIP 백엔드; 8 GB RTX 5060에서 Q4_K_M 텍스트 실행(실측 피크 VRAM 7.05 GiB, RAM 21.8 GiB) | 8 GB 카드에서 Q4_K_M 기준 약 17 GB(설치 프로그램 추정치) | 12.5~20.2 GB; 이미지 추가 시 +0.9 GB | Windows, Linux; 이미지, Q6_K, Q8_0 미테스트 |
| [Inkling 2 Mini](docs/models/inkling.md) (실험적) | NVIDIA, 8 GB 이상; RTX 4090 D 및 RTX 4070 Laptop(8 GB, UD-Q3_K_XL)에서 실행 확인 | 8 GB 카드에서 UD-Q4_K_XL 기준 약 21 GB(설치 프로그램 추정치) | 9~18 GB | Windows, Linux, Mac (베타) |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) ([Strata](https://github.com/Niko1221/Strata) 프로젝트의 엔진) | NVIDIA V100~RTX 50, 8 GB 이상; AMD RX 6000~9000 및 Strix Halo; Intel Arc | SQ-64는 64 GB 이상, SQ-96은 96 GB, SQ-128은 128 GB | 130~181 GB (SSD) | Windows, Linux, Mac |

RAM 수치는 설치 프로그램의 추정치이며 그래픽카드가 클수록 적게 듭니다. 나머지는 모두 설치 프로그램이 처리합니다. Windows에서는 미리 빌드된 엔진을 다운로드하며, AVX2가 없는 CPU, AMD 카드용 PolyStrata 자체 모델, 또는 최신 릴리스보다 새 엔진이 포함된 경우에만 PC에서 직접 컴파일합니다(필요한 도구가 없으면 설치 여부를 묻습니다). 2장 또는 3장의 카드로 모델 하나를 나누어 실행할 수도 있습니다([멀티 GPU](docs/MULTI_GPU.md)). 구형 그래픽카드, Intel Arc, Apple Silicon Mac(Qwen3.8-Flash-Next, 그리고 베타로 Qwen3.6·LFM2.5·Inkling 2 Mini 지원), Strix Halo, AVX2 미지원 구형 CPU 안내는 [전체 지원 목록](docs/INSTALL.md#what-you-need)에서 확인하세요. 각 모델의 상세 카드·RAM·크기 조건은 모델별 페이지에 정리되어 있습니다.

Qwen3.6, Clover, Ornith 1.5, Gemma 4, Tiel Coder, MiniCPM-V 각각의 요구 사양과 검증 방식: [docs/BACKENDS.md](docs/BACKENDS.md#install).

## 설치하기

### AI에게 설치 맡기기

AI 코딩 어시스턴트(Claude Code, Cursor, Codex, GitHub Copilot 등)를 쓰고 계신가요? 아래 프롬프트를 그대로 붙여 넣어 보세요.

```text
Set up PolyStrata on this PC for me: https://github.com/simplexai-labs/PolyStrata - follow docs/AI_SETUP.md in that repository.
```

AI가 그래픽카드, RAM, 디스크를 확인해 알맞은 모델을 골라 설치하고 실행한 뒤, 사용 중인 앱 연결 방법까지 안내해 줍니다. AI 도구는 PolyStrata의 [MCP 서버](docs/MCP_SERVER.md)를 통해서도 설치·시작·중지를 실행할 수 있습니다.

### 직접 설치하기

[PolyStrata 다운로드](https://github.com/simplexai-labs/PolyStrata/archive/refs/heads/main.zip) 후 압축을 풀거나 `git clone`으로 받으세요.
**Windows:** **`START-HERE.bat`**를 더블클릭하세요. **Linux:** PolyStrata 폴더에서 **`./setup.sh`**를 실행하세요.

**Mac (Apple Silicon, M1~M5, macOS 15 이상):** 터미널에서 한 번만 Apple Command Line Tools를 설치하세요(`xcode-select --install`, Xcode 전체는 필요하지 않습니다). 그런 다음 PolyStrata 폴더에서 터미널을 열고 **`./setup.sh`**를 실행하세요. Mac용 엔진을 로컬에서 빌드하고(약 7분) 동일한 질문 몇 가지를 거친 뒤 모델을 받아 실행합니다. 다음부터는 `./setup.sh`가 바로 시작됩니다. Mac에 맞는 크기와 속도 정보: [docs/MAC.md](docs/MAC.md). 기본값으로는 Qwen3.8-Flash-Next를 설정합니다. `./setup.sh --family qwen36` 또는 `--family lfm25`를 실행하면 `strata-poly` Metal 엔진용 Qwen3.6 또는 LFM2.5(베타)를 설정합니다. M5 Ultra에서 Qwen3.6 UD-Q2_K_XL은 짧은 대화에서 초당 134토큰을 작성했고 3,768토큰 프롬프트를 초당 2,978토큰으로 읽었습니다. `--family inkling`으로 Inkling 2 Mini도 같은 방식으로 설정할 수 있으며, M5 Ultra에서 UD-Q3_K_XL이 짧은 대화 105 tokens/s, 32,768토큰 프롬프트 읽기 2,442 tokens/s, 이후 답변 107 tokens/s를 기록했습니다(이미지는 CPU에서 처리). 설치 프로그램은 Mac용 GLM, DeepSeek, Ornith, Gemma 4, Tiel Coder, MiniCPM-V 메뉴도 제공하지만 실제 가중치로 실행 검증되지는 않았습니다. Kolibri, Flint, Clover는 NVIDIA 또는 AMD 카드가 필요합니다.

설치 프로그램이 그래픽카드를 감지하고 알맞은 엔진을 구성한 뒤 몇 가지를 묻습니다:

- 어떤 모델과 크기를 받을지
- 컨텍스트 길이(모델이 한 번에 기억할 텍스트 양)
- 이미지를 읽을지 여부(GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Clover, Kolibri 1은 이미지 미지원)

추천 기본값을 쓰려면 매번 Enter만 누르면 됩니다. 이후 모델(Qwen3.8-Flash-Next 약 70 GB, GLM 5.3 Flash 79~114 GB, DeepSeek V4 Flash 91 GB, Kolibri 1 29~48 GB, 나머지 8개 11~42 GB)을 다운로드하고 실행합니다. 다운로드가 중간에 멈추면 다시 실행하세요. 멈춘 지점부터 이어서 받습니다. 준비가 완료되면 API 주소가 `http://127.0.0.1:8080/v1`로 열립니다.
채팅용 앱이 필요하다면 [Linger](https://github.com/simplexai-labs/linger)를 추천하며, OpenAI 또는 Anthropic API를 지원하는 어떤 앱이든 사용할 수 있습니다.

설치 프로그램 목록에는 14개 모델이 모두 들어 있습니다. `./setup.sh --family glm`, `deepseek`, `lfm25`, `flint`, `qwen36`, `clover`, `ornith`,
`gemma4`, `tiel`, `minicpmv`, `kolibri`, `groot`, `inkling`처럼 지정하면 해당 모델 설정으로 바로 진입합니다([질문 항목 및 설정 파일 생성 설명](docs/GLM.md#install)).

> **모델이 처음 시작되는 동안 1~3분간 PC가 느려지거나 응답하지 않을 수 있습니다**(최초 실행 시 가장 깁니다).
> PolyStrata가 RAM에 35~55 GB를 불러와 일부를 그래픽카드용으로 잠그기 때문이며 정상 동작입니다. 창을 닫지 말고
> 기다리세요. 진행 중인 작업은 창에 계속 표시됩니다.

**다음에 다시 실행할 때**는 `START-HERE.bat`(또는 `./setup.sh`)만 다시 실행하면 됩니다. 중복 다운로드 없이 곧바로 시작됩니다. 모델을 종료하려면 실행 창을 닫으세요. `UPDATE.bat`(`./setup.sh --update`)는 모델을 시작하지 않고 PolyStrata만 업데이트합니다.
0.1.45-poly.10 이전 버전에서 넘어오는 경우 설정 스크립트가 `terminal/` 안으로 이동했습니다([변경 사항 안내](docs/INSTALL.md#coming-from-0145-poly10-or-older)).
업데이트, 다중 카드, 파일 저장 경로 및 모든 옵션 설명: [docs/INSTALL.md](docs/INSTALL.md).

**내 PC에서 얼마나 빠른지 측정해 보려면** `tools/BENCH.bat`(`tools/bench.sh`)를 실행하세요. 약 5~10분 동안 현재 설정으로 짧은 대화, 4K/16K 프롬프트, 에이전트 스타일 세션을 측정하고 공유 가능한 보고서를 작성합니다([방법](docs/COMMUNITY_BENCHMARKS.md#run-the-benchmark)).

## 어떤 모델을 선택할까요?

같은 모델이라도 압축 수준에 따라 여러 크기가 제공됩니다. 작은 크기는 더 빠르고 RAM을 덜 쓰며, 큰 크기는 원본 모델에 가깝습니다. 설치 시 Enter를 누르면 내 RAM과 그래픽카드에 맞는 크기를 고르며, 다른 크기를 원하면 설치 시 `--model <size>`를 추가하세요.

| 모델 | 설치 프로그램 기본 선택 | RAM이 더 적을 때 | 이름 지정 가능 크기 |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | 32 GB RAM: Coder; 48~64 GB: IQ2_XS; 96 GB 이상: IQ3_S |  | Q2_0, IQ3_XXS, Unsloth 4~8비트 파일 |
| [GLM 5.3 Flash](docs/models/glm.md) | 3.0BIT | UD-IQ2_XXS, 그다음 REAP50-Q3_K_M |  |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | UD-IQ2_XXS (단일 크기) |  |  |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | UD-Q4_K_XL | UD-Q3_K_XL | QAD-Q4_0, UD-Q6_K_XL, Q8_0 |
| [Flint 40B-A2.5B](docs/models/flint.md) | 약 40 GB RAM 이상부터 UD-Q4_K_XL | UD-Q3_K_XL | UD-Q6_K_XL, Q8_0 |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | Q3_K_M | APEX-I-NANOPLUS | Q4_K_M |
| [Ornith 1.5](docs/models/ornith.md) | APEX-I-COMPACT | APEX-I-MINI | APEX-I-QUALITY |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M, QAT-UD-Q4_K_XL |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | UD-Q3_K_XL | UD-IQ3_XXS | UD-Q4_K_XL |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | Q4_K_M | mix_q3gud_im | Q6_K |
| [Kolibri 1](docs/models/kolibri.md) | 약 48 GB RAM 이상부터 Q4_K_M | Q2_K | Q3_K_M |
| [Groot 19B-A3B 261023](docs/models/groot.md) | Q4_K_M | — | Q6_K, Q8_0 |
| [Inkling 2 Mini](docs/models/inkling.md) | UD-Q4_K_XL | UD-Q3_K_XL | UD-Q2_K_XL |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | 64 GB RAM부터 SQ-64, 96 GB부터 SQ-96, 128 GB부터 SQ-128 |  |  |

각 크기의 상세 설명, 다운로드 용량, 다른 카드 조합에서의 필요 RAM, 최대 크기 대비 품질 차이는 "얼마나 빠른가요?" 표에서 연결된 모델별 페이지를 참고하세요.

## 사용하기

14개 모델 모두 동일한 API와 방식으로 사용합니다.

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="docs/media/linger-desktop.jpg" width="900" alt="Mac에서 실행 중인 Linger: 에이전트가 작업 결과를 보고하는 채팅방과 그 옆에서 작업 중인 Chrome 창"></a><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a>: 여러 에이전트가 한 대의 컴퓨터와 이미 로그인해 둔 브라우저를 함께 사용합니다. Linger 프로젝트에서 제공한 이미지입니다.</sub></p>

- **개인 AI 에이전트 앱으로:** [Linger](https://github.com/simplexai-labs/linger)를 추천합니다. Mac(Apple Silicon), Windows, Linux용 빌드를 [최신 릴리스](https://github.com/simplexai-labs/linger/releases/latest)에서 받으세요.
- **터미널에서:** PolyStrata 폴더에서 `python polystrata.py --model <name>`을 실행하면 설치된 모델과 대화할 수 있고, `--list-models`로 목록을 확인할 수 있습니다([자세히 보기](docs/INSTALL.md#the-terminal)).
- **브라우저에서:** `http://127.0.0.1:8080`에서 모델 및 GPU/CPU/RAM 상태를 실시간으로 보는 **Monitor**, 켜 두면 별도 탭으로 [API 요청 모니터](docs/DETAILS.md#api-request-monitor)를 여는 **Requests**, 설정과 주소를 보여 주는 **About** 화면을 제공합니다. 두 개 이상 모델을 설치했다면 상단 목록에서 모델을 전환할 수 있습니다.
- **앱 및 코딩 에이전트 연결:** "OpenAI-compatible" 공급자를 추가하고 기본 URL에 **`http://127.0.0.1:8080/v1`**을 입력하세요. API 키와 모델 이름은 아무 값이나 넣어도 동작합니다.
  - Anthropic API를 사용하는 앱: `http://127.0.0.1:8080/v1/messages` (Claude Code의 경우 `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, 그리고 `strata-<model>.json`에 `"anthropic_thinking": "on_request"` 설정 — [이유 보기](docs/FAQ.md#can-i-use-it-with-claude-code-codex-or-other-apps)).
  - Codex CLI 등 OpenAI Responses API를 사용하는 앱: `/v1/responses` ([설정 안내](docs/DETAILS.md#the-responses-api-and-codex-cli)).
- **사고 수준(Thinking):** 앱의 "reasoning effort" 설정에서 **off, low, medium, high** 중 선택하세요. `off`가 가장 빠르고 `high`는 어려운 질문에 적합합니다.
- **스마트폰이나 다른 PC에서 접속:** `START-HERE.bat --setup --host 0.0.0.0 --api-key <secret>`. 외부 노출 시에는 반드시 키를 설정하세요.

모델별 차이점:

| | Qwen3.8-Flash-Next | GLM 5.3 Flash | DeepSeek V4 Flash | LFM2.5-24B-A2B | Flint 40B-A2.5B | Kolibri 1 | Qwen3.6-35B-A3B, Clover-35B-A3B-Preview, Ornith 1.5, Gemma 4 26B-A4B, Tiel Coder 35B-A3B, MiniCPM-V 4.7 35B-A3B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **이미지** | 설치 질문 "Images?"에 yes를 선택한 뒤 앱에서 이미지를 첨부하세요. 그래픽 메모리가 24 GB 미만이면 NVIDIA와 AMD 모두 CPU에서 이미지 인코더를 실행합니다. | 아직 미지원. | 텍스트만 읽습니다. | 텍스트만 읽습니다. | 텍스트만 읽습니다. | 텍스트만 읽습니다. | 설치 질문 "Images?"에 yes를 선택하면 Qwen3.8-Flash-Next와 동일하게 동작합니다. 16 GB 미만 카드에서는 CPU에서 이미지 인코더가 실행되며 이미지 한 장에 몇 초 걸립니다. Clover는 텍스트만 읽습니다. |
| **동시 요청** | 기본값은 한 번에 1건씩 처리하고 나머지는 대기합니다. `"parallel": 2`로 여러 요청을 동시에 처리할 수 있으며([BATCHING.md](docs/BATCHING.md)), 12 GB 카드에서는 응답 속도가 각각 느려집니다. | 한 번에 1건, 나머지는 대기. | 한 번에 1건, 나머지는 대기. | 한 번에 1건, 나머지는 대기. | 한 번에 1건, 나머지는 대기. | 한 번에 1건, 나머지는 대기. | 한 번에 1건, 나머지는 대기. |
| **여러 대화 유지** | 여유가 있으면 기본적으로 여러 대화를 RAM에 보관해 이어지는 메시지나 번갈아 호출하는 에이전트가 몇 초 안에 시작됩니다([세부 정보](docs/DETAILS.md#conversation-cache)). | 마지막 대화 1건을 유지합니다. 에이전트와 서브에이전트가 프롬프트를 다시 읽지 않고 번갈아 쓰도록 RAM에 여러 개를 유지할지 설치 시 묻습니다([방법](docs/GLM.md#several-conversations-at-once)). | GLM 5.3 Flash와 같음. | GLM 5.3 Flash와 같음. | GLM 5.3 Flash와 같음. | GLM 5.3 Flash와 같음. | GLM 5.3 Flash와 같음. |
| **긴 프롬프트** | 대화의 첫 메시지는 전체를 읽으며 30,000토큰당 약 1분이 걸립니다. | 첫 메시지 전체를 읽는 데 30,000토큰당 약 40초 걸립니다. | 첫 메시지 전체를 읽는 데 30,000토큰당 약 29초 걸립니다. | 첫 메시지 전체를 읽습니다. 30,000토큰에 워크스테이션에서 1.3~1.5초, 8 GB 노트북에서 8~10초 걸립니다. | 첫 메시지 전체를 읽습니다. 30,000토큰에 워크스테이션에서 약 2.3초, 8 GB 노트북에서 15~22초 걸립니다. | 첫 메시지 전체를 읽습니다. Q2_K 기준 30,000토큰에 워크스테이션 약 6초, 8 GB 노트북 약 40초 걸립니다. | 첫 메시지 전체를 읽습니다. 30,000토큰에 워크스테이션에서 4~5초, 8 GB 노트북에서 14~27초 걸립니다. |

더 보기: [파일 저장 위치](docs/INSTALL.md#where-things-are-stored), [API 상세](docs/DETAILS.md#using-it).

### 선택 사항: 모델 전체가 RAM에 들어갈 때 단일 카드 속도 더 높이기

두 가지 선택적(opt-in) 설정입니다(RubenTorney 기여, #1904 및 #1905). 단일 그래픽카드를 사용하고 모든 expert가 RAM에 들어가는 경우(PolyStrata arena 모드, 예: 64 GB PC에서 Q2_0 또는 IQ3_XXS)에 효과가 있습니다. PolyStrata의 `terminal` 폴더 안 설정 파일 `strata-<model>.json`([파일 위치](docs/INSTALL.md#where-things-are-stored))을 열어 다음을 추가하세요:

- **디코드 속도 향상:** `"args"` 목록에 `"--adapt-async", "1"`을 추가합니다. 답변을 멈추지 않고 보조 스레드에서 expert 캐시를 갱신합니다. RTX 5070 (Windows, Q2_0) 실측: 디코드 +4~5%, 코드 및 긴 문서에서 +7~10%. 답변이 기본값과 미세하게 달라질 수 있으나, 반복 실행해도 매번 동일하게 유지됩니다.
- **Windows 프롬프트 읽기 속도 향상:** `"env"` 블록에 `"STRATA_PIN_BY_NEED": "1"`을 추가합니다. Windows는 그래픽카드용으로 RAM의 약 절반만 잠글 수 있는데, 이 설정은 카드가 실제로 필요로 하는 expert를 우선 잠급니다. RTX 5070 실측: 프롬프트 읽기 +4.4%.

```json
"args": [ ..., "--adapt-async", "1" ],
"env": { "STRATA_PIN_BY_NEED": "1" }
```

수정 후 PolyStrata(`START-HERE.bat` 또는 `./setup.sh`)를 재시작하세요. 원래대로 되돌리려면 추가한 두 항목을 지우면 됩니다.

## 문제가 생겼나요?

- **PolyStrata를 처음 켤 때 PC가 멈춘 것처럼 보입니다.** 모델을 로드하는 동안 흔히 일어나는 현상입니다. 창을 닫지 말고 기다려 보세요. 10분이 지나도 멈춰 있으면 PC를 재부팅한 뒤 다른 프로그램을 닫고 다시 시도하거나 더 작은 크기를 선택하세요.
- **다운로드나 설치 도중에 멈췄습니다.** `START-HERE.bat`(또는 `./setup.sh`)를 다시 실행하세요. 멈춘 부분부터 이어서 진행됩니다.
- **매우 느리고 디스크 LED가 계속 깜박이거나 `"the engine stopped unexpectedly"` 오류가 납니다.** PC의 여유 RAM이 부족합니다. 브라우저 등 메모리를 많이 쓰는 다른 프로그램을 닫거나 더 작은 크기(Q2_0 또는 IQ2_XS)를 선택하세요.
- **8080 포트가 이미 사용 중이라고 나옵니다.** PolyStrata가 이미 실행 중입니다. 열려 있는 실행 창을 찾아보세요.

추가 문제와 해결 방법: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). 그래도 해결되지 않으면 `terminal` 폴더의 `strata-<model>.log`를 첨부해 [이슈](https://github.com/simplexai-labs/PolyStrata/issues)를 등록해 주세요. 보안 취약점을 발견했다면 [SECURITY.md](SECURITY.md)를 통해 비공개로 제보해 주세요.

## 어떻게 동작하나요?

이와 같은 대형 모델은 보통 수백 기가바이트의 그래픽 메모리를 갖춘 서버에서 실행합니다. 일반 PC 그래픽카드는 8~32 GB입니다. PolyStrata는 **PC 전체 자원으로 작업을 나누어** 모델이 실행되도록 합니다. 주방에 비유하면 자주 쓰는 도구는 조리대에 올려 두고 나머지는 식료품 저장실에 보관하는 것과 같습니다.

모델별 도식과 동작 원리: [docs/HOW_IT_WORKS_MODELS.md](docs/HOW_IT_WORKS_MODELS.md).

## PolyStrata로 만든 프로젝트

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="https://raw.githubusercontent.com/simplexai-labs/linger/main/assets/linger-story.webp" width="820" alt="28초로 보는 Linger: 노트북을 열고 로컬 모델을 설정한 뒤 앱을 연결합니다. 메일과 채팅, 회의가 공유 기억이 됩니다. 요청 한 번으로 에이전트 팀이 꾸려지고, 에이전트가 브라우저를 사용하다 메일을 보내기 전에 승인을 기다립니다. 제때 알림이 캘린더 예약으로 이어진 뒤 노트북을 닫습니다."></a><br>
<sub>28초로 보는 Linger: 로컬 모델을 설정하고 앱을 연결하며 메일과 회의를 기억으로 만들고, 메일을 보내기 전에 확인을 받습니다.</sub></p>

**[Linger](https://github.com/simplexai-labs/linger)**는 내 PC 안에서만 동작하며 로컬 모델 구동에 PolyStrata를 사용하는 오픈 소스 개인용 에이전트입니다. 여러 앱에서 필요한 내용을 찾아내고 중요한 사실을 기억하며 자리를 비운 사이에도 할 일을 처리합니다. [문서](https://docs.heylinger.com/) · [GitHub](https://github.com/simplexai-labs/linger)

PolyStrata 기반으로 무언가를 만드셨나요? [이슈](https://github.com/simplexai-labs/PolyStrata/issues)를 열어 주시면 이곳에 추가해 드립니다.

## 크레딧 및 라이선스

Qwen3.8-Flash-Next는 [Qwen 팀](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)이 만들었으며, [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), UkisAI (Swift 1.5), Unsloth가 압축했습니다.
GLM 5.3 Flash는 [neuralll](https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF), Unsloth, patrickbdevaney의 파일로 동작합니다.
Qwen3.6-35B-A3B는 Qwen 팀, Gemma 4는 Google, DeepSeek V4 Flash는 DeepSeek의 모델이며 세 모델 모두 [Unsloth](https://huggingface.co/unsloth)의 양자화를 사용합니다.
LFM2.5-24B-A2B는 [Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B)의 모델이며 Unsloth 양자화와 Liquid AI 자체 QAD-Q4_0 버전을 지원합니다.
Flint 40B-A2.5B는 [Recursive](https://huggingface.co/RecursiveSI/flint)의 모델이며 Unsloth 양자화를 사용합니다.
Inkling 2 Mini는 [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini)의 모델이며 Unsloth 양자화를 사용합니다.
Groot 19B-A3B 261023은 GrootTeam의 모델이며 [bartowski](https://huggingface.co/bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF)의 양자화를 사용합니다.
Kolibri 1은 [Aleph Alpha](https://huggingface.co/Aleph-Alpha/Kolibri-1)의 모델이며 [Hob-forge](https://huggingface.co/Hob-forge/Kolibri-1-GGUF)의 GGUF 변환본을 사용합니다.
Clover-35B-A3B-Preview는 [DiffuSpace](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)의 모델이며 [maternion](https://huggingface.co/maternion/Clover-35B-A3B-Preview-GGUF)의 양자화와 IsValorum의 APEX 버전을 사용합니다.
Ornith 1.5는 ornith-ai의 모델이며 [mudler](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF)의 APEX 양자화를 사용합니다.
Tiel Coder 35B-A3B는 [peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP)이 양자화한 Ornith 1.5로, [u/Sensitive_Song4219](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf3r111/)가 PolyStrata에서 동작함을 확인했습니다.
MiniCPM-V 4.7 35B-A3B는 [OpenBMB](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf)의 자체 양자화 모델이며 [iMilnb](https://github.com/iMilnb)가 PolyStrata에 포팅했습니다.
PolyStrata는 Niko1221과 기여자들의 [Strata](https://github.com/Niko1221/Strata)를 바탕으로 만들어졌으며 [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)의 일부를 사용합니다.
전체 크레딧: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). PolyStrata는 [MIT License](LICENSE)를 따르는 오픈 소스입니다. 일부 구성 요소와 각 모델에는 개별 라이선스가 적용됩니다([상세 목록](docs/HOW_IT_WORKS.md#license)).
