<h1 align="center">PolyStrata</h1>

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Türkçe](README.tr.md) · [한국어](README.ko.md) · **Magyar**

<p align="center"><b>Nagy AI-modellek futtatása a saját PC-den</b><br>
Qwen3.8-Flash-Next, Hy4-Flash, GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Qwen3.6, Clover, Ornith 1.5, Gemma 4, Tiel Coder, MiniCPM-V és Kolibri 1 · ingyenes és nyílt forráskódú</p>

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img height="28" alt="A Linger használja" src="docs/media/used-by-linger.svg"></a></p>

<p align="center"><img src="docs/media/speed.svg" width="820" alt="Tokenek másodpercenként válaszírás közben: a Qwen3.6-35B-A3B egy 8 GB-os kártyával felszerelt laptopon 106, egy RTX 4090 D-n pedig 374 token/s sebességgel ír"></p>

<p align="center"><img src="docs/media/claude-code-demo.gif" width="820" alt="Claude Code egy terminálban a PolyStrata API Monitorja mellett"><br>
<sub>Claude Code Qwen3.6-35B-A3B UD-Q3_K_M modellen, a 8 GB-os kártyával felszerelt laptopon, valós időben: hozzáad egy <code>--json</code> kapcsolót egy kis programhoz, tesztet ír hozzá, majd lefuttatja a teszteket. A szerver induláskor betöltötte a Claude Code rendszerpromptját (<code>"warm_start": true</code>).</sub></p>

<p align="center"><img src="docs/media/linger-inkling-3d.gif" width="820" alt="A Linger a PolyStratán egy 3D-s falut ír"><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a> a PolyStratán: Inkling 2 Mini UD-Q3_K_XL a 8 GB-os kártyával felszerelt laptopon, körülbelül 33 token/s sebességgel, egy low-poly falut ír egyetlen three.js fájlba, a Linger pedig megnyitja azt.</sub></p>

A PolyStrata nagy AI-modelleket futtat egy átlagos PC-n olyan modelleket, amelyekhez általában szerver kell. Csevegnek, kódot írnak, és együtt dolgoznak
az alkalmazásaiddal és kódoló ágenseiddel. Semmi sem hagyja el a PC-det.

Tizennégy modellt futtat, két motorral:

- **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**
  12 GB-os vagy nagyobb NVIDIA vagy AMD videokártyán, Windowson vagy Linuxon. Képeket is tud feldolgozni. A motorja a Strata projekté, változtatás nélkül.

A másik tizenhárom a PolyStratához írt motoron fut, egy NVIDIA kártyával vagy [kettővel](docs/MULTI_GPU.md#the-strata-poly-models): Linuxon, és a GLM 5.3 Flash és a
DeepSeek V4 Flash kivételével Windowson is. Kísérleti jellegűek: futottak egy 32 GB-os kártyával felszerelt PC-n, a kisebb modellek közül kilenc egy 8 GB-os kártyával felszerelt laptopon is,
  a Groot pedig egy 8 GB-os RTX 5060-nal felszerelt PC-n.

- **[GLM 5.3 Flash](docs/models/glm.md)**, a legnagyobb: 79-114 GB-os fájl, amelynek a nagy része RAM-ban marad.
- **[DeepSeek V4 Flash](docs/models/deepseek.md)**, 91 GB-os fájl, amelynek a nagy része szintén RAM-ban marad. A beszélgetéshez tartozó memóriája
  kicsi: egy 128K kontextus 0,7 GB-tal több VRAM-ot igényel, mint egy 32K kontextus.
- **[LFM2.5-24B-A2B](docs/models/lfm25.md)** a Liquid AI-tól, 11-25 GB-os fájl. Rétegeinek többsége nem használ attentiont, így egy
  hosszú beszélgetés kevés VRAM-ot igényel: egy 128K kontextus 2 GB-tal többet igényel, mint egy 32K. Licence csak azoknak a cégeknek
  engedélyezi a kereskedelmi felhasználást, amelyek éves árbevétele 10 millió dollár alatt van.
- **[Flint 40B-A2.5B](docs/models/flint.md)** a Recursive-től, kódoló ágensekhez készült: 18-42 GB-os fájl. Rétegeinek többsége
  csak 513 tokenre tekint vissza, így egy hosszú beszélgetés kevés VRAM-ot igényel: egy 128K kontextus 2,6 GB-tal többet igényel, mint egy 32K.
- **[Qwen3.6-35B-A3B](docs/models/qwen36.md)**, 13-23 GB-os fájl. Képeket is tud feldolgozni.
- **[Groot 19B-A3B 261023](docs/models/groot.md)**, kísérleti telepítő-integráció Bartowski három kvantált változatához,
  Q4_K_M, Q6_K és Q8_0 (12,5-20,2 GB), MTP-vel és opcionális képprojektorral. A Q4_K_M szöveges módja futott egy
  8 GB-os RTX 5060-on és egy RTX 5090-en Linux alatt; a képek, a Q6_K és a Q8_0 még tesztelés előtt állnak.
- **[Inkling 2 Mini](docs/models/inkling.md)** a Thinking Machines-tól, kísérleti: 9-18 GB-os fájl. Futott
  Linuxon egy 32 GB-os NVIDIA kártyával és Windowson egy 8 GB-os laptopkártyával. Képeket is tud feldolgozni, egyszerre csak egy kérést dolgoz fel.
- **[Clover-35B-A3B-Preview](docs/models/clover.md)** a DiffuSpace-től, a Qwen3.6-35B-A3B továbbtanítva arra, hogy egyszerre egy
  tokenblokkot is ki tudjon adni: 13-21 GB-os fájl. Csak szöveget kezel.
- **[Ornith 1.5](docs/models/ornith.md)**, amely a Qwen3.6-35B-A3B architektúráját használja, de más súlyokkal: 14-24 GB-os fájl. Képeket
  is tud feldolgozni.
- **[Gemma 4 26B-A4B](docs/models/gemma4.md)**, 11-17 GB-os fájl. Képeket is tud feldolgozni.
- **[Tiel Coder 35B-A3B](docs/models/tiel.md)**, az Ornith 1.5 peculiar-ragdoll kódoló ágensekhez kvantált változata: 14-23 GB-os fájl. Képeket
  is tud feldolgozni.
- **[MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md)** az OpenBMB-től, amely a Qwen3.6-35B-A3B architektúráját használja saját súlyokkal, és képek feldolgozására készült: 16-29 GB-os fájl.
- **[Kolibri 1](docs/models/kolibri.md)** az Aleph Alpha-tól, amely angolul és németül is tud írni: 29-48 GB-os fájl,
  amelynek nagy része kis kártya mellett is RAM-ban marad.
- **[Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)** a Tencenttől, 220B-A12B, a Strata projekt saját motorján (`strata-hy4`): 130-181 GB-os fájl,
  64 GB RAM-tól, 8 GB-os kártya mellett. Képeket is tud feldolgozni.
- **[Qwen4-35B-A3B](docs/models/qwen4.md)** a Qwentől, 35B-A3B (40 réteg + PLE n-gram táblázat), a `strata-poly` motoron (`--family qwen4`, Windows/Linux CUDA és HIP, valamint macOS Apple Silicon Metal):
  24,5-62,3 GB az Unsloth Dynamic GGUF-jei között (16-48 GB RAM), kompakt gondolkodással, eszközhívással, látással, beágyazott MTP-vel és DFlash2-vel (mért értékek: akár 305 token/s RTX PRO 6000 Blackwell `UD-Q4_K_XL` esetén, 314 token/s RTX 4090 D `UD-IQ2_XS` esetén, 72 token/s RTX 5060 Laptop 8 GB esetén, és 158 token/s Apple M5 Ultra Metal esetén; az AMD HIP forráskódja hordozható, hardveren még nem tesztelték).
  Az ISTA-DASLab ugyanannak a modellnek a 2-3 bites GSQ-RCO buildjei a `--family qwen4-gsq` kapcsolóval érhetők el (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S; méretük a rögzített fejlécekből származik, saját hardveren még nem mértük őket).
  Az UkisAI ugyanannak a modellnek a Swift finomhangolása, ugyanazokban a 2-3 bites buildekben, a `--family qwen4-gsq-swift` kapcsolóval érhető el (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S; méretük a rögzített fejlécekből származik, saját hardveren még nem mértük őket).

A szerver futás közben is tud váltani a telepített modellek között ([hogyan](docs/BACKENDS.md#changing-the-model)).

A PolyStratát [VecSzn](https://github.com/VecSzn) hozta létre.
A PolyStrata Niko1221 [Strata](https://github.com/Niko1221/Strata) projektjére épül.
Miért külön repo ez, AMD és kisebb kártyák, finomhangolások és egyéb kérdések: [GYIK](docs/FAQ.md).

## Milyen gyors?

Egy token körülbelül ¾ szó.

- **Válaszírás:** milyen gyorsan jelenik meg a válasz egy rövid csevegésben. Másodpercenként 60 token gyorsabb, mint ahogy olvasni tudsz.
- **Promptfeldolgozás:** milyen gyorsan dolgozza fel, amit küldesz (dokumentumot, kódot vagy csevegési előzményt).

A táblázat annak a méretnek a sebességét mutatja token/másodpercben, amelyet a telepítő az adott modellhez választ. Minden méret adatai, a llama.cpp-vel való összehasonlítás és a mérés módja az egyes modellek oldalán található.

| Modell | 8 GB-os kártyás laptop<br>ír / olvas | RTX 4090 D<br>ír / olvas | Minden méret |
| --- | ---: | ---: | --- |
| LFM2.5-24B-A2B | 86 / 4035 | 365 / 16,669 | [LFM2.5](docs/models/lfm25.md) |
| Flint 40B-A2.5B | 64 / 2643 | 166 / 6301 | [Flint](docs/models/flint.md) |
| Qwen3.6-35B-A3B | 106 / 2483 | 374 / 10,672 | [Qwen3.6](docs/models/qwen36.md) |
| Clover-35B-A3B-Preview | 83 / 2242 | 250 / 9891 | [Clover](docs/models/clover.md) |
| Ornith 1.5 | 87 / 2362 | 273 / 10,038 | [Ornith](docs/models/ornith.md) |
| Gemma 4 26B-A4B | 92 / 2187 | 281 / 7575 | [Gemma 4](docs/models/gemma4.md) |
| Tiel Coder 35B-A3B | 89 / 2517 | 311 / 10,774 | [Tiel Coder](docs/models/tiel.md) |
| MiniCPM-V 4.7 35B-A3B | 79 / 2263 | 263 / 10,121 | [MiniCPM-V](docs/models/minicpmv.md) |
| Kolibri 1 | 66 / 851 | 157 / 3276 | [Kolibri 1](docs/models/kolibri.md) |
| GLM 5.3 Flash | nem fut rajta: 32 GB-os kártya kell | nem fut rajta: 68 GB RAM kell | [GLM](docs/models/glm.md) |
| DeepSeek V4 Flash | nem fut rajta: 32 GB-os kártya kell | nem fut rajta: 80 GB RAM kell | [DeepSeek](docs/models/deepseek.md) |
| Inkling 2 Mini | 53 / 892 | 221 / 3106 | [Inkling 2 Mini](docs/models/inkling.md) |
| Groot 19B-A3B 261023 | 97 / 2785 | 330 / 10,919 | [Groot](docs/models/groot.md) |
| Hy4-Flash | nem fut rajta: 64 GB RAM kell | nem fut rajta: 64 GB RAM kell | [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) |

Laptop: RTX 4070 Laptop (8 GB), Core i7-14700HX, 32 GB RAM. Munkaállomás: RTX 4090 D (24 GB), Xeon Gold 6330, 62 GB RAM. A Flint a laptopon UD-Q3_K_XL, a telepítő 32 GB RAM mellett ezt választja, a munkaállomáson pedig UD-Q4_K_XL. A Kolibri 1 mindkettőn Q2_K.

A Qwen3.8-Flash-Next és a Hy4-Flash a Strata projekt motorjain fut, és az a projekt mérte őket. Qwen3.8-Flash-Next egy RTX 5070-nel (12 GB) és 64 GB RAM-mal felszerelt PC-n: IQ2_XS másodpercenként 79 tokent ír, egy 32K promptot pedig 2090 token/s sebességgel dolgoz fel ([minden méret](docs/models/qwen38.md)). Hy4-Flash RTX 5090-en: 90-111 token/s, egy 128K promptot pedig 1694 token/s sebességgel dolgoz fel ([a kiadása](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)).

A PolyStrata saját motorjának tizenhárom modelljét a saját benchmarkjával mértük, amelyet te is lefuttathatsz a gépeden:
`python polystrata.py benchmark --model <name> --prompt-tokens 24000`
([mit küld és mit ír ki](docs/BACKENDS.md#benchmark)).
Mások mérései a saját kártyájukon, és hogyan hasonlítsd össze a saját gépeden a llama.cpp-vel:
[közösségi eredmények](docs/COMMUNITY_BENCHMARKS.md#the-models-polystrata-adds).
A laptopon a PolyStrata 2,7-3,5-szer gyorsabban dolgozta fel a promptokat, mint a llama.cpp b11540, és 1,5-1,8-szor gyorsabban
írt, Qwen3.6-tal és Tiel Coderrel is ([a két futtatás](docs/COMMUNITY_BENCHMARKS.md#comparing-with-llamacpp)).

## Mennyi RAM-ot használ

A 0.1.45-poly.7 óta a tizenhárom modell motorja kevesebb RAM-ot foglal: már nem tartja a RAM-ban a modellfájl azon
részeit, amelyek a videokártyán is megvannak. A laptopon a Qwen3.6-35B-A3B egy 32 000 tokenes prompt után 17,9 GiB-ot
foglalt a 0.1.45-poly.6-tal, most pedig 13,1 GiB-ot, és ugyanolyan gyorsan ír. Linux alatt 17,8-ról 12,6 GiB-ra
csökkent.

Kevesebb RAM-foglaláshoz add hozzá a `"--ram-experts-mib", "6144"` értéket a `strata-<model>.json`
`"args"` listájához ([hol](docs/INSTALL.md#where-things-are-stored)), és indítsd újra. A motor ekkor ennyi MiB
RAM-ot foglal le a VRAM-on kívül maradó experteknek, válaszadás közben is, és ezt induláskor ki is írja. A többi
a rendszer fájlgyorsítótárában marad, onnan más programok is felhasználhatják, a motor pedig onnan olvassa be,
amikor egy tokenhez szüksége van rájuk. Ha az expertek elférnek a szabad RAM-ban, ez alapból ki van
kapcsolva, mert lassabb az írás, és még dolgozunk ezen; ha nem férnek el, a motor automatikusan bekapcsolja (lásd alább). A
laptopon (RTX 4070 Laptop 8 GB, 32 GB RAM, Windows 11), Qwen3.6-35B-A3B UD-Q3_K_M:

| | alapértelmezett | `--ram-experts-mib 6144` |
| --- | ---: | ---: |
| Betöltés után lefoglalt RAM | 11,7 GiB | **6,5 GiB** |
| csúcsérték írás közben: rövid csevegés / 32K prompt után | 14,3 / 14,0 GiB | **6,7 / 7,3 GiB** |
| kérések között | 12,8 GiB | **7,1 GiB** |
| Írási sebesség (token/s): első rövid csevegés | 71,6 | 69,4 (3%-kal lassabb) |
| a 32K prompt után | 65,4 | 63,7 (3%-kal lassabb) |
| egy rövid csevegés ezután | 84,2 | 72,9 (13%-kal lassabb) |
| hosszú válasz (rövid csevegés 1024 tokenje) | 90,6 | 78,3 (14%-kal lassabb) |

Ebben a mérésben más programok is használták a VRAM egy részét, ezért mindkét oszlop lassabb,
mint szabad kártyával. Két másik mérésben a 32K prompt után 6-8%-kal, az azt követő csevegésben 8-10%-kal volt
lassabb az írás. Linux alatt (kb. 8 GB-ra korlátozott RTX PRO 6000-en) 12,3-14,3 helyett
7,0-7,7 GiB-ot foglalt, és 7-14%-kal lassabban írt. Ha az expert cache rögzített, ahogyan kiadás
ellenőrzésekor, a válaszok tokenről tokenre azonosak.

Ha a VRAM-on kívüli expertek nem férnek el a szabad RAM-ban, a motor a leggyakrabban használtakat tartja meg,
a szabad RAM-nál 4 GiB-tal kisebb keretben, a többit pedig SSD-ről olvassa be, amikor egy tokenhez kell;
ezt induláskor ki is írja. Korábban mindet memóriába képezte, és a rendszer laponként, oldalhibákkal olvasta
vissza őket. A konténer memóriakorlátját is figyelembe veszi. Linux alatt mérve, kb. 8 GB-ra korlátozott
RTX PRO 6000-en, a motort 12, illetve 10 GB RAM-ra korlátozva - amennyi egy 16 GB-os gépen jutna neki -, úgy,
hogy a modellfájl minden indításkor kívül volt a fájlgyorsítótáron: Qwen3.6-35B-A3B UD-Q3_K_M, token/s az első rövid
csevegésben, egy 24 000 tokenes prompt után és az azt követő rövid csevegésben.

| RAM a motornak | minden expert memóriába képezve (korábban) | jelenlegi keret |
| --- | ---: | ---: |
| 12 GB | 51 / 75-78 / 94-98 | **57-60 / 77-85 / 131-139** |
| 10 GB | 39 / 48 / 69 | **51 / 64 / 92** |

Korlát nélkül ugyanez a gép 63 / 169 / 203 tokent ír másodpercenként. Windowson, ahol ugyanez a kód fut, nem mérték.
A `"--ram-experts-mib", "-1"` minden expertet memóriába képezve tart, mint korábban.

Másik lehetőségként a `"--lock-experts"` a VRAM-on kívüli experteket a RAM-ban tartja, így a rendszer nem adhatja
oda a memóriájukat más programoknak, és a motornak később nem kell újra SSD-ről beolvasnia őket. Egy NVIDIA
kártyán a motor betöltéskor rögzített (pinned) memóriába másolja őket, amelyet a rendszer nem lapoz ki, és amelyet
az `ulimit -l` sem korlátoz; a VRAM-ból később kikerülő expertet kérések között tölti be a modellfájlból.
Ahol ez nem történik meg (AMD kártya, Mac, kártyák között megosztott rétegek, túl kevés szabad RAM), ott
a modellfájl lapjait zárolja; Linux alatt ez az `ulimit -l` korlátnál megáll, a motor pedig induláskor kiírja
a korlátot és azt, hogyan emelheted meg.

A promptfeldolgozáshoz is 350-400 MiB-tal kevesebb VRAM kell: ez az expert cache-be kerül
(a Qwen3.6 2444 helyett 2712 expertet tart a VRAM-ban), vagy a `--vram-reserve-mib` kapcsolóval más programoknak hagyható.
Hogyan működik, és hogyan mérték: [docs/BACKENDS.md](docs/BACKENDS.md#less-of-the-pcs-ram-and-vram).

## Rendszerkövetelmények

| Modell | Videokártya | RAM (telepítő által választott mérethez) | Tárhely | Rendszer |
| --- | --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | NVIDIA RTX 20-50 sorozat, vagy AMD RX 6800 / 6900, RX 7700 XT / 7800 XT / 7900 XT / XTX, RX 9060 XT / 9070 / 9070 XT, Radeon AI PRO R9700; 12 GB vagy több | 32 GB vagy több; 64 GB-tal minden méret fut | körülbelül 80 GB | Windows, Linux |
| [GLM 5.3 Flash](docs/models/glm.md) | NVIDIA RTX 20 sorozat vagy újabb; csak 32 GB-os kártyán tesztelték | 96 GB 32 GB-os kártya mellett | 79-114 GB, SSD-n | Linux |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | ugyanaz, mint fent | 72 GB 32 GB-os kártya mellett | 91 GB, SSD-n | Linux |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | NVIDIA RTX 20 sorozat vagy újabb, 8 GB vagy több | körülbelül 20 GB 8 GB-os kártya mellett | 11-25 GB | Windows, Linux, Mac (béta) |
| [Flint 40B-A2.5B](docs/models/flint.md) | ugyanaz, mint fent | körülbelül 22 GB 8 GB-os kártya mellett | 18-42 GB | Windows, Linux |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | ugyanaz, mint fent; AMD béta támogatással | körülbelül 21 GB 8 GB-os kártya mellett | 13-23 GB | Windows, Linux, Mac (béta) |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | NVIDIA RTX 20 sorozat vagy újabb, 8 GB vagy több | körülbelül 20 GB 8 GB-os kártya mellett | 13-21 GB | Windows, Linux |
| [Ornith 1.5](docs/models/ornith.md) | ugyanaz, mint fent; AMD béta támogatással | körülbelül 22 GB 8 GB-os kártya mellett | 14-24 GB | Windows, Linux |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | ugyanaz, mint fent; AMD béta támogatással | körülbelül 18 GB 8 GB-os kártya mellett | 11-17 GB | Windows, Linux |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | ugyanaz, mint fent; AMD béta támogatással | körülbelül 21 GB 8 GB-os kártya mellett | 14-23 GB | Windows, Linux |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | ugyanaz, mint fent; AMD béta támogatással | körülbelül 25 GB 8 GB-os kártya mellett | 16-29 GB | Windows, Linux |
| [Kolibri 1](docs/models/kolibri.md) | NVIDIA RTX 20 sorozat vagy újabb, 8 GB vagy több | körülbelül 33 GB 8 GB-os kártya mellett | 29-48 GB | Windows, Linux |
| [Groot 19B-A3B 261023](docs/models/groot.md) (kísérleti) | közös CUDA/HIP backend; Q4_K_M szöveges módban futott 8 GB-os RTX 5060-on (mért csúcs: 7,05 GiB VRAM, 21,8 GiB RAM) | körülbelül 17 GB 8 GB-os kártya mellett Q4_K_M-hez, a telepítő becslése | 12,5-20,2 GB; képekhez további 0,9 GB kell | Windows, Linux; képeket, Q6_K-t és Q8_0-t még nem tesztelték |
| [Inkling 2 Mini](docs/models/inkling.md) (kísérleti) | NVIDIA, 8 GB vagy több; tesztelték RTX 4090 D-n és RTX 4070 Laptopon (8 GB, UD-Q3_K_XL) | körülbelül 21 GB 8 GB-os kártya mellett UD-Q4_K_XL-hez, a telepítő becslése | 9-18 GB | Windows, Linux, Mac (béta) |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) (a Strata projekt motorja) | NVIDIA V100-tól RTX 50-ig, 8 GB vagy több; AMD RX 6000-től 9000-ig és Strix Halo; Intel Arc | 64 GB vagy több az SQ-64-hez, 96 GB az SQ-96-hoz, 128 GB az SQ-128-hoz | 130-181 GB, SSD-n | Windows, Linux, Mac |

A RAM-értékek a telepítő becslései; nagyobb kártya mellett kevesebb is elég. A telepítő mindent elintéz: Windowson kész
motort tölt le, és csak AVX2 nélküli processzoron, a PolyStrata saját modelljeihez AMD kártyán, vagy akkor
fordítja le a gépeden, ha a példányod motorja újabb a legfrissebb kiadásnál; ilyenkor felajánlja a szükséges eszközök telepítését. Két
vagy három kártya közösen is futtathat egy modellt ([több GPU](docs/MULTI_GPU.md)). Régebbi videokártyák, Intel Arc, Apple
Silicon Mac-ek (Qwen3.8-Flash-Next, valamint Qwen3.6, LFM2.5 és Inkling 2 Mini bétaként), Strix Halo és régebbi,
AVX2 nélküli processzorok: [a teljes lista](docs/INSTALL.md#what-you-need). Részletek minden modellről a saját oldalán találhatók.

Hogy a Qwen3.6-hoz, a Cloverhez, az Ornith 1.5-höz, a Gemma 4-hez, a Tiel Coderhez és a MiniCPM-V-hez pontosan
mi kell, és ezt hogyan ellenőrizték: [docs/BACKENDS.md](docs/BACKENDS.md#install).

## Telepítés

### Bízd az AI-asszisztensedre

Használsz AI kódoló asszisztenst (Claude Code, Cursor, Codex, GitHub Copilot, ...)? Másold be neki ezt:

```text
Set up PolyStrata on this PC for me: https://github.com/simplexai-labs/PolyStrata - follow docs/AI_SETUP.md in that repository.
```

Ellenőrzi a videokártyádat, a RAM-odat és a tárhelyedet, és kiválasztja a gépedhez illő modellt. Aztán telepíti, elindítja, és elmondja,
hogyan kapcsold hozzá az alkalmazásaidat. Az AI eszközök a PolyStratát az
[MCP-szerverén](docs/MCP_SERVER.md) keresztül telepíteni, indítani és leállítani is tudják.

### Vagy csináld magad

[Töltsd le a PolyStratát](https://github.com/simplexai-labs/PolyStrata/archive/refs/heads/main.zip) és csomagold ki, vagy klónozd git-tel.
**Windows:** kattints duplán a **`START-HERE.bat`** fájlra. **Linux:** futtasd a **`./setup.sh`** parancsot a PolyStrata mappában.

**Mac (Apple Silicon, M1-től M5-ig, macOS 15 vagy újabb):** telepítsd egyszer az Apple Command Line Tools eszközöket
(`xcode-select --install` a Terminalban; maga az Xcode nem kell). Aztán nyisd meg a Terminalt a PolyStrata mappában, és futtasd a
**`./setup.sh`** parancsot. Ez a Maceden fordítja le a motort (kb. 7 perc), ugyanazokat kérdezi, letölti a modellt
és elindítja. Következő indításkor a `./setup.sh` azonnal elindul. Melyik méret fér el a gépeden, és mennyire gyors:
[docs/MAC.md](docs/MAC.md). Alapból a Qwen3.8-Flash-Next modellt telepíti. A `./setup.sh --family qwen36` vagy `--family lfm25`
helyette a Qwen3.6 vagy az LFM2.5 modellt telepíti, béta Metal motorral: M5 Ultrán a Qwen3.6 UD-Q2_K_XL
másodpercenként 134 tokent írt rövid csevegésben, egy 3768 tokenes promptot pedig 2978 token/s sebességgel dolgozott fel. A `--family inkling` ugyanígy telepíti az Inkling 2
Mini modellt: M5 Ultrán az UD-Q3_K_XL másodpercenként 105 tokent írt rövid csevegésben, egy 32 768 tokenes promptot 2442
token/s sebességgel dolgozott fel, utána pedig másodpercenként 107 tokent írt; a képeket a CPU dolgozza fel. A telepítő Macen a GLM, DeepSeek, Ornith, Gemma
4, Tiel Coder és MiniCPM-V modelleket is kínál, de valódi súlyokkal ott még nem tesztelték őket. A Kolibri, Flint és
Clover NVIDIA vagy AMD kártyát igényel.

A telepítő felismeri a kártyádat, és a megfelelő motort állítja be. Néhány dolgot kérdez:

- melyik modellt és melyik méretet,
- mekkora kontextust (mennyi szöveget tartson észben a modell),
- kezeljen-e képeket (a GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Clover és Kolibri 1 nem kezel).

Az ajánlott válaszhoz mindenhol nyomj Entert. Aztán letölti a modellt (kb. 70 GB a Qwen3.8-Flash-Next,
79-114 GB a GLM 5.3 Flash, 91 GB a DeepSeek V4 Flash, 29-48 GB a Kolibri 1, 11-42 GB a többi nyolc esetében), és elindítja. Ha a letöltés megszakad, indítsd újra:
onnan folytatja, ahol abbahagyta. Ha kész, az API itt érhető el: `http://127.0.0.1:8080/v1`.
Csevegéshez a [Lingert](https://github.com/simplexai-labs/linger) ajánljuk. Minden OpenAI- vagy Anthropic API-kompatibilis alkalmazás működik.

Mind a tizennégy megtalálható a telepítő modellistájában. A `./setup.sh --family glm`, `deepseek`, `lfm25`, `flint`, `qwen36`, `clover`, `ornith`,
`gemma4`, `tiel`, `minicpmv`, `kolibri`, `groot` vagy `inkling` közvetlenül ahhoz visz ([mit kérdez és mit ír](docs/GLM.md#install)).

> **A modell indulása közben a PC-d 1-3 percre belassulhat vagy nem reagálhat** (először tart a legtovább).
> A PolyStrata 35-55 GB-ot tölt be a RAM-ba, és egy részét a videokártyának foglalja le. Ez rendben van. Várj, és ne
> zárd be az ablakot; az ablak mutatja, mit csinál a PolyStrata.

**Következő alkalommal** indítsd újra a `START-HERE.bat` fájllal (vagy a `./setup.sh` paranccsal). Azonnal elindul, és nem tölt le semmit újra. A modell
leállításához zárd be az ablakot. Az `UPDATE.bat` (`./setup.sh --update`) elindítás nélkül frissíti a PolyStratát.
0.1.45-poly.10 vagy régebbi verzióról frissítve: a telepítő fájljai átkerültek a `terminal/` mappába ([mit kell megváltoztatni](docs/INSTALL.md#coming-from-0145-poly10-or-older)).
Frissítés, több kártya, a fájlok helye és az összes beállítás: [docs/INSTALL.md](docs/INSTALL.md).

**Gyors a gépeden?** Futtasd a `tools/BENCH.bat` fájlt (`tools/bench.sh`): kb. 5-10 perc alatt a saját beállításaiddal méri a csevegést, a 4K/16K promptokat és egy ügynökszerű munkamenetet, majd megosztható jelentést készít ([hogyan](docs/COMMUNITY_BENCHMARKS.md#run-the-benchmark)).

## Melyik modellt válasszam?

Ugyanaz a modell többféle tömörítésű méretben érhető el: a kisebb gyorsabb, és kevesebb RAM kell neki, a nagyobb közelebb áll az eredeti minőséghez. Enterrel a telepítő a gépedhez illő méretet választja; másik mérethez telepítéskor add meg a `--model <size>` kapcsolót.

| Modell | Telepítő választása | Kevesebb RAM-mal | További méretek |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | 32 GB RAM: Coder; 48-64 GB: IQ2_XS; 96 GB vagy több: IQ3_S |  | Q2_0, IQ3_XXS, Unsloth 4-8 bites fájljai |
| [GLM 5.3 Flash](docs/models/glm.md) | 3.0BIT | UD-IQ2_XXS, majd REAP50-Q3_K_M |  |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | UD-IQ2_XXS (az egyetlen méret) |  |  |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | UD-Q4_K_XL | UD-Q3_K_XL | QAD-Q4_0, UD-Q6_K_XL, Q8_0 |
| [Flint 40B-A2.5B](docs/models/flint.md) | UD-Q4_K_XL kb. 40 GB RAM-tól | UD-Q3_K_XL | UD-Q6_K_XL, Q8_0 |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | Q3_K_M | APEX-I-NANOPLUS | Q4_K_M |
| [Ornith 1.5](docs/models/ornith.md) | APEX-I-COMPACT | APEX-I-MINI | APEX-I-QUALITY |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M, QAT-UD-Q4_K_XL |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | UD-Q3_K_XL | UD-IQ3_XXS | UD-Q4_K_XL |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | Q4_K_M | mix_q3gud_im | Q6_K |
| [Kolibri 1](docs/models/kolibri.md) | Q4_K_M kb. 48 GB RAM-tól | Q2_K | Q3_K_M |
| [Groot 19B-A3B 261023](docs/models/groot.md) | Q4_K_M | - | Q6_K, Q8_0 |
| [Inkling 2 Mini](docs/models/inkling.md) | UD-Q4_K_XL | UD-Q3_K_XL | UD-Q2_K_XL |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | SQ-64 64 GB RAM-tól, SQ-96 96 GB-tól, SQ-128 128 GB-tól |  |  |

Minden méretről, a letöltés nagyságáról, a RAM-igényről és a legnagyobbtól való eltérésről a modellek saját oldalán olvashatsz; ezeket a fenti "Milyen gyors?" táblázat linkeli.
## Használat

Mind a tizennégy modell ugyanúgy, ugyanazon az API-val használható.

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="docs/media/linger-desktop.jpg" width="900" alt="Linger egy Macen: csevegőfelület, ahol az ügynökök jelentik a munkájukat, mellettük azokkal a Chrome-ablakokkal, amelyekben dolgoznak"></a><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a>: több ügynök használ közösen egy gépet és a bejelentkezett böngésződet. Kép: Linger projekt.</sub></p>

- **Személyes ügynöknek** a [Lingert](https://github.com/simplexai-labs/linger) ajánljuk; töltsd le Macre
  (Apple silicon), Windowsra vagy Linuxra [a legújabb kiadásából](https://github.com/simplexai-labs/linger/releases/latest).
- **Terminálban:** a PolyStrata mappájában a `python polystrata.py --model <name>` paranccsal telepített modellel cseveghetsz, a
  `--list-models` pedig kilistázza őket ([továbbiak](docs/INSTALL.md#the-terminal)).
- **Böngészőben:** a `http://127.0.0.1:8080` címen a **Monitor** élő állapotot mutat a modellről és a GPU/CPU/RAM-ról; a **Requests**
  bekapcsolva külön lapon nyitja meg az [API-kérések figyelőjét](docs/DETAILS.md#api-request-monitor); az **About** alatt a beállítások és a címek
  vannak. Több telepített modell között a fenti listával válthatsz.
- **Az alkalmazásaid és kódoló ügynökeid:** vedd fel "OpenAI-compatible" szolgáltatóként ezzel az alap URL-lel:
  **`http://127.0.0.1:8080/v1`**. API-kulcsnak és modellnévnek bármi megadható.
  - Anthropic API-t használó alkalmazásokhoz: `http://127.0.0.1:8080/v1/messages` (Claude Code:
    `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, és `"anthropic_thinking": "on_request"` a `strata-<model>.json` fájlban
    ([miért](docs/FAQ.md#can-i-use-it-with-claude-code-codex-or-other-apps))).
  - Codex CLI-hez és Responses API-t használó alkalmazásokhoz: `/v1/responses`
    ([beállítás](docs/DETAILS.md#the-responses-api-and-codex-cli)).
- **Gondolkodás:** állítsd be az alkalmazásban a "reasoning effort" értéket: **off, low, medium vagy high**. Az off a
  leggyorsabb, a high nehéz kérdésekhez a legjobb.
- **A telefonodról vagy egy másik PC-ről:** `START-HERE.bat --setup --host 0.0.0.0 --api-key <secret>`. Mindig adj meg kulcsot.

Eltérések:

| | Qwen3.8-Flash-Next | GLM 5.3 Flash | DeepSeek V4 Flash | LFM2.5-24B-A2B | Flint 40B-A2.5B | Kolibri 1 | Qwen3.6-35B-A3B, Clover-35B-A3B-Preview, Ornith 1.5, Gemma 4 26B-A4B, Tiel Coder 35B-A3B, MiniCPM-V 4.7 35B-A3B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Képek** | Telepítéskor válaszolj igennel az "Images?" kérdésre, utána csatolhatsz képeket az alkalmazásban. 24 GB-nál kevesebb VRAM esetén a képkódoló CPU-n fut, NVIDIA-n és AMD-n is. | Még nem. | Csak szöveget kezel. | Csak szöveget kezel. | Csak szöveget kezel. | Csak szöveget kezel. | Telepítéskor válaszolj igennel az "Images?" kérdésre, utána ugyanúgy működik, mint a Qwen3.8-Flash-Nextnél. 16 GB-nál kisebb kártyán a képkódoló CPU-n fut, egy kép feldolgozása néhány másodperc. A Clover csak szöveget kezel. |
| **Több kérés** | Alapból egyszerre egy kérést dolgoz fel, a többi vár. A `"parallel": 2` értékkel többet párhuzamosan ([BATCHING.md](docs/BATCHING.md)); 12 GB-os kártyán így minden válasz lassabb. | Egyszerre egy kérést dolgoz fel, a többi vár. | Egyszerre egy kérést dolgoz fel, a többi vár. | Egyszerre egy kérést dolgoz fel, a többi vár. | Egyszerre egy kérést dolgoz fel, a többi vár. | Egyszerre egy kérést dolgoz fel, a többi vár. | Egyszerre egy kérést dolgoz fel, a többi vár. |
| **Több beszélgetés** | Alapból több beszélgetés is a RAM-ban marad, ha fér, így a folytatások és a felváltva dolgozó ügynökök másodpercek alatt folytathatják ([részletek](docs/DETAILS.md#conversation-cache)). | Csak a legutóbbi marad meg. Telepítéskor megkérdezi, maradjon-e több a RAM-ban, hogy egy ügynök és az alügynökei a promptjaik újrafeldolgozása nélkül válthassák egymást ([hogyan](docs/GLM.md#several-conversations-at-once)). | Mint a GLM 5.3 Flash. | Mint a GLM 5.3 Flash. | Mint a GLM 5.3 Flash. | Mint a GLM 5.3 Flash. | Mint a GLM 5.3 Flash. |
| **Hosszú promptok** | Az első üzenetet teljes egészében feldolgozza, kb. 30 000 tokenenként 1 perc alatt. | Az első üzenetet teljes egészében feldolgozza, kb. 30 000 tokenenként 40 másodperc alatt. | Az első üzenetet teljes egészében feldolgozza, kb. 30 000 tokenenként 29 másodperc alatt. | Az első üzenetet teljes egészében feldolgozza: 30 000 token a munkaállomáson 1,3-1,5, a 8 GB-os laptopon 8-10 másodperc alatt készül el. | Az első üzenetet teljes egészében feldolgozza: 30 000 token a munkaállomáson kb. 2,3, a 8 GB-os laptopon 15-22 másodperc alatt készül el. | Az első üzenetet teljes egészében feldolgozza: 30 000 token a munkaállomáson Q2_K-val kb. 6, a 8 GB-os laptopon kb. 40 másodperc alatt készül el. | Az első üzenetet teljes egészében feldolgozza: 30 000 token a munkaállomáson 4-5, a 8 GB-os laptopon 14-27 másodperc alatt készül el. |

További részletek: [a fájlok helye](docs/INSTALL.md#where-things-are-stored), [az API használata](docs/DETAILS.md#using-it).

### Opcionális: gyorsítás egy kártyával, ha a modell teljesen RAM-ba fér

Két opcionális beállítás (RubenTorneytól, #1904 és #1905). Egy kártya esetén segítenek, ha a RAM-ba minden expert
belefér (aréna mód, például Q2_0 vagy IQ3_XXS 64 GB-os gépen). Nyisd meg a `strata-<model>.json` fájlt
a PolyStrata `terminal` mappájában ([hol](docs/INSTALL.md#where-things-are-stored)), és vedd fel:

- **Gyorsabb dekódoláshoz** add a `"--adapt-async", "1"` értéket az `"args"` listához. Az expert cache segédszálon frissül,
  nem állítja meg a válasz generálását. RTX 5070-en mérve (Windows, Q2_0): 4-5%-kal gyorsabb dekódolás, kódnál és hosszú
  dokumentumoknál 7-10%-kal gyorsabb. A válasz az alapértelmezettől kissé eltérhet, de futtatások között azonos marad.
- **Gyorsabb promptfeldolgozáshoz Windowson** add a `"STRATA_PIN_BY_NEED": "1"` értéket az `"env"` blokkba. A Windows a RAM-nak csak kb. a
  felét tudja a kártyának zárolni; ezzel a szükséges expertek kerülnek előre. RTX 5070-en mérve
  4,4%-kal gyorsabb promptfeldolgozás.

```json
"args": [ ..., "--adapt-async", "1" ],
"env": { "STRATA_PIN_BY_NEED": "1" }
```

Változtatás után indítsd újra a PolyStratát (`START-HERE.bat` vagy `./setup.sh`). Visszavonáshoz töröld a két bejegyzést.

## Probléma adódott?

- **A PC lefagyott az első indításkor.** A modell betöltése közben ez normális; várj, és ne zárd be az
  ablakot. 10 perc után sem reagál? Indítsd újra a gépet, zárd be a többi programot, és próbáld újra, vagy válassz kisebb méretet.
- **A letöltés vagy a telepítés megszakadt.** Indítsd újra a `START-HERE.bat` fájlt (vagy a `./setup.sh` szkriptet); onnan folytatja, ahol
  abbahagyta.
- **Nagyon lassú, a lemezjelző folyamatosan villog, vagy "the engine stopped unexpectedly" üzenetet kapsz.** Nincs elég
  szabad RAM: zárd be a többi programot (a böngésző sokat foglal), vagy válassz kisebb méretet (Q2_0 vagy IQ2_XS).
- **A 8080-as port foglalt.** A PolyStrata már fut; keresd meg az ablakát.

További hibák és megoldások: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Nem jutsz tovább? Nyiss
[issue-t](https://github.com/simplexai-labs/PolyStrata/issues), és csatold a `strata-<model>.log` fájlt a `terminal` mappából. Biztonsági hibát találtál? Privátban jelentsd: [SECURITY.md](SECURITY.md).

## Hogyan működik?

Az ilyen modellek általában több száz GB VRAM-mal rendelkező szervereken futnak, a kártyádban viszont csak
8-32 GB van. A PolyStrata **az egész gépen megosztja a munkát**, így a modell elfér. Mint egy konyhában: a gyakran
használt dolgok a pulton maradnak, a többi a kamrában vár.

A modellek ábrái és működésük: [docs/HOW_IT_WORKS_MODELS.md](docs/HOW_IT_WORKS_MODELS.md).

## PolyStratára épülő projektek

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="https://raw.githubusercontent.com/simplexai-labs/linger/main/assets/linger-story.webp" width="820" alt="A Linger 28 másodpercben: egy laptop kinyílik, helyi modellt telepít, és alkalmazásokat kapcsol hozzá. A levelek, csevegések és megbeszélések közös memóriába kerülnek. Egy kérésre ügynökcsapat áll össze; egy ügynök böngészőt használ, és e-mail küldése előtt jóváhagyást kér. Egy időszerű emlékeztetőből naptárbejegyzés lesz, végül a laptop becsukódik."></a><br>
<sub>A Linger 28 másodpercben: helyi modellt telepít, hozzákapcsolja az alkalmazásaidat, a levelekből és megbeszélésekből memóriát épít, és e-mail küldése előtt kérdez.</sub></p>

A **[Linger](https://github.com/simplexai-labs/linger)** nyílt forráskódú személyes ügynök, teljesen a gépeden fut,
a helyi modelleket PolyStratával használva. Az alkalmazásaidban megkeresi, amire szükséged van, megjegyzi a fontos dolgokat, és távollétedben elintézi az ügyeket. [Dokumentáció](https://docs.heylinger.com/) · [GitHub](https://github.com/simplexai-labs/linger)

Készítettél valamit PolyStratával? Nyiss [issue-t](https://github.com/simplexai-labs/PolyStrata/issues), és felvesszük ide.

## Köszönetnyilvánítás és licenc

A Qwen3.8-Flash-Next modellt a [Qwen csapat](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) készítette. Tömörített változatait az
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), az UkisAI (Swift 1.5) és az Unsloth.
A GLM 5.3 Flash a
[neuralll](https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF), az Unsloth és patrickbdevaney fájljaival fut.
A Qwen3.6-35B-A3B a Qwen csapattól, a Gemma 4 a Google-től és a DeepSeek V4 Flash a DeepSeektől származik, mindhárom az
[Unsloth](https://huggingface.co/unsloth) kvantált változatában. Az LFM2.5-24B-A2B a
[Liquid AI-tól](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) származik, az Unsloth kvantált változatában és a Liquid AI saját
QAD-Q4_0 változatával is elérhető. A Flint 40B-A2.5B a [Recursive-tól](https://huggingface.co/RecursiveSI/flint) származik, az Unsloth kvantált változatában.
Az Inkling 2 Mini a [Thinking Machines-től](https://huggingface.co/thinkingmachines/Inkling-2-Mini) származik, az Unsloth
kvantált változatában. A Groot 19B-A3B 261023 a GrootTeamtől származik, a [bartowski](https://huggingface.co/bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF) kvantált változatában.
A Kolibri 1 az [Aleph Alpha-tól](https://huggingface.co/Aleph-Alpha/Kolibri-1) származik, a
[Hob-forge](https://huggingface.co/Hob-forge/Kolibri-1-GGUF) GGUF-átalakításában.
A Clover-35B-A3B-Preview a [DiffuSpace-től](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) származik, a
[maternion](https://huggingface.co/maternion/Clover-35B-A3B-Preview-GGUF) kvantált változatában és IsValorum APEX változatával.
Az Ornith 1.5 az ornith-ai-tól származik, a
[mudler](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF) APEX kvantált változatában. A Tiel Coder 35B-A3B az Ornith 1.5 a
[peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP) kvantálásában;
[u/Sensitive_Song4219](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf3r111/) vette észre, hogy PolyStratán is fut.
A MiniCPM-V 4.7 35B-A3B az [OpenBMB-től](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) származik, saját
kvantálásukkal; [iMilnb](https://github.com/iMilnb) hozta a PolyStratára.
A PolyStrata Niko1221 és közreműködői
[Stratájára](https://github.com/Niko1221/Strata) épül, és [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) részeket is használ. Teljes köszönetnyilvánítás:
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). A PolyStrata [MIT licenc](LICENSE) alatt nyílt forráskódú. Egyes
részekre és minden modellre saját licenc vonatkozik ([részletek](docs/HOW_IT_WORKS.md#license)).
