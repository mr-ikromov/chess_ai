# ♟️ chess_ai: AlphaZero uslubidagi shaxmat AI

Rust'da yozilgan tez shaxmat dvigateli, MCTS qidiruv va Transformer neyron tarmoq. Model avval
ochiq Stockfish baholaridan (ustoz darslari), keyin o'zi bilan o'ynab (self-play) o'rganadi.

![Rust](https://img.shields.io/badge/Rust-dvigatel%20%2B%20MCTS-orange)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformer-red)
![ONNX](https://img.shields.io/badge/ONNX-telefon%20%2F%20CPU-lightgrey)
![Tests](https://img.shields.io/badge/testlar-449%20py%20%2B%20201%20rust-brightgreen)
![License](https://img.shields.io/badge/litsenziya-MIT-green)
![Colab](https://img.shields.io/badge/Colab-brauzerda-F9AB00)

---

## 🔎 Qisqacha

<table style="text-align: center">
<tr><td nowrap><b>Maqsad</b></td><td width="100%">Bitta kod bazasi: kichik hisobda (bitta GPU) ham, katta hisobda ham ishlaydigan va kuchayib boradigan model</td></tr>
<tr><td nowrap><b>Dvigatel</b></td><td width="100%">Rust: bitboard, yurish generatori, MCTS, tablebase, ma'lumot ombori. Python'ga PyO3 orqali ulanadi</td></tr>
<tr><td nowrap><b>Tarmoq</b></td><td width="100%">Transformer, 64 katak = 64 token. Boshlar: yurish (policy), natija (WDL), o'yin oxirigacha qolgan yurishlar (moves-left)</td></tr>
<tr><td nowrap><b>O'qitish</b></td><td width="100%">1) Lichess'dagi ochiq Stockfish baholaridan <b>ustoz darslari</b> → 2) aralash → 3) <b>self-play</b></td></tr>
<tr><td nowrap><b>Chiqish</b></td><td width="100%"><code>best.pt</code> (PyTorch) va <code>--export-onnx</code> bilan <code>best.onnx</code> (telefon / CPU). UCI dvigatel sifatida ishlatsa bo'ladi</td></tr>
<tr><td nowrap><b>Moslashuv</b></td><td width="100%">Qatlamlar soni, kenglik, aniqlik (fp32/fp16/bf16), qurilma va papkalar buyruqdan olinadi: istalgan GPU va servisda (Colab, Kaggle, RunPod, lokal) kodni o'zgartirmasdan ishlaydi</td></tr>
</table>

---

## 🔧 Qanday ishlaydi

```mermaid
flowchart LR
    subgraph U["1. Ustoz bosqichi"]
        L[("Lichess eval DB<br/>~415 mln pozitsiya<br/>Stockfish baholari")] --> T["teacher.py<br/>Rust EvalStream"]
        T --> HF[("Hugging Face<br/>Parquet, 395 fayl")]
        HF -- "oqim (lessons.py)" --> D["Aralashtirish buferi<br/>2 mln dars"]
    end
    subgraph S["2. Self-play bosqichi"]
        M["MCTS<br/>(Rust)"] <--> N["Tarmoq<br/>(PyTorch)"]
        M --> R[("Replay ombori<br/>manbalar bo'yicha halqalar")]
    end
    D --> R
    TB[("4 donali tablebase")] --> R
    R --> TR["train.py<br/>o'qitish"]
    TR --> N
    TR --> O["best.pt / best.onnx"]
    O --> P["play.py (UCI)"]
    O --> E["evaluate.py<br/>Stockfish zinapoyasi"]
```

### Uch bosqich

Trening budjeti (`--hours`) bosqichlarga bo'linadi. Ustoz ulushi vaqt o'tishi bilan kamayadi:

```mermaid
xychart-beta
    title "Partiyadagi ustoz ulushi (--teacher-frac 0.5, --teacher-mix 0.5)"
    x-axis "Trening budjeti (%)" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    y-axis "Ustoz ulushi" 0 --> 1
    line [1, 1, 1, 1, 1, 0.5, 0.4, 0.3, 0.2, 0.1, 0]
```

<table style="text-align: center">
<tr><th nowrap>Bosqich</th><th width="41%">Nima bo'ladi</th><th width="59%">Nega</th></tr>
<tr><td nowrap><b>Faqat ustoz</b> (<code>--teacher-frac</code>)</td><td width="41%">Model Stockfish bahosidan olingan yurish va natijalarni o'rganadi</td><td width="59%">Arzon: GPU o'yin o'ynamaydi, faqat o'qiydi. Noldan self-play'ga qaraganda ancha tez kuchayadi</td></tr>
<tr><td nowrap><b>Aralash</b> (<code>--teacher-mix</code>)</td><td width="41%">Partiyada ustoz darslari va o'z o'yinlari birga</td><td width="59%">Self-play boshidagi pasayishni to'xtatadi</td></tr>
<tr><td nowrap><b>Faqat self-play</b></td><td width="41%">AlphaZero'dagidek faqat o'z o'yinlaridan</td><td width="59%">Abadiy ustoz bilan qolgan model uning odatlarida qotib qoladi (o'lchangan)</td></tr>
</table>


<summary><b>Ustoz darsi nima? (Stockfish bahosidan dars)</b></summary>
Lichess har bir tahlil qilingan pozitsiya uchun Stockfish bahosini (centipawn yoki mat) va eng
yaxshi variantlarni ochiq e'lon qiladi (`lichess_db_eval.jsonl.zst`, ~22.5 GB siqilgan). Rust'dagi
`EvalStream` faylni oqim bilan o'qiydi va har pozitsiyadan bitta ixcham yozuv (~60 bayt) yasaydi:

- **yurishlar ulushi (policy):** variantlar baholaridan softmax;
- **natija (WDL):** baho g'alaba / durang / mag'lubiyat ehtimoliga aylantiriladi;
- **matgacha masofa:** mat bahosi bo'lsa.

Stockfish'ni o'zimiz ishga tushirmaymiz: tayyor baholar ishlatiladi, shuning uchun darslik yaratish
bepul va CPU'da bajariladi.



<summary><b>Self-play qanday tashkil etilgan</b></summary>

- **Uzluksiz o'yinlar:** tugagan o'yin o'rniga darrov yangisi boshlanadi, shuning uchun GPU partiyasi
  doim to'la. Bir martalik o'yinlarda oxirida GPU'ning ~30% i band edi.
- **Bir nechta oqim** (`--sp-streams`): baho kutish vaqtlari ustma-ust tushadi.
- **Playout cap randomization** (KataGo): ko'p yurishlar tez (`--fast-sims`) qidiriladi, faqat bir
  qismi to'liq qidiruv bilan o'qitishga yoziladi.
- **Forced playouts** (KataGo) va **FPU**: kam ko'rilgan yurishlarni ham sinash uchun.
- **Taslim bo'lish** avtomatik kalibrlanadi: o'yinlarning `--resign-playthrough` (10%) qismi
  taslimsiz oxirigacha o'ynaladi va noto'g'ri taslim darajasi o'lchanadi.
- **Self-play bufer** hajmi jami yaratilgan pozitsiyalar bilan sekin o'sadi (KataGo formulasi).
- **Tablebase o'qituvchi:** 4 va undan kam dona qolganda natija aniq ma'lum, o'yin matgacha ko'rsatiladi.

## 📦 Dataset: Hugging Face

Ustoz darslari (414.9 mln pozitsiya, Stockfish baholari) Hugging Face'da ochiq turadi:
[mr-ikromov/chess-stockfish-lessons](https://huggingface.co/datasets/mr-ikromov/chess-stockfish-lessons)
(11 GB, CC0, Parquet). Trening ularni **oqim bilan** o'qiydi: datasetni yuklab olish, Drive'ga
qo'yish yoki boshqa formatga o'girish kerak emas. Diskka hech narsa yozilmaydi.

```bash
python tools/run.py ustoz --backup ZAXIRA --tablebase tb4.bin -- \
  --n-layers 6 --d-model 256 --n-heads 8 --hours 10 \
  --lessons mr-ikromov/chess-stockfish-lessons
```

```mermaid
flowchart LR
    HF[("Hugging Face<br/>data/train/*.parquet")] -- "fon oqimi: fayl + 8 blok oldindan" --> RS["Rust: Parquet ustunlari → darslar<br/>(barcha yadrolar)"]
    RS --> B[("Aralashtirish buferi<br/>--teacher-positions")]
    B -- "tasodifiy partiya" --> TR["train.py"]
    TR -- "har iteratsiyada" --> ST[("darslik-0.json<br/>fayl, qator, aylana")]
```

- **Tartib:** fayllar har aylanada `--seed` bo'yicha aralashtiriladi, har biri blok-blok o'qiladi.
  Qismlar tarkibi bir xil emas (masalan, `part-06` da g'alaba ko'proq), aralashtirish buni tekislaydi.
- **Har dars necha marta:** `--lesson-reuse` (standart 1): qancha dars o'rganilsa, shuncha yangisi
  oqimdan buferga qo'shiladi, eng eskisi chiqadi.
- **Davom etish:** oqim joyi `latest.pt` ga emas, alohida `darslik-<rank>.json` ga yoziladi
  (model fayliga tegmaydi). `tools/run.py` uni zaxiraga ham yozadi. Qayta ishga tushganda oqim
  shu joydan davom etadi, bufer yangi darslar bilan to'ldiriladi.
- **Tanlash:** `--lessons-files 'part-1[34]-*.parquet'` faqat shu fayllarni o'qiydi.
- **Tezlik:** o'qish va o'girish ~150 000 dars/s (8 yadro), T4'da 12 qatlamli model ~1 000 dars/s
  o'rganadi, ya'ni oqim GPU'ni kuttirmaydi.
- **Lokal nusxa:** internet sekin bo'lsa yoki bir necha marta ishlatilsa, `--lessons` ga shu
  tuzilishdagi papkani bering (`data/train`, `data/validation`):
  `hf download mr-ikromov/chess-stockfish-lessons --repo-type dataset --local-dir HF_DATASET`.

<table style="text-align: center">
<tr><th nowrap>Ustun</th><th width="100%">Ma'nosi</th></tr>
<tr><td nowrap><code>fen</code></td><td width="100%">Pozitsiya</td></tr>
<tr><td nowrap><code>best_move</code></td><td width="100%">Stockfish'ning eng yaxshi yurishi (UCI: <code>e2e4</code>, <code>e7e8q</code>)</td></tr>
<tr><td nowrap><code>moves</code>, <code>probs</code></td><td width="100%">Tahlil qilingan yurishlar va ularning ehtimoli (yig'indisi 1)</td></tr>
<tr><td nowrap><code>value</code></td><td width="100%">Yuradigan tomon uchun kutilgan natija, -1 … +1</td></tr>
<tr><td nowrap><code>wdl</code></td><td width="100%">Eng ehtimolli natija: <code>win</code>, <code>draw</code>, <code>loss</code></td></tr>
<tr><td nowrap><code>mate_plies</code></td><td width="100%">Majburiy matgacha yarim yurishlar, mat bo'lmasa bo'sh</td></tr>
</table>

O'z darsliklaringizni yaratish va Hugging Face'ga chiqarish:

```bash
python teacher.py --positions 30000000 --out CHESS_DATASET
hf upload FOYDALANUVCHI/NOM CHESS_DATASET . --repo-type dataset
```

`teacher.py` Lichess baholarini to'g'ridan-to'g'ri shu tuzilishda yozadi: dastlabki 20 000 dars
`data/validation/validation.parquet`, qolgani `data/train/part-XX-NNNN.parquet` (har biri ~1 mln).
Uzilsa, `ustoz.json` dagi joydan davom etadi. Dataset kartasini (`README.md`) yuklashdan oldin
papkaga qo'ying.

---

## 🧠 Arxitektura

### Neyron tarmoq (`network.py`)

```mermaid
flowchart TB
    X["Kirish: 64 katak × 109 belgi + 8 umumiy belgi<br/>(8 yurishlik tarix, rokirovka huquqlari, 50 yurish hisoblagichi;<br/>taxta doim yuruvchi tomon nuqtai nazaridan)"] --> E["Katak proyeksiyasi + umumiy proyeksiya + katak embedding"]
    E --> B1["Blok 1"]
    B1 --> B2["…"]
    B2 --> BN["Blok N"]
    BN --> NR["RMSNorm"]
    NR --> PH["Policy boshi<br/>qayerdan · qayerga<br/>4672 yurish"]
    NR --> PL["Pool → 32×64"]
    PL --> WDL["WDL boshi<br/>g'alaba / durang / mag'lubiyat"]
    PL --> MLH["Moves-left boshi<br/>qolgan yarim yurishlar"]
    NR -. ixtiyoriy .-> AV["Yurish bahosi boshi<br/>(ChessBench)"]
```

<table style="text-align: center">
<tr><th nowrap>Qism</th><th width="100%">Tafsilot</th></tr>
<tr><td nowrap><b>Token</b></td><td width="100%">Har katak bitta token (64 ta). Belgilar: dona turlari × 8 yurishlik tarix, takror belgilari</td></tr>
<tr><td nowrap><b>Blok</b></td><td width="100%">Pre-norm: <code>RMSNorm → Attention → RMSNorm → SwiGLU</code></td></tr>
<tr><td nowrap><b>Attention</b></td><td width="100%">Har boshga ikki qo'shimcha: kataklar siljishiga bog'liq o'rganiladigan jadval (15×15) va pozitsiyaga qarab 32 ta asosiy 64×64 naqshdan yig'iladigan jadval</td></tr>
<tr><td nowrap><b>Policy boshi</b></td><td width="100%">Yurish logiti = "qayerdan" va "qayerga" kataklari vektorlarining skalyar ko'paytmasi; kichik donaga aylanish uchun alohida qo'shimcha</td></tr>
<tr><td nowrap><b>Moves-left</b></td><td width="100%"><code>sqrt(ply / 512)</code> ko'rinishida kodlanadi: o'yin oxiriga yaqin aniqlik muhimroq</td></tr>
<tr><td nowrap><b>Init</b></td><td width="100%">Chuqur tarmoqda chiqish qatlamlari <code>0.02/sqrt(2N)</code> bilan, attention aralashmasi noldan</td></tr>
</table>

### Model o'lchami (`--n-layers`, `--d-model`, `--n-heads`)

O'lcham kodga qotirilmagan, buyruqdan olinadi. Namunalar va i5-8250U protsessorida bitta bahoning o'lchangan vaqti:

<table style="text-align: center">
<tr><th nowrap>Buyruq</th><th width="10%">d_model</th><th width="9%">Qatlam</th><th width="9%">Boshlar</th><th width="11%">Parametr</th><th width="9%">1 oqim</th><th width="9%">4 oqim</th><th width="43%">Kimga</th></tr>
<tr><td nowrap><code>--n-layers 6 --d-model 256 --n-heads 8</code></td><td width="10%">256</td><td width="9%">6</td><td width="9%">8</td><td width="11%">6.6 M</td><td width="9%">10.2 ms</td><td width="9%">6.1 ms</td><td width="43%">Telefon: 150 ms ichida bir necha marta "o'ylay" oladi</td></tr>
<tr><td nowrap><code>--n-layers 12 --d-model 384 --n-heads 8</code></td><td width="10%">384</td><td width="9%">12</td><td width="9%">8</td><td width="11%">24.6 M</td><td width="9%">39.2 ms</td><td width="9%">19.0 ms</td><td width="43%">Noutbuk / kompyuter</td></tr>
<tr><td nowrap><code>--n-layers 16 --d-model 512 --n-heads 8</code></td><td width="10%">512</td><td width="9%">16</td><td width="9%">8</td><td width="11%">54.8 M</td><td width="9%">87.5 ms</td><td width="9%">40.2 ms</td><td width="43%">Kuchli kompyuter</td></tr>
<tr><td nowrap><code>--n-layers 20 --d-model 768 --n-heads 12</code></td><td width="10%">768</td><td width="9%">20</td><td width="9%">12</td><td width="11%">149.6 M</td><td width="9%">237 ms</td><td width="9%">103 ms</td><td width="43%">GPU server</td></tr>
</table>

### Rust dvigatel (`rust_engine/`)

<table style="text-align: center">
<tr><th nowrap>Modul</th><th width="100%">Vazifa</th></tr>
<tr><td><code>bitboard</code>,&nbsp;<code>attacks</code>,&nbsp;<code>movegen</code>, <code>moves</code>,&nbsp;<code>board</code>,&nbsp;<code>zobrist</code>,&nbsp;<code>types</code></td><td width="100%">Taxta, hujum jadvallari, qonuniy yurishlar. <code>perft</code> bilan tekshirilgan</td></tr>
<tr><td nowrap><code>game</code>, <code>play</code></td><td width="100%">O'yin holati, tarix, takror va 50 yurish qoidalari, 512 yarim yurish chegarasi</td></tr>
<tr><td nowrap><code>encoding</code></td><td width="100%">Pozitsiya → tarmoq kirishi (6984 son), yurish ↔ 4672 indeks</td></tr>
<tr><td nowrap><code>mcts</code>, <code>search</code></td><td width="100%">PUCT, FPU, forced playouts, partiyalab baholash (<code>leaves_per_wave</code>)</td></tr>
<tr><td nowrap><code>forest</code></td><td width="100%">Ko'p o'yinli self-play o'rmoni: barcha o'yinlarning barglari bitta GPU partiyasida</td></tr>
<tr><td nowrap><code>replay</code></td><td width="100%">Ixcham yozuvlar, manbalar bo'yicha halqalar (<code>selfplay</code>, <code>teacher</code>, <code>stockfish</code>, <code>tablebase</code>, <code>av</code>), diskdagi versiyali bo'laklar</td></tr>
<tr><td nowrap><code>lichess</code>, <code>labels</code></td><td width="100%">Lichess eval DB'ni oqim bilan o'qish, Stockfish bahosini darsga aylantirish</td></tr>
<tr><td nowrap><code>egtb</code></td><td width="100%">O'z retrograd tablebase yechuvchisi (3–4 dona)</td></tr>
<tr><td nowrap><code>chessbench</code></td><td width="100%">DeepMind ChessBench action-value yozuvlari</td></tr>
<tr><td nowrap><code>matchplay</code></td><td width="100%">O'lchov uchun bir vaqtda ko'p o'yinni yuritish</td></tr>
<tr><td nowrap><code>pybind</code></td><td width="100%">Python interfeysi (PyO3, <code>extension</code> feature)</td></tr>
</table>

---

## 🔥 Trening

### Asosiy sozlamalar

<table style="text-align: center">
<tr><th nowrap>Sozlama</th><th width="13%">Standart</th><th width="87%">Ma'nosi</th></tr>
<tr><td nowrap><code>--n-layers</code> / <code>--d-model</code> / <code>--n-heads</code></td><td width="13%">6 / 256 / 8</td><td width="87%">Model o'lchami: istalgan qatlam soni va kenglik</td></tr>
<tr><td nowrap><code>--precision</code></td><td width="13%">auto</td><td width="87%"><code>auto</code> / <code>fp32</code> / <code>fp16</code> / <code>bf16</code>. <code>auto</code>: bf16 ni qo'llovchi GPU (A100, H100, L4) da bf16, boshqa GPU (T4) da fp16, CPU da fp32</td></tr>
<tr><td nowrap><code>--device</code></td><td width="13%">cuda / cpu</td><td width="87%">Qurilma: <code>cuda</code>, <code>cuda:1</code>, <code>cpu</code></td></tr>
<tr><td nowrap><code>--batch-size</code> / <code>--auto-batch</code></td><td width="13%">512</td><td width="87%">Partiya hajmi; <code>--auto-batch</code> GPU xotirasiga sig'adiganini o'zi tanlaydi</td></tr>
<tr><td nowrap><code>--hours</code></td><td width="13%">12</td><td width="87%">Jami budjet (hamma sessiyalar birga). LR va bosqich jadvallari shunga moslanadi</td></tr>
<tr><td nowrap><code>--session-hours</code></td><td width="13%">—</td><td width="87%">Shu sessiyada ishlash vaqti, keyin toza to'xtaydi (Colab kabi joylar uchun)</td></tr>
<tr><td nowrap><code>--init</code></td><td width="13%">—</td><td width="87%">Yangi trening shu checkpoint og'irliklaridan boshlanadi</td></tr>
<tr><td nowrap><code>--teacher-frac</code></td><td width="13%">1.0</td><td width="87%">Budjetning qancha qismi faqat ustoz bilan</td></tr>
<tr><td nowrap><code>--teacher-mix</code></td><td width="13%">0.5</td><td width="87%">Undan keyingi aralash davrdagi ustoz ulushi, oxirida 0 gacha tushadi</td></tr>
<tr><td nowrap><code>--lessons</code></td><td width="13%">—</td><td width="87%">Ustoz darslari: Hugging Face dataseti (<code>egasi/nomi</code>) yoki shu tuzilishdagi papka. Oqim bilan o'qiladi</td></tr>
<tr><td nowrap><code>--lessons-files</code></td><td width="13%">*.parquet</td><td width="87%"><code>data/train</code> dan olinadigan fayllar andozasi</td></tr>
<tr><td nowrap><code>--lesson-reuse</code></td><td width="13%">1.0</td><td width="87%">Har darsdan o'rtacha necha marta o'rganiladi</td></tr>
<tr><td nowrap><code>--teacher-positions</code></td><td width="13%">2 M</td><td width="87%">Aralashtirish buferi: xotiradagi ustoz darslari (~60 bayt har biri)</td></tr>
<tr><td nowrap><code>--sims</code> / <code>--sims-final</code></td><td width="13%">300</td><td width="87%">Self-play MCTS simulyatsiyasi</td></tr>
<tr><td nowrap><code>--tablebase</code></td><td width="13%">—</td><td width="87%">3–4 donali tablebase fayli</td></tr>
<tr><td nowrap><code>--av-files</code></td><td width="13%">—</td><td width="87%">ChessBench action-value fayllari (ixtiyoriy yurish bahosi boshi)</td></tr>
<tr><td nowrap><code>--actor-dir</code></td><td width="13%">—</td><td width="87%">O'yinlarni boshqa mashinalardagi aktyorlar o'ynaydi, bu jarayon faqat o'rganadi</td></tr>
<tr><td nowrap><code>--ema-decay</code></td><td width="13%">avto</td><td width="87%">Og'irliklarning siljuvchi o'rtachasi</td></tr>
</table>


### Bir nechta mashina (aktyorlar)

```mermaid
flowchart LR
    A1["actors.py --id 1<br/>(GPU / CPU)"] -- o'yin bo'laklari --> F[("Umumiy papka")]
    A2["actors.py --id 2"] -- o'yin bo'laklari --> F
    F -- yangi bo'laklar --> L["train.py --actor-dir<br/>(o'quvchi)"]
    L -- har iteratsiyada yangi tarmoq --> F
```

```bash
python train.py --actor-dir /umumiy/papka ...
python actors.py --dir /umumiy/papka --id 1 --tablebase tb4.bin
```

Bir nechta GPU bitta mashinada: `torchrun --nproc_per_node=N train.py ...` (DDP).

### Istalgan joyda ishga tushirish: `tools/run.py`

Bitta ishga tushirgich hamma xizmatda bir xil ishlaydi: kutubxonalarni tekshiradi, Rust dvigatelini
quradi (`cargo` bo'lmasa o'rnatadi), tablebase'ni tayyorlaydi va trening holatini har `--sync-min`
daqiqada **doimiy papkaga** (`--backup`) yozadi. Sessiya uzilsa, server o'chsa yoki boshqa mashinaga
o'tilsa, **xuddi shu buyruq** zaxiradan davom etadi.

```bash
python tools/run.py NOM --backup DOIMIY_PAPKA [--hours 10] [--tablebase tb4.bin] -- [train.py sozlamalari]
```

```mermaid
flowchart LR
    R["tools/run.py"] --> S["sozlash<br/>(pip, Rust, tablebase)"]
    S --> T{"--backup da<br/>latest.pt bormi?"}
    T -- ha --> RS["zaxiradan tiklash"] --> TR["train.py"]
    T -- yo'q --> TR
    TR -- har N daqiqada --> B[("--backup<br/>doimiy papka")]
    TR -- SIGTERM / tugadi --> B
    TR --> F["final.pt (EMA)<br/>+ ixtiyoriy o'lchov"]
```

<table style="text-align: center">
<tr><th nowrap>Sozlama</th><th width="100%">Ma'nosi</th></tr>
<tr><td nowrap><code>--backup PAPKA</code></td><td width="100%">Doimiy saqlanadigan papka: checkpoint, self-play pozitsiyalari, <code>darslik-*.json</code>. Darslarning o'zi yozilmaydi, ular Hugging Face'da</td></tr>
<tr><td nowrap><code>--work PAPKA</code></td><td width="100%">Tez lokal disk, standart <code>runs/NOM</code>. Unda holat bo'lsa, zaxiradan tiklanmaydi</td></tr>
<tr><td nowrap><code>--hours</code></td><td width="100%">Jami vaqt</td></tr>
<tr><td nowrap><code>--sync-min</code></td><td width="100%">Zaxiraga yozish oralig'i, standart 10 daqiqa</td></tr>
<tr><td nowrap><code>--tablebase FAYL</code></td><td width="100%">Yo'q bo'lsa <code>FAYL.zst</code> dan ochiladi yoki yaratiladi (~12 daqiqa)</td></tr>
<tr><td nowrap><code>--av-shards 00000 …</code></td><td width="100%">ChessBench bo'laklarini yuklab olish (md5 tekshiriladi)</td></tr>
<tr><td nowrap><code>--olchov --compare eski.pt</code></td><td width="100%">Oxirida duel va Stockfish zinapoyasi, natija <code>natija.txt</code> ga</td></tr>
</table>


<summary><b>Google Colab</b></summary>

Brauzerdan qadam-baqadam yo'l (sessiya, Drive, trening, to'xtatish) README oxirida:
[💻 Google Colab: brauzerda](#-google-colab-brauzerda).


<summary><b>Kaggle</b></summary>

```bash
python tools/run.py telefon --backup /kaggle/working/telefon --tablebase /kaggle/working/tb4.bin -- \
  --n-layers 6 --d-model 256 --n-heads 8 --teacher-frac 1 --lessons mr-ikromov/chess-stockfish-lessons
```

Notebook sozlamalarida internetni yoqing (Rust va kutubxonalar o'rnatiladi). `/kaggle/working`
notebook versiyasi saqlanganda "Output" bo'lib qoladi: keyingi sessiyada uni kirish ma'lumoti
qilib ulang va undagi zaxirani `--backup` papkasiga nusxalang. 2 ta T4 bo'lsa:
`torchrun --nproc_per_node=2 train.py …` (DDP).



<summary><b>RunPod / Vast.ai / Lambda / AWS / GCP / o'z serveringiz</b></summary>

```bash
git clone <repo-url> chess_ai && cd chess_ai
python tools/run.py telefon --backup /workspace/zaxira/telefon --hours 20 --tablebase tb4.bin -- \
  --n-layers 6 --d-model 256 --n-heads 8 --lessons mr-ikromov/chess-stockfish-lessons
```

`--backup` ni doimiy diskka (network volume, biriktirilgan disk) qo'ying. Arzon "spot"
serverlar to'xtatilganda yuboriladigan `SIGTERM` ushlanadi: oxirgi holat zaxiraga yozilib,
keyin chiqiladi. Qayta ishga tushirishda xuddi shu buyruq.

<summary><b>Lokal kompyuter</b></summary>

```bash
python tools/run.py sinov --backup ~/chess_zaxira/sinov --hours 1 -- --n-layers 6 --d-model 256 --n-heads 8 --device cpu
```


---

## 📊 Jurnalni o'qish

<table style="text-align: center">
<tr><th nowrap>Maydon</th><th width="62%">Ma'nosi</th><th width="38%">Yaxshi yo'nalish</th></tr>
<tr><td nowrap><code>sinov_policy</code></td><td width="62%">Model yurish taqsimoti Stockfish'nikidan qanchalik farq qiladi (cross-entropy)</td><td width="38%">⬇️ kamayishi</td></tr>
<tr><td nowrap><code>sinov_wdl</code></td><td width="62%">G'alaba / durang / mag'lubiyat bashoratining xatosi</td><td width="38%">⬇️ kamayishi</td></tr>
<tr><td nowrap><code>sinov_yurish</code></td><td width="62%">Model eng yaxshi deb bilgan yurish Stockfish'ning eng yaxshisi bilan mos kelgan ulush</td><td width="38%">⬆️ oshishi</td></tr>
<tr><td nowrap><code>steps</code>, <code>elapsed_h</code></td><td width="62%">Jami o'qitish qadamlari va o'tgan soat (hamma sessiyalar birga)</td><td width="38%">—</td></tr>
<tr><td nowrap><code>Darsliklar: …</code></td><td width="62%">Oqim qayerda: fayl, o'qilgan darslar, nechanchi aylana</td><td width="38%">—</td></tr>
<tr><td nowrap><code>[OGOHLANTIRISH]</code></td><td width="62%">Saqlash, disk yoki harorat muammosi: matnida sababi va yechimi yoziladi</td><td width="38%">bo'lmasligi</td></tr>
</table>


### Telefon modeli (6 qatlam, 6.6 M parametr), darrov yurish

<table style="text-align: center">
<tr><th nowrap>Raqib</th><th width="27%">Natija (200 o'yin)</th><th width="11%">Elo farqi</th><th width="62%">Ma'nosi</th></tr>
<tr><td nowrap>Stockfish 1700</td><td width="27%"><b>94.8%</b> (+181 =17 −2)</td><td width="11%">+503</td><td width="62%">200 o'yindan atigi 2 tasini yutqazdi: bu darajadagi raqibdan ancha kuchli</td></tr>
<tr><td nowrap>Stockfish 2000</td><td width="27%"><b>83.8%</b> (+145 =45 −10)</td><td width="11%">+285</td><td width="62%">Har 10 o'yindan ~8 ochkoni oladi: aniq ustunlik</td></tr>
<tr><td nowrap>Stockfish 2400</td><td width="27%"><b>58.8%</b> (+88 =59 −53)</td><td width="11%">+61</td><td width="62%">Kuchlar yaqin, lekin model hali ham ustun</td></tr>
<tr><td nowrap><b>Stockfish shkalasida kuch</b></td><td width="27%"><b>2391</b> [2333..2448]</td><td width="11%"></td><td width="62%">Uchala natijadan hisoblangan kuch, qavs ichida 95% ishonch oralig'i</td></tr>
</table>


```mermaid
xychart-beta
    title "Telefon modeli: 10 soatlik ustoz treningi (Colab T4)"
    x-axis "Trening soati" [2, 4, 6, 8, 10]
    y-axis "Elo farqi (n1 ga qarshi)" 0 --> 120
    line [48, 72, 86, 87, 110]
```

<summary><b>Boshqa o'lchangan faktlar</b></summary>

- Ustoz bosqichida qadamlar soni ikki baravar oshganda ~+56 Elo.
- Noldan self-play: trening 1.5 soatdan 3 soatga uzaytirilganda +70 Elo (64 sims duel).
- Ko'p mashinali aktyorlar sxemasi ishlaydi (o'quvchi + aktyorlar).
- 6–8 soat oralig'ida o'sish sekinlashdi: o'sha paytgacha 30 mln dars ~4.5 marta takrorlangan edi.
  Yangi darslik qismlari bilan davom ettirish shu sababni tekshiradi.
- Tezlik (T4, telefon modeli): soatiga ~12,500–13,000 qadam × 1024 = ~13 mln dars.

---

## 🔒 Uzilishga chidamlilik

Trening elektr o'chishi yoki sessiya uzilishidan keyin **xuddi shu buyruq** bilan davom etadi.

```mermaid
sequenceDiagram
    participant T as train.py
    participant D as Disk
    T->>D: latest.pt.tmp yoziladi
    T->>D: sha256 summa (.sha256)
    T->>D: eski latest.pt → latest.prev.pt
    T->>D: atomik nomlash → latest.pt
    Note over T,D: Qaysi lahzada uzilmasin, diskda o'qiladigan latest.pt bor
    T-->>T: qayta ishga tushganda: summa tekshiriladi,<br/>buzuq bo'lsa latest.prev.pt dan davom etadi
```

- **Checkpoint:** summa bilan atomik yoziladi, oldingi nusxa saqlanadi.
- **Zaxira papkasi** (`tools/run.py --backup`): faqat summasi mos `latest.pt` ko'chiriladi, eskisi
  `latest.prev.pt` bo'lib qoladi. `SIGTERM` kelsa, chiqishdan oldin oxirgi holat yoziladi.
- **Replay ombori:** versiyali bo'laklar. Yarim yozilgan bo'lak o'tkazib yuboriladi, buzuq bayt dvigatelni yiqitmaydi.
- **Vaqt budjeti** checkpoint'da hisoblanadi: davom etganda faqat qolgan vaqt ishlaydi.
- **Disk to'lsa** faqat qayta yaratsa bo'ladigan manbalar (self-play, tablebase) o'chiriladi, ustoz darslari hech qachon.
- **Harorat nazorati** (`safety.py`): GPU yoki protsessor qizib ketsa, trening soviguncha kutadi.
- **Disk joyi** kam qolsa, saqlashdan oldin ogohlantiradi.

---

## 📁 Loyiha tuzilishi

```
chess_ai/
├── train.py          # trening: bosqichlar, partiyalar, checkpoint, o'lchov
├── config.py         # buyruq sozlamalari, aniqlik tanlovi, tekshiruvlar
├── schedules.py      # LR, ustoz ulushi, harorat, bufer hajmi jadvallari
├── checkpoint.py     # xavfsiz saqlash / yuklash, summa, davom etish
├── network.py        # Transformer tarmoq, ONNX eksport
├── inference.py      # PyTorch / ONNX baholovchilar
├── selfplay.py       # uzluksiz self-play (Rust o'rmoni + GPU partiyalari)
├── teacher.py        # Lichess eval DB → ustoz darslari (Parquet)
├── lessons.py        # darsliklar oqimi: Hugging Face / papka → aralashtirish buferi
├── actors.py         # ko'p mashinali o'yinchi (aktyor)
├── evaluate.py       # Stockfish zinapoyasi, Elo, endshpil imtihoni
├── play.py           # UCI dvigatel
├── safety.py         # GPU va protsessor harorati nazorati
├── tools/
│   ├── duel.py       # ikki model o'yini
│   ├── ema.py        # yakuniy (EMA) og'irliklarni ajratish
│   ├── av_eval.py    # ChessBench'da yurish aniqligi
│   └── run.py        # istalgan xizmatda: sozlash, zaxira, davom etish, o'lchov
├── data/openings.txt # o'lchov uchun muvozanatli debyutlar
├── rust_engine/      # Rust dvigatel (PyO3 modul: chess_engine_rs)
├── MODELS/rej1.onnx  # desktop ilova ishlatadigan model
├── DESCTOP/
│   ├── ui/           # ilova oynasi: HTML/CSS/JS, 3 til (UZ/RU/EN)
│   └── src-tauri/    # Tauri + Rust: model (ONNX Runtime) va shaxmat qoidalari
├── .github/workflows/desktop.yml  # Linux, Windows, macOS build
└── tests/            # Python testlari + Rust'ning sodda Python nusxalari
```

---

## 🖥️ Desktop ilova

Kompyuterda modelga qarshi o'ynash uchun. Model (`MODELS/rej1.onnx`, 26 MB) ilova ichiga
qo'shiladi, internet kerak emas. AI qidiruvsiz, darrov yuradi: model pozitsiyaga bir marta
qaraydi va eng kuchli yurishni tanlaydi (2443 Elo aynan shu rejimda o'lchangan). Ilova trening
kodiga bog'liq emas: shaxmat qoidalarining o'z nusxasi `DESCTOP/src-tauri/src/chess` ichida.

| Tizim | Fayl |
|-------|------|
| Linux x86_64 | `.deb`, `.rpm`, `.AppImage` |
| Windows x86_64 | `.exe` (o'rnatuvchi), `.msi` |
| macOS Apple Silicon (M1 va yangi) | `.dmg` |

Intel protsessorli Mac qo'llanmaydi: ONNX Runtime ular uchun tayyor build bermaydi.
Ilovalar imzolanmagan, shuning uchun birinchi ochishda Windows SmartScreen va macOS
Gatekeeper ogohlantiradi.

GitHub Actions har bir `v*` tegida uchala tizim uchun bir vaqtda build qiladi va
reliz qoralamasini (draft) yaratadi; Actions sahifasidan qo'lda ham ishga tushirish mumkin.

Mahalliy build (Linux, kerak: Rust, `cargo install tauri-cli`, `libwebkit2gtk-4.1-dev`):

```bash
cd DESCTOP/src-tauri
cargo test --release
cargo tauri build --bundles deb
```

Modelni yangilash: `network.export_onnx` bilan ONNX'ga o'tkazing va bitta faylga saqlang
(`onnx.save(..., save_as_external_data=False)`), so'ng `MODELS/rej1.onnx` o'rniga qo'ying.

---

## ❓ Ko'p uchraydigan savollar


<b>Bu AlphaZero / Leela Chess Zero darajasiga yetadimi?</b><br>
Arxitektura va usullar o'sha oilaga tegishli (MCTS + tarmoq + self-play, KataGo yaxshilanishlari).
Kichik hisobda kuch o'sishi o'lchangan. Lekin ularning hisob quvvati (minglab TPU/GPU-soat) sinab
ko'rilmagan, shuning uchun "xuddi shunday kuchli bo'ladi" deb kafolat berib bo'lmaydi.

<b>Nega avval ustoz, keyin self-play?</b><br>
Noldan self-play juda ko'p hisob talab qiladi: avval tasodifiy o'yinlardan qoidalarni "kashf"
qilish kerak. Tayyor Stockfish baholari bilan model bir necha soatda kuchli bo'ladi, self-play esa
undan keyin ustozdan oshib o'tish uchun ishlatiladi.

---

## 📜 Litsenziya

MIT, [LICENSE](LICENSE) faylida.

Ma'lumot manbalari: [Lichess evaluation database](https://database.lichess.org/#evals) (CC0),
[DeepMind ChessBench / searchless_chess](https://github.com/google-deepmind/searchless_chess) (ixtiyoriy),
[Stockfish](https://stockfishchess.org/) (GPLv3, faqat o'lchov uchun alohida dastur sifatida chaqiriladi).

Desktop ilovadagi donalar (`DESCTOP/ui/pieces/maestro`): "Maestro" to'plami, muallifi sadsnake1,
[Lichess](https://github.com/lichess-org/lila) orqali,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) litsenziyasi bilan. Bu fayllarga MIT tegishli emas:
ularni faqat tijoriy bo'lmagan maqsadda ishlatish mumkin, o'zgartirilgan nusxasi ham shu litsenziyada tarqatiladi.

---

## 💻 Google Colab: brauzerda

```python
!nvidia-smi

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

!mkdir -p /content/drive/MyDrive/chess_ckpt

from google.colab import files
files.upload()

!unzip -q chess_ai.zip

%cd chess_ai

!pip install -q -r requirements.txt
!apt-get -qq install -y zstd > /dev/null
!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
!cd rust_engine && PATH=$HOME/.cargo/bin:$PATH PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin build --release -o dist
!pip install -q rust_engine/dist/chess_engine_rs-*.whl

!python -m pytest -q tests/test_lessons.py tests/test_teacher_phase.py tests/test_run.py
!python -c "import chess_engine_rs; print('Rust dvigatel OK')"

!cp /content/drive/MyDrive/chess_ckpt/tb4.bin.zst /content/ 2>/dev/null || true

# 1-bosqich: ustozdan o'rganish (darslar Hugging Face'dan oqim bilan)
!python tools/run.py ustoz \
--backup /content/drive/MyDrive/chess_ckpt/ustoz --tablebase /content/tb4.bin --hours 5.5 -- \
--n-layers 6 --d-model 256 --n-heads 8 --teacher-frac 1 \
--batch-size 1024 --lr 3e-4 \
--lessons mr-ikromov/chess-stockfish-lessons

# 2-bosqich: self-play (1-bosqich modelidan davom etadi)
!python tools/run.py selfplay \
--backup /content/drive/MyDrive/chess_ckpt/selfplay --tablebase /content/tb4.bin --hours 10 -- \
--n-layers 6 --d-model 256 --n-heads 8 --init /content/drive/MyDrive/chess_ckpt/ustoz/final.pt \
--lessons mr-ikromov/chess-stockfish-lessons --seed 1 --teacher-frac 0 --teacher-mix 0.3 \
--sims 300 --sims-final 600
```

<table style="text-align: center">
<tr><th nowrap>Qism</th><th width="100%">Tushuntirish</th></tr>
<tr><td nowrap><code>files.upload()</code></td><td width="100%">Oyna ochiladi: <code>chess_ai.zip</code> ni tanlang</td></tr>
<tr><td nowrap>Rust qurish</td><td width="100%">Dvigatel Colab'da kompilyatsiya qilinadi (~3–5 daqiqa)</td></tr>
<tr><td nowrap>Testlar</td><td width="100%">Darslik oqimi va zaxira/davom etish testlari (~1 daqiqa). Xato bo'lsa, treningni boshlamang</td></tr>
<tr><td nowrap><code>tb4.bin.zst</code></td><td width="100%">Drive'da bo'lsa ochiladi, bo'lmasa tablebase o'zi yaratiladi (~15–25 daqiqa)</td></tr>
<tr><td nowrap><b>1-bosqich</b></td><td width="100%">Faqat ustoz darslari, Hugging Face'dan oqim bilan (Drive'da dataset kerak emas). Natija: <code>chess_ckpt/ustoz/final.pt</code></td></tr>
<tr><td nowrap><b>2-bosqich</b></td><td width="100%">Self-play: 1-bosqich modelidan boshlanadi, darslar ulushi 30% dan 0 gacha kamayib boradi (<code>--seed 1</code>: fayllar boshqa tartibda)</td></tr>
<tr><td nowrap>Kuzatish</td><td width="100%">Katakda <code>[USTOZ] iter=…</code> qatorlari chiqadi (<a href="#jurnalni-oqish">Jurnalni o'qish</a>). Har 10 daqiqada Drive'ga zaxira</td></tr>
<tr><td nowrap>Uzilsa</td><td width="100%">Hammasini qayta ishga tushiring: tugagan bosqich darrov o'tadi, to'xtagani Drive'dagi zaxiradan davom etadi</td></tr>
</table>
