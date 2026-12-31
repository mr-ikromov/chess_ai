from __future__ import annotations

import os
import torch
import argparse

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AlphaZero uslubidagi shaxmat AI treningi", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    g = p.add_argument_group("model")
    g.add_argument("--d-model", type=int, default=256, help="Har qatlam kengligi (--n-heads ga qoldiqsiz bo'linsin)")
    g.add_argument("--n-layers", type=int, default=6, help="Transformer qatlamlari soni")
    g.add_argument("--n-heads", type=int, default=8, help="Attention boshlari soni")
    g.add_argument("--dropout", type=float, default=0.1, help="Transformer dropout; 0.0 = o'chirilgan (eval rejimda avtomatik o'chadi)")
    g = p.add_argument_group("self-play")
    g.add_argument("--games-per-iter", type=int, default=64)
    g.add_argument("--parallel", type=int, default=0, help="Bir vaqtda o'ynaladigan o'yinlar. 0 = avtomatik: qurilmada o'lchanadi")
    g.add_argument("--sp-streams", type=int, default=0, help="Self-play o'rmonlari, har biri --parallel o'yin, alohida oqimda: biri " "tarmoq bahosini kutganda boshqasi qidiradi. 0 = avtomatik (GPU: 2, CPU: 1)")
    g.add_argument("--actor-dir", default=None, metavar="DIR", help="O'yinlarni shu umumiy papkadagi aktyorlar o'ynaydi (actors.py), bu jarayon " "faqat o'rganadi va har iteratsiyada tarmoqni papkaga e'lon qiladi")
    g.add_argument("--actor-timeout", type=float, default=3600.0, help="--actor-dir: bir iteratsiya o'yinlarini shuncha soniya kutadi")
    g.add_argument("--sims", type=int, default=300, help="Har yurish uchun MCTS simulyatsiyasi")
    g.add_argument("--sims-final", type=int, default=300, help="Oxirgi iteratsiyadagi sims (chiziqli o'sadi)")
    g.add_argument("--leaves-per-wave", type=int, default=8, help="Bir batch'da yig'iladigan barglar (GPU utilizatsiyasi)")
    g.add_argument("--temp-moves", type=int, default=30, help="Shuncha ply yurish ziyoratlar " "bo'yicha tasodifiy tanlanadi (AlphaZero: 30)")
    g.add_argument("--start-fens", default=None, metavar="FILE", help="Self-play shu fayldagi pozitsiyalardan boshlanadi (har qatorda bitta FEN)")
    g.add_argument("--temp-schedule", choices=["step", "linear"], default="step")
    g.add_argument("--temp-endgame-final", type=float, default=None, help="Berilsa, --temp-endgame trening oxirida shu qiymatga chiziqli tushadi " "(boshida durang qulashiga qarshi, oxirida aniq o'yin)")
    g.add_argument("--temp-endgame", type=float, default=0.0, help="--temp-moves dan keyingi harorat (Lc0 --temp-endgame). 0 = doim eng ko'p " "ziyoratli yurish; kuchsiz modelda takror durangga olib keladi")
    g.add_argument("--c-puct", type=float, default=1.6)
    g.add_argument("--fpu", type=float, default=0.2, help="First Play Urgency reduction. Ziyorat qilinmagan bolaga " "ota-onaning Q'sidan shuncha kam qiymat beriladi. 0 = o'chirilgan.")
    g.add_argument("--dirichlet-alpha", type=float, default=0.3)
    g.add_argument("--dirichlet-eps", type=float, default=0.25)
    g.add_argument("--resign-threshold", type=float, default=-0.9, help="Root Q shundan past bo'lsa taslim (o'yin qisqaradi, kompyuter " "tejaladi). -1.0 = o'chirilgan.")
    g.add_argument("--resign-fp-window", type=int, default=30, help="Taslim kalibrlashi shu qadar qaror yig'ilgach bir marta sozlanadi")
    g.add_argument("--resign-fp-target", type=float, default=0.05, help="Noto'g'ri taslim nishoni; oshsa --resign-threshold avtomatik qattiqlashadi")
    g.add_argument("--resign-playthrough", type=float, default=0.1, help="Taslim bo'lmasdan oxirigacha o'ynaladigan o'yinlar ulushi — " "noto'g'ri taslim darajasini o'lchash uchun (AlphaZero: 0.1).")
    g.add_argument("--tablebase", type=str, default=None, help="O'qituvchi: 3-4 tosh qolganda o'yinni matgacha ko'rsatadi")
    g = p.add_argument_group("trening")
    g.add_argument("--hours", type=float, default=12.0, help="Treningning jami vaqti, hamma sessiyalar birga. Jadvallar shunga moslanadi")
    g.add_argument("--session-hours", type=float, default=None, help="Shu sessiya shuncha soatdan keyin saqlab to'xtaydi (keyin davom etadi)")
    g.add_argument("--iterations", type=int, default=None, help="Iteratsiya chegarasi (berilmasa faqat vaqt hal qiladi)")
    g.add_argument("--buffer-size", type=int, default=4_000_000, help="Self-play buferining eng katta sig'imi (xotira chegarasi). Haqiqiy sig'im " "jami o'yin pozitsiyalari bilan o'sadi (KataGo)")
    g.add_argument("--min-buffer", type=int, default=40000)
    g.add_argument("--replay-ratio", type=float, default=3.0, help="Har yangi pozitsiyadan o'rtacha necha marta o'rganiladi; trening " "qadamlari soni shundan hisoblanadi")
    g.add_argument("--batch-size", type=int, default=512)
    g.add_argument("--accum-steps", type=int, default=1)
    g.add_argument("--auto-batch", action="store_true")
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--lr-min", type=float, default=1e-5)
    g.add_argument("--warmup-steps", type=int, default=400)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--policy-weight", type=float, default=1.0)
    g.add_argument("--value-weight", type=float, default=1.0, help="WDL yo'qotish vazni. Value overfitting bo'lsa pasaytiring.")
    g.add_argument("--label-smoothing", type=float, default=0.03)
    g.add_argument("--wdl-smoothing", type=float, default=0.02, help="Qiymat boshi uchun label smoothing")
    g.add_argument("--value-blend-warmup", type=int, default=20, help="Shu iteratsiyada --value-blend 1.0 dan maqsadga tushadi (0 = ramp yo'q)")
    g.add_argument("--value-blend", type=float, default=0.7, help="Qiymat maqsadi: blend*z + (1-blend)*Q. 1.0 = faqat natija")
    g.add_argument("--mlh-weight", type=float, default=0.1, help="Moves-left boshi yo'qotish og'irligi. 0 = o'chirilgan")
    g.add_argument("--teacher-frac", type=float, default=1.0, help="Budjetning shu qismida model faqat ustozdan o'rganadi (teacher.py). " "Ustoz darslari bo'lmasa ta'siri yo'q")
    g.add_argument("--teacher-mix", type=float, default=0.5, help="--teacher-frac dan keyingi davrda partiyadagi ustoz ulushi " "boshlanishi; budjet oxirida 0 gacha chiziqli tushadi " "(0 = ustoz faqat --teacher-frac davrida)")
    g.add_argument("--teacher-positions", type=int, default=30_000_000, help="Xotiradagi eng ko'p ustoz darsi (har biri ~60 bayt)")
    g.add_argument("--teacher-dir", default=None, metavar="PAPKA", help="Ustoz darslari shu papkadan o'qiladi (masalan CHESS_DATASET/part-02, ichida " "valid/ bilan). Faqat o'qiladi, checkpoint zaxirasiga nusxalanmaydi")
    g.add_argument("--dataset", default=None, metavar="PAPKA", help="--teacher-plan dagi qismlar shu papka ichidan olinadi")
    g.add_argument("--teacher-plan", nargs="+", default=None, metavar="QISM:SOAT", help="Darslik qismlari navbati: part-02:2 part-03:2 = 2 soat part-02, keyin 2 soat " "part-03. Jami vaqt (--hours) shundan olinadi. Navbatdagi qism hali yo'q " "bo'lsa, joriysi davom etadi va har iteratsiyada qayta tekshiriladi")
    g.add_argument("--av-files", nargs="*", default=[], metavar="BAG", help="ChessBench action-value fayllari (.bag yoki .bag.zst). Har sessiyada " "shu fayllardan o'qiladi, checkpoint zaxirasiga yozilmaydi")
    g.add_argument("--av-frac", type=float, default=0.0, help="Partiyaning shu ulushi ChessBench yozuvlari: ular faqat yurish bahosi " "boshini o'qitadi (0 = o'chiq, bosh ham qo'shilmaydi)")
    g.add_argument("--av-positions", type=int, default=20_000_000, help="Xotiradagi eng ko'p ChessBench yozuvi (har biri ~66 bayt)")
    g.add_argument("--av-weight", type=float, default=1.0, help="Yurish bahosi loss vazni")
    g.add_argument("--init", default=None, metavar="CKPT", help="Yangi trening shu checkpointning og'irliklaridan boshlanadi (optimizator " "yangidan); davom etishda e'tiborga olinmaydi")
    g.add_argument("--teacher-steps", type=int, default=1000, help="Ustoz bosqichidagi bitta iteratsiya qadamlari; aralash davrda ustoz " "ulushiga ko'paytirilib qo'shimcha faqat-ustoz qadamlar beriladi")
    g.add_argument("--tb-distill-frac", type=float, default=0.15, help="Har partiyada tablebase darslarining eng katta ulushi (0 = o'chirilgan)")
    g.add_argument("--tb-distill-pool", type=int, default=50000, help="Saqlanadigan tablebase darslari soni")
    g.add_argument("--fast-sims", type=int, default=0, help="Playout cap: tez yurishlar uchun sims (0 = o'chirilgan)")
    g.add_argument("--full-search-prob", type=float, default=1.0, help="To'liq qidiruv va yozib olish ehtimoli (KataGo playout cap)")
    g.add_argument("--forced-playout-k", type=float, default=0.0, help="Majburiy ziyoratlar koeffitsienti; pi target prunning (0 = o'chirilgan)")
    g.add_argument("--ema-decay", type=float, default=None, help="0 = EMA o'chirilgan; berilmasa trening uzunligiga o'zi moslashadi")
    g = p.add_argument_group("tizim")
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--ckpt-dir", default="checkpoints")
    g.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto", help="Hisob aniqligi. auto = GPU bf16 ni qo'llasa bf16, aks holda fp16; CPU da doim fp32")
    g.add_argument("--no-compile", action="store_true")
    g.add_argument("--export-onnx", action="store_true", help="Har best.pt yangilanganda best.onnx eksport qilish (deployment)")
    g.add_argument("--deterministic", action="store_true", help="Bit-aniq takrorlanish (sekinroq)")
    g.add_argument("--data-disk-gb", type=float, default=10.0, help="Pozitsiyalar diskda egallaydigan eng ko'p joy; oshsa eng eski self-play " "fayllari o'chiriladi")
    g.add_argument("--log-dir", type=str, default="", help="Bo'sh = <ckpt-dir>/logs; 'none' = o'chirilgan")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--gpu-max-temp", type=int, default=84)
    g.add_argument("--gpu-resume-temp", type=int, default=70)
    g.add_argument("--allow-unsafe-ckpt", action="store_true", help="Checkpoint'ni weights_only=False bilan yuklashga ruxsat")
    return p

def resolve_precision(precision: str, device: str) -> tuple[bool, torch.dtype]:
    if precision == "fp32" or not device.startswith("cuda") or not torch.cuda.is_available():
        return False, torch.float32
    if precision == "auto":
        precision = "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    return True, torch.bfloat16 if precision == "bf16" else torch.float16

def parse_args():
    return build_parser().parse_args()

def teacher_stages(args) -> list[tuple[str, float]]:
    if args.teacher_plan and args.teacher_dir:
        raise SystemExit("--teacher-dir va --teacher-plan birga berilmaydi: bittasini tanlang")
    if not args.teacher_plan:
        return [(args.teacher_dir, float("inf"))] if args.teacher_dir else []
    stages, end = [], 0.0
    for item in args.teacher_plan:
        name, _, hours = item.rpartition(":")
        try:
            h = float(hours)
        except ValueError:
            h = 0.0
        if not name or not h > 0:
            raise SystemExit(f"--teacher-plan: '{item}' QISM:SOAT ko'rinishida bo'lsin " f"(masalan part-02:2)")
        end += h
        path = name if os.path.isabs(name) or not args.dataset else os.path.join(args.dataset, name)
        stages.append((path, end))
    args.hours = end
    return stages

def validate_args(args, is_main: bool) -> None:
    if args.n_layers < 1:
        raise SystemExit(f"--n-layers kamida 1 bo'lishi kerak (berildi: {args.n_layers})")
    if args.n_heads < 1:
        raise SystemExit(f"--n-heads kamida 1 bo'lishi kerak (berildi: {args.n_heads})")
    if args.ema_decay is not None and not 0.0 <= args.ema_decay < 1.0:
        raise SystemExit(f"--ema-decay 0..1 oralig'ida bo'lishi kerak (berildi: {args.ema_decay})")
    if not args.replay_ratio > 0:
        raise SystemExit(f"--replay-ratio musbat bo'lishi kerak (berildi: {args.replay_ratio})")
    args.teacher_stages = teacher_stages(args)
    if args.teacher_stages and not os.path.isdir(os.path.join(args.teacher_stages[0][0], "valid")):
        raise SystemExit(f"{args.teacher_stages[0][0]}/valid topilmadi (darslik qismi emas)")
    if not args.data_disk_gb > 0:
        raise SystemExit(f"--data-disk-gb musbat bo'lishi kerak (berildi: {args.data_disk_gb})")
    if args.d_model < 1:
        raise SystemExit(f"--d-model kamida 1 bo'lishi kerak (berildi: {args.d_model})")
    if args.export_onnx:
        import importlib.util as _u
        miss = [m for m in ("onnx", "onnxscript") if _u.find_spec(m) is None]
        if miss:
            raise SystemExit(
                f"--export-onnx uchun {', '.join(miss)} kerak. "
                f"Yechim: pip install {' '.join(miss)} — yoki --export-onnx ni olib tashlang."
            )
    if args.d_model % args.n_heads != 0:
        raise SystemExit(
            f"--d-model ({args.d_model}) --n-heads ({args.n_heads}) ga qoldiqsiz "
            f"bo'linishi kerak. Masalan: --d-model 256 --n-heads 8."
        )
    positive = [
        ("sims", args.sims), ("sims_final", args.sims_final),
        ("leaves_per_wave", args.leaves_per_wave),
        ("games_per_iter", args.games_per_iter), ("buffer_size", args.buffer_size),
        ("batch_size", args.batch_size), ("accum_steps", args.accum_steps),
    ]
    for name, value in positive:
        if value < 1:
            raise SystemExit(f"--{name.replace('_', '-')} kamida 1 bo'lishi kerak (berildi: {value})")
    if args.parallel < 0:
        raise SystemExit(f"--parallel manfiy bo'lmasligi kerak, 0 = avtomatik (berildi: {args.parallel})")
    if args.iterations is not None and args.iterations < 1:
        raise SystemExit(f"--iterations kamida 1 bo'lishi kerak (berildi: {args.iterations})")
    if not args.hours > 0:
        raise SystemExit(f"--hours musbat bo'lishi kerak (berildi: {args.hours})")
    if args.session_hours is not None and args.session_hours < 0:
        raise SystemExit(f"--session-hours manfiy bo'lmasligi kerak ({args.session_hours})")
    non_negative = [
        ("min_buffer", args.min_buffer), ("tb_distill_pool", args.tb_distill_pool),
        ("warmup_steps", args.warmup_steps),
        ("temp_moves", args.temp_moves),
    ]
    for name, value in non_negative:
        if value < 0:
            raise SystemExit(f"--{name.replace('_', '-')} manfiy bo'lishi mumkin emas (berildi: {value})")
    if not 0.0 <= args.resign_playthrough <= 1.0:
        raise SystemExit("--resign-playthrough 0..1 oralig'ida bo'lishi kerak")
    if not -1.0 <= args.resign_threshold <= 0.0:
        raise SystemExit("--resign-threshold -1.0..0.0 oralig'ida bo'lishi kerak")
    if args.resign_fp_window < 1:
        raise SystemExit(f"--resign-fp-window kamida 1 bo'lishi kerak ({args.resign_fp_window})")
    if not 0.0 < args.resign_fp_target <= 1.0:
        raise SystemExit("--resign-fp-target 0 dan katta va 1 dan kichik bo'lishi kerak")
    if args.value_blend_warmup < 0:
        raise SystemExit(f"--value-blend-warmup manfiy bo'lmasligi kerak ({args.value_blend_warmup})")
    if not 0.0 <= args.value_blend <= 1.0:
        raise SystemExit(f"--value-blend 0..1 oralig'ida bo'lishi kerak ({args.value_blend})")
    if not 0.0 <= args.wdl_smoothing < 1.0:
        raise SystemExit(f"--wdl-smoothing 0..1 oralig'ida bo'lishi kerak ({args.wdl_smoothing})")
    if args.mlh_weight < 0.0:
        raise SystemExit(f"--mlh-weight manfiy bo'lmasligi kerak ({args.mlh_weight})")
    if args.fast_sims < 0:
        raise SystemExit(f"--fast-sims manfiy bo'lmasligi kerak ({args.fast_sims})")
    if args.fast_sims >= args.sims > 0 and is_main:
        print(f"[OGOHLANTIRISH] --fast-sims ({args.fast_sims}) >= --sims ({args.sims}) — "
        f"playout cap ishlamaydi. --fast-sims ni --sims'ning 1/4 qiling "
        f"(masalan {max(1, args.sims // 4)}).")
    if args.fast_sims > 0 and args.full_search_prob >= 1.0 and is_main:
        print(f"[OGOHLANTIRISH] --fast-sims {args.fast_sims} berilgan, lekin "
        f"--full-search-prob 1.0 — har yurish to'liq qidiriladi, cap ishlamaydi.")
    if args.forced_playout_k < 0.0:
        raise SystemExit(f"--forced-playout-k manfiy bo'lmasligi kerak ({args.forced_playout_k})")
    if not 0.0 <= args.full_search_prob <= 1.0:
        raise SystemExit(
        f"--full-search-prob 0..1 oralig'ida bo'lishi kerak ({args.full_search_prob})")
    if not 0.0 <= args.teacher_frac <= 1.0:
        raise SystemExit(f"--teacher-frac 0..1 oralig'ida bo'lishi kerak ({args.teacher_frac})")
    if not 0.0 <= args.av_frac < 1.0:
        raise SystemExit(f"--av-frac 0..1 oralig'ida bo'lishi kerak ({args.av_frac})")
    if args.av_frac > 0.0 and not args.av_files:
        raise SystemExit("--av-frac berilgan, lekin --av-files yo'q")
    if not 0.0 <= args.teacher_mix <= 1.0:
        raise SystemExit(f"--teacher-mix 0..1 oralig'ida bo'lishi kerak ({args.teacher_mix})")
    if args.teacher_positions < 1 or args.teacher_steps < 1:
        raise SystemExit("--teacher-positions va --teacher-steps musbat bo'lishi kerak")
    if not 0.0 <= args.tb_distill_frac < 1.0:
        raise SystemExit(f"--tb-distill-frac 0..1 oralig'ida bo'lishi kerak ({args.tb_distill_frac})")
    if args.fpu < 0.0:
        raise SystemExit("--fpu manfiy bo'lishi mumkin emas")
    if args.batch_size > args.buffer_size:
        raise SystemExit(f"--batch-size ({args.batch_size}) --buffer-size ({args.buffer_size}) dan katta")
    if args.min_buffer > args.buffer_size:
        raise SystemExit(f"--min-buffer ({args.min_buffer}) --buffer-size ({args.buffer_size}) dan " f"katta: trening hech qachon boshlanmaydi")
    if args.min_buffer < args.batch_size:
        args.min_buffer = args.batch_size
        if is_main:
            print(f"[OGOHLANTIRISH] --min-buffer --batch-size gacha ko'tarildi ({args.batch_size}).")
    if args.sims_final < args.sims:
        if is_main:
            print(f"[OGOHLANTIRISH] --sims-final ({args.sims_final}) < --sims ({args.sims}) — " f"sims-final = sims qilindi.")
        args.sims_final = args.sims
    if not is_main:
        return
    wave = args.parallel * args.leaves_per_wave
    if 0 < wave < 128 and args.device.startswith("cuda"):
        print(f"[OGOHLANTIRISH] --parallel {args.parallel}: GPU partiyasi {wave} pozitsiya, "
        f"GPU to'liq yuklanmaydi. --parallel 0 qurilmaga mosini o'zi tanlaydi.")
    if args.leaves_per_wave > 64:
        print(f"[OGOHLANTIRISH] --leaves-per-wave {args.leaves_per_wave} juda katta — "
        f"MCTS sifatini pasaytiradi. Tavsiya: 8-32.")
