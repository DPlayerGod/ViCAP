"""CLI của phần huấn luyện: ``python -m model <lệnh>`` (chạy ở gốc repo).

Lệnh:

- ``features``  tính / nạp đặc trưng (cần GPU nếu chưa có cache) và ghi ``text_inputs_v2.csv``
- ``folds``     tạo / nạp fold CV và in bảng kiểm tra fold theo creator
- ``run``       chạy một hoặc nhiều mục thực nghiệm (``run all`` = đúng thứ tự notebook)
- ``final``     train model cuối và đóng gói ``final_model.pt``
- ``export``    xuất ``video_predictions.csv`` (OOF CV creator của FINAL)
- ``verify``    so bảng CSV của một lần chạy với output tham chiếu
- ``check-data`` kiểm file dữ liệu với ``configs/model/data_manifest.json``
- ``toy``       chạy toàn bộ trên dữ liệu giả (CI, smoke test)
- ``kaggle``    chạy trên Kaggle: phiên SSH (sshd + tunnel) hoặc job batch; xem ``python -m model kaggle -h``

Tuỳ chọn chung: ``-c configs/model/local.yaml`` và ``--set khoá=giá_trị`` (lặp lại được) để đổi config.
"""

from __future__ import annotations

import argparse
import os
import sys

from loguru import logger

FEATURES_ALL = ["T_cap", "T_asr", "TXT", "T_ocr", "T_all", "VIS", "T_cap_tok", "V_frames_seq", "V_thumb", "V_tsf",
                "T_caponly", "T_hash", "V_clip", "T_visobert", "T_me5", "T_bgem3", "T_asrclean"]


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default=os.environ.get("MODEL_CONFIG", "configs/model/local.yaml"),
                   help="file YAML (mặc định: $MODEL_CONFIG hoặc configs/model/local.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KHOÁ=GIÁ_TRỊ",
                   help="đổi một khoá config, vd. --set allow_train=false")
    p.add_argument("--strict", action="store_true", help="dừng ngay khi một mục lỗi")


def _cfg(args):
    from model.config import load_config

    path = args.config if args.config and os.path.exists(args.config) else None
    if args.config and path is None:
        logger.warning("không thấy {}, dùng config mặc định", args.config)
    return load_config(path, args.overrides)


def _log_to(work_dir: str) -> None:
    os.makedirs(work_dir, exist_ok=True)
    logger.add(os.path.join(work_dir, "run.log"), level="INFO", encoding="utf-8")


def _session(args, with_text: bool = True):
    from model.context import build_ctx
    from model.manifest import RunManifest, main_command

    cfg = _cfg(args)
    _log_to(cfg.work_dir)
    ctx = build_ctx(cfg, with_text=with_text)
    man = RunManifest(cfg.work_dir, main_command(), cfg.to_dict(), ctx.device)
    return ctx, man


def cmd_features(args) -> int:
    ctx, man = _session(args)
    names = args.names or FEATURES_ALL
    status = {}
    for n in names:
        ok = ctx.feat.has(n)
        status[n] = "ok" if ok else "không có"
        if n == "T_all" and ok:
            cols = ["video_id", "caption_hashtag", "ocr_text", "transcript_clean", "text_all"]
            ctx.data.df[cols].to_csv(ctx.path("text_inputs_v2.csv"), index=False, encoding="utf-8-sig")
            ctx.written.append("text_inputs_v2.csv")
        ctx.feat.release_models()
    man.finish(status, ctx.written)
    return 0 if all(v == "ok" for v in status.values()) else 1


def cmd_folds(args) -> int:
    from model import experiments

    ctx, man = _session(args, with_text=False)
    st = experiments.run(ctx, ["folds_check"], strict=True)
    man.finish(st, ctx.written)
    return 0


def cmd_run(args) -> int:
    from model import experiments

    names = experiments.ORDER if args.experiments == ["all"] else args.experiments
    for n in names:
        experiments.get(n)  # báo lỗi tên sai trước khi nạp dữ liệu
    ctx, man = _session(args)
    st = experiments.run(ctx, names, strict=args.strict)
    man.finish(st, ctx.written)
    _print_status(st)
    return 1 if any(v.startswith("lỗi") for v in st.values()) else 0


def cmd_final(args) -> int:
    from model.final import compare_checkpoints, compare_predictions, train_final

    ctx, man = _session(args)
    path = train_final(ctx)
    st = {"final": "ok"}
    if args.compare and os.path.exists(args.compare):
        cmp = compare_checkpoints(path, args.compare) | compare_predictions(ctx, path, args.compare)
        logger.info("so với {}: {}", args.compare, cmp)
        st["compare"] = str(cmp)
    man.finish(st, ctx.written)
    return 0


def cmd_retrain(args) -> int:
    from model.retrain import retrain

    ctx, man = _session(args)
    t = retrain(ctx, args.names, args.tol)
    ok = bool(len(t)) and bool(t["đạt"].all())
    man.finish({f"{r.exp} [{r.scheme}]": "đạt" if r.đạt else "lệch" for r in t.itertuples()}, ctx.written)
    print("đạt" if ok else "có cấu hình lệch ≥ tol (xem retrain_compare.csv)")
    return 0 if ok else 1


def cmd_export(args) -> int:
    from model.export import export_predictions

    ctx, man = _session(args)
    export_predictions(ctx)
    man.finish({"export": "ok"}, ctx.written)
    return 0


def cmd_verify(args) -> int:
    import pandas as pd

    from model.verify import verify

    t = verify(args.run, args.reference, args.tol)
    with pd.option_context("display.max_rows", 500, "display.width", 220, "display.max_colwidth", 120):
        print(t.to_string())
    if args.out:
        t.to_csv(args.out, encoding="utf-8-sig")
    n_bad = int((t["status"] != "khớp").sum())
    counts = t["status"].value_counts().to_dict()
    print(f"\n{counts}")
    return 1 if (t["status"].isin(["lệch", "lệch cột", "lệch số dòng"])).any() or (args.require_all and n_bad) else 0


def cmd_check_data(args) -> int:
    import json

    from model.manifest import build_data_manifest, check_data

    if args.build:  # người có quyền dữ liệu chạy một lần sau khi dataset đổi
        from model.kaggle import SMALL_FILES, owner

        own = owner()
        files = {f"{own}/{ds}": [os.path.basename(f) for f in fs] for ds, fs in SMALL_FILES.items()}
        man = build_data_manifest(args.root, files)
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"đã ghi {args.manifest}")
        return 0
    bad = check_data(args.manifest, args.root)
    for b in bad:
        print(b)
    print("khớp" if not bad else f"{len(bad)} file lệch / thiếu")
    return 1 if bad else 0


def cmd_toy(args) -> int:
    from model import experiments
    from model.context import build_ctx
    from model.export import export_predictions
    from model.final import train_final
    from model.manifest import RunManifest, main_command
    from model.toy import fake_features, make_toy_input

    out = os.path.abspath(args.out)
    make_toy_input(os.path.join(out, "input"))
    args.overrides = [f"input_root={os.path.join(out, 'input')}", f"work_dir={os.path.join(out, 'run')}",
                      "cache_dirs=[]", *args.overrides]
    cfg = _cfg(args)
    _log_to(cfg.work_dir)
    ctx = build_ctx(cfg)
    fake_features(ctx)
    man = RunManifest(cfg.work_dir, main_command(), cfg.to_dict(), ctx.device)
    st = experiments.run(ctx, args.experiments or experiments.ORDER, strict=args.strict)
    if not args.experiments:
        train_final(ctx)
        export_predictions(ctx)
        st |= {"final": "ok", "export": "ok"}
    man.finish(st, ctx.written)
    _print_status(st)
    return 1 if any(v.startswith("lỗi") for v in st.values()) else 0


def _print_status(st: dict[str, str]) -> None:
    w = max(map(len, st), default=0)
    print("\n".join(f"{k:<{w}}  {v}" for k, v in st.items()))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252: in được tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m model", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("features", help="tính / nạp đặc trưng")
    _common(p)
    p.add_argument("names", nargs="*", help=f"tên đặc trưng (mặc định: tất cả = {' '.join(FEATURES_ALL)})")
    p.set_defaults(fn=cmd_features)

    p = sub.add_parser("folds", help="tạo / nạp fold và kiểm tra")
    _common(p)
    p.set_defaults(fn=cmd_folds)

    p = sub.add_parser("run", help="chạy mục thực nghiệm (all = mọi mục theo thứ tự notebook)")
    _common(p)
    p.add_argument("experiments", nargs="+", help="tên mục, vd. rq1 rq2 … hoặc all")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("final", help="train và đóng gói model cuối")
    _common(p)
    p.add_argument("--compare", default="models/final_model.pt", help="checkpoint để so (nếu có)")
    p.set_defaults(fn=cmd_final)

    p = sub.add_parser("retrain", help="train lại cấu hình và so với ablation_out.pkl (lộ trình B)")
    _common(p)
    p.add_argument("names", nargs="+", help='tên cấu hình, vd. "A concat thô (F6)"; FINAL = cấu hình model cuối')
    p.add_argument("--tol", type=float, default=0.005, help="lệch tối đa mỗi lần chạy (mặc định như notebook)")
    p.set_defaults(fn=cmd_retrain)

    p = sub.add_parser("export", help="xuất video_predictions.csv")
    _common(p)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("verify", help="so CSV của một lần chạy với tham chiếu")
    p.add_argument("--run", required=True, help="thư mục output lần chạy")
    p.add_argument("--reference", required=True, help="thư mục output tham chiếu (vd. output Kaggle)")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--out", help="ghi báo cáo ra CSV")
    p.add_argument("--require-all", action="store_true", help="lỗi cả khi có file chỉ ở một bên")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("check-data", help="kiểm dữ liệu với data_manifest.json")
    p.add_argument("--manifest", default="configs/model/data_manifest.json")
    p.add_argument("--root", default="data/model/input")
    p.add_argument("--build", action="store_true", help="ghi lại manifest từ file đang có (chủ dữ liệu)")
    p.set_defaults(fn=cmd_check_data)

    p = sub.add_parser("toy", help="chạy toàn bộ trên dữ liệu giả")
    _common(p)
    p.set_defaults(config="configs/model/toy.yaml")
    p.add_argument("--out", default="data/model/toy")
    p.add_argument("experiments", nargs="*", help="chỉ chạy các mục này (mặc định: tất cả + final + export)")
    p.set_defaults(fn=cmd_toy)

    p = sub.add_parser("kaggle", help="chạy trên Kaggle (SSH hoặc batch)", add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: __import__("model.kaggle", fromlist=["main"]).main(a.rest))

    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
