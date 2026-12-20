"""Zero-shot Qwen2.5-VL so với model đã train, trên cùng tập video (cell 57–59).

- Đầu vào giống model của mình: caption + hashtag, chữ OCR, transcript đã lọc, ``zs_n_frames`` frame lấy đều trong 8.
- Prompt: 20 nhãn kèm định nghĩa rút gọn từ guideline, trả JSON ``{"labels": [...]}``, mặc định 1 nhãn, tối đa 2.
- So với dự đoán OOF của FINAL; CV theo creator là điều kiện công bằng nhất (cả hai đều chưa thấy creator đó).
- Kết quả ghi từng dòng vào ``zeroshot_qwen.csv``; bị ngắt thì chạy lại là tiếp tục. Cần GPU (7B nf4 ≈ 6 GB VRAM).
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import f1_score

from model import specs
from model.experiments._util import fold_of
from model.metrics import macro_p, mean_ap, micro
from model.store import oof

if TYPE_CHECKING:
    from model.context import Ctx

ZS_FILE = "zeroshot_qwen.csv"
ZS_COLS = ["video_id", "labels", "status", "sec", "raw"]
ZS_DEF = {
    "Tech": "thiết bị, phần mềm, ứng dụng, AI, viễn thông: review, mẹo, tin công nghệ",
    "Beauty_Review": "đánh giá mỹ phẩm, skincare, nước hoa, sản phẩm tóc, spa/salon (có tên + đặc tính sản phẩm)",
    "Beauty_Tutorial": "dạy kỹ thuật trang điểm / chăm da / làm tóc theo từng bước, người xem làm theo được",
    "Food_Cooking": "creator tự nấu, pha chế: công thức, quy trình làm món",
    "Food_Review": "đánh giá món ăn, đồ uống, quán ăn, thực phẩm đóng gói mà creator không tự làm",
    "Fashion_Lookbook": ("trình diễn trang phục có dàn dựng: tạo dáng, ánh sáng, thay nhiều bộ, catwalk, "
                         "slideshow outfit"),
    "Fashion_Review": "đánh giá quần áo, giày, phụ kiện cụ thể: chất liệu, form, size",
    "Fitness_Workout": "bài tập tăng cơ, sức mạnh, thể lực: động tác, số hiệp, giáo án tập",
    "Fitness_Wellness": "sức khỏe: dinh dưỡng, giấc ngủ, kiến thức cơ thể, thuốc, Đông y, giãn cơ để giảm đau",
    "Knowledge_Study": "học tập, thi cử, ngoại ngữ, bài giảng môn học, phương pháp học, khóa học",
    "Knowledge_General": ("kiến thức chung không thuộc nhãn khác: khoa học, lịch sử, xã hội, tài chính, kinh doanh, "
                          "tâm lý"),
    "Lifestyle_Vlog": "đời thường, kể chuyện cá nhân, một ngày của creator, hậu trường công việc",
    "Lifestyle_Travel": "du lịch: giới thiệu điểm đến, cách đi, chi phí, khách sạn, khu vui chơi, ăn uống tại điểm đến",
    "Entertainment_Comedy": "tiểu phẩm, skit, prank, meme có vai diễn và cú chốt",
    "Entertainment_Dance": "nhảy, biểu diễn vũ đạo, nhảy trend",
    "Entertainment_Sing": "hát, cover, biểu diễn nhạc cụ, MV",
    "Entertainment_Game": "chỉ game điện tử: gameplay, livestream game",
    "Sports": "thể thao: thi đấu, tin thể thao, vận động viên, kiến thức hoặc dụng cụ của một môn thể thao",
    "Commerce": "video bán hàng chỉ lướt sơ sản phẩm (tên, giá, khuyến mãi, lịch livestream), không mô tả đặc tính",
    "Others": "không thuộc nhãn nào: ảnh/clip ghép nhạc, quote, nhép, photo dump",
}


def system_prompt(labels: list[str]) -> str:
    return ("Bạn là người gán nhãn nội dung video TikTok tiếng Việt. Chọn nhãn từ danh sách sau:\n"
            + "\n".join(f"- {lab}: {ZS_DEF.get(lab, lab)}" for lab in labels)
            + "\n\nQuy tắc:\n"
              "- Gán theo mục đích chính của creator (nội dung video), không theo hashtag hay giọng điệu.\n"
              "- Mặc định 1 nhãn; chỉ thêm nhãn thứ 2 khi video có một phần riêng, đủ dài thuộc nhãn đó. "
              "Tối đa 2 nhãn.\n"
              "- Others không đi cùng nhãn khác.\n"
              "- Sản phẩm được mô tả đặc tính -> nhãn lĩnh vực (Beauty_Review, Fashion_Review, Tech, Food_Review...); "
              "chỉ tên, giá, khuyến mãi -> Commerce.\n"
              'Chỉ trả về đúng một dòng JSON, ví dụ: {"labels": ["Food_Review"]}')


def user_text(df: pd.DataFrame, i: int) -> str:
    def cut(s, n):
        return (s[:n] + "…") if len(s) > n else s

    asr = " ".join(df["transcript_clean"].iat[i].split()[:150])
    return ("Caption + hashtag: %s\nChữ trên video (OCR): %s\nLời nói (ASR, có thể sai chính tả): %s\n\n"  # noqa: UP031
            "Nhãn của video là gì?"
            % (cut(df["caption_hashtag"].iat[i], 600) or "(không có)", cut(df["ocr_text"].iat[i], 300) or "(không có)",
               asr or "(không có lời nói)"))


def parse(txt: str, labels: list[str]) -> tuple[list[str], str]:
    """JSON {"labels": [...]} -> list nhãn hợp lệ. Hỏng JSON thì dò tên nhãn trong chữ; không có gì -> Others."""
    rx = re.compile("|".join(sorted(map(re.escape, labels), key=len, reverse=True)))
    labs, status = [], "ok"
    m = re.search(r"\{.*?\}", txt, re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get("labels", [])
            labs = [lab for lab in (v if isinstance(v, list) else [v]) if lab in labels]
        except (ValueError, AttributeError):
            pass
    if not labs:
        labs, status = rx.findall(txt), "regex"
    labs = list(dict.fromkeys(labs))[:3]
    if not labs:
        labs, status = ["Others"], "fail"
    if "Others" in labs and len(labs) > 1:
        labs.remove("Others")
    return labs, status


def order(ctx: Ctx) -> np.ndarray:
    """Thứ tự video cố định, mỗi đoạn 1/10 phân tầng theo nhãn -> ``zs_max_videos`` video đầu là mẫu phân tầng, mẫu
    nhỏ nằm trong mẫu lớn (tăng ``zs_max_videos`` ở lần sau thì chỉ chạy thêm phần mới)."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    EL, Y = ctx.data.EL, ctx.data.Y
    mskf = MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=ctx.cfg.seed)
    return np.concatenate([EL[b] for _, b in mskf.split(np.zeros((len(EL), 1)), Y[EL])])


def load(ctx: Ctx) -> pd.DataFrame:
    paths = ctx.finder.find(ZS_FILE)
    if not paths:
        return pd.DataFrame(columns=ZS_COLS)
    z = pd.concat([pd.read_csv(p, dtype={"video_id": str}, keep_default_na=False) for p in paths])
    return z[z["status"] != "error"].drop_duplicates("video_id", keep="last")


def make_qwen(cfg):
    """Trả hàm gen(images, text) -> chuỗi trả lời của model."""
    import torch
    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": torch.float16, "device_map": "auto"}
    if cfg.zs_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg.zs_model, **kw).eval()
    proc = AutoProcessor.from_pretrained(cfg.zs_model, min_pixels=64 * 28 * 28, max_pixels=cfg.zs_max_pixels)
    return model, proc


def generate(model, proc, system: str, images, text: str) -> str:
    import torch

    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[prompt], images=images or None, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def images_of(ctx: Ctx, i: int):
    from PIL import Image

    ps = [p for p in ctx.data.frame_paths[i] if p] or [p for p in [ctx.data.df["thumbnail_path"].iat[i]] if p]
    n = ctx.cfg.zs_n_frames
    if len(ps) > n:
        ps = [ps[int(round(x))] for x in np.linspace(0, len(ps) - 1, n)]
    return [Image.open(p).convert("RGB") for p in ps]


def infer(ctx: Ctx) -> None:
    cfg, ids, labels, df = ctx.cfg, ctx.data.ids, ctx.data.label_list, ctx.data.df
    out_path = ctx.path(ZS_FILE)
    have = load(ctx)
    if not os.path.exists(out_path) and len(have):  # mang kết quả các lần trước sang output lần này
        have[ZS_COLS].to_csv(out_path, index=False, encoding="utf-8")
        ctx.finder.refresh()
    rows = order(ctx)
    rows = rows[:cfg.zs_max_videos] if cfg.zs_max_videos else rows
    done = set(have["video_id"])
    todo = [i for i in rows if ids[i] not in done]
    logger.info("Zero-shot {} | mẫu {} video | đã có {} | cần chạy {}", cfg.zs_model, len(rows), len(rows) - len(todo),
                len(todo))
    if not todo:
        return
    if not ctx.data.has_frames:
        logger.warning("không có frame: bỏ chạy zero-shot")
        return
    try:
        model, proc = make_qwen(cfg)
    except Exception as e:  # noqa: BLE001 — lỗi tải model không làm dừng cả lần chạy
        logger.error("không tải được {} -> bỏ qua zero-shot lần này: {}: {}", cfg.zs_model, type(e).__name__, e)
        return
    from tqdm.auto import tqdm

    system = system_prompt(labels)
    new_file = not os.path.exists(out_path)
    n_err = 0
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(ZS_COLS)
        for i in tqdm(todo, desc="zero-shot"):
            t0 = time.time()
            try:
                txt = generate(model, proc, system, images_of(ctx, i), user_text(df, i))
                labs, st = parse(txt, labels)
            except Exception as e:  # noqa: BLE001 — OOM / ảnh hỏng: ghi error, lần sau thử lại
                txt, labs, st = f"{type(e).__name__}: {str(e)[:200]}", [], "error"
                n_err += 1
            w.writerow([ids[i], "|".join(labs), st, round(time.time() - t0, 2), txt.replace("\n", " ")[:300]])
            f.flush()
    if n_err:
        logger.warning("{} video lỗi (status=error), chạy lại để thử lại", n_err)
    ctx.finder.refresh()


def predictions(ctx: Ctx):
    """(R_zs, D_zs): dòng có nhãn đã có zero-shot và quyết định của zero-shot; None nếu chưa có file."""
    zs = load(ctx)
    if not len(zs):
        return None
    pos_of, has_label, labels = ctx.data.pos_of, ctx.data.has_label, ctx.data.label_list
    zs = zs[zs["video_id"].map(lambda v: v in pos_of and bool(has_label[pos_of[v]]))]
    R_zs = np.array([pos_of[v] for v in zs["video_id"]])
    D_zs = np.zeros((len(R_zs), len(labels)), dtype=int)
    for k, s in enumerate(zs["labels"]):
        for lab in filter(None, s.split("|")):
            D_zs[k, labels.index(lab)] = 1
    ctx.shared["zs"] = (R_zs, D_zs, pd.to_numeric(zs["sec"]).mean())
    return R_zs, D_zs


def model_short(cfg) -> str:
    return cfg.zs_model.split("/")[-1]


def compare(ctx: Ctx) -> None:
    from scipy.stats import wilcoxon

    cfg, Y, labels = ctx.cfg, ctx.data.Y, ctx.data.label_list
    got = predictions(ctx)
    if got is None:
        logger.info("chưa có {}: bỏ phần so sánh", ZS_FILE)
        return
    R_zs, D_zs = got
    Y_zs = Y[R_zs]
    final = specs.resolve_final(ctx)

    def oof_on(name, scheme, rows):
        R, P, D = oof(ctx, name, scheme)
        m = {r: k for k, r in enumerate(R)}
        return D[[m[r] for r in rows]], P[[m[r] for r in rows]]

    comp = {f"Zero-shot {model_short(cfg)}": (D_zs, None)}
    for name, short in dict.fromkeys([(final, "FINAL"), (cfg.base, "A")]):
        for scheme in cfg.schemes:
            comp[f"{short} {name} · CV theo {scheme}"] = oof_on(name, scheme, R_zs)
    zs_tab = pd.DataFrame({k: {"macro-F1": macro_p(Y_zs, D), "micro-F1": micro(Y_zs, D),
                               "mAP": mean_ap(Y_zs, P) if P is not None else np.nan,
                               "nhãn/video": D.sum(1).mean()} for k, (D, P) in comp.items()}).T
    logger.info("Zero-shot vs model đã train | {} video | TB {:.2f} s/video", len(R_zs), ctx.shared["zs"][2])
    ctx.show(zs_tab.round(3), "zeroshot_vs_model.csv")

    f_of = fold_of(ctx, "creator")
    D_fin, _ = oof_on(final, "creator", R_zs)
    pf = pd.DataFrame([{"fold": f, "n": int((f_of[R_zs] == f).sum()),
                        "zero-shot": macro_p(Y_zs[f_of[R_zs] == f], D_zs[f_of[R_zs] == f]),
                        "FINAL": macro_p(Y_zs[f_of[R_zs] == f], D_fin[f_of[R_zs] == f])}
                       for f in range(cfg.n_folds) if (f_of[R_zs] == f).sum() >= 20]).set_index("fold")
    pf["Δ FINAL − zero-shot"] = pf["FINAL"] - pf["zero-shot"]
    ctx.show(pf.round(3), "zeroshot_by_fold.csv")
    if len(pf) >= 2 and (pf["Δ FINAL − zero-shot"] != 0).any():
        logger.info("FINAL thắng {}/{} fold | Wilcoxon p = {:.3f}", (pf["Δ FINAL − zero-shot"] > 0).sum(), len(pf),
                    wilcoxon(pf["Δ FINAL − zero-shot"]).pvalue)
    per = pd.DataFrame({"n": Y_zs.sum(0).astype(int), "zero-shot đoán": D_zs.sum(0),
                        "F1 zero-shot": f1_score(Y_zs, D_zs, average=None, zero_division=0),
                        "F1 FINAL (creator)": f1_score(Y_zs, D_fin, average=None, zero_division=0)}, index=labels)
    per["Δ"] = per["F1 FINAL (creator)"] - per["F1 zero-shot"]
    ctx.show(per.sort_values("Δ").round(3), "zeroshot_per_label.csv")


def run(ctx: Ctx):
    if ctx.cfg.run_zeroshot and ctx.cfg.compute_features:
        infer(ctx)
    compare(ctx)
