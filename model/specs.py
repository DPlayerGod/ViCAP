"""Tên và spec của mọi cấu hình trong luận văn (cell 28–41, 55, 62, 63, 64 của notebook).

Tên cấu hình là khoá của ``ablation_out.pkl``: **giữ nguyên từng ký tự**. Đổi định nghĩa một cấu hình thì phải đặt tên
mới, nếu không bảng sẽ dùng nhầm kết quả cũ. Spec chỉ ghi **tên** đặc trưng (xem ``model.features.build``), nên dựng
được mọi spec mà không nạp embedding nào.

Phụ thuộc giữa các mục:

- λ tốt nhất (``best_lambda``) chọn theo val macro-F1 CV video trong các cấu hình ``D TwoTower + align λ=…`` (RQ1).
  PROJ, RQ2, ATTN, Đợt 2 dùng λ này.
- ``resolve_final``: mô hình cuối (P1) cố định theo tên trong config; tên chưa có kết quả thì dùng P1 với λ tốt nhất.
- ``p1_cv_spec``: spec đúng của mô hình cuối, lấy từ hợp các registry như cell 61.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from loguru import logger

from model.nets import AttnFusion, FusionHead, MLPDepth, MLPHead, PooledNet, TwoTower

if TYPE_CHECKING:
    from model.context import Ctx

THREE_D = {"T_cap_tok", "V_frames_seq"}  # đặc trưng 3D (token / frame) cho attention pooling


def TT(**kw):  # noqa: N802 — giữ tên của notebook
    return partial(TwoTower, **kw)


TV = {"mods": ["TXT", "VIS"], "roles": ["t", "v"]}
SPEC_T = {"mods": ["TXT"], "roles": ["t"], "build": MLPHead, "norm": "none"}
SPEC_V = {"mods": ["VIS"], "roles": ["v"], "build": MLPHead, "norm": "none"}


def d_name(lam: float) -> str:
    return "D TwoTower + align λ=%g" % lam  # noqa: UP031 — %g: tên phải khớp notebook (0.1, 1, …)


def p_name(k: int, lam: float) -> str:
    return "P%d chiếu %s, λ=%g" % (k, {1: "tuyến tính", 2: "1 lớp ẩn", 3: "2 lớp ẩn"}[k], lam)  # noqa: UP031


def p1_name(lam: float) -> str:
    return p_name(1, lam)


# ── RQ1 (cell 28, 31, 32) ──
def rq1(base: str, lambdas: list[float]) -> dict[str, dict]:
    R = {
        "T text-only (T2)": SPEC_T,
        "V vision-only (V2)": SPEC_V,
        base: dict(TV, build=MLPHead, norm="none"),
        "B1 scale RMS + concat": dict(TV, build=MLPHead, norm="scale"),
        "B2 z-score + concat": dict(TV, build=MLPHead, norm="zscore"),
        "C FusionHead (F7, MTikGuard)": dict(mods=["T_cap", "T_asr", "VIS"], roles=["t", "t", "v"],
                                             build=FusionHead, norm="none"),
        "D0 TwoTower λ=0": dict(TV, build=TT(fuse="concat"), norm="zscore", align=0.0),
    }
    R.update({d_name(lam): dict(TV, build=TT(fuse="concat"), norm="zscore", align=lam) for lam in lambdas})
    return R


PROJ_DEPTHS = [1, 3]  # 2 = cấu hình D0 / D đã chạy


def proj(lam: float) -> dict[str, dict]:
    P = {}
    for k in PROJ_DEPTHS:
        for a in (0.0, lam):
            P[p_name(k, a)] = dict(TV, build=TT(fuse="concat", proj_layers=k), norm="zscore", align=a)
    # InfoNCE bỏ cặp âm cùng creator (video cùng kênh thường cùng chủ đề -> là 'âm giả')
    P["D align λ=%g, bỏ âm cùng creator" % lam] = dict(TV, build=TT(fuse="concat"), norm="zscore",  # noqa: UP031
                                                      align=lam, align_mask="creator")
    return P


NORMS = ["none", "scale", "zscore"]


def norm_arch(base: str, lam: float) -> dict[str, tuple]:
    """Kiến trúc -> (hàm tạo spec theo norm, {norm: tên cấu hình đã có}) cho thiết kế giai thừa (cell 32)."""
    fh = rq1(base, [])["C FusionHead (F7, MTikGuard)"]
    return {
        "MLP concat (A/B)": (lambda nm: dict(TV, build=MLPHead, norm=nm),
                             {"none": base, "scale": "B1 scale RMS + concat", "zscore": "B2 z-score + concat"}),
        "FusionHead (C, F7)": (lambda nm: dict(fh, norm=nm), {"none": "C FusionHead (F7, MTikGuard)"}),
        "TwoTower λ=0": (lambda nm: dict(TV, build=TT(fuse="concat"), norm=nm, align=0.0),
                         {"zscore": "D0 TwoTower λ=0"}),
        "TwoTower align λ=%g" % lam: (lambda nm: dict(TV, build=TT(fuse="concat"), norm=nm, align=lam),  # noqa: UP031
                                      {"zscore": d_name(lam)}),
        "Gated": (lambda nm: dict(TV, build=TT(fuse="gate"), norm=nm, align=0.0), {"zscore": "G gated fusion"}),
    }


def norm_names(base: str, lam: float) -> dict[tuple[str, str], tuple[str, dict]]:
    """(kiến trúc, norm) -> (tên cấu hình, spec)."""
    out = {}
    for arch, (mk, known) in norm_arch(base, lam).items():
        for nm in NORMS:
            out[(arch, nm)] = (known.get(nm, f"N {arch} | norm={nm}"), mk(nm))
    return out


# ── RQ2 (cell 34) ──
def rq2(lam: float) -> dict[str, dict]:
    return {
        "L late fusion (w tune val)": {"late": (SPEC_T, SPEC_V)},
        "G gated fusion": dict(TV, build=TT(fuse="gate"), norm="zscore", align=0.0),
        "G+AL gated + align λ=%g" % lam: dict(TV, build=TT(fuse="gate"), norm="zscore", align=lam),  # noqa: UP031
        "GMU cổng theo chiều (Arevalo 2017)": dict(TV, build=TT(fuse="gmu"), norm="zscore", align=0.0),
        "G+aux gated + head đơn modality β=0.5": dict(TV, build=TT(fuse="gate", aux=True), norm="zscore", aux=0.5),
        "X attention fusion 2 token (MTikGuard)": dict(TV, build=AttnFusion, norm="zscore"),
        "X4 attention fusion 4 token cap|ASR|OCR|hình": dict(mods=["T_cap", "T_asr", "T_ocr", "VIS"],
                                                            roles=["t", "t", "t", "v"], build=AttnFusion,
                                                            norm="zscore"),
    }


# ── RQ3 (cell 37) ──
def rq3(moddrop_p: float) -> dict[str, dict]:
    return {
        "M1 z-score concat + moddrop": dict(TV, build=MLPHead, norm="zscore", moddrop=moddrop_p),
        "M2 gated + moddrop": dict(TV, build=TT(fuse="gate"), norm="zscore", moddrop=moddrop_p),
    }


# ── Ablation nguồn + mất cân bằng (cell 39) ──
SRC_MODS = {"caption": "T_cap", "ASR": "T_asr", "OCR": "T_ocr", "hình": "VIS"}
SRC_ROLE = {"caption": "t", "ASR": "t", "OCR": "t", "hình": "v", "TimeSformer": "v"}
MOD_NORM = "zscore"
TSF_NAMES = ["S chỉ TimeSformer", "S 4 nguồn, hình = TimeSformer", "S 4 nguồn + TimeSformer"]


def modab(with_tsf: bool) -> dict[str, dict]:
    mods = dict(SRC_MODS)
    if with_tsf:
        mods["TimeSformer"] = "V_tsf"

    def src_spec(keys):
        return dict(mods=[mods[k] for k in keys], roles=[SRC_ROLE[k] for k in keys], build=MLPHead, norm=MOD_NORM)

    four = list(SRC_MODS)
    M = {"S đủ 4 nguồn": src_spec(four)}
    M.update({"S bỏ %s" % k: src_spec([x for x in four if x != k]) for k in four})  # noqa: UP031
    M.update({"S chỉ %s" % k: src_spec([k]) for k in four})  # noqa: UP031
    if with_tsf:  # encoder hình của MTikGuard là TimeSformer -> so trực tiếp với SigLIP2 8 frame
        M["S chỉ TimeSformer"] = src_spec(["TimeSformer"])
        M["S 4 nguồn, hình = TimeSformer"] = src_spec(["caption", "ASR", "OCR", "TimeSformer"])
        M["S 4 nguồn + TimeSformer"] = src_spec(["caption", "ASR", "OCR", "hình", "TimeSformer"])
    return M


def imb(base_spec: dict) -> dict[str, dict]:
    return {
        "I BCE không pos_weight": dict(base_spec, loss="bce"),
        "I focal γ=2": dict(base_spec, loss="focal", gamma=2.0),
        "I pos_weight + sampler": dict(base_spec, sampler=True),
        "I focal + sampler": dict(base_spec, loss="focal", gamma=2.0, sampler=True),
    }


# ── Attention pooling (cell 41) ──
def pooled_spec(base: dict, mods: list[str], roles: list[str], pool: str = "attn", heads: int = 1) -> dict:
    """Giữ mọi thiết lập của base (chuẩn hoá 2D, align, loss), chỉ đổi đầu vào + thêm lớp gộp."""
    is3d = [m in THREE_D for m in mods]
    return dict(base, mods=mods, roles=roles,
                build=partial(PooledNet, roles=roles, is3d=is3d, inner=base["build"], pool=pool, heads=heads))


AP_CONTROLS = {"AP1-V P1 + attention 8 frame": "AP0-V P1 + TB frame trong model (đối chứng)",
               "AP1-T P1 + attention token caption": "AP0-T P1 + TB token trong model (đối chứng)"}


def attn(lam: float) -> dict[str, dict]:
    P1B = proj(lam)[p1_name(lam)]
    TV_SEQ = (["TXT", "V_frames_seq"], ["t", "v"])  # caption TB token ⊕ ASR, hình từng frame
    TT_SEQ = (["T_cap_tok", "T_asr", "VIS"], ["t", "t", "v"])  # caption từng token, ASR, hình TB frame
    TTV_SEQ = (["T_cap_tok", "T_asr", "V_frames_seq"], ["t", "t", "v"])
    return {
        "AP0-V P1 + TB frame trong model (đối chứng)": pooled_spec(P1B, *TV_SEQ, pool="mean"),
        "AP1-V P1 + attention 8 frame": pooled_spec(P1B, *TV_SEQ),
        "AP0-T P1 + TB token trong model (đối chứng)": pooled_spec(P1B, *TT_SEQ, pool="mean"),
        "AP1-T P1 + attention token caption": pooled_spec(P1B, *TT_SEQ),
        "AP1-TV P1 + attention token + frame": pooled_spec(P1B, *TTV_SEQ),
        "AP4-TV P1 + 4 đầu attention": pooled_spec(P1B, *TTV_SEQ, heads=4),
    }


# ── Đợt 2 (cell 55) ──
REPRO_NAME = "A concat thô (F6) [kiểm tra tái lập]"


def p1_spec(lam: float) -> dict:
    return dict(TV, build=TT(fuse="concat", proj_layers=1), norm="zscore", align=lam)


def r2(base_spec: dict, lam: float, moddrop_p: float) -> dict[str, dict]:
    P1 = p1_spec(lam)
    nh = ["TXT_NH", "VIS"]
    return {
        # hashtag phụ thuộc kênh bao nhiêu?
        "S chỉ hashtag": dict(mods=["T_hash"], roles=["t"], build=MLPHead, norm="zscore"),
        "S chỉ caption (bỏ hashtag)": dict(mods=["T_caponly"], roles=["t"], build=MLPHead, norm="zscore"),
        # bỏ hashtag khỏi model chính
        "R A bỏ hashtag": dict(base_spec, mods=nh),
        "R P1 bỏ hashtag": dict(P1, mods=nh),
        # P1 + modality dropout
        "R P1 + moddrop": dict(P1, moddrop=moddrop_p),
        "R P1 bỏ hashtag + moddrop": dict(P1, mods=nh, moddrop=moddrop_p),
        # độ sâu bộ phân loại F6
        "H0 F6 tuyến tính (0 lớp ẩn)": dict(base_spec, build=partial(MLPDepth, n_hidden=0)),
        "H2 F6 2 lớp ẩn": dict(base_spec, build=partial(MLPDepth, n_hidden=2)),
        "H1-512 F6 1 lớp ẩn, 512": dict(base_spec, build=partial(MLPDepth, n_hidden=1, hidden=512)),
    }


# ── Đợt 17.2 / 17.3 (cell 62, 64) ──
def r_loss(p1: dict, base_spec: dict) -> dict[str, dict]:
    return {
        "L P1 BCE không pos_weight": dict(p1, loss="bce"),
        "L P1 focal γ=2": dict(p1, loss="focal", gamma=2.0),
        "L P1 ASL": dict(p1, loss="asl"),
        "L P1 class-balanced": dict(p1, loss="cb"),
        "L P1 ZLPR": dict(p1, loss="zlpr"),
        # cùng bộ loss mới trên concat (A) để bảng loss cân đối; focal / BCE thô của concat đã có ở mục 8 (IMB)
        "L concat ASL": dict(base_spec, loss="asl"),
        "L concat class-balanced": dict(base_spec, loss="cb"),
        "L concat ZLPR": dict(base_spec, loss="zlpr"),
    }


# encoder -> (tên cấu hình, đặc trưng, vị trí thay trong [text, hình])
R_ENC_DEF = [
    ("tsf", "E P1 hình=TimeSformer", "V_tsf", 1),
    ("clip", "E P1 hình=CLIP-B/16", "V_clip", 1),
    ("visobert", "E P1 text=ViSoBERT", "T_visobert", 0),
    ("me5", "E P1 text=mE5-base", "T_me5", 0),
    ("bgem3", "E P1 text=BGE-M3 (ASR nguyên văn)", "T_bgem3", 0),
    ("asr_clean", "E P1 ASR đã lọc", "T_asrclean", 0),
]


def r_enc_spec(p1: dict, feat: str, slot: int) -> dict:
    mods = list(p1["mods"])
    mods[slot] = feat
    return dict(p1, mods=mods)


# ── Registry và các lựa chọn phụ thuộc kết quả ──
def lambda_from_store(ctx: Ctx) -> float | None:
    r = ctx.store.all_rows()
    if r.empty:
        return None
    v = r[r["scheme"] == "video"].groupby("exp")["val_macro"].mean()
    cands = [lam for lam in ctx.cfg.lambdas if d_name(lam) in v.index]
    if len(cands) < len(ctx.cfg.lambdas):
        return None
    return max(cands, key=lambda lam: v[d_name(lam)])


def best_lambda(ctx: Ctx) -> float:
    """λ tốt nhất theo val (CV video) trong ``D TwoTower + align λ=…`` (cell 29)."""
    if "best_lambda" not in ctx.shared:
        lam = lambda_from_store(ctx)
        if lam is None:
            raise RuntimeError("chưa có đủ kết quả RQ1 (D TwoTower + align λ=…, CV video): chạy `run rq1` trước")
        ctx.shared["best_lambda"] = lam
        logger.info("λ tốt nhất theo VAL (CV video): {:g}", lam)
    return ctx.shared["best_lambda"]


def resolve_final(ctx: Ctx) -> str:
    """FINAL cố định theo tên (ghi trong báo cáo). Tên chưa chạy (vd. λ tốt nhất đổi khi dữ liệu đổi) thì dùng P1 với
    λ tốt nhất; ``final=None`` thì chọn theo val macro-F1 CV creator (cell 25)."""
    if "final" in ctx.shared:
        return ctx.shared["final"]
    names = ctx.store.names()
    fin = ctx.cfg.final
    if fin is None:
        r = ctx.store.all_rows()
        v = r[r["scheme"] == "creator"].groupby("exp")["val_macro"].mean()
        fin = v[[n for n in v.index if n not in ("T text-only (T2)", "V vision-only (V2)")]].idxmax()
    elif fin not in names:
        lam = lambda_from_store(ctx)
        if lam is not None:
            alt = p1_name(lam)
            logger.warning("FINAL = '{}' chưa có kết quả -> dùng '{}'", fin, alt)
            fin = alt
    ctx.shared["final"] = fin
    return fin


def registry(ctx: Ctx) -> dict[str, dict]:
    """Hợp RQ1, RQ2, RQ3, PROJ, MODAB, IMB, R2, ATTN theo đúng thứ tự cell 61 (spec sau ghi đè spec trước)."""
    cfg = ctx.cfg
    R1 = rq1(cfg.base, cfg.lambdas)
    out: dict[str, dict] = dict(R1)
    lam = lambda_from_store(ctx)
    if lam is None:
        lam = ctx.shared.get("best_lambda")
    if lam is not None:
        out.update(rq2(lam))
    out.update(rq3(cfg.moddrop_p))
    if lam is not None:
        out.update(proj(lam))
    out.update(modab(with_tsf=True))
    out.update(imb(R1[cfg.base]))
    if lam is not None:
        out.update(r2(R1[cfg.base], lam, cfg.moddrop_p))
        out.update(attn(lam))
    return out


def p1_cv_spec(ctx: Ctx) -> dict:
    """Spec đúng của FINAL (λ cố định trong báo cáo), không có thì P1 với λ tốt nhất (cell 61)."""
    return registry(ctx).get(resolve_final(ctx), p1_spec(best_lambda(ctx)))
