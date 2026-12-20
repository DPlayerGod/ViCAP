"""Tên cấu hình là khoá của ablation_out.pkl: đổi một ký tự là mất kết quả cũ."""

from __future__ import annotations

from model import specs

KNOWN = [  # tên trong ablation_out.pkl của notebook (output Kaggle dùng cho luận văn)
    "T text-only (T2)", "V vision-only (V2)", "A concat thô (F6)", "B1 scale RMS + concat", "B2 z-score + concat",
    "C FusionHead (F7, MTikGuard)", "D0 TwoTower λ=0", "D TwoTower + align λ=0.1", "D TwoTower + align λ=0.3",
    "D TwoTower + align λ=1", "P1 chiếu tuyến tính, λ=0", "P1 chiếu tuyến tính, λ=0.1", "P3 chiếu 2 lớp ẩn, λ=0.1",
    "D align λ=0.1, bỏ âm cùng creator", "L late fusion (w tune val)", "G gated fusion", "G+AL gated + align λ=0.1",
    "GMU cổng theo chiều (Arevalo 2017)", "G+aux gated + head đơn modality β=0.5",
    "X attention fusion 2 token (MTikGuard)", "X4 attention fusion 4 token cap|ASR|OCR|hình",
    "M1 z-score concat + moddrop", "M2 gated + moddrop", "S đủ 4 nguồn", "S bỏ OCR", "S chỉ hình",
    "S chỉ TimeSformer", "S 4 nguồn + TimeSformer", "I BCE không pos_weight", "I focal + sampler",
    "AP0-V P1 + TB frame trong model (đối chứng)", "AP4-TV P1 + 4 đầu attention", "R P1 bỏ hashtag + moddrop",
    "H1-512 F6 1 lớp ẩn, 512", "S chỉ caption (bỏ hashtag)",
]


class _Store:
    def all_rows(self):
        import pandas as pd

        return pd.DataFrame()

    def names(self):
        return set()


class _Cfg:
    base, lambdas, moddrop_p, final = "A concat thô (F6)", [0.1, 0.3, 1.0], 0.3, "P1 chiếu tuyến tính, λ=0.1"


class _Ctx:
    cfg, store, shared = _Cfg(), _Store(), {"best_lambda": 0.1}


def test_known_names_exist():
    reg = specs.registry(_Ctx())
    missing = [n for n in KNOWN if n not in reg]
    assert not missing


def test_loss_and_encoder_names():
    p1 = specs.p1_spec(0.1)
    assert "L P1 ZLPR" in specs.r_loss(p1, p1)
    assert [n for _, n, _, _ in specs.R_ENC_DEF][:2] == ["E P1 hình=TimeSformer", "E P1 hình=CLIP-B/16"]


def test_every_spec_uses_known_features():
    feats = {
        "T_cap", "T_asr", "TXT", "T_ocr", "T_all", "T_cap_tok", "VIS", "V_frames_seq", "V_thumb", "V_tsf",
        "T_caponly", "T_hash", "TXT_NH", "V_clip", "T_visobert", "T_me5", "T_bgem3", "T_asrclean"}
    for name, spec in specs.registry(_Ctx()).items():
        for part in spec.get("late", (spec,)):
            for m in part["mods"]:
                assert m in feats, (name, m)
            assert len(part["mods"]) == len(part["roles"]), name
