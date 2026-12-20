"""Embedding hình (cell 19, 20 của notebook).

SigLIP2 dùng chung ``vicap.features.image.SigLip`` với pipeline hệ thống: ``encode`` trả ``(n, K, D)`` (ảnh thiếu =
vector 0); ``siglip_mean`` lấy trung bình các ảnh **có thật**, đúng như ``siglip_encode(per_frame=False)`` của
notebook. TimeSformer K400 (frozen) chỉ dùng cho ablation nguồn / encoder.
"""

from __future__ import annotations

import numpy as np
from loguru import logger


def siglip_frames(path_lists: list[list[str | None]], model_name: str, device: str) -> np.ndarray:
    from vicap.features.image import SigLip

    if not any(p for ps in path_lists for p in ps):
        raise FileNotFoundError("Không có ảnh nào -> kiểm tra dataset_dir / frames_dir")
    X = SigLip(model_name, device).encode(path_lists)
    logger.info("{}: video không có ảnh = {}", model_name, int((np.abs(X).sum((1, 2)) == 0).sum()))
    return X


def mean_present(X: np.ndarray) -> np.ndarray:
    """``(n, K, D)`` → ``(n, D)``: trung bình các ảnh có thật; không có ảnh nào → vector 0."""
    present = np.abs(X).sum(-1) > 0
    cnt = present.sum(1, keepdims=True)
    return ((X * present[..., None]).sum(1) / np.clip(cnt, 1, None)).astype(np.float32)


def siglip_mean(path_lists: list[list[str | None]], model_name: str, device: str) -> np.ndarray:
    return mean_present(siglip_frames(path_lists, model_name, device))


def timesformer_encode(path_lists: list[list[str | None]], model_name: str, device: str, batch_size: int = 4,
                       size: int = 224) -> np.ndarray:
    """8 frame/video -> CLS của TimeSformer K400 (frozen). Resize cạnh ngắn + center crop (không bóp méo)."""
    import torch
    from PIL import Image
    from tqdm.auto import tqdm
    from transformers import AutoImageProcessor, TimesformerModel

    try:
        pp = AutoImageProcessor.from_pretrained(model_name)
        mean, std = list(pp.image_mean), list(pp.image_std)
    except Exception:  # noqa: BLE001 — như notebook: không đọc được processor thì dùng thống kê K400
        mean, std = [0.45] * 3, [0.225] * 3
    model = TimesformerModel.from_pretrained(model_name).to(device).half().eval()
    T = model.config.num_frames
    mean_t, std_t = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)

    def load_clip(paths):
        paths = [p for p in paths if p]
        if not paths:
            return None
        paths = [paths[int(round(x))] for x in np.linspace(0, len(paths) - 1, T)]  # lặp frame nếu thiếu
        frames = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            s = size / min(w, h)
            im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
            w, h = im.size
            left, top = (w - size) // 2, (h - size) // 2
            x = torch.from_numpy(np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.float32) / 255.0)
            frames.append((x.permute(2, 0, 1) - mean_t) / std_t)
        return torch.stack(frames)

    X = np.zeros((len(path_lists), model.config.hidden_size), dtype=np.float32)
    n_missing = 0
    with torch.no_grad():
        for j in tqdm(range(0, len(path_lists), batch_size), desc="TimeSformer"):
            clips, owners = [], []
            for i in range(j, min(j + batch_size, len(path_lists))):
                c = load_clip(path_lists[i])
                if c is None:
                    n_missing += 1
                else:
                    clips.append(c)
                    owners.append(i)
            if clips:
                px = torch.stack(clips).to(device).half()
                X[owners] = model(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy()
    logger.info("TimeSformer: video không có frame = {}", n_missing)
    return X
