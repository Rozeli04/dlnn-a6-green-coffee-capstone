"""Custom Dataset, deterministic splits and augmentation for the coffee-bean images."""
import hashlib
from pathlib import Path

import pandas as pd
import torch
import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

CLASSES = ["defect", "longberry", "peaberry", "premium"]          # USK-Coffee classes
SOUND = {"longberry", "peaberry", "premium"}                      # non-defective bean types
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def build_manifest(root: Path, check_duplicates: bool = True) -> pd.DataFrame:
    """One row per image: path, class, label and split.

    USK-Coffee ships fixed train/val/test folders; we keep them (so results are comparable with the
    literature) but record them in a manifest and verify that no identical image appears in two splits.
    """
    rows = []
    for split in ["train", "val", "test"]:
        for label, cls in enumerate(CLASSES):
            for p in sorted((root / split / cls).glob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    rows.append({"path": str(p), "cls": cls, "label": label, "split": split})
    df = pd.DataFrame(rows)
    if check_duplicates:
        df["md5"] = [md5(Path(p)) for p in df.path]
        dup = df.groupby("md5").split.nunique()
        df.attrs["cross_split_duplicates"] = int((dup > 1).sum())
    return df


def deterministic_split(df: pd.DataFrame, val_frac=0.2, test_frac=0.2, seed=42) -> pd.DataFrame:
    """Stratified split that depends only on the file content and the seed (reproducible on any machine)."""
    df = df.copy()
    key = df.path.map(lambda p: hashlib.sha1(f"{seed}-{Path(p).name}-{Path(p).parent.name}".encode()).hexdigest())
    df["_order"] = key
    parts = []
    for _, g in df.sort_values("_order").groupby("label"):
        n = len(g); n_test = round(n * test_frac); n_val = round(n * val_frac)
        g = g.assign(split=["test"] * n_test + ["val"] * n_val + ["train"] * (n - n_test - n_val))
        parts.append(g)
    return pd.concat(parts).drop(columns="_order").sort_index()


def external_manifest(root: Path) -> pd.DataFrame:
    """Loja (Ecuador) external test: binary bueno / defectuoso, lab camera and mobile phone."""
    rows = []
    for source, sub in [("Loja_lab", "dataset-lojano/img-recortadas"), ("Loja_phone", "img-generalizacon/recortadas")]:
        for folder, is_defect in [("bueno", 0), ("defectuoso", 1)]:
            for p in sorted((root / sub / folder).glob("*.jpg"), key=lambda q: int(q.stem) if q.stem.isdigit() else 0):
                rows.append({"path": str(p), "source": source, "is_defect": is_defect, "idx": int(p.stem) if p.stem.isdigit() else -1})
    return pd.DataFrame(rows)


class RandomBackgroundReplace:
    """Custom augmentation (PIL -> PIL). Finds the bean as the pixels that differ from the border colour (Otsu
    threshold, so the soft shadow stays background) and replaces the background with a realistic surface colour
    (white paper, grey, bluish, reddish-brown, wood) plus a smooth texture.
    Motivation: Grad-CAM showed that the model trained on USK's uniform light background relies on background
    texture/colour (Part C); this transform breaks that shortcut."""

    PALETTE = np.array([[235, 232, 225], [200, 200, 200], [170, 185, 200], [175, 120, 105],
                        [150, 105, 95], [190, 160, 120], [120, 115, 110]], dtype=np.float32)

    def __init__(self, p=0.5, texture=0.06, seed=None):
        self.p, self.texture = p, texture
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _otsu(x):
        hist, edges = np.histogram(x, bins=64)
        w = np.cumsum(hist); m = np.cumsum(hist * edges[:-1]); tot, mt = w[-1], m[-1]
        between = (mt * w / tot - m) ** 2 / (w * (tot - w) + 1e-9)
        return edges[np.argmax(between)]

    def __call__(self, img):
        if self.rng.random() > self.p:
            return img
        a = np.asarray(img.convert("RGB")).astype(np.float32)
        border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
        dist = np.sqrt(((a - np.median(border, 0)) ** 2).sum(-1))
        mask = dist > max(40.0, self._otsu(dist))
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
                          .filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)[..., None] / 255.0
        colour = self.PALETTE[self.rng.integers(len(self.PALETTE))] * self.rng.uniform(0.85, 1.1)
        h, w = a.shape[:2]
        noise = self.rng.normal(0, 1, (h // 16 + 2, w // 16 + 2)).astype(np.float32)
        noise = np.asarray(Image.fromarray(np.uint8(np.clip(noise * 40 + 128, 0, 255))).resize((w, h), Image.BICUBIC),
                           dtype=np.float32)[..., None] - 128
        bg = np.clip(colour * (1 + self.texture * noise / 40), 0, 255)
        out = mask * a + (1 - mask) * bg
        return Image.fromarray(np.uint8(out))


class RandomColourCast:
    """Custom augmentation (PIL -> PIL): multiplies each RGB channel by a random gain, simulating a warm (reddish)
    or cold (bluish) light source or a different camera white balance."""

    def __init__(self, p=0.5, max_gain=0.15, seed=None):
        self.p, self.max_gain = p, max_gain
        self.rng = np.random.default_rng(seed)

    def __call__(self, img):
        if self.rng.random() > self.p:
            return img
        gains = 1 + self.rng.uniform(-self.max_gain, self.max_gain, 3)
        a = np.asarray(img.convert("RGB")).astype(np.float32) * gains
        return Image.fromarray(np.uint8(np.clip(a, 0, 255)))


def get_transforms(kind: str, size: int = 224):
    """'eval': resize + normalise. 'light': baseline. 'strong': augmentation used by the tuned model.
    'robust': 'strong' + the two custom transforms above (background replacement and colour cast)."""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if kind == "eval" or kind == "light":
        return T.Compose([T.Resize((size, size))] + norm)
    if kind == "strong":
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            T.RandomRotation(180),                              # a bean can lie in any orientation
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        ] + norm + [T.RandomErasing(p=0.25, scale=(0.02, 0.08))])
    if kind == "robust":
        return T.Compose([
            RandomBackgroundReplace(p=0.5), RandomColourCast(p=0.5),
            T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            T.RandomRotation(180, fill=0),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
        ] + norm + [T.RandomErasing(p=0.25, scale=(0.02, 0.08))])
    raise ValueError(kind)


class CoffeeBeanDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, transform, label_col: str = "label"):
        self.paths = manifest.path.tolist(); self.labels = manifest[label_col].tolist(); self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), torch.tensor(self.labels[i], dtype=torch.long)


def make_loaders(manifest, train_tf, eval_tf, batch_size=64, num_workers=2, seed=0):
    pin = torch.cuda.is_available()
    g = torch.Generator().manual_seed(seed)
    mk = lambda split, tf, shuffle: DataLoader(
        CoffeeBeanDataset(manifest[manifest.split == split], tf), batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0, generator=g if shuffle else None)
    return mk("train", train_tf, True), mk("val", eval_tf, False), mk("test", eval_tf, False)
