import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

SIZE = 256
RESAMPLE = getattr(Image, "Resampling", Image)


def rgb_crop(image, mask):
    if random.random() < 0.5:
        image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
    longest = random.randint(128, 512)
    factor = longest / max(image.size)
    size = tuple(int(n * factor + 0.5) for n in image.size)
    image = image.resize(size, RESAMPLE.BILINEAR)
    mask = mask.resize(size, RESAMPLE.NEAREST)
    w, h = size
    border = (0, 0, max(0, SIZE - w), max(0, SIZE - h))
    image, mask = ImageOps.expand(image, border), ImageOps.expand(mask, border)
    x = random.randint(0, image.width - SIZE)
    y = random.randint(0, image.height - SIZE)
    box = (x, y, x + SIZE, y + SIZE)
    image, mask = image.crop(box), mask.crop(box)
    if random.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(random.random()))
    return image, mask


class QTRDataset(Dataset):
    def __init__(self, data_root, dataset, split_file, role):
        self.root = Path(data_root) / dataset
        self.rows = [r for r in json.loads(split_file.read_text()) if r["role"] == role]
        self.gray = dataset == "NUDT-SIRST"
        self.training = role == "fit"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / "images" / row["image"]) as im:
            image = im.convert("I" if self.gray else "RGB")
        with Image.open(self.root / "masks" / row["mask"]) as im:
            mask = im.convert("L")
        if self.training:
            mask = mask.resize(image.size, RESAMPLE.NEAREST)
            if not self.gray:
                image, mask = rgb_crop(image, mask)
        else:
            if not self.gray:
                image = TF.resize(image, [SIZE, SIZE])
            mask = mask.resize((SIZE, SIZE), RESAMPLE.NEAREST)
        if self.gray:
            if image.size != (SIZE, SIZE):
                raise ValueError("NUDT-SIRST expects native 256x256 images")
            x = (np.asarray(image, dtype=np.float32) - 107.80905151367188) / 33.02274703979492
            y = np.asarray(mask, dtype=np.float32) / 255.0
            if self.training:
                while True:
                    random.randint(0, 0)
                    random.randint(0, 0)
                    if random.random() > 0.5 or y.any():
                        break
                for axis in (0, 1):
                    if random.random() < 0.5:
                        x, y = np.flip(x, axis), np.flip(y, axis)
                if random.random() < 0.5:
                    x, y = x.T, y.T
            tensor = torch.from_numpy(x.copy())[None].repeat(3, 1, 1)
        else:
            tensor = TF.normalize(TF.to_tensor(image), [.485, .456, .406], [.229, .224, .225])
            y = np.asarray(mask, dtype=np.float32) / 255.0
        if not self.training:
            y = y > 0
        return tensor, torch.from_numpy(y.copy())[None], row["id"]
