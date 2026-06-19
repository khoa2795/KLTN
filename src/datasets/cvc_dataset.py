from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from src.utils import filter_split_rows, preprocess_image, preprocess_mask


class CVCClinicDBDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_size=(192, 256),
        split="train",
        seed=42,
        records_df: pd.DataFrame | None = None,
        split_rows: pd.DataFrame | None = None,
        split_csv=None,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.split = split
        self.seed = seed

        if records_df is not None:
            self.records = records_df.reset_index(drop=True).to_dict("records")
            return

        if split_rows is None and split_csv is None:
            raise ValueError("Either split_rows or split_csv must be provided.")

        if split_rows is None:
            split_rows = pd.read_csv(split_csv)
        self.records = filter_split_rows(split_rows, split).to_dict("records")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_tensor = preprocess_image(record["image_path"])
        mask_tensor = preprocess_mask(record["mask_path"])
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "filename": record["filename"],
            "image_path": record["image_path"],
            "mask_path": record["mask_path"],
        }
