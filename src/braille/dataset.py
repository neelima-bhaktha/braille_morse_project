# This dataset loads single-character Braille images.
# Each subfolder name is treated as the label.
# Images are converted to grayscale and resized.
# Labels are mapped to integers using a fixed dictionary.


import os
from PIL import Image

import torch
from torch.utils.data import Dataset


class BrailleImageDataset(Dataset):
    """
    Dataset for image-based Braille character recognition.

    Assumptions:
    - Data directory structure:
        data/braille_clean/
            a/
            b/
            c/
            ...
    - Each subfolder name is the label (single character).
    - Each image represents ONE Braille character.
    """

    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir (str): Path to braille_clean directory
            transform (callable, optional): Optional image transformations
        """
        self.data_dir = data_dir
        self.transform = transform

        # Store image paths and labels
        self.image_paths = []
        self.labels = []

        # Create label mapping: {'a': 0, 'b': 1, ..., 'z': 25}
        self.label_to_index = {}
        self.index_to_label = {}

        self._prepare_dataset()

    def _prepare_dataset(self):
        """
        Reads the directory structure and prepares
        image paths and corresponding labels.
        """
        # Sort folders to ensure deterministic label mapping
        label_folders = sorted(
            [
                d for d in os.listdir(self.data_dir)
                if os.path.isdir(os.path.join(self.data_dir, d))
            ]
        )

        for idx, label in enumerate(label_folders):
            self.label_to_index[label] = idx
            self.index_to_label[idx] = label

            label_folder_path = os.path.join(self.data_dir, label)

            for file_name in os.listdir(label_folder_path):
                if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                    image_path = os.path.join(label_folder_path, file_name)
                    self.image_paths.append(image_path)
                    self.labels.append(idx)

    def __len__(self):
        """Returns total number of samples."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        Returns:
            image (Tensor or PIL Image)
            label (int)
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(image_path).convert("L")  # grayscale

        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)

        return image, label
