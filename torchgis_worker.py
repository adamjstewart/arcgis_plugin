"""
This worker.py is under development for the TorchGIS ArcGIS Pro integration.
It currently accepts raster paths and training settings from the command line,
remaps mask classes covering at least 1% of the raster to consecutive indices,
and loads matching image and mask patches through TorchGeo.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import rasterio
from torch.utils.data import DataLoader
from torchgeo.datasets import RasterDataset, stack_samples
from torchgeo.samplers import RandomPatchSampler

"""Read paths and settings for this development stage.

Args:
    Arguments come from the command line.

Returns:
    argparse.Namespace: Parsed paths and training settings.
"""
def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--test-image")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive integers.")

    for path in (args.train_image, args.mask):
        if not Path(path).is_file():
            parser.error(f"Raster file does not exist: {path}")

    return args

"""
Convert mask classes to consecutive training indices.

Classes covering at least 1% of the raster receive indices starting at 1.
All other classes receive index 0.

Args:
    mask_path (str): Path to the original class mask.
    out_folder (str): Existing folder for processed_mask.tif.

Returns:
    tuple[str, dict]: Processed mask path and a mapping from training
    indices back to the original class values.
"""
def preprocess_mask(mask_path, out_folder):
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
        meta = src.meta.copy()

    unique, counts = np.unique(mask, return_counts=True)
    total_pixels = mask.size
    class_percentages = {cls: count / total_pixels for cls, count in zip(unique, counts)}

    filtered_classes = {cls for cls, percentage in class_percentages.items() if percentage >= 0.01}
    print(f"Classes with >= 1% of the data: {filtered_classes}")

    class_to_index = {}
    current_index = 1

    for cls in unique:
        if cls in filtered_classes:
            class_to_index[cls] = current_index
            current_index += 1
        else:
            class_to_index[cls] = 0  # Assign all other classes to 0

    index_to_class = {idx: cls for cls, idx in class_to_index.items() if idx != 0}
    index_to_class[0] = 0

    indexed_mask = np.vectorize(class_to_index.get)(mask)

    processed_mask_path = os.path.join(out_folder, "processed_mask.tif")
    meta.update({"dtype": "uint8", "count": 1})
    with rasterio.open(processed_mask_path, "w", **meta) as dst:
        dst.write(indexed_mask.astype(np.uint8), 1)

    print(f"Processed mask saved to {processed_mask_path}")
    return processed_mask_path, index_to_class

"""Load a small batch and display its dimensions and class indices.

Args:
    image_path (str): Path to the training raster.
    mask_path (str): Path to the processed class mask.
    batch_size (int): Number of 64 by 64 patches to load.

Returns:
    dict: A batch containing image and mask tensors.
"""
def inspect_training_batch(image_path, mask_path, batch_size):

    image_dataset = RasterDataset(paths=image_path)
    mask_dataset = RasterDataset(paths=mask_path)
    mask_dataset.is_image = False
    dataset = image_dataset & mask_dataset

    sampler = RandomPatchSampler(dataset, size=64, length=batch_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=stack_samples,
        num_workers=0,
    )

    batch = next(iter(loader))
    print("Image batch shape:", batch["image"].shape)
    print("Mask batch shape:", batch["mask"].shape)
    print("Mask classes:", batch["mask"].unique())
    return batch

"""Read inputs, write the processed mask, and inspect a training batch."""
def main():
    args = read_arguments()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print("Training image:", args.train_image)
    print("Training mask:", args.mask)
    print("Output folder:", output)
    print("Batch size:", args.batch_size)
    print("Epoch setting for later training:", args.epochs)

    processed_mask, mapping = preprocess_mask(args.mask, str(output))
    print("Class mapping:", mapping)
    inspect_training_batch(args.train_image, processed_mask, args.batch_size)
    print("Mask preprocessing and batch inspection completed.")


if __name__ == "__main__":
    main()
