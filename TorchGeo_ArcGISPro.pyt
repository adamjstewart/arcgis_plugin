"""Run the original land-cover workflow with the installed TorchGIS interpreter."""

import subprocess
import sys
from pathlib import Path

# ArcGIS imports this file to build the panel. Only the child process loads Torch.
if __name__ == "__main__" and sys.argv[1:2] == ["--torchgis-worker"]:
    import argparse
    import os

    import numpy as np
    import rasterio
    import torch
    import torch.nn.functional as F
    from kornia.augmentation import (
        AugmentationSequential,
        RandomHorizontalFlip,
        RandomRotation,
        RandomVerticalFlip,
    )
    from lightning.pytorch import Trainer
    from lightning.pytorch.loggers import TensorBoardLogger
    from torch.utils.data import DataLoader
    from torchgeo.datasets import RasterDataset, stack_samples
    from torchgeo.models import ResNet50_Weights
    from torchgeo.samplers import GriddedPatchSampler, RandomPatchSampler
    from torchgeo.tasks import SemanticSegmentation


    def preprocess_mask(mask_path, out_folder):
        """
        Preprocesses the mask to map unique class values to sequential indices.
        Only keeps classes that represent at least 1% of the dataset.

        Args:
            mask_path (str): Path to the mask image.

        Returns:
            processed_mask_path (str): Path to the processed mask image with indices.
            class_to_index (dict): Mapping from original class values to indices.
            index_to_class (dict): Mapping from indices back to original class values.
        """
        with rasterio.open(mask_path) as src:
            mask = src.read(1)  # Read the first band
            meta = src.meta.copy()

        # Calculate the percentage of each class
        unique, counts = np.unique(mask, return_counts=True)
        total_pixels = mask.size
        class_percentages = {cls: count / total_pixels for cls, count in zip(unique, counts)}

        # Filter classes with at least 1% of the dataset
        filtered_classes = {cls for cls, percentage in class_percentages.items() if percentage >= 0.01}
        print(f"Classes with >= 1% of the data: {filtered_classes}")

        # Create mappings for filtered classes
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

        # Replace class values with indices
        indexed_mask = np.vectorize(class_to_index.get)(mask)

        # Save the processed mask
        processed_mask_path = os.path.join(out_folder, "processed_mask.tif")
        meta.update({"dtype": "uint8", "count": 1})
        with rasterio.open(processed_mask_path, "w", **meta) as dst:
            dst.write(indexed_mask.astype(np.uint8), 1)

        print(f"Processed mask saved to {processed_mask_path}")
        return processed_mask_path, index_to_class


    def postprocess_prediction(prediction_path, output_path, index_to_class):
        """
        Postprocesses the prediction by mapping indices back to original class values.

        Args:
            prediction_path (str): Path to the predicted image with indices.
            output_path (str): Path to save the processed output image.
            index_to_class (dict): Mapping from indices to original class values.

        Returns:
            None
        """
        with rasterio.open(prediction_path) as src:
            prediction = src.read(1)  # Read the first band
            meta = src.meta.copy()

        # Replace indices with original class values
        remapped_prediction = np.vectorize(index_to_class.get)(prediction)

        # Save the remapped prediction
        meta.update({"dtype": "uint8", "count": 1})
        with rasterio.open(output_path, "w", **meta) as dst:
            dst.write(remapped_prediction.astype(np.uint8), 1)

        print(f"Postprocessed prediction saved to {output_path}")


    # ------------------------- Training -------------------------
    def train_model(image_path, mask_path, out_folder, batch_size, epochs, num_workers, patch_size, quick_test):
        """Train a segmentation model on raster patches and save its weights.

        Args:
            image_path (str): Path to input image.
            mask_path (str): Path to the mask.
            out_folder (str): Output folder.
            batch_size (int): Batch size.
            epochs (int): Number of training epochs.
            num_workers (int): Number of subprocesses for loading samples.
            patch_size (int): Width and height of each patch in pixels.

        Returns:
            tuple[int, int]: The input band count and the number of model classes.
        """

        augmentation = AugmentationSequential(
            RandomHorizontalFlip(p=0.5),
            RandomVerticalFlip(p=0.5),
            RandomRotation(degrees=90),
            data_keys=["input", "mask"],
        )

        def collate_samples(samples):
            """Stack patches and apply matching spatial transforms to images and masks."""
            batch = stack_samples(samples)
            # Kornia expects a channel dimension on the mask. Cross-entropy uses
            # integer class indices with that dimension removed.
            image, mask = augmentation(batch["image"], batch["mask"].unsqueeze(1))
            batch["image"] = image
            batch["mask"] = mask.squeeze(1).long()
            return batch

        # Initialize datasets
        image_dataset = RasterDataset(paths=image_path)
        mask_dataset = RasterDataset(paths=mask_path)
        mask_dataset.is_image = False

        # combine datasets
        dataset = image_dataset & mask_dataset


        # Draw random patches from the overlapping image and mask for training.
        sampler = RandomPatchSampler(dataset, size=patch_size, length=min(batch_size, 2) if quick_test else 10000)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_samples,
            pin_memory=torch.backends.mps.is_available(),
            persistent_workers=num_workers > 0
        )
        # Class indices start at zero, so index N requires N + 1 output classes.
        # A mask containing only class zero has no foreground labels to train on.
        with rasterio.open(mask_path) as src:
            mask_data = src.read(1)
            num_classes = int(mask_data.max()) + 1
            if num_classes < 2:
                raise ValueError("The training mask contains no classes covering at least 1% of the raster.")
            print(f"Number of classes: {num_classes}")

        with rasterio.open(image_path) as src:
            num_bands = src.count
            print(f"Number of bands: {num_bands}")

        # Landsat weights have seven input channels. Other band counts train from scratch.
        weights = None
        if not quick_test and num_bands == 7:
            weights = ResNet50_Weights.LANDSAT_OLI_SR_SIMCLR
        print("Initial weights:", weights or "random initialization")
        task = SemanticSegmentation(
            model="unet",
            backbone="resnet50",
            weights=weights,
            in_channels=num_bands,
            num_classes=num_classes,
            loss="ce",
            lr=1e-3,
        )

        # Configure Logger
        logger = TensorBoardLogger(save_dir=out_folder, name="segmentation_logs")

        # Validation samples a regular grid over the same dataset. Both loaders
        # use collate_samples, so both apply the configured augmentations.
        val_sampler = GriddedPatchSampler(dataset, size=patch_size, stride=patch_size // 2)
        val_dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            collate_fn=collate_samples,
            pin_memory=torch.backends.mps.is_available(),
            persistent_workers=num_workers > 0
        )


        # The worker uses the CPU for both training and prediction.
        trainer = Trainer(
            max_epochs=1 if quick_test else epochs,
            limit_val_batches=1 if quick_test else 1.0,
            num_sanity_val_steps=0 if quick_test else 2,
            enable_progress_bar=False,
            enable_checkpointing=False,
            logger=logger,
            log_every_n_steps=1,
            accelerator="cpu",
        )

        # Start training
        print("start training ...")
        trainer.fit(model=task, train_dataloaders=dataloader, val_dataloaders=val_dataloader)

        # Save the trained model
        torch.save(task.state_dict(), os.path.join(out_folder, "trained_model.pth"))
        print(f"Model saved to {os.path.join(out_folder, 'trained_model.pth')}")
        return(num_bands, num_classes)

    # ------------------------- Segmentation -------------------------

    @torch.inference_mode()
    def prediction(image_path, model_path, output_path, num_bands, num_classes, patch_size, stride=32):
        """Predict class indices on CPU and write a georeferenced GeoTIFF.

        Inference mode disables gradient tracking. The test raster must have the
        same number of bands as the raster used to train the model.
        """
        # Load model
        device = "cpu"

        task = SemanticSegmentation(
            model="unet",
            backbone="resnet50",
            in_channels=num_bands,
            num_classes=num_classes,
        ).to(device)

        task.load_state_dict(torch.load(model_path, map_location=device))
        task.eval()

        # Load image
        with rasterio.open(image_path) as src:
            image = src.read(out_dtype="float32")
            if src.count != num_bands:
                raise ValueError("The test image must have the same band count as the training image.")
            transform = src.transform
            width, height = src.width, src.height
            crs = src.crs

        # Transform into Tensor
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()

        # Process patch-wise
        prediction_map = np.zeros((height, width), dtype=np.uint8)

        for row in range(0, height, stride):
            for col in range(0, width, stride):
                row_end = min(row + patch_size, height)
                col_end = min(col + patch_size, width)

                patch = image_tensor[:, :, row:row_end, col:col_end]

                pad_h = patch_size - patch.shape[2]
                pad_w = patch_size - patch.shape[3]
                # Skip empty patches
                if patch.shape[2] == 0 or patch.shape[3] == 0 or pad_h > patch_size/2 or pad_w > patch_size/2:
                    continue
                # Process incomplete patches
                elif pad_h > 0 or pad_w > 0:
                    padding = (0, max(0, pad_w), 0, max(0, pad_h))
                    # Reflection requires padding smaller than the input dimension.
                    # Replication can extend an edge farther when needed.
                    mode = "reflect" if pad_h < patch.shape[2] and pad_w < patch.shape[3] else "replicate"
                    patch = F.pad(patch, padding, mode=mode)

                pred = task(patch).argmax(dim=1).squeeze().byte().numpy()
                prediction_map[row:row_end, col:col_end] = pred[:row_end - row, :col_end - col]

        # Save result
        with rasterio.open(output_path, "w", driver="GTiff", height=height, width=width, count=1, dtype="uint8",
                           crs=crs, transform=transform) as dst:
            dst.write(prediction_map, 1)

        print(f"Saved prediction: {output_path}")


    def main():
        """Read command-line arguments and run the dependency check or training."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--quick-test", action="store_true")
        parser.add_argument("--train-image")
        parser.add_argument("--mask")
        parser.add_argument("--test-image")
        parser.add_argument("--output")
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--epochs", type=int)
        args = parser.parse_args(sys.argv[2:])

        if not all((args.train_image, args.mask, args.test_image, args.output,
                    args.batch_size, args.epochs)) or min(args.batch_size, args.epochs) < 1:
            parser.error("Training requires three raster paths, an output folder, and positive batch size and epochs.")

        if args.quick_test:
            args.batch_size = min(2, args.batch_size)
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        os.makedirs(args.output, exist_ok=True)
        print("Preprocessing the mask...")
        processed_mask, index_to_class = preprocess_mask(args.mask, args.output)
        print("Training the model...")
        patch_size = 64
        num_bands, num_classes = train_model(
            args.train_image, processed_mask, args.output,
            args.batch_size, args.epochs, num_workers=0, patch_size=patch_size, quick_test=args.quick_test,
        )

        print("Predicting land cover...")
        model_path = os.path.join(args.output, "trained_model.pth")
        raw_prediction = os.path.join(args.output, "prediction_output_raw.TIF")
        prediction(args.test_image, model_path, raw_prediction, num_bands, num_classes, patch_size)
        # Restore the source class values in the GeoTIFF that ArcGIS Pro opens.
        output = os.path.join(args.output, "prediction.TIF")
        postprocess_prediction(raw_prediction, output, index_to_class)

    main()
else:
    import arcpy


    class Toolbox:
        def __init__(self):
            """ArcGIS Python Toolbox for training land use classification models using TorchGeo."""
            self.label = "TorchGeo Land Use Classification Toolbox"
            self.alias = "torchgeo_landuse"
            self.tools = [TrainLandUseModel]


    class TrainLandUseModel:
        def __init__(self):
            self.label = "Train Land Cover Mapping Model"
            self.description = "Train a TorchGeo-based semantic segmentation model."
            self.canRunInBackground = False

        def getParameterInfo(self):
            """Define parameter definitions."""
            param0 = arcpy.Parameter(
                displayName="Input Training Image Layer",
                name="in_image",
                datatype="GPRasterLayer",
                parameterType="Required",
                direction="Input",
            )

            param01 = arcpy.Parameter(
                displayName="Input Mask Layer",
                name="in_mask",
                datatype="GPRasterLayer",
                parameterType="Required",
                direction="Input",
            )

            param1 = arcpy.Parameter(
                displayName="Output Folder",
                name="out_folder",
                datatype="DEFolder",
                parameterType="Required",
                direction="Input",
            )
            param2 = arcpy.Parameter(
                displayName="Batch Size",
                name="batch_size",
                datatype="GPLong",
                parameterType="Required",
                direction="Input",
            )
            param2.value = 64

            param3 = arcpy.Parameter(
                displayName="Number of Epochs",
                name="epochs",
                datatype="GPLong",
                parameterType="Required",
                direction="Input",
            )
            param3.value = 15

            param4 = arcpy.Parameter(
                displayName="Test Image Layer",
                name="test_image",
                datatype="GPRasterLayer",
                parameterType="Required",
                direction="Input",
            )

            quick = arcpy.Parameter(
                displayName="Quick test (one training batch and one validation batch)",
                name="quick_test",
                datatype="GPBoolean",
                parameterType="Optional",
                direction="Input",
            )
            quick.value = False
            return [param0, param01, param1, param2, param3, param4, quick]

        def execute(self, parameters, messages):
            release = Path(__file__).resolve().parent
            try:
                binding = release / "python-runtime.txt"
                if not binding.is_file():
                    raise RuntimeError("Run Install or Update TorchGIS before opening the training tool.")
                python = Path(binding.read_text(encoding="utf-8").strip())
                if not python.is_file():
                    raise RuntimeError("The TorchGIS Python environment is missing. Run the installer again.")

                args = [
                    str(python), "-I", "-X", "utf8", "-u", str(Path(__file__).resolve()), "--torchgis-worker",
                    "--train-image", arcpy.Describe(parameters[0].value).catalogPath,
                    "--mask", arcpy.Describe(parameters[1].value).catalogPath,
                    "--output", parameters[2].valueAsText,
                    "--batch-size", parameters[3].valueAsText,
                    "--epochs", parameters[4].valueAsText,
                    "--test-image", arcpy.Describe(parameters[5].value).catalogPath,
                ]
                if len(parameters) > 6 and parameters[6].value:
                    args.append("--quick-test")
                    messages.addWarningMessage("Quick test runs one batch. Use the result only to check the workflow.")
                with subprocess.Popen(
                    args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding="utf-8", errors="replace",
                    creationflags=subprocess.CREATE_NO_WINDOW,
                ) as process:
                    for line in process.stdout:
                        if line.strip():
                            messages.addMessage(line.rstrip())
                    if process.wait():
                        raise RuntimeError(f"TorchGIS training failed (exit code {process.returncode}).")

                prediction = Path(parameters[2].valueAsText) / "prediction.TIF"
                if not prediction.is_file():
                    raise RuntimeError("TorchGIS finished without writing prediction.TIF.")
                project = arcpy.mp.ArcGISProject("CURRENT")
                if project.activeMap is None:
                    messages.addWarningMessage(f"Open a map to add the prediction at {prediction}.")
                else:
                    project.activeMap.addDataFromPath(str(prediction))
                    messages.addMessage("Prediction layer added to the map.")
            except (OSError, RuntimeError, ValueError) as exc:
                messages.addErrorMessage(str(exc))
                raise arcpy.ExecuteError from exc
