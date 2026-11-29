"""ArcGIS Pro segmentation inputs for the future TorchGIS training backend.

Run the tool to validate the selected rasters and settings. Backend integration
is pending. The six parameters retain the existing training tool's order.
"""

from pathlib import Path

import arcpy


def validate_inputs(parameters):
    """Check raster inputs, the existing output folder, and positive settings.

    Args:
        parameters (list): Training image, mask, output folder, batch size,
            epochs, and test image in their original order.

    Returns:
        dict[int, str]: Parameter indices mapped to validation errors.
    """
    errors = {}
    rasters = {}
    for index in (0, 1, 5):
        parameter = parameters[index]
        if not parameter.valueAsText:
            errors[index] = "Select a raster."
            continue
        try:
            raster = arcpy.Raster(parameter.valueAsText)
            band_count = int(raster.bandCount)
            if band_count < 1:
                errors[index] = "Select a raster with at least one band."
            else:
                rasters[index] = raster
        except (OSError, RuntimeError, ValueError, AttributeError):
            errors[index] = "The selected raster could not be read."

    if 1 in rasters and rasters[1].bandCount != 1:
        errors[1] = "Select a single-band mask containing integer class labels."
    integer_types = {"U1", "U2", "U4", "U8", "S8", "U16", "S16", "U32", "S32"}
    if 1 in rasters and rasters[1].pixelType not in integer_types:
        errors[1] = "Select an integer mask containing class labels."
    if 0 in rasters and 5 in rasters:
        if rasters[0].bandCount != rasters[5].bandCount:
            errors[5] = "Training and test images must have the same number of bands."

    output = parameters[2].valueAsText
    if not output or not Path(output).is_dir():
        errors[2] = "Select an existing output folder."

    for index in (3, 4):
        try:
            value = int(parameters[index].valueAsText)
            if value < 1 or value > 2147483647:
                errors[index] = "Enter a positive integer up to 2147483647."
        except (TypeError, ValueError):
            errors[index] = "Enter a positive integer."

    return errors


class Toolbox:
    """Expose the segmentation interface in the ArcGIS Pro Catalog."""

    def __init__(self):
        """Set toolbox metadata and list its tools.

        Args:
            None.

        Returns:
            None.
        """
        self.label = "TorchGIS Segmentation"
        self.alias = "torchgis_segmentation"
        self.tools = [TrainLandUseModel]


class TrainLandUseModel:
    """Collect and validate the inputs for a segmentation training job."""

    def __init__(self):
        """Set the tool's label and development status.

        Args:
            None.

        Returns:
            None.
        """
        self.label = "Validate Segmentation Inputs"
        self.description = (
            "Select training imagery, a labelled mask, a test image, an existing "
            "output folder, and training settings. Run validates these inputs. "
            "Training backend integration is pending."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        """Build the segmentation input panel.

        Args:
            None.

        Returns:
            list: Six parameters matching the existing tool's input order.
        """
        image = arcpy.Parameter(
            displayName="Training Image",
            name="in_image",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        mask = arcpy.Parameter(
            displayName="Training Class Mask",
            name="in_mask",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        output = arcpy.Parameter(
            displayName="Output Folder",
            name="out_folder",
            datatype="DEFolder",
            parameterType="Required",
            direction="Input",
        )
        batch_size = arcpy.Parameter(
            displayName="Batch Size",
            name="batch_size",
            datatype="GPLong",
            parameterType="Required",
            direction="Input",
        )
        batch_size.value = 2
        batch_size.filter.type = "Range"
        batch_size.filter.list = [1, 2147483647]

        epochs = arcpy.Parameter(
            displayName="Number of Epochs",
            name="epochs",
            datatype="GPLong",
            parameterType="Required",
            direction="Input",
        )
        epochs.value = 1
        epochs.filter.type = "Range"
        epochs.filter.list = [1, 2147483647]

        test_image = arcpy.Parameter(
            displayName="Test Image",
            name="test_image",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input",
        )
        return [image, mask, output, batch_size, epochs, test_image]

    def updateMessages(self, parameters):
        """Show input errors after ArcGIS Pro performs internal validation.

        Args:
            parameters (list): Current tool parameter values.

        Returns:
            None.
        """
        for index, error in validate_inputs(parameters).items():
            if not parameters[index].hasError():
                parameters[index].setErrorMessage(error)

    def execute(self, parameters, messages):
        """Validate and report the inputs for future backend integration.

        Args:
            parameters (list): Current tool parameter values.
            messages: ArcGIS Pro geoprocessing message interface.

        Returns:
            None.
        """
        errors = validate_inputs(parameters)
        if errors:
            for index, error in errors.items():
                messages.addErrorMessage(f"{parameters[index].displayName}: {error}")
            raise arcpy.ExecuteError("Segmentation inputs are invalid.")

        for index in (0, 1, 5):
            path = arcpy.Describe(parameters[index].value).catalogPath
            messages.addMessage(f"{parameters[index].displayName}: {path}")
        for index in (2, 3, 4):
            messages.addMessage(
                f"{parameters[index].displayName}: {parameters[index].valueAsText}"
            )

        messages.addMessage("Segmentation input validation completed.")
        messages.addWarningMessage(
            "Training backend integration is pending. "
            "Run currently validates inputs. Training and prediction are unavailable."
        )
