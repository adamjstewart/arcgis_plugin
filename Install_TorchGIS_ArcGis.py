"""Install TorchGIS toolboxes in the current ArcGIS Pro project.

Download the toolboxes from the configured GitHub branch archive.
"""

# ------------------------- Imports -------------------------

import hashlib, io, os, tempfile, arcpy;
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

# ------------------------- Installer Settings -------------------------

DEFAULT_RELEASE_URL = (
    "https://github.com/adamjstewart/torchgis/"
    "archive/refs/heads/installer-Segmen.zip"
)

TOOLBOX_NAMES = (
    "TorchGIS_Segmentation.pyt",
    "TorchGeo_ArcGISPro.pyt",
)

# ------------------------- Download Toolboxes -------------------------

def read_toolboxes(messages):
    """Download all configured toolboxes present on the GitHub branch.

    Args:
        messages: ArcGIS Pro geoprocessing message interface.

    Returns:
        dict[str, bytes]: Available toolbox filenames and their source.
    """
    messages.addMessage(f"Downloading the toolboxes from {DEFAULT_RELEASE_URL}")
    with urlopen(DEFAULT_RELEASE_URL, timeout=60) as resp:
        data = resp.read()

    with ZipFile(io.BytesIO(data)) as archive:
        entries = []
        for archive_path in archive.namelist():
            folder, _, relative_path = archive_path.partition("/")
            if folder and relative_path:
                entries.append((relative_path, archive_path))

        sources = {}
        for filename in TOOLBOX_NAMES:
            allowed_paths = (filename, f"release/{filename}")
            paths = [
                archive_path
                for relative_path, archive_path in entries
                if relative_path in allowed_paths
            ]
            if len(paths) > 1:
                raise ValueError(f"The GitHub archive contains multiple copies of {filename}.")
            if paths:
                sources[filename] = archive.read(paths[0])

    if sources:
        return sources

    expected_names = ", ".join(TOOLBOX_NAMES)
    raise ValueError(
        "The GitHub branch archive must contain one of these files "
        f"at the repository root or in release/: {expected_names}"
    )

# ------------------------- Register Toolboxes -------------------------

def register_toolboxes(project, toolboxes, releases):
    """Connect each installed toolbox and preserve unrelated connections.

    Args:
        project: The current writable ArcGIS Pro project.
        toolboxes (list[Path]): Paths to the installed toolboxes.
        releases (Path): Directory containing managed releases.

    Returns:
        None.
    """
    replacements = {toolbox.name.casefold(): toolbox for toolbox in toolboxes}
    original = project.toolboxes
    updated = []
    connected = {}
    for entry in original:
        path = Path(entry["toolboxPath"]).resolve()
        key = path.name.casefold()
        if key not in replacements or path.parent.parent != releases:
            updated.append(entry)
            continue

        if key in connected:
            if entry.get("isDefaultToolbox", False):
                connected[key]["isDefaultToolbox"] = True
            continue

        connection = {**entry, "toolboxPath": str(replacements[key])}
        connected[key] = connection
        updated.append(connection)

    for key, toolbox in replacements.items():
        if key not in connected:
            updated.append({"toolboxPath": str(toolbox), "isDefaultToolbox": False})

    if updated != original:
        project.updateToolboxes(updated, validate=False)

    registered = {Path(entry["toolboxPath"]).resolve() for entry in project.toolboxes}
    missing = [toolbox.name for toolbox in toolboxes if toolbox not in registered]
    if missing:
        raise RuntimeError(f"ArcGIS Pro could not register {', '.join(missing)}.")


# ------------------------- Install Toolboxes -------------------------

def install_torchgis(parameters, messages):
    """Stage the toolboxes and connect them to the current project.

    Args:
        parameters (list): Empty parameter list supplied by ArcGIS Pro.
        messages: ArcGIS Pro geoprocessing message interface.

    Returns:
        None.
    """
    project = arcpy.mp.ArcGISProject("CURRENT")
    if project.isReadOnly:
        raise RuntimeError("Open a writable ArcGIS Pro project before installing.")

    root = (Path(os.environ["LOCALAPPDATA"]) / "TorchGIS").resolve()
    releases = root / "releases"
    releases.mkdir(parents=True, exist_ok=True)

    sources = read_toolboxes(messages)
    for filename, data in sources.items():
        try:
            compile(data, filename, "exec")
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"{filename} contains invalid Python source.") from exc

    installed_toolboxes = []
    for filename, data in sources.items():
        digest = hashlib.sha256(filename.encode("utf-8") + b"\0" + data).hexdigest()
        installed = releases / digest[:24]
        toolbox = installed / filename
        if not installed.exists():
            with tempfile.TemporaryDirectory(dir=releases) as temp_dir:
                staged = Path(temp_dir) / "release"
                staged.mkdir()
                (staged / filename).write_bytes(data)
                try:
                    staged.rename(installed)
                except FileExistsError:
                    pass

        if not toolbox.is_file() or toolbox.read_bytes() != data:
            raise RuntimeError(f"The installed toolbox is incomplete at {installed}.")
        installed_toolboxes.append(toolbox)

    register_toolboxes(project, installed_toolboxes, releases)

    for toolbox in installed_toolboxes:
        messages.addMessage(f"Installed toolbox: {toolbox}")
    for filename in TOOLBOX_NAMES:
        if filename not in sources:
            messages.addWarningMessage(f"{filename} was not found on the GitHub branch.")

    messages.addMessage("Open the installed toolboxes in Catalog > Toolboxes.")
    messages.addMessage("Save the project to keep the connection.")


# ------------------------- Tool Definitions -------------------------

class Toolbox:
    """Expose the installer in the ArcGIS Pro Catalog."""

    def __init__(self):
        """Set the installer toolbox metadata.

        Args:
            None.

        Returns:
            None.
        """
        self.label = "TorchGIS Installer"
        self.alias = "torchgis_installer"
        self.tools = [InstallOrUpdateTorchGIS]


class InstallOrUpdateTorchGIS:
    """Install the configured TorchGIS toolboxes."""

    def __init__(self):
        """Set the installer tool metadata.

        Args:
            None.

        Returns:
            None.
        """
        self.label = "Install or Update TorchGIS"
        self.description = "Install the available TorchGIS toolboxes in this project."
        self.canRunInBackground = False

    def getParameterInfo(self):
        """Declare the installer inputs.

        Args:
            None.

        Returns:
            list: Empty because the source is configured in this file.
        """
        return []

    def execute(self, parameters, messages):
        """Run the installation and report errors in ArcGIS Pro.

        Args:
            parameters (list): Empty tool parameter list.
            messages: ArcGIS Pro geoprocessing message interface.

        Returns:
            None.
        """
        try:
            install_torchgis(parameters, messages)
        except (OSError, RuntimeError, ValueError, BadZipFile) as exc:
            messages.addErrorMessage(str(exc))
            raise arcpy.ExecuteError from exc
