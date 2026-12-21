"""Process and visualise SEM–EDS elemental maps in Python or on the desktop."""

from .engine import ProcessingEngine
from .metadata import APP_NAME, APP_VERSION
from .projects import read_project_file, state_from_project, write_project_file
from .settings import (
    AppState,
    AreaAnalysisSettings,
    AreaRegion,
    ConditionalReplacementRule,
    FileReadSettings,
    FormulaOutput,
    GrayscaleMaskRule,
    LineProfileCurveSettings,
    LineProfileSettings,
    LowValueRule,
    MaskingAndNoiseSettings,
    OutputDisplaySettings,
    ScaleBarSettings,
)
from .sources import SourceVerificationError, accept_reviewed_sources, inspect_source_files
from .workflow import export_project, open_project

__version__ = APP_VERSION
__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "AppState",
    "AreaAnalysisSettings",
    "AreaRegion",
    "ConditionalReplacementRule",
    "FileReadSettings",
    "FormulaOutput",
    "GrayscaleMaskRule",
    "LineProfileCurveSettings",
    "LineProfileSettings",
    "LowValueRule",
    "MaskingAndNoiseSettings",
    "OutputDisplaySettings",
    "ProcessingEngine",
    "ScaleBarSettings",
    "SourceVerificationError",
    "accept_reviewed_sources",
    "export_project",
    "inspect_source_files",
    "open_project",
    "read_project_file",
    "state_from_project",
    "write_project_file",
]
