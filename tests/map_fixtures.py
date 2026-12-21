"""Small independent inputs for the reader, engine, desktop and export tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from elementti import (
    AppState,
    AreaRegion,
    FileReadSettings,
    FormulaOutput,
    OutputDisplaySettings,
    ProcessingEngine,
)


class MapCase(TestCase):
    """Provide two 3 by 3 quantified maps and a registered video image."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = st = AppState(output_folder=str(self.root / "results"), figure_dpi=45)
        self.files = {}
        matrices = {
            "A": "1,2,3\n4,5,6\n7,8,9",
            "B": "0,1,1\n2,2,2\n3,3,4",
            "Grey": "0,40,80\n0,40,80\n0,40,80",
        }
        for name, rows in matrices.items():
            f = self.root / (name + ".csv")
            self.files[name] = f
            unit = "Video" if name == "Grey" else "AT%"
            f.write_text(
                f"Image Name,Test\nNumber X Pixels,3\nNumber Y Pixels,3\nPixel Size,500 nm\nData Type,{unit}\n{rows}\n",
                encoding="utf-8-sig",
            )
            st.selected_file_paths.append(str(f))
            st.renamed_names_by_path[str(f)] = name
            st.file_processing_settings[str(f)] = FileReadSettings(
                scale_factor="1", pixel_size_um="0.5"
            )
        st.selected_maps = ["A", "B", "Grey"]
        st.selected_ratios = [("A", "B")]
        st.selected_formulas = [FormulaOutput("Sum", "A+B")]
        st.display_settings = {n: OutputDisplaySettings() for n in st.get_output_names()}
        self.engine = ProcessingEngine(st)
        self.area = st.area_analysis_settings
        self.area.base_output_name = "A"
        self.area.selected_output_names = ["A", "B", "A / B", "Sum"]
        raw = self.engine.load_raw_arrays()
        self.area.grid_signature, _ = self.engine.area_grid_info(
            self.engine.prepare_area_arrays(raw), raw
        )
        self.area.regions = [AreaRegion(name="All", points=[[0, 0], [2, 2]], color="#ff0000")]

    def regional_result(self):
        """Calculate areas from files so that headers, units and grid checks participate."""
        raw = self.engine.load_raw_arrays()
        return self.engine.compute_area_analysis(self.engine.prepare_area_arrays(raw), raw)

    def save_small_project(self):
        """Write a verified project without image or Word exports."""
        self.state.save_word = self.state.save_png = False
        self.engine.compute_output_stats()
        return Path(self.engine.generate_outputs()[0])
