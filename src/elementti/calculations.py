"""Calculate maps, ratios, formulas and output ranges."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from elementti.formulas import (
    CompiledFormula,
    compile_formula_expression,
    evaluate_compiled_formula,
)


class MapCalculations:
    """Calculate derived map arrays and the ranges used by the display."""

    def calculate_ratio_array(
        self,
        working_arrays: Dict[str, np.ndarray],
        numerator: str,
        denominator: str,
    ) -> np.ndarray:
        """Divide equally shaped inputs and replace non-finite quotients with NaN."""
        if numerator not in working_arrays:
            raise ValueError(f"Ratio numerator '{numerator}' was not loaded.")
        if denominator not in working_arrays:
            raise ValueError(f"Ratio denominator '{denominator}' was not loaded.")

        num_arr = working_arrays[numerator]
        den_arr = working_arrays[denominator]

        if num_arr.shape != den_arr.shape:
            raise ValueError(
                f"Ratio '{numerator} / {denominator}' cannot be calculated because the two arrays "
                f"have different shapes: {num_arr.shape} and {den_arr.shape}."
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_arr = num_arr / den_arr
            ratio_arr[~np.isfinite(ratio_arr)] = np.nan

        return ratio_arr

    def compile_formula(self, expression: str) -> CompiledFormula:
        """Validate an expression against the ordered input names."""
        return compile_formula_expression(expression, self.state.get_ordered_names())

    def get_formula_referenced_names(self, expression: str) -> List[str]:
        """List input names used by an expression."""
        return self.compile_formula(expression).referenced_names

    def calculate_formula_array(
        self,
        working_arrays: Dict[str, np.ndarray],
        formula_name: str,
        expression: str,
    ) -> np.ndarray:
        """Evaluate a named formula on the supplied working arrays."""
        compiled = self.compile_formula(expression)
        return evaluate_compiled_formula(compiled, working_arrays, formula_name)

    def build_output_arrays(
        self,
        raw_arrays: Optional[Dict[str, np.ndarray]] = None,
        working_arrays: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """Collect selected direct maps, ratios and formulas in export order."""
        if raw_arrays is None:
            raw_arrays = self.load_raw_arrays()
        if working_arrays is None:
            working_arrays = self.apply_processing_rules(raw_arrays)

        output_arrays: Dict[str, np.ndarray] = {}

        for map_name in self.state.selected_maps:
            if map_name not in working_arrays:
                raise ValueError(f"Selected map '{map_name}' was not loaded.")
            output_arrays[map_name] = working_arrays[map_name]

        for numerator, denominator in self.state.selected_ratios:
            ratio_name = f"{numerator} / {denominator}"
            output_arrays[ratio_name] = self.calculate_ratio_array(
                working_arrays,
                numerator,
                denominator,
            )

        for formula in self.state.selected_formulas:
            formula_name = formula.name.strip()
            if formula_name == "":
                continue
            output_arrays[formula_name] = self.calculate_formula_array(
                working_arrays,
                formula_name,
                formula.expression,
            )

        return output_arrays

    def compute_output_stats(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Store visible finite ranges, using two missing endpoints for an empty range."""
        raw_arrays = self.load_raw_arrays()
        working_arrays = self.apply_processing_rules(raw_arrays)

        result: Dict[str, Tuple[Optional[float], Optional[float]]] = {}

        def record_range(name: str, array: np.ndarray) -> None:
            mask = self.build_combined_grayscale_mask(raw_arrays, output_name=name)
            finite = self.get_visible_finite_values(array, mask=mask)
            result[name] = (
                (float(np.min(finite)), float(np.max(finite))) if finite.size else (None, None)
            )

        # The display also needs ranges for inputs that are not selected for export.
        for name, array in working_arrays.items():
            record_range(name, array)
        for numerator, denominator in self.state.selected_ratios:
            if numerator in working_arrays and denominator in working_arrays:
                record_range(
                    f"{numerator} / {denominator}",
                    self.calculate_ratio_array(working_arrays, numerator, denominator),
                )
        for formula in self.state.selected_formulas:
            name = formula.name.strip()
            if name:
                record_range(
                    name, self.calculate_formula_array(working_arrays, name, formula.expression)
                )
        self.state.processed_min_max_by_name = result
        return result
