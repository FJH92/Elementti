"""Check numerical results against small hand-calculated examples."""

import math
import unittest

import numpy as np
from map_fixtures import MapCase

from elementti import ConditionalReplacementRule, GrayscaleMaskRule, LowValueRule
from elementti.formulas import (
    FORMULA_ALLOWED_FUNCTIONS,
    compile_formula_expression,
    evaluate_compiled_formula,
)
from elementti.numbers import parse_bins_text, parse_float_user_text
from elementti.units import area_unit_info


class FormulaTests(unittest.TestCase):
    def calculate(self, text, values):
        compiled = compile_formula_expression(text, list(values))
        return evaluate_compiled_formula(compiled, values, "test")

    def test_function_table_and_arithmetic(self):
        maps = {"A": np.array([[1.0, 4.0]])}
        cases = {
            "sqrt(A)": [1, 2],
            "log(A)": [0, math.log(4)],
            "ln(A)": [0, math.log(4)],
            "log10(A)": [0, math.log10(4)],
            "log2(A)": [0, 2],
            "exp(A)": [math.e, math.exp(4)],
            "abs(-A)": [1, 4],
            "sin(A*pi/2)": [1, 0],
            "cos(A*pi)": [-1, 1],
            "tan(A*pi/4)": [1, 0],
            "min(A,2)": [1, 2],
            "minimum(A,2)": [1, 2],
            "max(A,2)": [2, 4],
            "maximum(A,2)": [2, 4],
            "clip(A,2,3)": [2, 3],
        }
        self.assertEqual(set(FORMULA_ALLOWED_FUNCTIONS), {s.split("(")[0] for s in cases})
        for expr, expected in cases.items():
            with self.subTest(expr=expr):
                np.testing.assert_allclose(
                    self.calculate(expr, maps), [expected], rtol=1e-14, atol=1e-14
                )
        np.testing.assert_allclose(self.calculate("+(A**2-2*A)/2 + ln(e)", maps), [[0.5, 5]])
        np.testing.assert_array_equal(maps["A"], [[1, 4]])

    def test_bracketed_inputs_and_overlapping_names(self):
        maps = {
            name: np.array([[float(n)]])
            for n, name in enumerate(["A", "A2", "A B", "min", "pi"], 1)
        }
        np.testing.assert_array_equal(self.calculate("[A B]+A2-A+{min}+[pi]", maps), [[13]])

    def test_invalid_syntax_and_unknown_names(self):
        for expression in (
            "",
            "A+",
            "unknown",
            "[missing]",
            "[A",
            "A}",
            "A^2",
            "A//2",
            "A>0",
            "A.real",
            "A and A",
            "True+A",
            "round(A)",
            "sqrt(A,A)",
            "clip(A,1,b=2)",
            "'A'",
            "A" * 501,
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                compile_formula_expression(expression, ["A"])

    def test_invalid_values_and_scalar_division(self):
        inputs = {"A": np.array([[-1.0, 0.0, 4.0, np.nan]])}
        np.testing.assert_array_equal(self.calculate("sqrt(A)", inputs), [[np.nan, 0, 2, np.nan]])
        self.assertTrue(np.isnan(self.calculate("A/0", inputs)).all())
        self.assertTrue(np.isnan(self.calculate("nan+A", inputs)).all())
        with self.assertRaises(ZeroDivisionError):
            self.calculate("A+(1/0)", inputs)

    def test_missing_and_incompatible_maps(self):
        formula = compile_formula_expression("A+B", ["A", "B"])
        for arrays in ({"A": np.ones((2, 2))}, {"A": np.zeros((2, 2)), "B": np.ones((1, 2))}):
            with self.assertRaises(ValueError):
                evaluate_compiled_formula(formula, arrays, "Sum")

    def test_international_fields_and_separators(self):
        for number in ("1 234,5", "1,234.5", "1.234,5", "１２３４.５", "1'234.5"):
            self.assertEqual(parse_float_user_text(number), 1234.5)
        self.assertEqual(parse_bins_text("−1,25; 0; 1,25"), [-1.25, 0, 1.25])
        self.assertEqual(parse_bins_text("1,2,3"), [1, 2, 3])
        with self.assertRaises(ValueError):
            parse_float_user_text("bad")

    def test_declared_units_require_matching_scale(self):
        for kind, scale, unit in (
            ("AT% × 100", "0.01", "at.%"),
            ("WT%", "1", "wt.%"),
            ("Video", "1", "greyscale"),
            ("Counts", "1", "counts"),
            ("Counts", "2", "scaled counts"),
            ("Unknown", "1", "scaled values"),
        ):
            self.assertEqual(area_unit_info(kind, scale)["unit"], unit)
        for header in ("AT% x 100", "WT% x 0"):
            self.assertTrue(area_unit_info(header, "1")["warning"])


class ProcessingOrder(MapCase):
    def test_replacement_can_fill_a_missing_target(self):
        raw = {"A": np.array([[1.0, 0.0, np.nan]]), "B": np.array([[np.nan, 2.0, 5.0]])}
        ms = self.state.masking_and_noise_settings
        ms.enabled = ms.conditional_enabled = True
        ms.conditional_rules = [
            ConditionalReplacementRule(
                condition_source_name="A", value_a="1", target_name="B", replacement_value="7"
            )
        ]
        changed = self.engine.apply_processing_rules(raw)
        np.testing.assert_array_equal(changed["B"], [[7, 2, 5]])
        self.assertTrue(np.isnan(raw["B"][0, 0]))

    def test_display_mask_uses_original_source_after_floor(self):
        ms = self.state.masking_and_noise_settings
        ms.enabled = ms.grayscale_enabled = ms.low_value_enabled = True
        ms.grayscale_rules = [
            GrayscaleMaskRule(source_name="Grey", condition="below", value_a="40")
        ]
        ms.low_value_by_name = {"Grey": LowValueRule(True, "100")}
        raw = self.engine.load_raw_arrays()
        self.assertTrue((self.engine.apply_processing_rules(raw)["Grey"] == 100).all())
        np.testing.assert_array_equal(
            self.engine.build_combined_grayscale_mask(raw, "A"), [[True, True, False]] * 3
        )

    def test_rule_errors_preserve_input(self):
        raw = {"A": np.ones((1, 3)), "B": np.zeros((3, 1))}
        ms = self.state.masking_and_noise_settings
        ms.enabled = ms.conditional_enabled = True
        rule = ConditionalReplacementRule(
            condition_source_name="A", target_name="B", value_a="1", replacement_value="2"
        )
        ms.conditional_rules = [rule]
        with self.assertRaisesRegex(ValueError, "different shapes"):
            self.engine.apply_processing_rules(raw)
        rule.condition_source_name = "X"
        with self.assertRaisesRegex(ValueError, "unknown source"):
            self.engine.apply_processing_rules(raw)
        self.assertFalse(raw["B"].any())
