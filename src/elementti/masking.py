"""Apply numerical processing rules and build display masks."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from elementti.numbers import parse_float_user_text
from elementti.settings import (
    GrayscaleMaskRule,
    normalize_conditional_operator,
    normalize_grayscale_condition,
)


def threshold_mask(
    values: np.ndarray, condition: str, a: float, b: float | None = None
) -> np.ndarray:
    """Select finite pixels with the same boundary rules for processing and reporting."""
    finite = np.isfinite(values)
    if condition == "below":
        return finite & (values <= a)
    if condition == "above":
        return finite & (values >= a)
    if b is None:
        raise ValueError("An interval needs two limits.")
    low, high = min(a, b), max(a, b)
    if condition == "between":
        return finite & (values >= low) & (values <= high)
    if condition == "outside":
        return finite & ((values < low) | (values > high))
    raise ValueError(f"Unknown threshold condition '{condition}'.")


class Masking:
    """Apply numerical rules separately from grayscale display masks."""

    def apply_low_value_protection(
        self, arrays_by_name: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Copy the inputs and raise finite values at or below each enabled floor."""
        settings = self.state.masking_and_noise_settings
        output = {name: np.array(arr, copy=True) for name, arr in arrays_by_name.items()}

        if not settings.enabled or not settings.low_value_enabled:
            return output

        for name, arr in output.items():
            rule = settings.low_value_by_name.get(name)
            if not rule or not rule.enabled:
                continue

            floor_text = str(rule.floor).strip()
            if floor_text == "":
                continue

            floor_value = parse_float_user_text(floor_text, "Low-value floor")
            arr[threshold_mask(arr, "below", floor_value)] = floor_value

        return output

    def apply_conditional_replacements(
        self, arrays_by_name: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Apply replacements in order so later conditions see earlier changes."""
        settings = self.state.masking_and_noise_settings
        output = {name: np.array(arr, copy=True) for name, arr in arrays_by_name.items()}

        if not settings.enabled or not settings.conditional_enabled:
            return output

        for idx, rule in enumerate(settings.conditional_rules, start=1):
            if not rule.enabled:
                continue

            source_name = rule.condition_source_name.strip()
            target_name = rule.target_name.strip()
            operator = normalize_conditional_operator(rule.condition_operator)
            replacement_text = rule.replacement_value.strip()

            if source_name == "" or target_name == "" or replacement_text == "":
                raise ValueError(f"Conditional replacement rule {idx} is incomplete.")

            if source_name not in output:
                raise ValueError(
                    f"Conditional replacement rule {idx} uses unknown source file '{source_name}'."
                )
            if target_name not in output:
                raise ValueError(
                    f"Conditional replacement rule {idx} uses unknown target file '{target_name}'."
                )

            source_arr = output[source_name]
            target_arr = output[target_name]

            if source_arr.shape != target_arr.shape:
                raise ValueError(
                    f"Conditional replacement rule {idx} cannot be applied because "
                    f"'{source_name}' and '{target_name}' have different shapes: "
                    f"{source_arr.shape} and {target_arr.shape}."
                )

            replacement_value = parse_float_user_text(replacement_text, "Replacement value")

            if operator == "between":
                a_text = rule.value_a.strip()
                b_text = rule.value_b.strip()
                if a_text == "" or b_text == "":
                    raise ValueError(
                        f"Conditional replacement rule {idx} requires both Value A and Value B."
                    )
                a = parse_float_user_text(a_text, "Value A")
                b = parse_float_user_text(b_text, "Value B")
                condition_mask = threshold_mask(source_arr, operator, a, b)
            else:
                a_text = rule.value_a.strip()
                if a_text == "":
                    raise ValueError(f"Conditional replacement rule {idx} requires Value A.")
                a = parse_float_user_text(a_text, "Value A")

                if operator not in ("above", "below"):
                    raise ValueError(
                        f"Conditional replacement rule {idx} uses unknown operator '{operator}'."
                    )
                condition_mask = threshold_mask(source_arr, operator, a)

            target_arr[condition_mask] = replacement_value

        return output

    def apply_processing_rules(self, raw_arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply low-value floors before conditional replacements."""
        working = self.apply_low_value_protection(raw_arrays)
        working = self.apply_conditional_replacements(working)
        return working

    @staticmethod
    def grayscale_rule_applies_to_output(
        rule: GrayscaleMaskRule, output_name: Optional[str]
    ) -> bool:
        """Check whether a rule targets this output or all outputs."""
        target = rule.target_output_name.strip()
        if output_name is None:
            return True
        return target == "" or target == "All outputs" or target == output_name

    def build_grayscale_rule_mask(
        self,
        raw_arrays_by_name: Dict[str, np.ndarray],
        rule: GrayscaleMaskRule,
        rule_index: int,
    ) -> np.ndarray:
        """Select finite pixels satisfying one grayscale rule on its source map."""
        source_name = rule.source_name.strip()
        condition = normalize_grayscale_condition(rule.condition)

        if source_name == "":
            raise ValueError(f"Grayscale mask rule {rule_index} has no source file.")
        if source_name not in raw_arrays_by_name:
            raise ValueError(
                f"Grayscale mask rule {rule_index} uses unknown source file '{source_name}'."
            )

        source_array = raw_arrays_by_name[source_name]

        if condition in ("below", "above"):
            if rule.value_a.strip() == "":
                raise ValueError(f"Grayscale mask rule {rule_index} requires Value A.")
            a = parse_float_user_text(rule.value_a, "Grayscale mask Value A")

            return threshold_mask(source_array, condition, a)

        if condition in ("between", "outside"):
            if rule.value_a.strip() == "" or rule.value_b.strip() == "":
                raise ValueError(
                    f"Grayscale mask rule {rule_index} requires both Value A and Value B."
                )
            a = parse_float_user_text(rule.value_a, "Grayscale mask Value A")
            b = parse_float_user_text(rule.value_b, "Grayscale mask Value B")
            return threshold_mask(source_array, condition, a, b)

        raise ValueError(f"Grayscale mask rule {rule_index} uses unknown condition '{condition}'.")

    def _active_grayscale_rules(self, output_name: Optional[str]) -> list[GrayscaleMaskRule]:
        """Keep enabled rules in their original order for both masks and overlays."""
        settings = self.state.masking_and_noise_settings
        if not settings.enabled or not settings.grayscale_enabled:
            return []
        return [
            rule
            for rule in settings.grayscale_rules
            if rule.enabled and self.grayscale_rule_applies_to_output(rule, output_name)
        ]

    def build_combined_grayscale_mask(
        self,
        raw_arrays_by_name: Dict[str, np.ndarray],
        output_name: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Return the union of applicable masks or None when no rule applies."""
        active_rules = self._active_grayscale_rules(output_name)
        combined_mask = None

        for idx, rule in enumerate(active_rules, start=1):
            rule_mask = self.build_grayscale_rule_mask(raw_arrays_by_name, rule, idx)

            if combined_mask is None:
                combined_mask = np.array(rule_mask, copy=True)
            else:
                if rule_mask.shape != combined_mask.shape:
                    raise ValueError(
                        f"Grayscale mask rule {idx} has shape {rule_mask.shape}, "
                        f"but previous grayscale mask rules use shape {combined_mask.shape}."
                    )
                combined_mask |= rule_mask

        return combined_mask

    def build_grayscale_mask_layers(
        self,
        raw_arrays_by_name: Dict[str, np.ndarray],
        output_name: Optional[str] = None,
    ) -> List[Tuple[np.ndarray, str]]:
        """Pair each applicable mask with its display colour in rule order."""
        active_rules = self._active_grayscale_rules(output_name)
        layers = []
        for idx, rule in enumerate(active_rules, start=1):
            rule_mask = self.build_grayscale_rule_mask(raw_arrays_by_name, rule, idx)
            layers.append((rule_mask, rule.color.strip() or "white"))

        return layers

    @staticmethod
    def get_visible_finite_values(
        array: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Extract finite values outside the supplied display mask."""
        if mask is not None and mask.shape != array.shape:
            raise ValueError(f"Mask shape {mask.shape} does not match data shape {array.shape}.")

        visible = array if mask is None else array[~mask]
        return visible[np.isfinite(visible)]
