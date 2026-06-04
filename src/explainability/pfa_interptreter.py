from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.gridspec import SubplotSpec
    from matplotlib.patches import Rectangle
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression


import csv
from pathlib import Path

def _load_topic_names(csv_path: str | Path) -> dict[int, str]:
    mapping = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                tid = int(float(row["topic_id"]))
                name = row["name"].strip() or row["german_name"].strip()
                if name:
                    mapping[tid] = name
            except (ValueError, KeyError):
                pass
    return mapping

_TOPICS_CSV = Path(__file__).parents[3] / "Lernnavi" / "topics_translated.csv"
TOPIC_NAMES: dict[int, str] = _load_topic_names(_TOPICS_CSV) if _TOPICS_CSV.exists() else {}


class PFAInterpreter:
    """Unified interpreter for PFA and R-PFA models."""

    # Model type detection
    MODEL_TYPES: ClassVar[dict[str, list[str]]] = {
        "PFA": ["success_before", "failures_before"],
        "R-PFA": ["T", "R"],
        "R-PFA-EXTENDED": ["T", "R_success", "R_failure"],
    }

    # Descriptive labels for features
    LABELS: ClassVar[dict[str, dict[str, str]]] = {
        "success_before": {
            "short": "gamma", "long": "Past Successes", "icon": "+",
        },
        "failures_before": {
            "short": "rho", "long": "Past Failures", "icon": "-",
        },
        "T": {"short": "T", "long": "Attempt Count", "icon": "T"},
        "R": {"short": "R", "long": "Weighted Performance", "icon": "R"},
        "R_success": {
            "short": "R_s", "long": "Weighted Successes", "icon": "R+",
        },
        "R_failure": {
            "short": "R_f", "long": "Weighted Failures", "icon": "R-",
        },
    }

    def __init__(
        self,
        model: LogisticRegression,
        encoder: ColumnTransformer,
        model_name: str,
    ) -> None:
        """Initialize the interpreter.

        Args:
            model: Trained logistic regression model.
            encoder: Fitted ColumnTransformer with feature names.
            model_name: Name of the model (e.g., "PFA", "R-PFA").
        """
        self.model = model
        self.encoder = encoder
        self.model_name = model_name
        self._coef_map: dict[str, float] | None = None
        self._model_type: str | None = None

    def interpret(self) -> None:
        """Main entry point for model interpretation."""
        print(f"CSV path: {_TOPICS_CSV}")
        print(f"CSV exists: {_TOPICS_CSV.exists()}")
        print(f"TOPIC_NAMES loaded: {len(TOPIC_NAMES)} entries")
        self._extract_coefficients()
        self._detect_model_type()

        # Create figure with proper sizing
        fig = plt.figure(figsize=(18, 8))
        gs = fig.add_gridspec(1, 2, width_ratios=[2, 1], wspace=0.3)

        # Plot components side by side
        self._plot_skill_difficulties(fig, gs[0, 0])
        self._plot_learning_dynamics(fig, gs[0, 1])

        plt.suptitle(
            f"{self.model_name} Model Interpretation",
            fontsize=14,
            fontweight="bold",
        )
        plt.show()

        # Print the interpretation summary (no longer drawn on the figure)
        self._print_interpretation_summary()

        # Print detailed summary
        self._print_detailed_summary()

    def _extract_coefficients(self) -> None:
        """Extract and store coefficients from the trained model."""
        coef = self.model.coef_[0]
        feature_names = self.encoder.get_feature_names_out()
        self._coef_map = dict(zip(feature_names, coef, strict=False))

    def _detect_model_type(self) -> None:
        """Detect which model type we're interpreting."""
        if self._coef_map is None:
            self._model_type = "UNKNOWN"
            return

        numeric_keys = {
            k.replace("num__", "")
            for k in self._coef_map
            if "num__" in k
        }

        for model_type, required_features in self.MODEL_TYPES.items():
            if all(f in numeric_keys for f in required_features):
                self._model_type = model_type
                break
        else:
            self._model_type = "CUSTOM"
    # Méthode à ajouter dans la classe PFAInterpreter
    def _skill_label(self, raw_id: str, max_len: int = 32) -> str:
        """Convert a raw skill ID string (e.g. '952.0') to a readable name."""
        try:
            tid = int(float(raw_id))
        except (ValueError, TypeError):
            return raw_id
        name = TOPIC_NAMES.get(tid, raw_id)  # fallback: affiche l'ID brut si inconnu
        return name[:max_len] if len(name) > max_len else name

    def _get_skill_coefficients(
        self,
    ) -> tuple[list[str], np.ndarray]:
        if self._coef_map is None:
            return [], np.array([])

        skill_items = {
            k.replace("cat__skill_id_", ""): v
            for k, v in self._coef_map.items()
            if "skill_id" in k
        }

        skills = list(skill_items.keys())
        coefficients = np.array(list(skill_items.values()))

        sort_idx = np.argsort(coefficients)
        sorted_skills = [skills[i] for i in sort_idx]

        # Map numeric IDs to readable names
        sorted_skills = [self._skill_label(s) for s in sorted_skills]

        return sorted_skills, coefficients[sort_idx]

    def _get_numeric_coefficients(self) -> dict[str, float]:
        """Extract numeric feature coefficients."""
        if self._coef_map is None:
            return {}

        return {
            k.replace("num__", ""): v
            for k, v in self._coef_map.items()
            if "num__" in k
        }

    def _plot_skill_difficulties(
        self, fig: Figure, grid_spec: SubplotSpec,
    ) -> None:
        """Create horizontal bar chart for skill difficulty coefficients."""
        skills, coefficients = self._get_skill_coefficients()

        if len(skills) == 0:
            print("No skill coefficients found in the model.")
            return

        # Select top 15 hardest and easiest for display
        n_show = min(15, len(skills) // 2)
        hardest = skills[-n_show:][::-1]
        easiest = skills[:n_show]
        hardest_coefs = coefficients[-n_show:][::-1]
        easiest_coefs = coefficients[:n_show]

        # Prepare for plotting
        all_skills = hardest + easiest
        all_coefs = np.concatenate([hardest_coefs, easiest_coefs])
        colors = ["#e74c3c"] * len(hardest) + ["#2ecc71"] * len(easiest)

        ax = fig.add_subplot(grid_spec)

        # Plot horizontal bars
        bars = ax.barh(all_skills, all_coefs, color=colors, height=0.6)

        # Add value labels
        for bar, val in zip(bars, all_coefs, strict=False):
            self._add_bar_label(ax, bar, val)

        # Formatting
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(
            "Skill Difficulty Coefficients (beta)\nMore negative = harder",
            fontsize=12,
        )
        ax.set_xlabel("Coefficient Value", fontsize=10)
        ax.set_ylabel("Skill", fontsize=10)

        # Add legend
        legend_elements = [
            Patch(facecolor="#e74c3c", label="Hardest skills"),
            Patch(facecolor="#2ecc71", label="Easiest skills"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    def _add_bar_label(self, ax: Axes, bar: Rectangle, val: float) -> None:
        """Add value label to a bar."""
        offset = 0.02 if val >= 0 else -0.02
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            ha=ha,
            fontsize=8,
        )

    def _plot_learning_dynamics(
        self, fig: Figure, grid_spec: SubplotSpec,
    ) -> None:
        """Plot learning dynamics coefficients based on model type."""
        numeric_coefs = self._get_numeric_coefficients()

        if not numeric_coefs:
            print("No numeric coefficients found.")
            return

        ax = fig.add_subplot(grid_spec)

        if self._model_type == "PFA":
            self._plot_pfa_dynamics(ax, numeric_coefs)
        elif self._model_type in ["R-PFA", "R-PFA-EXTENDED"]:
            self._plot_rpfa_dynamics(ax, numeric_coefs)
        else:
            self._plot_generic_dynamics(ax, numeric_coefs)

    def _plot_pfa_dynamics(
        self, ax: Axes, coefs: dict[str, float],
    ) -> None:
        """Plot PFA-specific learning dynamics."""
        gamma = coefs.get("success_before", 0.0)
        rho = coefs.get("failures_before", 0.0)

        x = np.arange(2)
        values = [gamma, rho]
        colors = [
            "#3498db" if gamma > 0 else "#e74c3c",
            "#2ecc71" if rho < 0 else "#e74c3c",
        ]
        labels = ["gamma (Successes)", "rho (Failures)"]

        bars = ax.bar(x, values, width=0.4, color=colors)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_title("Learning Dynamics - PFA Model", fontsize=12)
        ax.set_ylabel("Coefficient Value", fontsize=10)

        # Add value labels and interpretation
        for bar, val, label in zip(bars, values, labels, strict=False):
            self._add_numeric_label(ax, bar, val)
            self._add_pfa_interpretation(ax, bar, val, label, values)

    def _add_numeric_label(
        self, ax: Axes, bar: Rectangle, val: float,
    ) -> None:
        """Add numeric label to a bar."""
        offset = 0.02 if val >= 0 else -0.02
        va = "bottom" if val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:.3f}",
            ha="center",
            va=va,
            fontsize=10,
        )

    def _add_pfa_interpretation(
        self,
        ax: Axes,
        bar: Rectangle,
        val: float,
        label: str,
        all_values: list[float],
    ) -> None:
        """Add interpretation text below PFA bars."""
        if "Successes" in label:
            if val > 0:
                text = "+ correct -> higher probability"
            else:
                text = "+ correct -> lower probability"
        elif val < 0:
            text = "- incorrect -> lower probability"
        else:
            text = "- incorrect -> higher probability"

        y_pos = -0.15 * abs(max(all_values))
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            text,
            ha="center",
            fontsize=8,
            style="italic",
        )

    def _plot_rpfa_dynamics(
        self, ax: Axes, coefs: dict[str, float],
    ) -> None:
        """Plot R-PFA-specific learning dynamics."""
        # Define order for display
        if "T" in coefs and "R" in coefs:
            order = ["T", "R"]
        elif "T" in coefs and "R_success" in coefs and "R_failure" in coefs:
            order = ["T", "R_success", "R_failure"]
        else:
            order = sorted(coefs.keys())

        values = [coefs[k] for k in order if k in coefs]
        labels = [
            self.LABELS.get(k, {}).get("long", k) for k in order if k in coefs
        ]
        colors = ["#3498db" if v > 0 else "#e74c3c" for v in values]

        x = np.arange(len(values))
        bars = ax.bar(x, values, width=0.5, color=colors)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_title("Learning Dynamics - R-PFA Model", fontsize=12)
        ax.set_ylabel("Coefficient Value", fontsize=10)

        # Add value labels
        for bar, val in zip(bars, values, strict=False):
            self._add_numeric_label(ax, bar, val)

    def _plot_generic_dynamics(
        self, ax: Axes, coefs: dict[str, float],
    ) -> None:
        """Generic plot for any numeric coefficients."""
        names = sorted(coefs.keys())
        values = [coefs[n] for n in names]
        colors = ["#3498db" if v > 0 else "#e74c3c" for v in values]

        x = np.arange(len(names))
        bars = ax.bar(x, values, width=0.5, color=colors)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right")
        ax.set_title("Learning Dynamics Coefficients", fontsize=12)
        ax.set_ylabel("Coefficient Value", fontsize=10)

        for bar, val in zip(bars, values, strict=False):
            self._add_numeric_label(ax, bar, val)

    def _print_interpretation_summary(self) -> None:
        numeric_coefs = self._get_numeric_coefficients()
        skills, skill_coefs = self._get_skill_coefficients()

        # Build summary text
        summary_lines = self._build_summary_text(numeric_coefs, skills, skill_coefs)

        print("\n".join(summary_lines))

    def _build_summary_text(
        self,
        numeric_coefs: dict[str, float],
        skills: list[str],
        skill_coefs: np.ndarray,
    ) -> list[str]:
        """Build the summary text lines."""
        lines = []
        lines.append("INTERPRETATION SUMMARY")
        lines.append("=" * 35)

        # Skill insights
        if len(skill_coefs) > 0:
            hardest_idx = int(np.argmin(skill_coefs))
            easiest_idx = int(np.argmax(skill_coefs))
            lines.append("\nSKILL INSIGHTS:")
            lines.append(f"  Hardest skill: {skills[hardest_idx][:30]}")
            lines.append(f"  Easiest skill: {skills[easiest_idx][:30]}")
            diff_range = float(skill_coefs.max() - skill_coefs.min())
            lines.append(f"  Difficulty range: {diff_range:.3f}")

        # Model-specific insights
        model_type = self._model_type or "UNKNOWN"
        lines.append(f"\n{model_type} MODEL INSIGHTS:")

        if model_type == "PFA":
            self._add_pfa_insights(lines, numeric_coefs)
        elif model_type in ["R-PFA", "R-PFA-EXTENDED"]:
            self._add_rpfa_insights(lines, numeric_coefs)

        return lines

    def _add_pfa_insights(
        self, lines: list[str], coefs: dict[str, float],
    ) -> None:
        """Add PFA-specific insights to summary."""
        gamma = coefs.get("success_before", 0.0)
        rho = coefs.get("failures_before", 0.0)

        lines.append(f"  Success effect (gamma): {gamma:+.3f}")
        effect = "Increases" if gamma > 0 else "Decreases"
        lines.append(f"    -> {effect} success probability")
        lines.append(f"  Failure effect (rho): {rho:+.3f}")
        effect = "Decreases" if rho < 0 else "Increases"
        lines.append(f"    -> {effect} success probability")

        if gamma > abs(rho):
            lines.append("  Successes have stronger impact than failures")
        else:
            lines.append("  Failures have stronger impact than successes")

    def _add_rpfa_insights(
        self, lines: list[str], coefs: dict[str, float],
    ) -> None:
        """Add R-PFA-specific insights to summary."""
        for name, value in coefs.items():
            label = self.LABELS.get(name, {}).get("long", name)
            lines.append(f"  {label}: {value:+.3f}")

        if "T" in coefs:
            t_val = coefs["T"]
            effect = "Positive" if t_val > 0 else "Negative"
            learn = "learn from" if t_val > 0 else "do not benefit from"
            lines.append(
                f"  Attempt effect: {effect} - Students {learn} "
                "repeated attempts",
            )

        if "R" in coefs:
            r_val = coefs["R"]
            effect = "Positive" if r_val > 0 else "Negative"
            outcome = "successes help" if r_val > 0 else "failures hurt"
            lines.append(
                f"  Recent performance effect: {effect} - "
                f"Recent {outcome}",
            )

    def _print_detailed_summary(self) -> None:
        """Print detailed interpretation summary to console."""
        numeric_coefs = self._get_numeric_coefficients()
        skills, skill_coefs = self._get_skill_coefficients()

        print("\n" + "=" * 60)
        print(f"{self.model_name} MODEL INTERPRETATION - DETAILED SUMMARY")
        print("=" * 60)

        self._print_skill_analysis(skills, skill_coefs)
        self._print_learning_analysis(numeric_coefs)

        print("\n" + "=" * 60 + "\n")

    def _print_skill_analysis(
        self, skills: list[str], skill_coefs: np.ndarray,
    ) -> None:
        """Print skill difficulty analysis."""
        if len(skill_coefs) == 0:
            return

        hardest_idx = int(np.argmin(skill_coefs))
        easiest_idx = int(np.argmax(skill_coefs))

        print("\n1. SKILL DIFFICULTY ANALYSIS")
        print(f"   - Hardest skill: {skills[hardest_idx]} "
              f"(beta = {skill_coefs[hardest_idx]:.3f})")
        print(f"   - Easiest skill: {skills[easiest_idx]} "
              f"(beta = {skill_coefs[easiest_idx]:.3f})")
        diff_range = float(skill_coefs.max() - skill_coefs.min())
        print(f"   - Difficulty range: {diff_range:.3f}")
        print("   - Skills with negative beta are harder "
              "(require more practice)")

    def _print_learning_analysis(
        self, numeric_coefs: dict[str, float],
    ) -> None:
        """Print learning dynamics analysis."""
        print("\n2. LEARNING DYNAMICS ANALYSIS")

        model_type = self._model_type
        if model_type == "PFA":
            self._print_pfa_analysis(numeric_coefs)
        elif model_type in ["R-PFA", "R-PFA-EXTENDED"]:
            self._print_rpfa_analysis(numeric_coefs)
        else:
            print("   Unknown model type - cannot provide detailed analysis")

    def _print_pfa_analysis(self, coefs: dict[str, float]) -> None:
        """Print PFA-specific learning analysis."""
        gamma = coefs.get("success_before", 0.0)
        rho = coefs.get("failures_before", 0.0)

        print(f"   - Success effect (gamma): {gamma:+.4f}")
        effect = "increases" if gamma > 0 else "decreases"
        print(f"     Interpretation: Each correct answer {effect} "
              f"the probability of future success by {abs(gamma):.4f}")

        print(f"   - Failure effect (rho): {rho:+.4f}")
        effect = "decreases" if rho < 0 else "increases"
        print(f"     Interpretation: Each incorrect answer {effect} "
              f"the probability of future success by {abs(rho):.4f}")

        print("\n3. LEARNING BALANCE")
        if gamma > abs(rho):
            print("   - Successes have a stronger impact on learning "
                  "than failures")
            print("   - Students benefit more from correct answers "
                  "than they are penalized by mistakes")
        else:
            print("   - Failures have a stronger impact on learning "
                  "than successes")
            print("   - Students are more sensitive to incorrect answers")

    def _print_rpfa_analysis(self, coefs: dict[str, float]) -> None:
        """Print R-PFA-specific learning analysis."""
        print("   Model Type: R-PFA (Recent Performance Factors Analysis)")
        print("   - Uses exponentially weighted averages to capture "
              "recency effects")

        for name, value in coefs.items():
            label = self.LABELS.get(name, {}).get("long", name)
            print(f"   - {label}: {value:+.4f}")

        if "T" in coefs:
            t_val = coefs["T"]
            print("\n   Attempt Count Analysis:")
            print(f"   - T coefficient: {t_val:+.4f}")
            if t_val > 0:
                print("     -> Students learn from repeated practice attempts")
            else:
                print("     -> Repeated attempts do not improve performance "
                      "(possible fatigue or difficulty effect)")

        if "R" in coefs:
            r_val = coefs["R"]
            print("\n   Recent Performance Analysis:")
            print(f"   - R coefficient: {r_val:+.4f}")
            if r_val > 0:
                print("     -> Recent correct answers strongly predict "
                      "future success")
            else:
                print("     -> Recent performance is negatively correlated "
                      "with future success")
