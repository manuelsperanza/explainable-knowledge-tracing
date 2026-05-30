
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


class BKTSimulator:
    def __init__(self) -> None:
        self.p_guess = 0.3
        self.p_slip = 0.1
        self.p_transit = 0.1
        self.p_init = 0.0
        self.rng = np.random.default_rng()

    def simulate_attempts(self, n_attempts: int = 20,
                ) -> tuple[list[float], list[int], list[float]]:
        p_mastery = self.p_init
        p_correct_history = []
        p_mastery_history = [p_mastery]
        responses = []

        for _ in range(n_attempts):
            p_correct = self._calculate_p_correct(p_mastery)
            p_correct_history.append(p_correct)

            correct = self._generate_response(p_correct)
            responses.append(1 if correct else 0)

            p_mastery = self._update_mastery(p_mastery, p_correct, correct=correct)
            p_mastery_history.append(p_mastery)

        return p_correct_history, responses, p_mastery_history

    def _calculate_p_correct(self, p_mastery: float) -> float:
        return p_mastery * (1 - self.p_slip) + (1 - p_mastery) * self.p_guess

    def _generate_response(self, p_correct: float) -> bool:
        return self.rng.random() < p_correct

    def _update_mastery(self, p_mastery: float, p_correct: float, *, correct: bool=False,
                        ) -> float:
        if correct:
            p_mastery_given = (1 - self.p_slip) * p_mastery / p_correct
        else:
            p_mastery_given = self.p_slip * p_mastery / (1 - p_correct)

        return p_mastery_given + (1 - p_mastery_given) * self.p_transit

    def simulate(self, n_attempts: int = 20) -> tuple[list[float], list[int]]:
        _, responses, p_mastery_hist = self.simulate_attempts(n_attempts)

        self._plot_trajectory(p_mastery_hist, responses)
        self._print_summary(n_attempts, responses, p_mastery_hist)

        return p_mastery_hist, responses

    def _plot_trajectory(self, p_mastery_hist: list[float], responses: list[int]) -> None:
        _, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        self._plot_mastery_evolution(ax1, p_mastery_hist)
        self._plot_responses(ax2, responses)

        plt.tight_layout()
        plt.show()

    def _plot_mastery_evolution(self, ax: Axes, p_mastery_hist: list[float]) -> None:
        attempts = list(range(len(p_mastery_hist)))

        ax.plot(attempts, p_mastery_hist, "b-o",
                linewidth=2.5, markersize=6, label="P(Mastery)")
        ax.fill_between(attempts, 0, p_mastery_hist, alpha=0.2, color="blue")
        ax.set_xlabel("Practice Attempt", fontsize=11, fontweight="bold")
        ax.set_ylabel("Probability of Mastery", fontsize=11, fontweight="bold")
        ax.set_title("BKT State Trajectory: Student Mastery Evolution",
                      fontsize=13, fontweight="bold")
        ax.set_ylim((0, 1))
        ax.grid(visible=True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=10)

    def _plot_responses(self, ax: Axes, responses: list[int]) -> None:
        colors = ["green" if r == 1 else "red" for r in responses]
        ax.bar(range(1, len(responses) + 1), responses, color=colors, alpha=0.7,
               edgecolor="black", linewidth=1.5)
        ax.set_xlabel("Practice Attempt", fontsize=11, fontweight="bold")
        ax.set_ylabel("Response", fontsize=11, fontweight="bold")
        ax.set_title("Student Responses (Green=Correct, Red=Incorrect)",
                     fontsize=13, fontweight="bold")
        ax.set_ylim((0, 1.2))
        ax.set_xticks(range(1, len(responses) + 1))
        ax.grid(visible=True, alpha=0.3, axis="y", linestyle="--")

    def _print_summary(self, n_attempts: int, responses: list[int],
                    p_mastery_hist: list[float]) -> None:
        correct_count = sum(responses)
        correct_pct = 100 * correct_count / n_attempts
        final_mastery = p_mastery_hist[-1]
        mastery_threshold = 0.95
        mastery_achieved = "Yes" if final_mastery > mastery_threshold else "No"

        print("\n" + "="*60)
        print("BKT STATE TRAJECTORY SIMULATION")
        print("="*60)
        print("Parameters:")
        print(f"  Initial P(Mastery)................... {self.p_init:.4f}")
        print(f"  Guess probability (p_g)............. {self.p_guess:.4f}")
        print(f"  Slip probability (p_s).............. {self.p_slip:.4f}")
        print(f"  Learning/Transit probability (p_t).. {self.p_transit:.4f}")
        print("\nResults:")
        print(f"  Total attempts....................... {n_attempts}")
        print(f"  Correct responses.................... {correct_count} "
              f"({correct_pct:.1f}%)")
        print(f"  Final P(Mastery)..................... {final_mastery:.4f}")
        print(f"  Mastery achieved (P > {mastery_threshold})......... "
              f"{mastery_achieved}")
        print("="*60 + "\n")
