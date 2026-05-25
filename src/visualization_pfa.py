import numpy as np
import matplotlib.pyplot as plt


def plot_pfa_interpretability(pfa):
    coef = pfa.model.coef_[0]
    n_skills = len(pfa._skill_encoder.classes_)
    skill_names = pfa._skill_encoder.classes_

    beta  = coef[0:n_skills]
    gamma = coef[n_skills:2*n_skills]
    rho   = coef[2*n_skills:3*n_skills]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    order = np.argsort(beta)
    axes[0].barh(skill_names[order[:10]], beta[order[:10]], color='#e74c3c', label='hard')
    axes[0].barh(skill_names[order[-10:]], beta[order[-10:]], color='#2ecc71', label='easy')
    axes[0].set_title('β : Baseline difficulty per skill')
    axes[0].axvline(0, color='black', linewidth=0.8)
    axes[0].legend()

    order_g = np.argsort(gamma)[-10:]
    axes[1].barh(skill_names[order_g], gamma[order_g], color='#3498db')
    axes[1].set_title('γ : Learning rate (correct responses)\nSkills where correct practice helps the most')

    order_r = np.argsort(rho)
    axes[2].barh(skill_names[order_r[:5]], rho[order_r[:5]], color='#e74c3c', label='errors hurt')
    axes[2].barh(skill_names[order_r[-5:]], rho[order_r[-5:]], color='#f39c12', label='errors help')
    axes[2].set_title('ρ : Learning rate (incorrect responses)\nSkills where errors still help')
    axes[2].axvline(0, color='black', linewidth=0.8)
    axes[2].legend()

    plt.tight_layout()
    plt.show()

    print('\n=== PFA Interpretation Summary ===')
    print(f'\nEasiest skill  : {skill_names[np.argmax(beta)]}  (β={beta.max():.3f})')
    print(f'Hardest skill  : {skill_names[np.argmin(beta)]}  (β={beta.min():.3f})')
    print(f'Highest γ      : {skill_names[np.argmax(gamma)]}  (γ={gamma.max():.3f})')
    print(f'Highest ρ      : {skill_names[np.argmax(rho)]}  (ρ={rho.max():.3f})')
    print(f'Skills where errors hurt : {(rho < 0).sum()} out of {n_skills}')
