import matplotlib.pyplot as plt


def plot_bkt_interpretability(bkt):
    df_params = bkt.model.params().reset_index()
    df_params.columns = ['skill', 'param', 'class', 'value']
    df_params = df_params[df_params['class'] == 'default']

    prior   = df_params[df_params['param'] == 'prior'].set_index('skill')['value']
    learns  = df_params[df_params['param'] == 'learns'].set_index('skill')['value']
    guesses = df_params[df_params['param'] == 'guesses'].set_index('skill')['value']
    slips   = df_params[df_params['param'] == 'slips'].set_index('skill')['value']

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    order = prior.sort_values()
    axes[0,0].barh(order.index[-10:], order.values[-10:], color='#2ecc71', label='easy')
    axes[0,0].barh(order.index[:10],  order.values[:10],  color='#e74c3c', label='hard')
    axes[0,0].set_title('P(L0) : Initial mastery probability')
    axes[0,0].legend()

    order = learns.sort_values()[-15:]
    axes[0,1].barh(order.index, order.values, color='#3498db')
    axes[0,1].set_title('P(T) : Learning rate\n(skills learned fastest)')

    order = guesses.sort_values()[-15:]
    axes[1,0].barh(order.index, order.values, color='#f39c12')
    axes[1,0].set_title('P(G) : Guess probability\n(skills most guessable)')

    order = slips.sort_values()[-15:]
    axes[1,1].barh(order.index, order.values, color='#e74c3c')
    axes[1,1].set_title('P(S) : Slip probability\n(skills most prone to errors despite mastery)')

    plt.tight_layout()
    plt.show()

    print('\n=== BKT Interpretation Summary ===')
    print(f'\nHighest initial mastery : {prior.idxmax()} (P(L0)={prior.max():.3f})')
    print(f'Lowest initial mastery  : {prior.idxmin()} (P(L0)={prior.min():.3f})')
    print(f'Fastest learning rate   : {learns.idxmax()} (P(T)={learns.max():.3f})')
    print(f'Slowest learning rate   : {learns.idxmin()} (P(T)={learns.min():.3f})')
    print(f'Most guessable skill    : {guesses.idxmax()} (P(G)={guesses.max():.3f})')
    print(f'Most slip-prone skill   : {slips.idxmax()} (P(S)={slips.max():.3f})')
