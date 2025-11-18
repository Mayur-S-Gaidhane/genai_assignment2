import os, pandas as pd, matplotlib.pyplot as plt
def plot_all(results_dir='results'):
    os.makedirs(os.path.join(results_dir,'plots'), exist_ok=True)
    bfile = os.path.join(results_dir,'baseline_metrics.csv')
    dfile = os.path.join(results_dir,'deletion_results.csv')
    if not os.path.exists(bfile):
        print('No baseline file'); return
    dfb = pd.read_csv(bfile)
    if not os.path.exists(dfile):
        print('No deletion file'); return
    dfd = pd.read_csv(dfile)

    # Fig-1
    plt.figure(); plt.plot(dfd['frac']*100, dfd['naive_acc'], marker='o', label='Naive'); plt.plot(dfd['frac']*100, dfd['sisa_acc'], marker='o', label='SISA'); plt.xlabel('% deleted'); plt.ylabel('Test accuracy'); plt.legend(); plt.grid(True); plt.title('Test Accuracy vs % deleted'); plt.savefig(os.path.join(results_dir,'plots','fig1_accuracy_vs_deleted.png'))

    # Fig-2
    timesaved = (dfd['naive_time'] - dfd['sisa_time']) / dfd['naive_time']
    plt.figure(); plt.plot(dfd['frac']*100, timesaved, marker='o'); plt.xlabel('% deleted'); plt.ylabel('Time saved fraction'); plt.grid(True); plt.title('Time Saved vs % deleted'); plt.savefig(os.path.join(results_dir,'plots','fig2_time_saved.png'))

    # Fig-3
    plt.figure(); plt.plot(dfd['frac']*100, dfd['mia_naive'], marker='o', label='Naive'); plt.plot(dfd['frac']*100, dfd['mia_sisa'], marker='o', label='SISA'); plt.xlabel('% deleted'); plt.ylabel('MIA AUC'); plt.legend(); plt.grid(True); plt.title('MIA AUC Comparison'); plt.savefig(os.path.join(results_dir,'plots','fig3_mia_auc.png'))

    # Table-1
    tfile = os.path.join(results_dir,'plots','table1_k_s_layout.csv')
    dfd[['frac','n_deleted','fraction_retrained','naive_time','sisa_time']].to_csv(tfile, index=False)
    print('Saved plots to', os.path.join(results_dir,'plots'))

if __name__=='__main__':
    plot_all()
