import os, pandas as pd
def collect_results(results_dir='results'):
    files = [f for f in os.listdir(results_dir) if f.endswith('.csv')]
    for f in files:
        print('---',f,'---')
        print(pd.read_csv(os.path.join(results_dir,f)).head())
if __name__=='__main__':
    collect_results()
