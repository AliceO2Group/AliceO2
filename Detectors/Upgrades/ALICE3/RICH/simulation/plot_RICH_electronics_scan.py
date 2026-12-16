#!/usr/bin/env python3
"""Plot the single-channel response calibration (total DCR in MHz per SiPM)."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv');p.add_argument('--output',default='electronics_scan_plots');p.add_argument('--png',action='store_true');a=p.parse_args()
    v=np.genfromtxt(a.csv,names=True,delimiter=',');v=np.atleast_1d(v);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rates=np.unique(v['dcrMHzPerSiPM']);widths=np.unique(v['gateWidthNs']);ext='png' if a.png else 'pdf'
    fields={'signalEfficiency':'Signal timestamp efficiency','discriminatorLoss':'Discriminator loss fraction','tdcLoss':'TDC loss fraction','vetoLoss':'Trigger veto fraction','gateLoss':'Acquisition loss fraction','meanNoisePulses':'Mean noise pulses per gate','noiseProbability':'Probability of at least one noise pulse','discriminatorHighAtSignal':'Discriminator high fraction at signal','allTdcBusyAtSignal':'All TDCs busy fraction at signal'}
    for key,label in fields.items():
        fig,ax=plt.subplots(figsize=(8,7))
        for w in widths:
            x=v[v['gateWidthNs']==w];idx=np.argsort(x['dcrMHzPerSiPM']);x=x[idx]
            if key=='signalEfficiency':ax.errorbar(x['dcrMHzPerSiPM'],x[key],yerr=x['signalEfficiencyError'],marker='o',label=f'{w:g} ns')
            else:ax.plot(x['dcrMHzPerSiPM'],x[key],marker='o',label=f'{w:g} ns')
        ax.set(xlabel='Total DCR per SiPM [MHz]',ylabel=label);ax.legend(title='Acquisition width');ax.grid(alpha=.3);ax.tick_params(labelsize=12);ax.xaxis.label.set_size(16);ax.yaxis.label.set_size(16);fig.tight_layout();fig.savefig(out/f'{key}.{ext}');plt.close(fig)
        z=np.full((len(widths),len(rates)),np.nan)
        for row in v:z[np.searchsorted(widths,row['gateWidthNs']),np.searchsorted(rates,row['dcrMHzPerSiPM'])]=row[key]
        fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(z,aspect='auto',origin='lower',interpolation='nearest');ax.set_xticks(np.arange(len(rates)),[f'{x:g}' for x in rates],rotation=45);ax.set_yticks(np.arange(len(widths)),[f'{x:g}' for x in widths]);ax.set(xlabel='Total DCR per SiPM [MHz]',ylabel='Acquisition width [ns]');fig.colorbar(im,ax=ax,label=label);fig.tight_layout();fig.savefig(out/f'map_{key}.{ext}');plt.close(fig)
if __name__=='__main__':main()
