#!/usr/bin/env python3
"""Plot time-resolved digitization diagnostics from primitive ROOT trees/branches.
The original debug_RICH_digitization.sh remains the legacy four-mode validator.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    import uproot
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('--output',default='readout_debug');p.add_argument('--gas-reconstruction');p.add_argument('--time-min',type=float,default=-5.);p.add_argument('--time-max',type=float,default=30.);p.add_argument('--bins',type=int,default=200);p.add_argument('--max-events',type=int,default=0);p.add_argument('--png',action='store_true');a=p.parse_args()
    if a.time_min>=a.time_max or a.bins<=0 or a.max_events<0:raise ValueError('Invalid plot range or limit')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);ext='png' if a.png else 'pdf'
    def plot(name,x,y,xlab,ylab,kind='line'):
        fig,ax=plt.subplots(figsize=(9,7));
        if kind=='hist': ax.hist(x,bins=a.bins,range=(a.time_min,a.time_max),histtype='step',linewidth=2)
        else: ax.plot(x,y,linewidth=2,marker='.' if kind=='points' else None)
        ax.set(xlabel=xlab,ylabel=ylab);ax.xaxis.label.set_size(18);ax.yaxis.label.set_size(18);ax.tick_params(labelsize=14);ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/f'{name}.{ext}');plt.close(fig)
    with uproot.open(a.input) as f:
        if 'RCHReadoutSummary' not in f:raise ValueError('Not an advanced readout file; use legacy digitization debug')
        summary={k:int(v[0]) for k,v in f['RCHReadoutSummary'].arrays(library='np').items()};summary['configuration']=str(f['RCHDigitizerConfig'].member('fTitle'))
        cfg=f['RCHReadoutModules'].arrays(library='np');m=cfg['module'];c=cfg['centreNs'];w=cfg['gateWidthNs'];
        plot('gate_centre',m,c,'Module index','Gate centre relative to collision [ns]');plot('gate_width',m,w,'Module index','Gate width [ns]');plot('sptr',m,1000*cfg['sptrNs'],'Module index','SPTR [ps]');plot('dcr',m,cfg['dcrMHzPerSiPM'] if 'dcrMHzPerSiPM' in cfg else cfg['dcrMHzMm2'],'Module index','Total DCR per SiPM [MHz]' if 'dcrMHzPerSiPM' in cfg else 'Legacy DCR [MHz/mm²]')
        if 'triggerWidthNs' in cfg:
            plot('trigger_width',m,cfg['triggerWidthNs'],'Module index','Electronics trigger width [ns]');plot('trigger_centre',m,cfg['triggerCentreNs'],'Module index','Electronics trigger centre [ns]')
        if 'RCHElectronicsLosses' in f:
            loss=f['RCHElectronicsLosses'].arrays(library='np');geometry=f['RCHModules'].arrays(['module','ring','tile'],library='np')
            lookup={int(k):(int(r),int(t)) for k,r,t in zip(geometry['module'],geometry['ring'],geometry['tile'])}
            summary['electronics_primary_outcomes']={k:int(np.sum(v)) for k,v in loss.items() if k!='module'}
            for kind in ('signal','dark'):
                denom=loss[kind];total=sum(loss[kind+x] for x in ('Recorded','Merged','NoEdge','TdcLost','Veto'))
                if not np.array_equal(total,denom):raise ValueError('Electronics primary outcome accounting disagrees by module')
                for name,num in [('timestamp_efficiency',loss[kind+'Recorded']),('discriminator_loss',loss[kind+'Merged']+loss[kind+'NoEdge']),('tdc_loss',loss[kind+'TdcLost']),('veto_loss',loss[kind+'Veto'])]:
                    frac=np.divide(num,denom,out=np.full(len(denom),np.nan),where=denom>0);plot(kind+'_'+name,loss['module'],frac,'Module index',name.replace('_',' '))
                    rings=sorted(set(r for r,t in lookup.values()));tiles=sorted(set(t for r,t in lookup.values()));z=np.full((len(rings),len(tiles)),np.nan)
                    for mod,val in zip(loss['module'],frac):
                        r,t=lookup[int(mod)];z[rings.index(r),tiles.index(t)]=val
                    fig,ax=plt.subplots(figsize=(11,6));im=ax.imshow(z,origin='lower',aspect='auto',vmin=0,vmax=1);ax.set_xticks(np.arange(len(tiles))[::max(1,len(tiles)//11)],tiles[::max(1,len(tiles)//11)]);ax.set_yticks(np.arange(len(rings)),rings);ax.set(xlabel='Azimuthal tile',ylabel='Polar ring');fig.colorbar(im,ax=ax,label=(kind+' '+name).replace('_',' '));fig.tight_layout();fig.savefig(out/f'map_{kind}_{name}.{ext}');plt.close(fig)
        times=f['RCHCollisionTimes']['timeNs'].array(library='np');stats=f['RCHDigitizationStats'].arrays(['event','accepted','digits'],library='np',entry_stop=a.max_events or None);plot('acquired_per_event',stats['event'],stats['digits'],'Collision index','Acquired pulse copies');plot('signal_contributions_per_event',stats['event'],stats['accepted'],'Collision index','Signal contributions before busy/gate')
        # Read only STL vectors of primitives; no O2 custom classes or ROOT bindings.
        t=f['o2sim'];ids=t['RCHPulseID'].array(library='ak',entry_stop=a.max_events or None);dark=t['RCHDarkCount'].array(library='ak',entry_stop=a.max_events or None)
        import awkward as ak
        counts=ak.to_numpy(ak.num(ids));noise=ak.to_numpy(ak.sum(dark,axis=1));pure=ak.to_numpy(ak.sum(dark>0,axis=1));plot('dark_contributions_per_event',np.arange(len(noise)),noise,'Collision index','Acquired dark contributions');plot('pulses_with_dark_per_event',np.arange(len(pure)),pure,'Collision index','Acquired pulses containing dark contributions');
        allids=ak.to_numpy(ak.flatten(ids));summary['checked_copies']=int(len(allids));summary['checked_unique_pulses']=int(len(np.unique(allids)));summary['checked_reused_copies']=summary['checked_copies']-summary['checked_unique_pulses'];summary['checked_dark_contributions']=int(np.sum(noise));
        if not np.array_equal(counts,stats['digits']):raise ValueError('Acquired pulse-vector sizes disagree with digit statistics')
        if len(times)>1 and np.any(np.diff(times)>0):plot('collision_spacing',times[1:]-times[:-1],None,'Collision interval [ns]','Entries','hist')
        if 'RCHReadoutPulses' in f:
            pulses=f['RCHReadoutPulses'].arrays(['frameEvent','module','timeNs','trueTimeNs','busyUntilNs','dark','charge'],library='np');dt=pulses['timeNs']-pulses['trueTimeNs'];plot('pulse_jitter',dt,None,'Measured - physical time [ns]','Pulses','hist');plot('pulse_high_duration',pulses['busyUntilNs']-pulses['trueTimeNs'],None,'Discriminator high duration [ns] (legacy files: busy duration)','Pulses','hist');
            if len(pulses['module']):
                occupancy=np.bincount(pulses['module'],minlength=len(m));plot('physical_pulses_by_module',m,occupancy,'Module index','Physical output pulses');
            summary['stream_rows']=len(dt)
        if 'RCHReadoutBusyIntervals' in f:
            b=f['RCHReadoutBusyIntervals'].arrays(['startNs','endNs','reason'],library='np')
            for reason,name in [(1,'discriminator_high'),(2,'all_tdc_busy')]:
                x=(b['endNs']-b['startNs'])[b['reason']==reason]
                fig,ax=plt.subplots(figsize=(8,7));ax.hist(x,bins=a.bins,histtype='step',linewidth=2);ax.set(xlabel=name.replace('_',' ')+' duration [ns]',ylabel='Intervals');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/f'{name}_duration.{ext}');plt.close(fig)
    if a.gas_reconstruction:
        with uproot.open(a.gas_reconstruction) as f:
            t=f['tracks'];
            for name in ('activeFraction','availableFraction','busyFraction','acquisitionFraction'):
                if name in t:
                    v=t[name].array(library='np');plot(name,np.arange(5),np.nanmean(v,axis=0),'Annulus index','Mean '+name,'points')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
