#!/usr/bin/env python3
"""Run paired ML validation using completed progressive scan cases, no new simulation."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import shlex

HERE=Path(__file__).resolve().parent

def need(ok,msg):
    if not ok: raise ValueError(msg)

def read_cases(scan,ref,final,modes="aerogel,gas,aerogelplusgas"):
    with (scan/'cases.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    cases=[]
    for role,idx in [('reference',ref),('electronics',final)]:
        matches=[r for r in rows if r['id']==idx]
        need(len(matches)==1,f'Expected exactly one completed case {idx}')
        r=matches[0]; name=r['name'];need(name and all(c.isalnum() or c in '_-' for c in name),'Invalid case name')
        if idx=='17': need(r['digit_key']=='trigger', 'Old case 17 uses case 12 electronics; run the updated scan')
        d=scan/f'{idx}_{name}'; need((d/'COMPLETE').is_file(),f'Incomplete case: {d}')
        for name in ('o2sim_recoRCH_aerogel.root','o2sim_recoRCH_gas.root','clusters.root','o2sim_Kine.root','o2sim_RCHTracksAerogel.root'):
            need((d/name).is_file() and (d/name).stat().st_size>0,f'Missing {d/name}')
        cases.append((role,idx,d))
    need(ref!=final,'Choose two different cases')
    if any(m in ('gas','aerogelplusgas') for m in modes.split(',')):
        sigmas=[]
        for _,_,d in cases:
            marker=d/'gas_timing.tsv'
            need(marker.is_file(),f'Missing gas timing provenance: {marker}; run updated reconstruction scan')
            fields=marker.read_text().split()
            need(len(fields)==2 and fields[1]=='combined' and float(fields[0])>0,f'Gas ML requires enabled combined timing: {d}')
            sigmas.append(float(fields[0]))
        need(sigmas[0]==sigmas[1],'Use the same gas timing Nsigma for both ML configurations')
    return cases

def partition(event_sets):
    ids=sorted(event_sets[0]);need(len(ids)>=2 and len(ids)==len(set(ids)) and all(sorted(x)==ids for x in event_sets),'Cases must cover the same unique reconstruction event IDs (at least two)')
    n=len(ids)//2
    return ids[:n],ids[n:]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan',nargs='?',default=None,help='Physics scan directory containing cases.tsv (or master scan root containing physics/)')
    p.add_argument('--output');p.add_argument('--plot-output');p.add_argument('--reference-case',default='20',choices=['04','05','06','07','20']);p.add_argument('--electronics-case',default='17',choices=['09','11','12','13','14','15','17','18','19']);p.add_argument('--modes',default='aerogel,gas,aerogelplusgas');p.add_argument('--jobs',type=int,default=4);p.add_argument('--estimators',type=int,default=250);p.add_argument('--depth',type=int,default=10);p.add_argument('--seed',type=int,default=7);p.add_argument('--theta-sigma',type=float,default=2);p.add_argument('--time-sigma',type=float,default=2);p.add_argument('--time-sigma-model',choices=['combined','sptr'],default='combined');p.add_argument('--timing-model',choices=['straight','optical'],default='straight');p.add_argument('--pmax',type=float,default=20);p.add_argument('--pbin',type=float,default=.2);p.add_argument('--threshold',type=float,default=.5);p.add_argument('--target-policy',choices=['auto','physical','aerogel-threshold','gas-threshold'],default='auto');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    scan=Path(a.scan or (os.environ.get('RICH_SIM_DIR','alice3_rich_test_generation').rstrip('/')+'_progressive_physics')).resolve()
    if not (scan/'cases.tsv').is_file() and (scan/'physics'/'cases.tsv').is_file():scan=scan/'physics'
    cases=read_cases(scan,a.reference_case,a.electronics_case,a.modes)
    modes=a.modes.split(',');need(len(modes)==len(set(modes)) and all(m in ('aerogel','gas','aerogelplusgas') for m in modes),'Invalid modes')
    need(a.jobs!=0 and a.estimators>0 and a.depth>0 and a.pmax>0 and a.pbin>0 and 0<=a.threshold<=1,'Invalid training/evaluation options')
    default_out=scan.parent.with_name(scan.parent.name+'_physics_ml') if scan.name=='physics' else scan.with_name(scan.name+'_ml')
    out=Path(a.output or default_out).resolve(); plots=Path(a.plot_output or (str(out)+'_plots')).resolve()
    need(out!=plots and out not in plots.parents and plots not in out.parents,'ML data and plots must be separate directories')
    for d in (out,plots): need(not d.exists() and not d.is_symlink(),f'Output already exists: {d}')
    def run(script,*args,log=None):
        cmd=[sys.executable,str(HERE/script),*map(str,args)];print(shlex.join(cmd),flush=True)
        if a.dry_run:return
        if log:
            with open(log,'x') as f:
                try: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
                except subprocess.CalledProcessError as e: raise RuntimeError(f'ML stage failed; see {log}') from e
        else: subprocess.run(cmd,check=True)
    if not a.dry_run:
        import numpy, pandas, uproot, xgboost, matplotlib, awkward
        # Verify the original reconstruction event lists before creating outputs.
        event_sets=[]
        import rich_ml
        for _,_,d in cases:
            for rad in ('aerogel','gas'):
                with uproot.open(d/f'o2sim_recoRCH_{rad}.root') as f:
                    event_sets.append(f['events']['event'].array(library='np').tolist())
                    if rad=='gas' and any(m in ('gas','aerogelplusgas') for m in modes):
                        cfg=rich_ml.config(f,'RCHGasReconstructionConfig')
                        expected=float((d/'gas_timing.tsv').read_text().split()[0])
                        need(cfg.get('timeSigmaModel')=='combined' and float(cfg.get('timeNSigma',0))==expected,f'Gas ROOT timing metadata disagrees with provenance: {d}')
        train,test=partition(event_sets)
        hashes=[rich_ml.digest(d/'o2sim_Kine.root') for _,_,d in cases];need(len(set(hashes))==1,'Cases must use the same generated kinematics')
        out.mkdir(parents=True)
        (out/'train_events.json').write_text(json.dumps(train)+'\n');(out/'test_events.json').write_text(json.dumps(test)+'\n')
        manifest=dict(scan=str(scan),cases=[dict(role=r,id=i,directory=str(d)) for r,i,d in cases],modes=modes,train_events=len(train),test_events=len(test),split='sorted event IDs, first half train, second half test',simulation_sha256=hashes[0],options=vars(a))
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(f'Event split: {len(train)} training, {len(test)} testing',flush=True)
    else: print('Dry run: event lists and equal simulation hashes will be checked during execution.')
    for role,idx,d in cases:
        base=out/f'{role}_{idx}';features=base/'features.root'
        if not a.dry_run:base.mkdir()
        run('rich_ml.py','prepare','--aerogel',d/'o2sim_recoRCH_aerogel.root','--gas',d/'o2sim_recoRCH_gas.root','--clusters',d/'clusters.root','--kine',d/'o2sim_Kine.root','--aerogel-tracks',d/'o2sim_RCHTracksAerogel.root','--dataset-id',f'{scan.name}_{idx}','--time-sigma-model',a.time_sigma_model,'--timing-model',a.timing_model,'--output',features,log=base/'prepare.log')
        for mode in modes:
            work=base/mode
            if not a.dry_run: work.mkdir()
            run('rich_ml.py','train','--train',features,'--event-list',out/'train_events.json','--output',work/'model','--mode',mode,'--jobs',a.jobs,'--estimators',a.estimators,'--depth',a.depth,'--seed',a.seed,'--theta-sigma',a.theta_sigma,'--time-sigma',a.time_sigma,'--pmax',a.pmax,'--target-policy',a.target_policy,log=work/'train.log')
            run('rich_ml.py','test','--test',features,'--event-list',out/'test_events.json','--model',work/'model','--output',work/'test','--no-plots','--threshold',a.threshold,'--pmax',a.pmax,'--pbin',a.pbin,log=work/'test.log')
    run('debug_rich_ml.py',out,'--output',plots)
    if not a.dry_run:(out/'COMPLETE').touch()
    print(f'ML results: {out}\nML debug plots: {plots}')

if __name__=='__main__':main()
