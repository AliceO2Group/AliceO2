#!/usr/bin/env python3
"""Prepare legacy RICH ML observables, train independent one-vs-rest XGBoost models,
then evaluate on a separate sample or verified disjoint events. No O2/ROOT Python bindings needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
import pandas as pd

SPECIES = ['Elec', 'Muon', 'Pion', 'Kaon', 'Prot']
PDG = np.array([11, 13, 211, 321, 2212])
MASS = np.array([.0005109, .105658, .139570, .493677, .938272])
GAS = ['cell','cell_far','cell_close1','cell_close2','total_charge','total_charge_far','total_charge_close1','total_charge_close2'] + [f'cell_with_more_than_{n}_pe' for n in range(2,7)]
C = 29.9792458

def require(ok, msg):
    if not ok: raise ValueError(msg)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def manifest_path(path): return Path(str(path)+'.json')

def new_path(path):
    p=Path(path); require(not p.exists() and not p.is_symlink(),f'Output already exists: {p}'); return p

def dump(path,obj):
    with open(path,'x') as f: json.dump(obj,f,indent=2,allow_nan=False)

def frame(file,tree,columns):
    return pd.DataFrame(file[tree].arrays(columns,library='np'))

def config(file,name):
    return {k.strip():v.strip() for x in str(file[name].member('fTitle')).split(';') if '=' in x for k,v in [x.split('=',1)]}

def read_table(path):
    result={}
    for line in Path(path).read_text().splitlines():
        x=line.partition('#')[0].split()
        if not x: continue
        require(len(x) in (2,3),'Expected ring [tile] value')
        k=(int(x[0]),int(x[1]) if len(x)==3 else -1); v=float(x[-1]); require(k not in result and np.isfinite(v) and v>=0,'Invalid table row'); result[k]=v
    require(bool(result),'Empty calibration table'); return result

def lookup(table,ring,tile):
    k=(int(ring),int(tile)); require(k in table or (k[0],-1) in table,f'Missing calibration: {k}'); return table[k] if k in table else table[k[0],-1]

def sig_token(v): return f'{v:.1f}'.replace('.','dot')
def deg_token(v): return f'{v:g}'.replace('.','dot')
def grids(s):
    v=[float(x) for x in s.split(',')]; require(v and all(np.isfinite(v)) and all(b>a for a,b in zip(v,v[1:])),'Expected increasing finite values'); return v

def feature_name(sp,a,t,lo,hi): return f'Nhits_{sp}Hyp_{sig_token(a)}theta_{sig_token(t)}time_{deg_token(lo)}to{deg_token(hi)}phi_All_hits'

def positional(x,y,z):
    with np.errstate(divide='ignore',invalid='ignore'):
        eta=np.arcsinh(z/np.hypot(x,y))
    return np.where(np.isfinite(eta),eta,np.nan),np.arctan2(y,x)

def azimuth(displacement, momentum):
    # Same convention as extract_photon_azinuthal_angle_barrel: reference is
    # projected beam axis, with sign chosen by pz. Rotation about p also uses sign(pz).
    u=momentum/np.linalg.norm(momentum,axis=1)[:,None]
    sign=np.where(u[:,2]<0,-1.,1.)
    ref=np.array([0.,0.,1.])-u*u[:,2,None]; norm=np.linalg.norm(ref,axis=1)
    with np.errstate(divide='ignore',invalid='ignore'): ref=ref*sign[:,None]/norm[:,None]
    second=np.cross(u,ref)*sign[:,None]
    phi=np.mod(np.arctan2(np.sum(displacement*second,axis=1),np.sum(displacement*ref,axis=1)),2*np.pi)
    transverse=displacement-u*np.sum(displacement*u,axis=1)[:,None]
    return np.where((norm>1e-12)&(np.linalg.norm(transverse,axis=1)>1e-12),np.degrees(phi),np.nan)

def photon_blocks(tree,columns,chunk_size,group_tracks):
    pending=None
    for block in tree.iterate(columns,library='np',step_size=chunk_size):
        b=pd.DataFrame(block)
        if pending is not None: b=pd.concat([pending,b],ignore_index=True);pending=None
        if b.empty: continue
        if group_tracks:
            last=b.iloc[-1];mask=(b.event==last.event)&(b.label==last.label)
            pending=b.loc[mask].copy();b=b.loc[~mask].reset_index(drop=True)
        if not b.empty: yield b
    if pending is not None and not pending.empty: yield pending.reset_index(drop=True)

def validate_candidate_envelope(acfg,a):
    # A finite reconstruction envelope cannot recover candidates for a wider ML cut.
    for key,cut in [('candidateCoarseXYCm',a.coarse_xy_cm),('candidateCoarseZCm',a.coarse_z_cm),('candidateCoarseTimeNs',a.coarse_time_ns)]:
        envelope=float(acfg.get(key,0))
        require(envelope==0 or (0<cut<=envelope),f'ML cut exceeds stored {key}={envelope}; rerun aerogel with a wider --ml-envelope or --hough-preselection false')

def track_sigma_ns(acfg,a):
    if a.time_sigma_model=='sptr': return 0.
    if a.track_time_resolution_ps is not None: ps=a.track_time_resolution_ps
    elif 'trackTimeResolutionPs' in acfg: ps=float(acfg['trackTimeResolutionPs'])
    elif a.aerogel_tracks:
        import uproot
        with uproot.open(a.aerogel_tracks) as f: ps=float(f['trackTimeResolutionPs'].member('fVal'))
    else: raise ValueError('Missing track timing metadata: supply --aerogel-tracks FILE or --track-time-resolution-ps N, or use --time-sigma-model sptr for legacy features')
    require(np.isfinite(ps) and ps>=0,'Invalid track time resolution'); return ps/1000.

def prepare(a):
    import uproot
    require(a.aerogel or a.gas,'Provide at least one radiator reconstruction file')
    out=new_path(a.output); new_path(manifest_path(out)); require(a.dataset_id.strip(),'Dataset ID required')
    angles=grids(a.angular_nsigma); times=grids(a.time_nsigma); phi=grids(a.phi_edges)
    require(angles[0]>0 and times[0]>0 and phi[0]==0 and phi[-1]==360,'Positive sigma cuts and phi endpoints 0,360 required')
    require(len({sig_token(x) for x in angles})==len(angles) and len({sig_token(x) for x in times})==len(times),'Sigma cut names collide (one decimal precision)')
    require((a.sptr_ns is None or a.sptr_ns>=0) and a.n_aerogel>1 and a.n_gas>1 and a.coarse_time_ns>=0 and a.coarse_xy_cm>=0 and a.coarse_z_cm>=0,'Invalid ML calibration or coarse cut')
    require(a.angle_margin_rad>=0 or a.angle_margin_rad==-1,'Use -1 to disable angle margin')
    keys=['event','label']; common=keys+['pdg','p','x','y','z','px','py','pz','t','ring','tile']
    af=uproot.open(a.aerogel) if a.aerogel else None; gf=uproot.open(a.gas) if a.gas else None
    acfg=config(af,'RCHAerogelReconstructionConfig') if af else {}; gcfg=config(gf,'RCHGasReconstructionConfig') if gf else {}
    if af: validate_candidate_envelope(acfg,a)
    if af: require(abs(float(acfg.get('nAerogel',a.n_aerogel))-a.n_aerogel)<1e-9,'ML refractive index disagrees with reconstruction')
    at=frame(af,'tracks',common+['singlePhotonSigma','nPhotons','theta','rms']) if af else None
    gt=frame(gf,'tracks',common+['projectionValid','hasAerogel']+GAS) if gf else None
    for t in (at,gt):
        if t is not None: require(not t.duplicated(keys).any(),'Duplicate (event,label) track')
    if af and gf:
        require(np.array_equal(af['events']['event'].array(library='np'),gf['events']['event'].array(library='np')),'Aerogel/gas event lists differ')
        joined=at.rename(columns={k:k+'_a' for k in at.columns if k not in keys}).merge(gt.rename(columns={k:k+'_g' for k in gt.columns if k not in keys}),on=keys,how='outer',validate='one_to_one',indicator=True)
        both=joined._merge=='both'; require((joined.loc[both,'pdg_a']==joined.loc[both,'pdg_g']).all(),'PDG mismatch across radiators')
    elif af: joined=at.rename(columns={k:k+'_a' for k in at.columns if k not in keys}); joined['_merge']='left_only'
    else: joined=gt.rename(columns={k:k+'_g' for k in gt.columns if k not in keys}); joined['_merge']='right_only'
    joined=joined.sort_values(keys).reset_index(drop=True); n=len(joined); require(n>0,'No tracks')
    d=pd.DataFrame({'event_id_final':joined.event.astype('int64'),'track_label_final':joined.label.astype('int64')})
    def col(k,r): return joined.get(k+'_'+r,pd.Series(np.nan,index=joined.index)).to_numpy(dtype=float)
    pdga,pdgg=col('pdg','a'),col('pdg','g'); d['pdg_id_final']=np.abs(np.where(np.isfinite(pdga),pdga,pdgg)).astype('int32')
    d['has_aerogel']=np.isfinite(pdga).astype('int32'); d['has_gas']=np.isfinite(pdgg).astype('int32'); d['gas_projection_valid']=np.nan_to_num(col('projectionValid','g'),nan=0).astype('int32')
    d['momentum_final']=np.where(np.isfinite(col('p','a')),col('p','a'),col('p','g')); d['momentum_gas_final']=col('p','g')
    d['eta_of_emission_final'],d['phi_of_emission_final']=positional(col('x','a'),col('y','a'),col('z','a'))
    d['eta_of_emission_gas_final'],d['phi_of_emission_gas_final']=positional(col('x','g'),col('y','g'),col('z','g'))
    evt=frame(af if af else gf,'events',['event','nInputTracks']).set_index('event')['nInputTracks']; d['track_number_final']=joined.event.map(evt).astype('int64')
    for k in GAS: d[k+'_final']=np.where(d.gas_projection_valid==1,col(k,'g'),np.nan)
    if gf:
        gi=pd.MultiIndex.from_frame(gt[keys]); ji=pd.MultiIndex.from_frame(joined[keys]); ix=gi.get_indexer(ji)
        for branch in ('nCells','charge','footprintFraction','activeFraction','meanTimeResidual','rmsTimeResidual','availableFraction','busyFraction','acquisitionFraction'):
            if branch not in gf['tracks']: continue
            arr=gf['tracks'][branch].array(library='np'); require(arr.shape==(len(gt),5),f'Unexpected {branch} shape')
            good=(ix>=0)&(d.gas_projection_valid==1)
            for k in range(5):
                values=np.full(n,np.nan);values[good]=arr[ix[good],k];d[f'gas_{branch}_{k}']=values
    d['n_hough_final']=col('nPhotons','a'); d['theta_hough_final']=col('theta','a'); d['rms_hough_final']=col('rms','a')
    names=[feature_name(sp,x,y,lo,hi) for sp in SPECIES for x in angles for y in times for lo,hi in zip(phi,phi[1:])]
    counts=np.zeros((n,len(names)),dtype=np.int32)
    if af:
        sigma_a=col('singlePhotonSigma','a')
        if a.angular_file:
            table=read_table(a.angular_file)
            rings=col('ring','a'); tiles=col('tile','a')
            for i in np.flatnonzero(d.has_aerogel): sigma_a[i]=lookup(table,rings[i],tiles[i])
        require(np.all(sigma_a[d.has_aerogel==1]>0),'Nonpositive angular resolution')
        track_sigma=track_sigma_ns(acfg,a)
        stored_sigma='photonSigmaNs' in af['photons'] and a.sptr_ns is None and not a.sptr_file and a.time_sigma_model=='combined'
        if a.clusters:
            with uproot.open(a.clusters) as cf:
                cfg=config(cf,'RCHDigitizerConfig'); fixed=float(cfg.get('sptrNs',.1)) if a.sptr_ns is None else a.sptr_ns; modules=frame(cf,'RCHModules',['module','ring','tile']);
                sigma_m={int(m):fixed for m in modules.module}
                if 'RCHReadoutModules' in cf and a.sptr_ns is None: sigma_m=dict(frame(cf,'RCHReadoutModules',['module','sptrNs']).itertuples(index=False,name=None))
                if a.time_sigma_model=='combined' and cfg.get('smearing')=='0' and a.sptr_ns is None: sigma_m={m:0. for m in sigma_m}
        else: modules=None; sigma_m=None; fixed=.1 if a.sptr_ns is None else a.sptr_ns
        if a.sptr_file:
            require(modules is not None,'--sptr-file needs --clusters for module mapping'); tab=read_table(a.sptr_file); sigma_m={int(m):lookup(tab,r,t) for m,r,t in modules.itertuples(index=False,name=None)}
        if a.time_sigma_model=='combined' and not stored_sigma and not a.clusters and a.sptr_ns is None: raise ValueError('Missing photon SPTR metadata: provide --clusters or --sptr-ns')
        keyindex=pd.MultiIndex.from_frame(joined[keys]); mom=col('p','a')
        with np.errstate(invalid='ignore',divide='ignore'):
            cos=np.sqrt(1+(MASS[None,:]/mom[:,None])**2)/a.n_aerogel; expected=np.where(cos<=1,np.arccos(np.clip(cos,-1,1)),np.nan)
        columns=keys+['module','x','y','z','emX','emY','emZ','theta','time','timeResidual']
        if stored_sigma: columns.append('photonSigmaNs')
        for b in photon_blocks(af['photons'],columns,a.chunk_size,a.unique_channels):
            ix=keyindex.get_indexer(pd.MultiIndex.from_frame(b[keys])); require(np.all(ix>=0),'Photon without track')
            disp=b[['x','y','z']].to_numpy()-b[['emX','emY','emZ']].to_numpy(); p=np.column_stack([col(k,'a')[ix] for k in ['px','py','pz']]); az=azimuth(disp,p)
            track_t=col('t','a')[ix]; dt=b.timeResidual.to_numpy() if a.timing_model=='optical' else b.time.to_numpy()-np.linalg.norm(disp,axis=1)/C-track_t
            # Coarse legacy cuts use the track crossing (rather than true photon vertex).
            delta=b[['x','y','z']].to_numpy()-np.column_stack([col(k,'a')[ix] for k in ['x','y','z']]); z=col('z','a')[ix];
            valid=np.isfinite(az)&np.isfinite(dt)&np.isfinite(b.theta)
            if a.coarse_time_ns: valid&=np.abs(b.time.to_numpy()-track_t)<=a.coarse_time_ns
            if a.coarse_xy_cm: valid&=(np.abs(delta[:,0])<=a.coarse_xy_cm)&(np.abs(delta[:,1])<=a.coarse_xy_cm)
            if a.coarse_z_cm: valid&=~(((z>0)&(delta[:,2]<-a.coarse_z_cm))|((z<0)&(delta[:,2]>a.coarse_z_cm)))
            if a.angle_margin_rad>=0: valid&=b.theta.to_numpy()<=math.acos(1/a.n_aerogel)+a.angle_margin_rad
            st=b.photonSigmaNs.to_numpy() if stored_sigma else (np.full(len(b),fixed) if sigma_m is None else b.module.map(sigma_m).to_numpy()); require(np.all(np.isfinite(st)) and np.all(st>=0),'Missing/invalid photon timing sigma')
            st=np.hypot(st,track_sigma)
            # Zero smearing: a zero-width sigma gate accepts only numerical equality.
            time_abs=np.abs(dt)
            if a.unique_channels:
                # Choose the valid pulse with the smallest time residual per SiPM
                # for each track; no truth label used. All rows of a track stay together.
                unique=np.zeros(len(b),dtype=bool)
                eligible=b.loc[valid,['event','label','module','x','y','z']].copy();eligible['dt']=time_abs[np.asarray(valid)];
                chosen=eligible.sort_values('dt',kind='stable').drop_duplicates(['event','label','module','x','y','z']).index.to_numpy();unique[chosen]=True;valid&=unique
            k=0
            for isp in range(5):
                da=np.abs(b.theta.to_numpy()-expected[ix,isp]);
                for ia,x in enumerate(angles):
                    sel=valid&(da<x*sigma_a[ix]);
                    if a.counting=='partial' and ia: sel&=da>=angles[ia-1]*sigma_a[ix]
                    for it,y in enumerate(times):
                        ok=sel&((time_abs<y*st)|((st==0)&(time_abs<=1e-12)&(it==0 or a.counting=='cumulative')))
                        if a.counting=='partial' and it: ok&=time_abs>=times[it-1]*st
                        for lo,hi in zip(phi,phi[1:]):
                            take=ok&(az>=lo)&(az<hi);np.add.at(counts[:,k],ix[take],1);k+=1
    count_frame=pd.DataFrame(counts,columns=names); count_frame.loc[d.has_aerogel==0,:]=-1
    d=pd.concat([d,count_frame],axis=1)
    # A flat TTree with stable scalar types, directly readable by the legacy notebooks.
    with uproot.open(a.kine) as kf:
        require(int(kf['o2sim'].num_entries)>int(joined.event.max()),'Kinematics file has too few events')
    data={k:d[k].to_numpy() for k in d}; tmp=Path(str(out)+'.partial'); new_path(tmp)
    with uproot.recreate(tmp) as f:
        f.mktree('final',{k:v.dtype for k,v in data.items()}).extend(data)
        events={'event_id_final':evt.index.to_numpy(dtype=np.int64),'track_number_final':evt.to_numpy(dtype=np.int64)}
        f.mktree('events',{k:v.dtype for k,v in events.items()}).extend(events)
    tmp.rename(out)
    provenance={'dataset_id':a.dataset_id,'simulation_sha256':digest(a.kine),'feature_sha256':digest(out),'rows':n,'aerogel_config':acfg,'gas_config':gcfg,'schema':{'angles':angles,'times':times,'phi':phi,'counting':a.counting,'n_aerogel':a.n_aerogel,'n_gas':a.n_gas,'timing_model':a.timing_model,'time_sigma_model':a.time_sigma_model,'coarse_time_ns':a.coarse_time_ns,'coarse_xy_cm':a.coarse_xy_cm,'coarse_z_cm':a.coarse_z_cm,'angle_margin_rad':a.angle_margin_rad,'unique_channels':a.unique_channels},'inputs':{k:str(v) for k,v in vars(a).items() if k not in ('func',)}}
    dump(manifest_path(out),provenance); print(f'{out}: {n} tracks; {len(names)} aerogel count variables')

def load_dataset(paths):
    import uproot
    frames=[]; manifests=[]; seen=set(); ids=set()
    for p in paths:
        m=json.loads(manifest_path(p).read_text()); m['schema'].setdefault('time_sigma_model','sptr'); require(digest(p)==m['feature_sha256'],'Feature file hash differs from manifest'); require(m['simulation_sha256'] not in seen and m['dataset_id'] not in ids,'Repeated simulation or dataset ID in same sample'); seen.add(m['simulation_sha256']);ids.add(m['dataset_id'])
        if manifests: require(m['schema']==manifests[0]['schema'],'Feature extraction schemas differ')
        manifests.append(m)
        with uproot.open(p) as f: x=pd.DataFrame(f['final'].arrays(library='np'))
        x['dataset_id']=m['dataset_id']; frames.append(x)
    return pd.concat(frames,ignore_index=True),manifests

def restrict_events(d, manifests, paths, event_list):
    """Explicit event-level selection; retain the true simulation/file provenance."""
    if event_list is None:
        return d, manifests
    import uproot
    require(len(paths)==1 and len(manifests)==1,'--event-list requires exactly one feature file')
    ids=json.loads(Path(event_list).read_text())
    require(isinstance(ids,list) and bool(ids) and all(type(x) is int and x>=0 for x in ids) and len(ids)==len(set(ids)), 'Expected a nonempty JSON list of unique nonnegative event IDs')
    with uproot.open(paths[0]) as f:
        available=f['events']['event_id_final'].array(library='np')
    require(len(available)==len(set(available)) and set(ids)<=set(available),'Unknown or duplicate event ID in split')
    m=dict(manifests[0],event_ids=sorted(ids))
    return d.loc[d.event_id_final.isin(ids)].copy(), [m]

def check_test_provenance(training, testing):
    for t in training:
        for q in testing:
            if not any(t[k]==q[k] for k in ('dataset_id','simulation_sha256','feature_sha256')):
                continue
            # Only permit same-simulation testing with identical feature provenance
            # and explicit, disjoint event selections on both sides.
            same=all(t[k]==q[k] for k in ('dataset_id','simulation_sha256','feature_sha256'))
            disjoint=('event_ids' in t and 'event_ids' in q and bool(t['event_ids']) and bool(q['event_ids']) and not (set(t['event_ids']) & set(q['event_ids'])))
            require(same and disjoint,'Training/test overlap: same simulation, dataset ID or feature file without verified disjoint event selections')

def choose_features(mode,schema,theta,time,other_kinematics=False,extra=()):
    common=['track_number_final']; aero=['eta_of_emission_final','phi_of_emission_final','momentum_final']; gas=['eta_of_emission_gas_final','phi_of_emission_gas_final']; gas_counts=[x+'_final' for x in GAS]
    if mode=='gas': result=common+['momentum_gas_final']+gas+gas_counts
    else:
        result=common+aero
        if mode=='aerogelplusgas' or other_kinematics: result+=gas
        if mode=='aerogelplusgas': result+=gas_counts
        require(theta in schema['angles'] and time in schema['times'],'Requested sigma cuts not present in feature file')
        result += [feature_name(sp,theta,time,l,h) for sp in SPECIES for l,h in zip(schema['phi'],schema['phi'][1:])]
    for group in extra:
        if group=='hough':
            require(mode!='gas','Hough features need aerogel'); result+=['n_hough_final','theta_hough_final','rms_hough_final']
        elif group in ('gas-annuli','availability'):
            require(mode!='aerogel','Gas extras need gas mode or combined mode')
            fields=('nCells','charge','footprintFraction','activeFraction','meanTimeResidual','rmsTimeResidual') if group=='gas-annuli' else ('availableFraction','busyFraction','acquisitionFraction')
            result += [f'gas_{b}_{k}' for b in fields for k in range(5)]
        else: raise ValueError(f'Unknown extra feature group: {group}')
    return result

def selection(d,mode,pmax,other=False):
    p=d.momentum_gas_final if mode=='gas' else d.momentum_final
    good=np.isfinite(p)&(p>0)&(p<pmax)
    if mode!='gas': good&=d.has_aerogel==1
    if mode!='aerogel' or other: good&=(d.has_gas==1)&(d.gas_projection_valid==1)
    return d.loc[good].copy()

def targets(d,mode,policy,n,n_gas=1.0006):
    pdg=d.pdg_id_final.to_numpy(); y=(pdg[:,None]==PDG[None,:]); p=(d.momentum_gas_final if mode=='gas' else d.momentum_final).to_numpy()
    if policy=='aerogel-threshold': y&=p[:,None]>=MASS[None,:]/math.sqrt(n*n-1)
    if policy=='gas-threshold': y&=p[:,None]>=MASS[None,:]/math.sqrt(n_gas**2-1)
    return y.astype(np.int32)

def train(a):
    import xgboost as xgb
    out=new_path(a.output); d,ms=load_dataset(a.train); d,ms=restrict_events(d,ms,a.train,getattr(a,'event_list',None)); schema=ms[0]['schema']; features=choose_features(a.mode,schema,a.theta_sigma,a.time_sigma,a.legacy_aerogel_kinematics,a.extra_features)
    policy=a.target_policy if a.target_policy!='auto' else ('physical' if a.mode=='gas' else 'aerogel-threshold')
    d=selection(d,a.mode,a.pmax,a.legacy_aerogel_kinematics); require(len(d)>0,'No selected training tracks'); require(all(f in d for f in features),'Requested features missing; check reconstruction and preparation options'); x=d[features].to_numpy(dtype=np.float32); y=targets(d,a.mode,policy,schema['n_aerogel'],schema.get('n_gas',1.0006))
    require(all(len(np.unique(y[:,i]))==2 for i in range(5)),'Training needs both positive and negative targets for every species under the chosen policy')
    require(a.estimators>0 and a.depth>0 and 0<a.subsample<=1 and a.learning_rate>0,'Invalid training hyperparameters')
    out.mkdir(parents=True); params=dict(n_estimators=a.estimators,max_depth=a.depth,learning_rate=a.learning_rate,subsample=a.subsample,reg_alpha=a.reg_alpha,reg_lambda=a.reg_lambda,random_state=a.seed,n_jobs=a.jobs,objective='binary:logistic',eval_metric='logloss')
    for i,sp in enumerate(SPECIES):
        model=xgb.XGBClassifier(**params);model.fit(x,y[:,i]);model.save_model(out/(sp+'.json'))
        pd.DataFrame({'feature':features,'importance':model.feature_importances_}).to_csv(out/(sp+'_importance.csv'),index=False)
    dump(out/'manifest.json',{'mode':a.mode,'features':features,'schema':schema,'target_policy':policy,'legacy_aerogel_kinematics':a.legacy_aerogel_kinematics,'extra_features':a.extra_features,'pmax':a.pmax,'params':params,'training_samples':[{k:m[k] for k in ('dataset_id','simulation_sha256','feature_sha256','event_ids') if k in m} for m in ms],'training_rows':len(d)})
    print(f'Trained five classifiers on {len(d)} tracks. Models in {out}')

def metrics_table(d,pred,truth,p,edges):
    rows=[]
    for lo,hi in zip(edges,edges[1:]):
        mask=(p>=lo)&(p<hi)
        for i,sp in enumerate(SPECIES,1):
            true=mask&(truth==i); assigned=mask&(pred==i); tp=int(np.sum(true&assigned)); nt=int(true.sum());na=int(assigned.sum());
            row={'p_min':lo,'p_max':hi,'species':sp,'true':nt,'assigned':na,'correct':tp,'efficiency':tp/nt if nt else np.nan,'purity':tp/na if na else np.nan}
            for j,other in enumerate(SPECIES,1):
                if i!=j:
                    row['contamination_from_'+other]=int(np.sum(assigned&(truth==j)))/na if na else np.nan
                    row['misid_as_'+other]=int(np.sum(true&(pred==j)))/nt if nt else np.nan
            row['unassigned']=int(np.sum(true&(pred==0)))/nt if nt else np.nan;row['contamination_from_other']=int(np.sum(assigned&(truth==0)))/na if na else np.nan;rows.append(row)
    return pd.DataFrame(rows)

def test(a):
    import xgboost as xgb
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=new_path(a.output); make_plots=not getattr(a,'no_plots',False); plot_out=Path(a.plot_output) if getattr(a,'plot_output',None) else out; m=json.loads((Path(a.model)/'manifest.json').read_text()); m['schema'].setdefault('time_sigma_model','sptr');d,ms=load_dataset(a.test)
    d,ms=restrict_events(d,ms,a.test,getattr(a,'event_list',None))
    for x in ms:
        require(x['schema']==m['schema'],'Test feature extraction schema differs from training')
    check_test_provenance(m['training_samples'],ms)
    require(0<=a.threshold<=1 and a.pbin>0 and a.pmax>0,'Invalid evaluation configuration')
    raw_events=d[['dataset_id','event_id_final','track_number_final']].drop_duplicates();
    d=selection(d,m['mode'],min(m['pmax'],a.pmax),m['legacy_aerogel_kinematics']); require(len(d)>0,'No selected test tracks');require(all(f in d for f in m['features']),'Test feature columns missing');x=d[m['features']].to_numpy(dtype=np.float32)
    scores=[]
    for sp in SPECIES:
        model=xgb.XGBClassifier(); model.load_model(Path(a.model)/(sp+'.json')); scores.append(model.predict_proba(x)[:,1])
    scores=np.column_stack(scores); pred=np.where(scores.max(axis=1)>a.threshold,scores.argmax(axis=1)+1,0)
    y=targets(d,m['mode'],m['target_policy'],m['schema']['n_aerogel'],m['schema'].get('n_gas',1.0006)); physical=(d.pdg_id_final.to_numpy()[:,None]==PDG[None,:]); truth=np.where(physical.any(axis=1),physical.argmax(axis=1)+1,0); target=np.where(y.any(axis=1),y.argmax(axis=1)+1,0)
    p=(d.momentum_gas_final if m['mode']=='gas' else d.momentum_final).to_numpy(); out.mkdir(parents=True)
    if make_plots and plot_out!=out: new_path(plot_out).mkdir(parents=True)
    pred_df=d[['dataset_id','event_id_final','track_label_final','track_number_final','pdg_id_final','momentum_final','momentum_gas_final','eta_of_emission_final','eta_of_emission_gas_final']].copy();pred_df['physical_class']=truth;pred_df['training_target_class']=target;pred_df['predicted_class']=pred
    for i,sp in enumerate(SPECIES):pred_df['single_'+sp]=scores[:,i]
    pred_df.to_csv(out/'predictions.csv',index=False)
    edges=np.arange(0,a.pmax,a.pbin); edges=np.append(edges,a.pmax)
    for tag,t in [('physical',truth),('training_target',target)]:
        tbl=metrics_table(d,pred,t,p,edges);tbl.to_csv(out/(tag+'_metrics_vs_p.csv'),index=False)
        cm=pd.crosstab(pd.Series(t,name='true'),pd.Series(pred,name='assigned')).reindex(index=range(6),columns=range(6),fill_value=0);cm.to_csv(out/(tag+'_confusion.csv'))
        for metric in (('efficiency','purity') if make_plots else ()):
            fig,ax=plt.subplots(figsize=(9,7));
            for sp,c in zip(SPECIES,['red','green','blue','orange','magenta']):
                q=tbl[tbl.species==sp];ax.plot((q.p_min+q.p_max)/2,q[metric],label=sp,color=c)
            ax.set(xlabel='Momentum [GeV/c]',ylabel=metric.capitalize(),xlim=(0,a.pmax),ylim=(0,1.05));ax.tick_params(labelsize=14);ax.xaxis.label.set_size(18);ax.yaxis.label.set_size(18);ax.grid(alpha=.3);ax.legend(fontsize=13);fig.tight_layout();fig.savefig(plot_out/f'{tag}_{metric}.pdf');plt.close(fig)
    # Centrality proxy using event multiplicity ranked over independent test collisions.
    events=raw_events.copy(); require(not events.duplicated(['dataset_id','event_id_final']).any(),'Inconsistent event multiplicity'); events['centrality_percent']=(events.track_number_final.rank(ascending=False,method='average')-.5)/len(events)*100
    cent=pred_df.merge(events,on=['dataset_id','event_id_final','track_number_final'],validate='many_to_one'); cuts=grids(a.centrality_edges);require(cuts[0]==0 and cuts[-1]==100,'Centrality edges must span 0..100');
    central_tables=[]
    for lo,hi in zip(cuts,cuts[1:]):
        mask=(cent.centrality_percent>=lo)&(cent.centrality_percent<hi);tab=metrics_table(d,pred[mask],truth[mask],p[mask],edges);tab.to_csv(out/f'centrality_{lo:g}_{hi:g}_physical.csv',index=False);central_tables.append((lo,hi,tab))
    for sp in (SPECIES if make_plots else ()):
        for metric in ('efficiency','purity'):
            fig,ax=plt.subplots(figsize=(9,7))
            for lo,hi,tab in central_tables:
                z=tab[tab.species==sp];ax.plot((z.p_min+z.p_max)/2,z[metric],label=f'{lo:g}–{hi:g}%')
            ax.set(xlabel='Momentum [GeV/c]',ylabel=metric.capitalize(),xlim=(0,a.pmax),ylim=(0,1.05));ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(plot_out/f'centrality_{sp}_{metric}.pdf');plt.close(fig)
    dump(out/'manifest.json',{'model':str(a.model),'test_samples':ms,'threshold':a.threshold,'rows':len(d),'pmax':a.pmax,'pbin':a.pbin,'centrality_edges':cuts,'centrality':'reference track multiplicity percentile of test events with at least one feature row; not true impact-parameter centrality'})
    print(f'Test: {len(d)} tracks, train/test provenance and event separation verified.')

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--aerogel');q.add_argument('--gas');q.add_argument('--clusters');q.add_argument('--kine',required=True);q.add_argument('--dataset-id',required=True);q.add_argument('--output',required=True);q.add_argument('--angular-file');q.add_argument('--sptr-file');q.add_argument('--sptr-ns',type=float,default=None);q.add_argument('--time-sigma-model',choices=['combined','sptr'],default='combined');q.add_argument('--aerogel-tracks',help='Track reference ROOT file for older reconstruction outputs without timing metadata');q.add_argument('--track-time-resolution-ps',type=float,default=None,help='Override track timing sigma in ps');q.add_argument('--angular-nsigma',default='.5,1,2,3');q.add_argument('--time-nsigma',default='1,2,3');q.add_argument('--phi-edges',default='0,90,180,270,360');q.add_argument('--counting',choices=['cumulative','partial'],default='cumulative');q.add_argument('--timing-model',choices=['straight','optical'],default='straight');q.add_argument('--n-aerogel',type=float,default=1.03);q.add_argument('--n-gas',type=float,default=1.0006);q.add_argument('--coarse-time-ns',type=float,default=3);q.add_argument('--coarse-xy-cm',type=float,default=100);q.add_argument('--coarse-z-cm',type=float,default=30);q.add_argument('--angle-margin-rad',type=float,default=.020);q.add_argument('--chunk-size',default='100 MB');q.add_argument('--unique-channels',action='store_true');q.set_defaults(func=prepare)
    q=sub.add_parser('train');q.add_argument('--train',nargs='+',required=True);q.add_argument('--event-list',help='JSON list of event IDs; enables verified same-file event split');q.add_argument('--output',required=True);q.add_argument('--mode',choices=['aerogel','gas','aerogelplusgas'],default='aerogelplusgas');q.add_argument('--legacy-aerogel-kinematics',action='store_true');q.add_argument('--extra-features',nargs='*',choices=['hough','gas-annuli','availability'],default=[]);q.add_argument('--theta-sigma',type=float,default=2);q.add_argument('--time-sigma',type=float,default=2);q.add_argument('--target-policy',choices=['auto','physical','aerogel-threshold','gas-threshold'],default='auto');q.add_argument('--pmax',type=float,default=20);q.add_argument('--estimators',type=int,default=250);q.add_argument('--depth',type=int,default=10);q.add_argument('--learning-rate',type=float,default=.1);q.add_argument('--subsample',type=float,default=.30);q.add_argument('--reg-alpha',type=float,default=.10);q.add_argument('--reg-lambda',type=float,default=.03);q.add_argument('--seed',type=int,default=7);q.add_argument('--jobs',type=int,default=-1);q.set_defaults(func=train)
    q=sub.add_parser('test');q.add_argument('--test',nargs='+',required=True);q.add_argument('--event-list',help='JSON list of event IDs, disjoint from training');q.add_argument('--model',required=True);q.add_argument('--plot-output',help='Separate plot directory (default: test output)');q.add_argument('--no-plots',action='store_true',help='Save predictions and metrics only; draw plots separately');q.add_argument('--output',required=True);q.add_argument('--threshold',type=float,default=.5);q.add_argument('--pmax',type=float,default=20);q.add_argument('--pbin',type=float,default=.2);q.add_argument('--centrality-edges',default='0,10,20,30,50,100');q.set_defaults(func=test)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
