#!/usr/bin/env python3
"""RICH ML test diagnostics in the notebook/ROOT plotting style.
Reads saved test predictions, metrics and importance CSVs; never trains models.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, AutoMinorLocator
from rich_ml import SPECIES

# ========================== USER CONFIGURATION ==========================
FIGSIZE = (10, 7)
DPI = 200
AXIS_TITLE_SIZE = 24
AXIS_LABEL_SIZE = 21
LEGEND_SIZE = 15
COMPARE_LEGEND_SIZE = 12
MARKER_SIZE = 6
ERROR_LINE_WIDTH = 1.0
CAP_SIZE = 1
MARGINS = dict(left=.15, right=.95, bottom=.14, top=.95)
LEGEND_ANCHOR = (.5, .99)
# Original notebook: show the complete efficiency/purity range with legend headroom.
# For the final ROOT macro's zoom, set EFF_PUR_YLIM = (.5, 1.2).
EFF_PUR_YLIM = (0., 1.4)
EFF_PUR_YSTEP = .2
MOMENTUM_XMAX = 14.0  # None: use saved test pmax
MOMENTUM_XSTEP = 2.0
# Final ROOT macro: species-dependent ranges for contamination and Mis-ID.
CONT_RANGES = [(0,3,.3),(0,3,.3),(0,8,1),(1,7,.5),(3,7,.4)]
MISID_FROM_RANGES = [(0,3,.3),(0,3,.3),(0,8,1),(0,7,.7),(0,7,.7)]
MISID_TO_RANGES = [(0,8,1)]*5
USE_SPECIES_RANGES = True
CROSS_LOG_Y = True
CROSS_LOG_YLIM = (1.e-6,50.)
CROSS_LINEAR_YLIM = (0.,1.4)
MIN_DENOMINATOR = 11  # notebook: N > 10; set 1 for small-statistics debugging
SHOW_OTHER_CONTAMINATION = True
PLOT_CENTRALITY_CLASS_DETAILS = True
PLOT_CENTRALITY_COMPARISONS = True
PLOT_2D_MAPS = True
MAP_ETA_RANGE = (-.8,.8)  # signed O2 eta, not the embedding notebook's one-sided selection
MAP_ETA_STEP = .05
MAP_PMAX = 8.
MAP_PSTEP = .1
MAP_MIN_DENOMINATOR = 10
MAP_COLOR_RANGE = (.1,1.)
SAVE_PDF = True
SAVE_PNG = False
# ========================================================================
COLORS = ['#ff0000','#008000','#0000ff','#ffa500','#ff00ff']
DARK_COLORS = ['#8b0000','#005000','#00008b','#b36b00','#8b008b']
CENT_COLORS = ['red','green','blue','magenta','orange']
SHORT = ['e','mu','pi','k','p']
SYMBOL = ['e',r'$\mu$',r'$\pi$','K','p']
LABELS = ['Unassigned/other']+SYMBOL
YLABEL = {'efficiency':'PID efficiency','purity':'PID purity',
          'unassigned':'Unassigned probability','contamination':'PID contamination',
          'misid':'PID Mis-ID probability','closure':'Probability sum'}
MODE_LABEL = {'aerogel':'Aerogel','gas':'Gas','aerogelplusgas':'Aerogel + gas'}


def figure():
    fig,ax=plt.subplots(figsize=FIGSIZE,dpi=DPI)
    fig.subplots_adjust(**MARGINS)
    return fig,ax


def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if SAVE_PDF: fig.savefig(path.with_suffix('.pdf'))
    if SAVE_PNG: fig.savefig(path.with_suffix('.png'),dpi=DPI)
    plt.close(fig)


def axes(ax,xlabel,ylabel):
    ax.set_xlabel(xlabel,fontsize=AXIS_TITLE_SIZE,loc='right')
    ax.set_ylabel(ylabel,fontsize=AXIS_TITLE_SIZE,loc='top')
    ax.tick_params(axis='both',which='major',labelsize=AXIS_LABEL_SIZE,length=7,width=1.1)
    ax.tick_params(axis='both',which='minor',length=3.5,width=.8)
    ax.minorticks_on();ax.grid(True,which='major',alpha=.38);ax.set_axisbelow(True)


def momentum_axes(ax,kind,pmax,idx=None):
    xmax=min(pmax,MOMENTUM_XMAX) if MOMENTUM_XMAX is not None else pmax
    xmin,xstep=0.,MOMENTUM_XSTEP
    if idx is not None and USE_SPECIES_RANGES and kind in ('contamination','misid_from','misid_to'):
        xmin,xhi,xstep={'contamination':CONT_RANGES,'misid_from':MISID_FROM_RANGES,'misid_to':MISID_TO_RANGES}[kind][idx]
        xmax=min(pmax,xhi)
        if xmax<=xmin: xmin=0.
    ax.set_xlim(xmin,xmax);ax.xaxis.set_major_locator(MultipleLocator(xstep))
    axes(ax,'Momentum [GeV/c]',YLABEL['misid' if kind.startswith('misid') else kind])
    if kind in ('contamination','misid_from','misid_to') and CROSS_LOG_Y:
        ax.set_yscale('log',nonpositive='mask');ax.set_ylim(*CROSS_LOG_YLIM)
    else:
        yr=CROSS_LINEAR_YLIM if kind in ('contamination','misid_from','misid_to') else EFF_PUR_YLIM
        if kind=='closure':yr=(.8,1.2)
        if kind=='unassigned':yr=(0,1.4)
        ax.set_ylim(*yr);ax.yaxis.set_major_locator(MultipleLocator(.05 if kind=='closure' else EFF_PUR_YSTEP))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


def ratio(q,metric,min_den=None):
    """Return bin centres, half widths, values, binomial sigma and validity."""
    if min_den is None:min_den=MIN_DENOMINATOR
    den=q['assigned' if metric=='purity' or metric.startswith('contamination_') else 'true'].to_numpy(float)
    y=q[metric].to_numpy(float)
    valid=(den>=min_den)&np.isfinite(y)&(y>=0)&(y<=1)
    err=np.full(len(q),np.nan);err[valid]=np.sqrt(y[valid]*(1-y[valid])/den[valid])
    x=(q.p_min.to_numpy()+q.p_max.to_numpy())/2
    ex=(q.p_max.to_numpy()-q.p_min.to_numpy())/2
    return x,ex,y,err,valid,den


def points(ax,q,metric,color,label,open_marker=False,log=False):
    x,ex,y,ey,valid,_=ratio(q,metric)
    if log:valid &= y>0 # zeros stay in CSV; logarithmic axes cannot show them
    ax.errorbar(x[valid],y[valid],xerr=ex[valid],yerr=ey[valid],fmt='o',
                linestyle='none',color=color,markerfacecolor='none' if open_marker else color,
                markeredgecolor=color,markersize=MARKER_SIZE,elinewidth=ERROR_LINE_WIDTH,
                capsize=CAP_SIZE,label=label,zorder=4 if open_marker else 3)
    return int(valid.sum())


def legend(ax,ncol,comparison=False):
    ax.legend(loc='upper center',bbox_to_anchor=LEGEND_ANCHOR,ncol=ncol,
              fontsize=COMPARE_LEGEND_SIZE if comparison else LEGEND_SIZE,
              frameon=True,framealpha=1.,edgecolor='none',columnspacing=.85,
              handletextpad=.4,borderpad=.35)


def species_rows(tbl,i):return tbl.loc[tbl.species==SPECIES[i]].sort_values('p_min')


def family_curves(kind,i=None):
    """(row species, column, colour species, label) from the reference macro."""
    if kind in ('efficiency','purity','unassigned'):
        return [(j,kind,j,SPECIES[j]) for j in range(5)] if i is None else [(i,kind,i,SPECIES[i])]
    if kind=='contamination':
        v=[(i,'contamination_from_'+SPECIES[j],j,f'{SYMBOL[j]} → {SYMBOL[i]}') for j in range(5) if j!=i]
        if SHOW_OTHER_CONTAMINATION:v.append((i,'contamination_from_other',None,f'Other → {SYMBOL[i]}'))
        return v
    if kind=='misid_from':return [(i,'misid_as_'+SPECIES[j],j,f'{SYMBOL[i]} → {SYMBOL[j]}') for j in range(5) if j!=i]
    if kind=='misid_to':return [(j,'misid_as_'+SPECIES[i],j,f'{SYMBOL[j]} → {SYMBOL[i]}') for j in range(5) if j!=i]
    raise ValueError(kind)


def draw_family(series,kind,path,pmax,i=None):
    # series = [(table, suffix, open_marker)]
    fig,ax=figure();log=CROSS_LOG_Y and kind in ('contamination','misid_from','misid_to')
    curves=family_curves(kind,i);n=0
    # Matplotlib fills legend columns first: interleave configurations so
    # the first row is reference/A and the second is electronics/A+G.
    for row,metric,c,label in curves:
        for tbl,suffix,open_marker in series:
            if metric not in tbl:continue
            color='0.45' if c is None else (DARK_COLORS if open_marker else COLORS)[c]
            n+=points(ax,species_rows(tbl,row),metric,color,label+suffix,open_marker,log)
    momentum_axes(ax,kind,pmax,i);legend(ax,len(curves),len(series)>1)
    if not n:ax.text(.5,.46,'No bins satisfying the plotting criteria',transform=ax.transAxes,ha='center',fontsize=15)
    save(fig,path)


def standard(series,dest,prefix,pmax,include_unassigned=True,per_species=False):
    for kind in ('efficiency','purity','unassigned') if include_unassigned else ('efficiency','purity'):
        draw_family(series,kind,dest/f'{prefix}{kind}_vs_p.pdf',pmax)
        if per_species:
            for i,sp in enumerate(SPECIES):draw_family(series,kind,dest/f'{prefix}{sp}_{kind}_vs_p.pdf',pmax,i)
    for kind in ('contamination','misid_from','misid_to'):
        stem='contamination_on' if kind=='contamination' else kind
        for i,s in enumerate(SHORT):draw_family(series,kind,dest/f'{prefix}{stem}_{s}.pdf',pmax,i)


def export_curves(tbl,path):
    """All 50 canonical curves plus unassigned/other contributions, incl. invalid bins."""
    rows=[]
    for i,sp in enumerate(SPECIES):
        q=species_rows(tbl,i)
        metrics=[('eff_'+SHORT[i],'efficiency'),('pur_'+SHORT[i],'purity'),
                 ('unassigned_'+SHORT[i],'unassigned'),('cont_other_on_'+SHORT[i],'contamination_from_other')]
        for j,s in enumerate(SPECIES):
            if i!=j:metrics += [('cont_'+SHORT[j]+'_on_'+SHORT[i],'contamination_from_'+s),('misid_'+SHORT[i]+'_to_'+SHORT[j],'misid_as_'+s)]
        for name,metric in metrics:
            x,ex,y,ey,valid,den=ratio(q,metric)
            rows.extend(dict(curve=name,p=x[k],ex=ex[k],value=y[k],error=ey[k],denominator=int(den[k]),valid=int(valid[k])) for k in range(len(x)))
    pd.DataFrame(rows).to_csv(path,index=False)


def closure(tbl,dest,prefix,pmax):
    for kind in ('purity','efficiency'):
        fig,ax=figure();maxdev=0.;n=0
        for i,sp in enumerate(SPECIES):
            q=species_rows(tbl,i);metric=kind
            fields=([metric,'contamination_from_other']+['contamination_from_'+s for s in SPECIES if s!=sp] if kind=='purity' else [metric,'unassigned']+['misid_as_'+s for s in SPECIES if s!=sp])
            y=q[fields].sum(axis=1,min_count=len(fields)).to_numpy();x,ex,_,_,valid,_=ratio(q,metric)
            if valid.any():maxdev=max(maxdev,float(np.max(np.abs(y[valid]-1))));n+=int(valid.sum())
            ax.errorbar(x[valid],y[valid],xerr=ex[valid],fmt='o',color=COLORS[i],markersize=MARKER_SIZE,capsize=CAP_SIZE,label=sp)
        if maxdev>1e-8:raise ValueError(f'{prefix}{kind} closure failed: {maxdev}')
        momentum_axes(ax,'closure',pmax);ax.axhline(1,color='black',ls='--',lw=1);legend(ax,5)
        if not n:ax.text(.5,.46,'No bins satisfying the plotting criteria',transform=ax.transAxes,ha='center',fontsize=15)
        save(fig,dest/f'{prefix}{kind}_closure.pdf')


def confusion(path,dst,tag):
    cm=pd.read_csv(path,index_col=0).to_numpy(dtype=float);den=cm.sum(axis=1,keepdims=True)
    frac=np.divide(cm,den,out=np.zeros_like(cm),where=den>0)
    fig,ax=figure();im=ax.imshow(frac,vmin=0,vmax=1,cmap='Blues');fig.colorbar(im,ax=ax,label='Fraction of true class')
    for i in range(6):
        for j in range(6):ax.text(j,i,f'{frac[i,j]*100:.1f}%\n({int(cm[i,j])})' if den[i,0] else '–',ha='center',va='center',fontsize=11,color='white' if frac[i,j]>.55 else 'black')
    ax.set_xticks(range(6),LABELS,rotation=30,ha='right');ax.set_yticks(range(6),LABELS);ax.set_xlabel('Assigned class',fontsize=18);ax.set_ylabel('True class' if tag=='physical' else 'Training target',fontsize=18);fig.tight_layout();save(fig,dst)


def score_plots(pred,work,dest,threshold):
    # Binary diagnostic curves use the actual training target, as in notebook.
    target=pred.training_target_class.to_numpy()
    for i,sp in enumerate(SPECIES,1):
        score=pred['single_'+sp].to_numpy(float);finite=np.isfinite(score)
        fig,ax=figure();n=0
        for mask,name,c in [(target==i,'True '+sp,'red'),(target!=i,'Fake '+sp,'blue')]:
            vals=score[mask&finite]
            if len(vals):ax.hist(vals,bins=np.linspace(0,1,51),histtype='step',weights=np.ones(len(vals))/len(vals),lw=2,color=c,label=name);n+=1
        ax.axvline(threshold,color='gray',ls='--');axes(ax,'Probability','Normalized counts');ax.set_xlim(0,1);ax.xaxis.set_major_locator(MultipleLocator(.1));ax.set_yscale('log');legend(ax,2);save(fig,dest/f'{sp}_score.pdf')
        # Display every feature, including zero importances, in a readable layout.
        imp=pd.read_csv(work/'model'/f'{sp}_importance.csv').sort_values('importance',kind='stable')
        fig,ax=plt.subplots(figsize=(15,max(8,.32*len(imp))),dpi=DPI);ax.barh(imp.feature,imp.importance,color=COLORS[i-1]);ax.tick_params(axis='y',labelsize=12);ax.tick_params(axis='x',labelsize=16);ax.set_xlabel('XGBoost feature importance',fontsize=22);ax.grid(axis='x',alpha=.3);ax.set_axisbelow(True);fig.tight_layout();save(fig,dest/f'{sp}_feature_importance.pdf')
        # Tie-safe exact ROC and threshold scan, no extra sklearn dependency.
        s=score[finite];y=(target[finite]==i).astype(int);npos=int(y.sum());nneg=len(y)-npos
        if not npos or not nneg:continue
        order=np.argsort(-s,kind='stable');s=s[order];y=y[order];ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
        tp=np.cumsum(y)[ends];fp=ends+1-tp;rec=tp/npos;prec=tp/(tp+fp)
        fpr=np.r_[0,fp/nneg];tpr=np.r_[0,rec];auc=float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2))
        fig,ax=figure();ax.plot(fpr,tpr,color='magenta',label=f'XGB AUC test = {auc:.4f}');ax.plot([0,1],[0,1],'k--',label='Random chance');axes(ax,'False positive rate','True positive rate');ax.set(xlim=(0,1),ylim=(0,1));ax.legend(loc='lower right',fontsize=LEGEND_SIZE);save(fig,dest/f'{sp}_ROC.pdf')
        fig,ax=figure();ax.plot(rec,prec,color=COLORS[i-1]);axes(ax,'Efficiency','Purity');ax.set(xlim=(0,1),ylim=(0,1.05));save(fig,dest/f'{sp}_precision_recall.pdf')
        fig,ax=figure();ax.plot(s[ends],rec,label='Efficiency',color='red');ax.plot(s[ends],prec,label='Purity',color='blue');ax.plot(s[ends],rec*prec,label='Efficiency × purity',color='magenta');ax.axvline(threshold,color='gray',ls='--');axes(ax,'Classifier score threshold (≥)','Probability');ax.set(xlim=(0,1),ylim=(0,1.4));legend(ax,3);save(fig,dest/f'{sp}_threshold_scan.pdf')


def maps(pred,mode,dest,pmax):
    p=pred['momentum_gas_final' if mode=='gas' else 'momentum_final'].to_numpy();eta=pred['eta_of_emission_gas_final' if mode=='gas' else 'eta_of_emission_final'].to_numpy()
    e0,e1=MAP_ETA_RANGE;eb=np.r_[np.arange(e0,e1,MAP_ETA_STEP),e1];pm=min(pmax,MAP_PMAX);pb=np.r_[np.arange(0,pm,MAP_PSTEP),pm]
    def hist(mask):return np.histogram2d(eta[mask],p[mask],bins=[eb,pb])[0]
    cmap=plt.get_cmap('inferno_r').copy();cmap.set_bad('white');phys=pred.physical_class.to_numpy();assigned=pred.predicted_class.to_numpy()
    for i,sp in enumerate(SPECIES,1):
        true=phys==i;sel=assigned==i;num=hist(true&sel)
        for metric,den in [('efficiency',hist(true)),('purity',hist(sel))]:
            z=np.divide(num,den,out=np.full_like(num,np.nan),where=den>=MAP_MIN_DENOMINATOR)
            fig,ax=figure();im=ax.pcolormesh(eb,pb,np.ma.masked_invalid(z.T),cmap=cmap,vmin=MAP_COLOR_RANGE[0],vmax=MAP_COLOR_RANGE[1],shading='auto');axes(ax,'Pseudorapidity','Momentum [GeV/c]');ax.set_title(sp,fontsize=AXIS_TITLE_SIZE);ax.xaxis.set_major_locator(MultipleLocator(.2));ax.yaxis.set_major_locator(MultipleLocator(1));cb=fig.colorbar(im,ax=ax,pad=.02);cb.set_label(YLABEL[metric],fontsize=AXIS_TITLE_SIZE);cb.ax.tick_params(labelsize=17);fig.tight_layout();save(fig,dest/f'{metric}_2D_test_{sp}.pdf')


def centrality_plots(work,dest,pmax):
    central=[]
    for path in (work/'test').glob('centrality_*_physical.csv'):
        lo,hi=path.stem.split('_')[1:3];central.append((float(lo),float(hi),pd.read_csv(path)))
    central.sort(key=lambda t:t[0])
    for lo,hi,tbl in central:
        if PLOT_CENTRALITY_CLASS_DETAILS:
            d=dest/'multiplicity_classes'/f'{lo:g}_{hi:g}percent';d.mkdir(parents=True,exist_ok=True)
            standard([(tbl,'',False)],d,'physical_',pmax);export_curves(tbl,d/'physical_curves.csv')
    if central and PLOT_CENTRALITY_COMPARISONS:
        for i,sp in enumerate(SPECIES):
            for metric in ('efficiency','purity'):
                fig,ax=figure()
                for j,(lo,hi,tbl) in enumerate(central):points(ax,species_rows(tbl,i),metric,CENT_COLORS[j%len(CENT_COLORS)],f'{lo:g}–{hi:g}%')
                momentum_axes(ax,metric,pmax);legend(ax,min(5,len(central)));ax.text(.02,.04,'Event multiplicity percentile',transform=ax.transAxes,fontsize=12);save(fig,dest/f'centrality_{sp}_{metric}.pdf')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('ml_directory');parser.add_argument('--output');a=parser.parse_args()
    root=Path(a.ml_directory).resolve();out=Path(a.output or (str(root)+'_debug_plots')).resolve()
    if out.exists() or out.is_symlink():raise ValueError(f'Output already exists: {out}; choose a new --output directory')
    cfg=json.loads((root/'manifest.json').read_text());train=set(json.loads((root/'train_events.json').read_text()));test=set(json.loads((root/'test_events.json').read_text()))
    if train&test:raise ValueError('Overlapping event lists')
    cases=cfg['cases'];modes=cfg['modes'];out.mkdir(parents=True);summary=[];all_tables={};limits={}
    for mode in modes:
        for c in cases:
            tag=f"{c['role']}_{c['id']}";work=root/tag/mode;dest=out/tag/mode;dest.mkdir(parents=True)
            print(f'[ML plots] {tag} / {mode}',flush=True)
            pred=pd.read_csv(work/'test/predictions.csv');model=json.loads((work/'model/manifest.json').read_text());evaluation=json.loads((work/'test/manifest.json').read_text());pmax=float(evaluation['pmax']);limits[tag,mode]=pmax
            if any(set(m.get('event_ids',[]))!=train for m in model['training_samples']) or any(set(m.get('event_ids',[]))!=test for m in evaluation['test_samples']) or not set(pred.event_id_final)<=test or set(pred.event_id_final)&train:raise ValueError('Prediction/model split mismatch')
            phys=pred.physical_class.to_numpy();assigned=pred.predicted_class.to_numpy();known=phys>0
            summary.append(dict(case=tag,mode=mode,training_events=len(train),test_events=len(test),training_tracks=model['training_rows'],test_tracks=len(pred),known_test_tracks=int(known.sum()),physical_accuracy=float((phys[known]==assigned[known]).mean()) if known.any() else np.nan,unassigned_fraction=float((assigned==0).mean())))
            for label in ('physical','training_target'):
                tbl=pd.read_csv(work/'test'/f'{label}_metrics_vs_p.csv');all_tables[tag,mode,label]=tbl
                standard([(tbl,'',False)],dest,label+'_',pmax)
                export_curves(tbl,dest/f'{label}_curves.csv');closure(tbl,dest,label+'_',pmax)
                confusion(work/'test'/f'{label}_confusion.csv',dest/f'{label}_confusion.pdf',label)
            score_plots(pred,work,dest,evaluation['threshold'])
            if PLOT_2D_MAPS:maps(pred,mode,dest,pmax)
            centrality_plots(work,dest,pmax)
        dest=out/'comparison'/mode;dest.mkdir(parents=True)
        for label in ('physical','training_target'):
            tags=[f"{c['role']}_{c['id']}" for c in cases];series=[(all_tables[tag,mode,label],f" ({'ref.' if c['role']=='reference' else 'elec.'})",c['role']=='reference') for tag,c in zip(tags,cases)]
            pmax=min(limits[tag,mode] for tag in tags)
            standard(series,dest,label+'_',pmax,per_species=True)
    # Match the original ROOT overlay: aerogel vs combined (also retain gas-only individual plots).
    if 'aerogel' in modes and 'aerogelplusgas' in modes:
        for c in cases:
            tag=f"{c['role']}_{c['id']}";dest=out/'comparison'/'aerogel_vs_aerogelplusgas'/tag;dest.mkdir(parents=True)
            for label in ('physical','training_target'):
                series=[(all_tables[tag,'aerogel',label],' (A)',True),(all_tables[tag,'aerogelplusgas',label],' (A+G)',False)]
                standard(series,dest,label+'_',min(limits[tag,'aerogel'],limits[tag,'aerogelplusgas']))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    (out/'plot_settings.json').write_text(json.dumps({k:v for k,v in globals().items() if k.isupper() and isinstance(v,(bool,int,float,str,list,tuple,dict,type(None)))},indent=2)+'\n')
    (out/'README.txt').write_text('Physical plots retain true species below threshold; training_target plots use model targets.\nEff/Mis-ID divide by true-source counts; purity/contamination divide by assigned-target counts.\nOther truth and unassigned predictions are kept for closure. Bins with insufficient denominator statistics are omitted; zero values are omitted only on log plots. CSV files retain all bins.\nMultiplicity percentiles are the saved O2 proxy, not true collision centrality. Aerogel/combined overlays compare their existing selected populations, not a new matched-track sample. No new eta or embedding cuts are applied to 1D curves. 2D maps use signed position eta and physical truth.\nReference or aerogel-only: open dark markers. Electronics or combined: filled bright markers.\n')
    print(f'ML diagnostic plots: {out}',flush=True)

if __name__=='__main__':main()
