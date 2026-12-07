#!/bin/sh
# Portable entry point, following the ALICE3 Fluence shell conventions.
# Execute directly or with sh/bash; source from bash, zsh or ksh93.
# The implementation uses Bash 3.2+ (including the macOS system Bash).
# For other sourcing shells, set RICH_SCRIPT_PATH to this file's full path.
# Only exported environment settings are passed to the workflow.
(
  set -eu
  _rich_script_path=${RICH_SCRIPT_PATH:-}
  if [ -z "$_rich_script_path" ]; then
    if [ -n "${BASH_VERSION:-}" ]; then
      _rich_script_path=$(eval 'printf "%s" "${BASH_SOURCE[0]}"')
    elif [ -n "${ZSH_VERSION:-}" ]; then
      _rich_script_path=$(eval 'printf "%s" "${(%):-%x}"')
    elif [ -n "${KSH_VERSION:-}" ]; then
      _rich_script_path=$(eval 'printf "%s" "${.sh.file}"' 2>/dev/null || true)
      [ -n "$_rich_script_path" ] || _rich_script_path=$0
    else
      _rich_script_path=$0
    fi
  fi
  case "$_rich_script_path" in
    */*) ;;
    *)
      if [ -f "$_rich_script_path" ]; then
        _rich_script_path=./$_rich_script_path
      else
        _rich_script_path=$(command -v "$_rich_script_path" 2>/dev/null || true)
      fi;;
  esac
  # In a generic POSIX shell, $0 is not the sourced filename.
  case "${_rich_script_path##*/}" in
    sh|-sh|dash|-dash|ash|-ash|bash|-bash|zsh|-zsh|ksh|-ksh|ksh93|-ksh93) _rich_script_path=;;
  esac
  [ -f "$_rich_script_path" ] || _rich_script_path=
  if [ -z "$_rich_script_path" ]; then
    printf '%s\n' 'ERROR: cannot locate this RICH script; execute it or set RICH_SCRIPT_PATH to its full path.' >&2
    exit 1
  fi
  # Do not propagate the explicit override to nested RICH scripts.
  unset RICH_SCRIPT_PATH
  if ! command -v bash >/dev/null 2>&1; then
    printf '%s\n' 'ERROR: Bash 3.2 or newer is required.' >&2
    exit 1
  fi
  # Feed the implementation through a separate descriptor, preserving stdin
  # and avoiding command-line length limits for embedded C++/Python code.
  exec bash -c 'source /dev/fd/3' "$_rich_script_path" "$@" 3<<'RICH_BASH_BODY'
set -Eeuo pipefail
# Standalone ROOT reconstruction diagnostics. Reads existing reconstruction files only.
# ==================== USER PLOT CONFIGURATION ====================
AERO_P_MIN=0; AERO_P_MAX=10; AERO_P_BINS=50
GAS_P_MIN=0;  GAS_P_MAX=5;   GAS_P_BINS=25
MAX_EVENTS=0                 # 0 = all stored events; no reconstruction is repeated
MIN_ENTRIES_RMS=30
MIN_HOUGH_PHOTONS=4          # Minimum selected clusters for accepted aerogel angle; 1 = original selection
CANVAS_WIDTH=850; CANVAS_HEIGHT=700
TITLE_SIZE=0.055; LABEL_SIZE=0.043; Y_TITLE_OFFSET=1.2
LEFT_MARGIN=0.14; RIGHT_MARGIN_1D=0.045; RIGHT_MARGIN_2D=0.16
BOTTOM_MARGIN=0.14; TOP_MARGIN=0.07
LINE_WIDTH=2; PALETTE=112    # ROOT kViridis
PDF=1                        # 1 = PDF, 0 = PNG
# Other histogram axis options are in the AXIS_RULES block below.
# By default, non-momentum axes retain the ranges/bins from the stored templates.
# ================================================================
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SIM_DIR=""; OUT=""; TAG=""; MODE=both
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<EOF
Usage: ./debug_RICH_reconstruction.sh [simulation_directory] [options]
  Default simulation directory: alice3_rich_test_generation (relative to the working directory)
  --output DIR            Output directory (relative to the working directory or absolute)
                          Default: reconstruction_debug_standalone (timestamp if exists)
  --tag TAG               Read reconstruction files with this suffix
  --mode both|aerogel|gas Default: both
  --aerogel-p-max N       Aerogel momentum upper edge (default $AERO_P_MAX GeV/c)
  --aerogel-p-bins N      Aerogel momentum bins (default $AERO_P_BINS)
  --gas-p-max N           Gas momentum upper edge (default $GAS_P_MAX GeV/c)
  --gas-p-bins N          Gas momentum bins (default $GAS_P_BINS)
  --max-events N          First N stored events (default $MAX_EVENTS; 0 = all)
  --min-entries-rms N     Minimum entries in a residual slice (default $MIN_ENTRIES_RMS)
  --min-hough-photons N   Minimum Hough-selected clusters for aerogel track angles (default $MIN_HOUGH_PHOTONS; 1 = original)
  --no-pdf                PNG instead of PDF
  --help, -h              Show help
Also saves per-event double-crossing selection counters when available.
Other ranges and style are editable in this script. Compiles a temporary ROOT-only
C++ program; no O2 rebuild, no reconstruction, no modification of input files.
EOF
}
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0;;
    --no-pdf) PDF=0;;
    --output|--tag|--mode|--aerogel-p-max|--aerogel-p-bins|--gas-p-max|--gas-p-bins|--max-events|--min-entries-rms|--min-hough-photons)
      [[ $# -ge 2 ]] || fail "Missing value for $1"
      case "$1" in
        --output) OUT=$2;; --tag) TAG=$2;; --mode) MODE=$2;;
        --aerogel-p-max) AERO_P_MAX=$2;; --aerogel-p-bins) AERO_P_BINS=$2;;
        --gas-p-max) GAS_P_MAX=$2;; --gas-p-bins) GAS_P_BINS=$2;;
        --max-events) MAX_EVENTS=$2;; --min-entries-rms) MIN_ENTRIES_RMS=$2;;
        --min-hough-photons) MIN_HOUGH_PHOTONS=$2;;
      esac; shift;;
    -*) fail "Unknown option: $1";;
    *) [[ -z $SIM_DIR ]] || fail 'Specify only one simulation directory'; SIM_DIR=$1;;
  esac; shift
done
[[ $MODE == both || $MODE == aerogel || $MODE == gas ]] || fail 'Invalid --mode'
[[ $TAG =~ ^[a-zA-Z0-9_-]*$ ]] || fail 'Invalid tag'
for n in "$AERO_P_BINS" "$GAS_P_BINS" "$MIN_ENTRIES_RMS"; do [[ $n =~ ^[0-9]+$ && $n =~ [1-9] ]] || fail 'Bins and minimum entries must be positive integers'; done
[[ $MIN_HOUGH_PHOTONS =~ ^[0-9]+$ && $MIN_HOUGH_PHOTONS =~ [1-9] && ${#MIN_HOUGH_PHOTONS} -le 9 ]] || fail "Minimum Hough photons must be a positive integer (1 = original selection)"
[[ $MAX_EVENTS =~ ^[0-9]+$ ]] || fail 'Invalid event limit'
for n in "$AERO_P_MAX" "$GAS_P_MAX"; do [[ $n =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ && $n =~ [1-9] ]] || fail 'Momentum upper edge must be positive'; done
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
[[ $SIM_DIR == /* ]] || SIM_DIR="$PWD/$SIM_DIR"
[[ -d $SIM_DIR ]] || fail "Missing simulation directory: $SIM_DIR"
SIM_DIR=$(CDPATH= cd -- "$SIM_DIR" && pwd -P)
SUFFIX=${TAG:+_$TAG}
AERO="$SIM_DIR/o2sim_recoRCH_aerogel${SUFFIX}.root"; GAS="$SIM_DIR/o2sim_recoRCH_gas${SUFFIX}.root"
if [[ $MODE != gas ]]; then [[ -s $AERO ]] || fail "Missing $AERO"; fi
if [[ $MODE != aerogel ]]; then [[ -s $GAS ]] || fail "Missing $GAS"; fi
command -v root-config >/dev/null || fail 'Load your O2/ROOT runtime environment first'
CXX_BIN=${CXX_BIN:-g++}; command -v "$CXX_BIN" >/dev/null || fail "Missing compiler $CXX_BIN"
if [[ -z $OUT ]]; then
  OUT="$(dirname -- "$SIM_DIR")/$(basename -- "$SIM_DIR")_debug_reconstruction${SUFFIX}"
  if [[ -e $OUT || -L $OUT ]]; then
    base="${OUT}_$(date +%Y%m%d_%H%M%S)"; OUT=$base; i=1
    while [[ -e $OUT || -L $OUT ]]; do OUT="${base}_$i"; ((i+=1)); done
  fi
else [[ $OUT == /* ]] || OUT="$PWD/$OUT"; fi
[[ ! -e $OUT && ! -L $OUT ]] || fail "Output already exists: $OUT"
mkdir -p -- "$(dirname -- "$OUT")"; mkdir -- "$OUT"
OUT=$(CDPATH= cd -- "$OUT" && pwd -P)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/rich-reco-debug.XXXXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
# ==================== HISTOGRAM AXIS OVERRIDES ====================
# Syntax: mode (aerogel/gas/*), histogram name or glob, X/Y, bins, min, max.
# Later rules win. Comment out a line with # to inherit the original range.
# Momentum rules above are applied first; additional rules below can override them.
# Do not change categorical axes (status, annulus index, MC origin).
cat > "$OUT/axis_rules.txt" <<AXIS_RULES
aerogel *VsP* X $AERO_P_BINS $AERO_P_MIN $AERO_P_MAX
gas *VsP* X $GAS_P_BINS $GAS_P_MIN $GAS_P_MAX
# Uncomment/edit any of these examples to override other axes:
# aerogel *VsEta* X 80 -2 2
# aerogel hSinglePhotonTheta X 400 0 400
# aerogel *AngleVsP* Y 300 0 300
# aerogel *ResidualVs* Y 200 -50 50
# aerogel hSinglePhoton*Residual X 400 -100 100
# aerogel hTrackResidual X 400 -100 100
# aerogel hTrackRMS X 200 0 50
# aerogel hTimeResidual X 400 -2000 2000
# aerogel hCandidates X 201 -0.5 200.5
# aerogel hSelected X 201 -0.5 200.5
# aerogel hSelectedVsP Y 101 -0.5 100.5
# gas hGas*Distance X 200 0 2
# gas hGasTimeVsDistance X 100 0 2
# gas hGasTimeVsDistance Y 200 -2000 2000
# gas hGas*TopologyLocalXY X 160 -2 2
# gas hGas*TopologyLocalXY Y 160 -2 2
# gas hGasImpactLocalXY X 220 -11 11
# gas hGasImpactLocalXY Y 220 -11 11
# gas hGasTimeResidual X 400 -2000 2000
# gas hGasMultiplicity X 101 -0.5 100.5
# gas hGasMultiplicityVsP* Y 101 -0.5 100.5
# gas hGasCellsAnnulus* X 101 -0.5 100.5
# gas hGasCharge* X 201 -0.5 200.5
# gas hGas*Fraction* X 101 0 1.01
AXIS_RULES
# ==================================================================
cat > "$TMP/debug_RICH_reconstruction.cxx" <<'CPP'
#include <TFile.h>
#include <TTree.h>
#include <TLeaf.h>
#include <TBranch.h>
#include <TH1.h>
#include <TH1D.h>
#include <TH2.h>
#include <TKey.h>
#include <TCanvas.h>
#include <TGraphErrors.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TColor.h>
#include <TNamed.h>
#include <TLatex.h>
#include <TList.h>
#include <fnmatch.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
void require(bool ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}
struct Options{fs::path out;Long64_t maxEvents;int minRMS,width,height;double title,label,yoffset,left,right1,right2,bottom,top;int line,palette;bool pdf;int minHoughPhotons;};
struct Axis{int bins;double lo,hi;};
struct Rule{std::string mode,pattern,axis;Axis a;};
std::vector<Rule> readRules(const fs::path& path){std::ifstream f(path);require(bool(f),"Cannot read axis rules");std::vector<Rule> r;std::string l;while(std::getline(f,l)){l=l.substr(0,l.find('#'));std::istringstream s(l);Rule a;if(!(s>>a.mode))continue;require(bool(s>>a.pattern>>a.axis>>a.a.bins>>a.a.lo>>a.a.hi),"Invalid axis rule: "+l);require((a.mode=="aerogel"||a.mode=="gas"||a.mode=="*")&&(a.axis=="X"||a.axis=="Y")&&a.a.bins>0&&a.a.bins<=10000&&std::isfinite(a.a.lo)&&std::isfinite(a.a.hi)&&a.a.lo<a.a.hi,"Invalid axis values: "+l);r.push_back(a);}return r;}
std::unique_ptr<TFile> open(const fs::path& p){std::unique_ptr<TFile> f(TFile::Open(p.c_str(),"READ"));require(f&&!f->IsZombie(),"Cannot open "+p.string());return f;}
// Read primitive leaves directly. No O2 object dictionaries are necessary.
struct Rows{
 TTree* t;Long64_t i=0,n=0;std::map<std::string,TLeaf*> leaves;
 Rows(TFile& f,const char* name,std::initializer_list<const char*> fields):t(f.Get<TTree>(name)){
  require(t,std::string("Missing tree ")+name);n=t->GetEntries();t->SetBranchStatus("*",0);
  for(auto k:fields){auto* l=t->GetLeaf(k);require(l,std::string("Missing leaf ")+name+"/"+k);leaves[k]=l;t->SetBranchStatus(l->GetBranch()->GetName(),1);}if(n)load();}
 bool optional(const char* k){auto* l=t->GetLeaf(k);if(!l)return false;leaves[k]=l;t->SetBranchStatus(l->GetBranch()->GetName(),1);if(valid())load();return true;}
 void load(){require(t->GetEntry(i)>0,std::string("Cannot read ")+t->GetName()+" row "+std::to_string(i));}
 bool valid()const{return i<n;}
 void next(){++i;if(valid())load();}
 double get(const char* k,int j=0)const{return leaves.at(k)->GetValue(j);}
 Long64_t event()const{return leaves.at("event")->GetValueLong64();}
 int label()const{return int(get("label"));}
};
const std::array<int,5> species={11,13,211,321,2212};
bool known(int p){return std::find(species.begin(),species.end(),std::abs(p))!=species.end();}
struct Histograms{
 std::map<std::string,std::unique_ptr<TH1>> h;
 std::map<std::string,std::pair<double,double>> original;
 void addDerived(std::unique_ptr<TH1> hist,const std::vector<Rule>& rules){
  std::string name=hist->GetName();if(h.count(name))return;
  hist->SetDirectory(nullptr);hist->SetStats(false);
  Axis x{hist->GetNbinsX(),hist->GetXaxis()->GetXmin(),hist->GetXaxis()->GetXmax()},y{hist->GetNbinsY(),hist->GetYaxis()->GetXmin(),hist->GetYaxis()->GetXmax()};bool changed=false;
  for(const auto& r:rules)if((r.mode=="aerogel"||r.mode=="*")&&fnmatch(r.pattern.c_str(),name.c_str(),0)==0){if(r.axis=="X")x=r.a;else {require(hist->GetDimension()==2,"Y bin rule on 1D histogram: "+name);y=r.a;}changed=true;}
  if(changed){if(auto* m=dynamic_cast<TH2*>(hist.get()))m->SetBins(x.bins,x.lo,x.hi,y.bins,y.lo,y.hi);else hist->SetBins(x.bins,x.lo,x.hi);}
  h.emplace(name,std::move(hist));
 }
 Histograms(TFile& f,const std::string& mode,const std::vector<Rule>& rules){
  TIter next(f.GetListOfKeys());while(auto* key=dynamic_cast<TKey*>(next())){
   // The files contain primitive trees and TH1D/TH2D histograms. Avoid loading trees here.
   std::string cls=key->GetClassName();if(cls!="TH1D"&&cls!="TH2D")continue;
   std::unique_ptr<TObject> obj(key->ReadObj());auto* hist=dynamic_cast<TH1*>(obj.get());require(hist,"Invalid histogram key");std::string name=hist->GetName();if(h.count(name))continue;
   auto* oldMap=dynamic_cast<TH2*>(hist);
   double oldSum=oldMap?oldMap->Integral(0,oldMap->GetNbinsX()+1,0,oldMap->GetNbinsY()+1):hist->Integral(0,hist->GetNbinsX()+1);
   original[name]={hist->GetEntries(),oldSum};
   hist->SetDirectory(nullptr);hist->Reset("ICESM");hist->GetXaxis()->UnZoom();hist->GetYaxis()->UnZoom();
   auto axis=[](TAxis* a){return Axis{a->GetNbins(),a->GetXmin(),a->GetXmax()};};Axis x=axis(hist->GetXaxis()),y=axis(hist->GetYaxis());bool changed=false;
   for(auto& r:rules)if((r.mode==mode||r.mode=="*")&&fnmatch(r.pattern.c_str(),name.c_str(),0)==0){if(r.axis=="X")x=r.a;else {require(hist->GetDimension()==2,"Y bin rule on 1D histogram: "+name);y=r.a;}changed=true;}
   if(changed){if(auto* m=dynamic_cast<TH2*>(hist))m->SetBins(x.bins,x.lo,x.hi,y.bins,y.lo,y.hi);else hist->SetBins(x.bins,x.lo,x.hi);}
   hist->SetStats(false);h.emplace(name,std::unique_ptr<TH1>(static_cast<TH1*>(obj.release())));
  }require(!h.empty(),"No stored histogram templates in input");
  // Inclusive aerogel plots are derived from the trees, not required in the input ROOT file.
  if(mode=="aerogel"){
   for(const auto& base:{std::string("hTrackAngleVsP_"),std::string("hSinglePhotonAngleVsP_")}){
    const std::string name=base+"All";
    if(h.count(name))continue;
    auto* source=f.Get<TH2>((base+"11").c_str());require(source,"Missing histogram template "+base+"11");
    std::unique_ptr<TH2> hist(dynamic_cast<TH2*>(source->Clone(name.c_str())));require(bool(hist),"Cannot clone histogram "+name);
    hist->SetDirectory(nullptr);hist->Reset("ICESM");hist->GetXaxis()->UnZoom();hist->GetYaxis()->UnZoom();
    auto axis=[](TAxis* a){return Axis{a->GetNbins(),a->GetXmin(),a->GetXmax()};};Axis x=axis(hist->GetXaxis()),y=axis(hist->GetYaxis());bool changed=false;
    for(auto& r:rules)if((r.mode==mode||r.mode=="*")&&fnmatch(r.pattern.c_str(),name.c_str(),0)==0){if(r.axis=="X")x=r.a;else y=r.a;changed=true;}
    if(changed)hist->SetBins(x.bins,x.lo,x.hi,y.bins,y.lo,y.hi);
    hist->SetStats(false);h.emplace(name,std::move(hist));
   }
   // Derive the new diagnostics also for older reconstruction files.
   auto* ph=f.Get<TTree>("photons");require(ph,"Missing photons tree");
   const bool hasCompatible=ph->GetLeaf("houghCompatible")||ph->GetLeaf("angleCompatible");
   const bool hasSelected=ph->GetLeaf("selected")!=nullptr;
   auto* src=f.Get<TH2>("hSinglePhotonAngleVsP_11");require(src,"Missing single-angle template");
   for(const auto& [base,title]:std::vector<std::pair<std::string,std::string>>{{"hSinglePhotonAngleVsP_AllCandidates_","All candidate angles"},{"hSinglePhotonAngleVsP_Background_","Background candidate angles"},{"hSinglePhotonAngleVsP_HTMCompatible_","HTM-compatible candidate angles"},{"hSinglePhotonAngleVsP_HTMSelected_","HTM-selected candidate angles"},{"hSinglePhotonAngleVsP_HTMSelectedTruth_","Truth-associated HTM-selected angles"}}){
    if((base=="hSinglePhotonAngleVsP_HTMCompatible_"&&!hasCompatible)||(base.find("HTMSelected")!=std::string::npos&&!hasSelected))continue;
    for(int k=-1;k<5;++k){auto name=base+(k<0?std::string("All"):std::to_string(species[k]));auto hist=std::unique_ptr<TH2>(dynamic_cast<TH2*>(src->Clone(name.c_str())));require(bool(hist),"Cannot clone angle template");hist->Reset("ICESM");hist->GetYaxis()->SetTitle((title+" [mrad]").c_str());addDerived(std::move(hist),rules);}
   }
   addDerived(std::make_unique<TH1D>("hTimeResidualBackground",";Photon emission time - track time [ps];Background candidates",400,-2000,2000),rules);
   if(hasCompatible){addDerived(std::make_unique<TH1D>("hTimeResidualHTMTruth",";Photon emission time - track time [ps];HTM-compatible truth candidates",400,-2000,2000),rules);addDerived(std::make_unique<TH1D>("hTimeResidualHTMBackground",";Photon emission time - track time [ps];HTM-compatible background candidates",400,-2000,2000),rules);}
   if(f.Get<TTree>("tracks")->GetLeaf("nTruthSelected")){
    addDerived(std::make_unique<TH1D>("hHoughPurity",";Truth-associated fraction of Hough peak;Tracks",101,-.005,1.005),rules);
    addDerived(std::make_unique<TH2D>("hHoughPurityVsP",";Momentum [GeV/c];Truth-associated fraction of Hough peak",100,0,20,101,-.005,1.005),rules);
    addDerived(std::make_unique<TH2D>("hHoughPurityVsEta",";Track #eta;Truth-associated fraction of Hough peak",80,-2,2,101,-.005,1.005),rules);
    for(int pdg:species){auto name="hHoughPurityVsP_"+std::to_string(pdg);addDerived(std::make_unique<TH2D>(name.c_str(),";Momentum [GeV/c];Truth-associated fraction of Hough peak",100,0,20,101,-.005,1.005),rules);}
   }
  }
 }
 TH1& at(const std::string& n){auto it=h.find(n);require(it!=h.end(),"Missing histogram template "+n);return *it->second;}
 void fill(const std::string& n,double x){auto& a=at(n);if(std::isfinite(x))a.Fill(x);}
 void map(const std::string& n,double x,double y,double w=1){auto* a=dynamic_cast<TH2*>(&at(n));require(a,"Not a 2D histogram: "+n);if(std::isfinite(x)&&std::isfinite(y)&&std::isfinite(w))a->Fill(x,y,w);}
};
Long64_t eventLimit(TFile& f,const Options& o){auto* t=f.Get<TTree>("events");require(t,"Missing events tree");return o.maxEvents?std::min(o.maxEvents,t->GetEntries()):t->GetEntries();}
// Read the new per-event selection counters without changing the reconstruction.
// Old files without these branches can still be plotted.
void trackSelection(TFile& f,const fs::path& dir,Long64_t ne){
 auto* t=f.Get<TTree>("events");require(t,"Missing events tree");
 if(!t->GetLeaf("nInputTracks")||!t->GetLeaf("nRejectedMissingReference")){
  std::cout<<"[debug] Double-crossing counters unavailable in this input (older format); skipping selection report\n";return;
 }
 Rows rows(f,"events",{"event","nInputTracks","nTracks","nRejectedMissingReference"});
 std::ofstream csv(dir/"track_selection.csv"),summary(dir/"track_selection_summary.txt");
 require(bool(csv)&&bool(summary),"Cannot create track-selection reports");
 csv<<"event,nInputTracks,nTracks,nRejectedMissingReference,consistent\n";
 Long64_t input=0,accepted=0,rejected=0,errors=0;
 for(Long64_t ev=0;ev<ne;++ev){
  require(rows.valid()&&rows.event()==ev,"Invalid event index in track-selection counters");
  auto n=Long64_t(rows.get("nInputTracks")),a=Long64_t(rows.get("nTracks")),r=Long64_t(rows.get("nRejectedMissingReference"));
  bool ok=n>=0&&a>=0&&r>=0&&n==a+r;
  csv<<ev<<','<<n<<','<<a<<','<<r<<','<<ok<<'\n';
  input+=n;accepted+=a;rejected+=r;errors+=!ok;rows.next();
 }
 summary<<"Processed events: "<<ne<<"\nInput tracks: "<<input<<"\nAccepted tracks: "<<accepted<<"\nRejected missing other crossing: "<<rejected<<"\nEvents with inconsistent counters: "<<errors<<'\n';
 if(input>0&&!errors)summary<<"Track selection efficiency: "<<double(accepted)/input<<'\n';
 else summary<<"Track selection efficiency: unavailable (zero input or inconsistent counters)\n";
 std::cout<<"[debug] Track selection: input="<<input<<", accepted="<<accepted<<", rejected="<<rejected<<", inconsistent events="<<errors<<'\n';
 if(errors)std::cerr<<"[debug WARNING] Track-selection counters disagree: check nInputTracks initialization (tc.n for aerogel, pc.n for gas). Plots are still generated.\n";
}
struct TrackInfo{double p,eta;int pdg;};
// Only these track-level histograms intentionally change under the plotting cut.
bool houghFilteredHistogram(const std::string& name){
 return name=="hTrackStatus"||name=="hTrackRMS"||name=="hTrackResidual"||
        name.rfind("hTrackResidualVs",0)==0||name.rfind("hTrackAngleVsP_",0)==0;
}
void aero(TFile& f,Histograms& h,const Options& o,Long64_t ne){
 Long64_t totalTracks=0,withPeak=0,accepted=0,coarseRejected=0,truthAvailable=0,truthCoarseRejected=0,truthCompatible=0,selectedTotal=0,selectedTruth=0;
 if(o.minHoughPhotons>1){
  h.at("hTrackStatus").GetXaxis()->SetBinLabel(2,"No accepted peak");
  h.at("hTrackStatus").GetXaxis()->SetBinLabel(3,"Accepted peak");
 }
 Rows tracks(f,"tracks",{"event","label","pdg","p","eta","nCandidates","nPhotons","theta","rms","residual"});
 Rows photons(f,"photons",{"event","label","theta","residual","truthMatches","directLabels","timeResidual"});
 const bool hasPurity=tracks.optional("nTruthSelected");const bool hasTruthAvailable=tracks.optional("nTruthAvailable");
 const bool hasCoarse=tracks.optional("nCoarseRejected"),hasTruthCoarse=tracks.optional("nTruthCoarseRejected"),hasTruthCompatible=tracks.optional("nTruthHoughCompatible");
 const char* compatibleLeaf=photons.optional("houghCompatible")?"houghCompatible":photons.optional("angleCompatible")?"angleCompatible":nullptr;
 const bool hasSelected=photons.optional("selected");
 auto angleMaps=[&](const std::string& base,int pdg,double p,double a){h.map(base+"All",p,a);if(known(pdg))h.map(base+std::to_string(pdg),p,a);};
 for(Long64_t ev=0;ev<ne;++ev){std::map<int,TrackInfo> info;
  while(tracks.valid()&&tracks.event()==ev){auto v=[&](const char* k){return tracks.get(k);};double p=v("p"),eta=v("eta"),r=1000*v("residual"),n=v("nPhotons"),c=v("nCandidates");int pdg=std::abs(int(v("pdg")));std::string tag=std::to_string(pdg);
   require(info.emplace(tracks.label(),TrackInfo{p,eta,pdg}).second,"Duplicate aerogel track key");
   const bool validRing=n>=o.minHoughPhotons;
   ++totalTracks;withPeak+=(n>0);accepted+=validRing;
   if(hasCoarse)coarseRejected+=v("nCoarseRejected");if(hasTruthAvailable)truthAvailable+=v("nTruthAvailable");if(hasTruthCoarse)truthCoarseRejected+=v("nTruthCoarseRejected");if(hasTruthCompatible)truthCompatible+=v("nTruthHoughCompatible");
   // Keep purity for all existing peaks, like the stored histograms. Report accepted peaks separately.
   if(hasPurity&&n>0){double purity=v("nTruthSelected")/n;h.fill("hHoughPurity",purity);h.map("hHoughPurityVsP",p,purity);h.map("hHoughPurityVsEta",eta,purity);if(known(pdg))h.map("hHoughPurityVsP_"+tag,p,purity);if(validRing){selectedTotal+=n;selectedTruth+=v("nTruthSelected");}}
   h.fill("hCandidates",c);h.fill("hSelected",n);h.map("hSelectedVsP",p,n);h.fill("hTrackStatus",validRing?2:c>0?1:0);
   if(validRing){h.fill("hTrackRMS",1000*v("rms"));h.fill("hTrackResidual",r);h.map("hTrackResidualVsP",p,r);h.map("hTrackResidualVsEta",eta,r);h.map("hTrackAngleVsP_All",p,1000*v("theta"));if(known(pdg)){h.map("hTrackAngleVsP_"+tag,p,1000*v("theta"));h.map("hTrackResidualVsP_"+tag,p,r);}}
   tracks.next();}
  require(!tracks.valid()||tracks.event()>ev,"Aerogel track tree not ordered by event");
  while(photons.valid()&&photons.event()==ev){auto v=[&](const char* k){return photons.get(k);};auto it=info.find(photons.label());require(it!=info.end(),"Photon row without matching aerogel track");auto [p,eta,pdg]=it->second;double a=1000*v("theta"),r=1000*v("residual");h.fill("hSinglePhotonTheta",a);
   const bool truth=v("truthMatches")>0;double dt=1000*v("timeResidual");
   angleMaps("hSinglePhotonAngleVsP_AllCandidates_",pdg,p,a);
   if(!truth){angleMaps("hSinglePhotonAngleVsP_Background_",pdg,p,a);h.fill("hTimeResidualBackground",dt);}
   if(compatibleLeaf&&v(compatibleLeaf)>0){angleMaps("hSinglePhotonAngleVsP_HTMCompatible_",pdg,p,a);h.fill(truth?"hTimeResidualHTMTruth":"hTimeResidualHTMBackground",dt);}
   if(hasSelected&&v("selected")>0){angleMaps("hSinglePhotonAngleVsP_HTMSelected_",pdg,p,a);if(truth)angleMaps("hSinglePhotonAngleVsP_HTMSelectedTruth_",pdg,p,a);}
   if(v("truthMatches")>0){h.map("hSinglePhotonAngleVsP_All",p,a);if(known(pdg))h.map("hSinglePhotonAngleVsP_"+std::to_string(pdg),p,a);h.fill("hSinglePhotonTruthResidual",r);h.map("hSinglePhotonTruthResidualVsP",p,r);h.map("hSinglePhotonTruthResidualVsEta",eta,r);h.fill("hTimeResidual",1000*v("timeResidual"));if(v("truthMatches")==1&&v("directLabels")==1){h.fill("hSinglePhotonCleanTruthResidual",r);h.map("hSinglePhotonCleanTruthResidualVsP",p,r);h.map("hSinglePhotonCleanTruthResidualVsEta",eta,r);}}
   photons.next();}
  require(!photons.valid()||photons.event()>ev,"Aerogel photon tree not ordered by event");
 }
 if(!o.maxEvents||ne==f.Get<TTree>("events")->GetEntries())require(!tracks.valid()&&!photons.valid(),"Unexpected rows beyond stored event range");
 std::ofstream report(o.out/"reconstruction_debug_aerogel"/"hough_selection_summary.txt");
 require(bool(report),"Cannot create Hough selection summary");
 report<<"Minimum Hough-selected clusters: "<<o.minHoughPhotons<<"\nProcessed events: "<<ne<<"\nTracks before Hough multiplicity cut: "<<totalTracks<<"\nTracks with any Hough peak: "<<withPeak<<"\nAccepted track angles: "<<accepted<<"\nRejected existing peaks below threshold: "<<withPeak-accepted<<'\n';
 if(compatibleLeaf)report<<"HTM compatibility branch: "<<compatibleLeaf<<" (before optional unique-channel selection)\n";
 if(hasTruthAvailable)report<<"Truth-associated candidates before common coarse preselection: "<<truthAvailable<<'\n';
 if(hasCoarse)report<<"Track-cluster pairs rejected before ray tracing: "<<coarseRejected<<'\n';
 if(hasTruthCoarse)report<<"Truth-associated candidates rejected by common coarse preselection: "<<truthCoarseRejected<<'\n';
 if(hasTruthCompatible)report<<"Truth-associated HTM-compatible candidates before unique-channel selection: "<<truthCompatible<<'\n';
 if(hasPurity)report<<"Accepted-peak selected clusters: "<<selectedTotal<<"\nAccepted-peak truth-associated clusters: "<<selectedTruth<<'\n';
 if(hasPurity&&selectedTotal)report<<"Accepted-peak cluster-weighted purity: "<<double(selectedTruth)/selectedTotal<<'\n';
 if(totalTracks)report<<"Accepted fraction of input track rows: "<<double(accepted)/totalTracks<<'\n';
 if(withPeak)report<<"Accepted fraction of tracks with a Hough peak: "<<double(accepted)/withPeak<<'\n';
 std::cout<<"[debug] Aerogel Hough selection: minimum="<<o.minHoughPhotons<<", accepted="<<accepted<<" / "<<totalTracks<<" track rows; peaks below cut="<<withPeak-accepted<<'\n';
}
void gas(TFile& f,Histograms& h,const Options& o,Long64_t ne){
 Rows tracks(f,"tracks",{"event","label","pdg","p","pAerogel","hasAerogel","projectionValid","localX","localY","cell","total_charge","nCells","charge","footprintFraction","activeFraction"});
 Rows pairs(f,"candidates",{"event","label","selected","matchedGas","distance","deltaLocalX","deltaLocalY","timeResidual","annulus","gas","aerogel","readout","other","nonOptical","nonCherenkov"});
 for(Long64_t ev=0;ev<ne;++ev){std::set<int> valid;
  while(tracks.valid()&&tracks.event()==ev){auto v=[&](const char* k,int j=0){return tracks.get(k,j);};bool ok=v("projectionValid")!=0;h.fill("hGasProjectionStatus",ok);
   if(ok){require(valid.insert(tracks.label()).second,"Duplicate valid gas track key");h.map("hGasImpactLocalXY",v("localX"),v("localY"));double p=v("hasAerogel")?v("pAerogel"):v("p");int pdg=std::abs(int(v("pdg")));h.fill("hGasMultiplicity",v("cell"));h.fill("hGasCharge",v("total_charge"));h.map("hGasMultiplicityVsP",p,v("cell"));if(known(pdg))h.map("hGasMultiplicityVsP_PDG"+std::to_string(pdg),p,v("cell"));
    for(int b=0;b<5;++b){auto n=std::to_string(b);h.fill("hGasCellsAnnulus"+n,v("nCells",b));h.fill("hGasChargeAnnulus"+n,v("charge",b));h.fill("hGasFootprintFraction"+n,v("footprintFraction",b));h.fill("hGasActiveFraction"+n,v("activeFraction",b));}}
   tracks.next();}
  require(!tracks.valid()||tracks.event()>ev,"Gas track tree not ordered by event");
  while(pairs.valid()&&pairs.event()==ev){auto v=[&](const char* k){return pairs.get(k);};require(valid.count(pairs.label()),"Gas pair without valid projection");double d=v("distance"),x=v("deltaLocalX"),y=v("deltaLocalY"),t=1000*v("timeResidual");if(v("matchedGas")>0){h.fill("hGasTruthDistance",d);h.map("hGasTruthTopologyLocalXY",x,y);}if(v("selected")){h.fill("hGasDistance",d);h.map("hGasTopologyLocalXY",x,y);h.fill("hGasTimeResidual",t);h.map("hGasTimeVsDistance",d,t);int b=int(v("annulus"));if(b>=0&&b<5){const char* names[]={"gas","aerogel","readout","other","nonOptical","nonCherenkov"};for(int k=0;k<6;++k){double w=v(names[k]);if(w>0)h.map("hGasTruthComposition",b,k,w);}}}pairs.next();}
  require(!pairs.valid()||pairs.event()>ev,"Gas candidate tree not ordered by event");
 }
 if(!o.maxEvents||ne==f.Get<TTree>("events")->GetEntries())require(!tracks.valid()&&!pairs.valid(),"Unexpected gas rows beyond stored event range");
}
void style(const Options& o){gROOT->SetBatch(kTRUE);TH1::AddDirectory(kFALSE);gStyle->SetOptStat(0);gStyle->SetOptTitle(0);gStyle->SetPadTickX(1);gStyle->SetPadTickY(1);gStyle->SetCanvasColor(0);gStyle->SetPadColor(0);gStyle->SetTitleSize(o.title,"XYZ");gStyle->SetLabelSize(o.label,"XYZ");gStyle->SetTitleOffset(o.yoffset,"Y");gStyle->SetPalette(o.palette);gStyle->SetNumberContours(100);}
void margins(TCanvas& c,const Options& o,bool map){c.SetLeftMargin(o.left);c.SetRightMargin(map?o.right2:o.right1);c.SetBottomMargin(o.bottom);c.SetTopMargin(o.top);}
void save(TCanvas& c,const fs::path& dir,const std::string& n,const Options& o){auto p=dir/(n+(o.pdf?".pdf":".png"));c.Modified();c.Update();c.SaveAs(p.c_str());require(fs::is_regular_file(p)&&fs::file_size(p)>0,"Failed to save "+p.string());}
void axes(TH1& h,const Options& o){for(auto* a:{h.GetXaxis(),h.GetYaxis(),h.GetZaxis()}){a->SetTitleSize(o.title);a->SetLabelSize(o.label);}h.GetYaxis()->SetTitleOffset(o.yoffset);}
void rms(TH2& h,const fs::path& dir,const Options& o,TFile& out){
 TGraphErrors g;std::string name=std::string(h.GetName())+"_RMS";g.SetName(name.c_str());g.SetMarkerStyle(20);g.SetMarkerColor(kBlue+1);g.SetLineColor(kBlue+1);
 for(int i=1;i<=h.GetNbinsX();++i){std::unique_ptr<TH1D> p(h.ProjectionY((name+"_slice_"+std::to_string(i)).c_str(),i,i));p->SetDirectory(nullptr);double n=p->Integral(1,p->GetNbinsX());if(n<o.minRMS)continue;p->GetXaxis()->SetRange(1,p->GetNbinsX());double s=p->GetStdDev(),err=p->GetStdDevError();if(!std::isfinite(s)||!std::isfinite(err))continue;int j=g.GetN();g.SetPoint(j,h.GetXaxis()->GetBinCenter(i),s);g.SetPointError(j,h.GetXaxis()->GetBinWidth(i)/2.,err);}
 if(!g.GetN()){std::cout<<name<<": insufficient statistics (need >="<<o.minRMS<<" in-range entries per bin)\n";return;}
 TCanvas c("c_rms","",o.width,o.height);margins(c,o,false);g.SetTitle((std::string(";")+h.GetXaxis()->GetTitle()+";Residual RMS [mrad]").c_str());g.SetMinimum(0);g.Draw("AP");g.GetXaxis()->SetLimits(h.GetXaxis()->GetXmin(),h.GetXaxis()->GetXmax());g.GetXaxis()->SetTitleSize(o.title);g.GetYaxis()->SetTitleSize(o.title);g.GetXaxis()->SetLabelSize(o.label);g.GetYaxis()->SetLabelSize(o.label);g.GetYaxis()->SetTitleOffset(o.yoffset);TLatex note;note.SetNDC();note.SetTextSize(.032);note.DrawLatex(.17,.89,("RMS of in-range residuals; N #geq "+std::to_string(o.minRMS)+" per bin").c_str());save(c,dir,name,o);out.cd();g.Write();
}
void run(const fs::path& input,const std::string& mode,const Options& o,const std::vector<Rule>& rules){
 auto f=open(input);auto* cfg=f->Get<TNamed>(mode=="gas" ? "RCHGasReconstructionConfig": "RCHAerogelReconstructionConfig");if(!cfg&&mode=="aerogel"&&!f->Get("RCHGasReconstructionConfig"))cfg=f->Get<TNamed>("RCHReconstructionConfig");require(cfg,"Missing reconstruction configuration for "+mode);auto dir=o.out/("reconstruction_debug_"+mode);require(fs::create_directory(dir),"Cannot create plot directory");Long64_t ne=eventLimit(*f,o);trackSelection(*f,dir,ne);std::cout<<"[debug] "<<mode<<": "<<ne<<" events; "<<cfg->GetTitle()<<'\n';Histograms h(*f,mode,rules);if(mode=="aerogel")aero(*f,h,o,ne);else gas(*f,h,o,ne);
 TFile out((dir/("debug_histograms_"+mode+".root")).c_str(),"CREATE");require(!out.IsZombie(),"Cannot create debug histogram file");TNamed("SourceReconstructionConfig",cfg->GetTitle()).Write();TNamed("SourceFile",input.c_str()).Write();
 if(mode=="aerogel")TNamed("PlotMinHoughPhotons",std::to_string(o.minHoughPhotons).c_str()).Write();
 std::ofstream report(dir/"histogram_summary.csv");require(bool(report),"Cannot create summary");report<<"name,entries,sum_in_range,sum_all,x_bins,x_min,x_max,y_bins,y_min,y_max,original_entries_all_events,original_sum_all_events\n";
 int mismatches=0,compared=0,filtered=0,derived=0;bool full=ne==f->Get<TTree>("events")->GetEntries();
 for(auto& [name,ptr]:h.h){auto& a=*ptr;auto* m=dynamic_cast<TH2*>(&a);axes(a,o);double in=m?m->Integral(1,m->GetNbinsX(),1,m->GetNbinsY()):a.Integral(1,a.GetNbinsX());double all=m?m->Integral(0,m->GetNbinsX()+1,0,m->GetNbinsY()+1):a.Integral(0,a.GetNbinsX()+1);report<<name<<','<<a.GetEntries()<<','<<in<<','<<all<<','<<a.GetNbinsX()<<','<<a.GetXaxis()->GetXmin()<<','<<a.GetXaxis()->GetXmax()<<','<<(m?m->GetNbinsY():0)<<','<<(m?m->GetYaxis()->GetXmin():0)<<','<<(m?m->GetYaxis()->GetXmax():0);
  const auto original=h.original.find(name);
  if(original!=h.original.end())report<<','<<original->second.first<<','<<original->second.second<<'\n';
  else report<<",,\n"; // No original histogram to compare for the new inclusive plots.
  const bool intentionalFilter=mode=="aerogel"&&o.minHoughPhotons>1&&houghFilteredHistogram(name);
  if(full){if(original==h.original.end())++derived;else if(intentionalFilter)++filtered;else ++compared;}
  if(full&&original!=h.original.end()&&!intentionalFilter&&(std::abs(a.GetEntries()-h.original.at(name).first)>1e-6||std::abs(all-h.original.at(name).second)>1e-6)){++mismatches;std::cerr<<"[debug WARNING] "<<name<<": refilled entries or total weights differ from stored histogram (including underflow/overflow)\n";}
  TCanvas c("c_debug","",o.width,o.height);margins(c,o,m!=nullptr);if(m)m->Draw("COLZ");else {a.SetLineColor(kBlue+1);a.SetLineWidth(o.line);a.SetMinimum(0);a.Draw("HIST");}save(c,dir,name,o);out.cd();a.Write();if(m&&name.find("ResidualVs")!=std::string::npos)rms(*m,dir,o,out);
 }
 out.Close();if(full)std::cout<<"[debug] Full-sample entry/weight comparison: "<<mismatches<<" discrepant histograms of "<<compared<<" compared; "<<filtered<<" intentionally filtered histograms excluded; "<<derived<<" new tree-derived histograms without stored references\n";std::cout<<"[debug] "<<mode<<": "<<h.h.size()<<" histogram plots + available RMS graphs; output "<<dir<<'\n';
}
int main(int argc,char** argv){try{
 require(argc==21,"Internal argument count mismatch");Options o{argv[3],std::stoll(argv[5]),std::stoi(argv[6]),std::stoi(argv[7]),std::stoi(argv[8]),std::stod(argv[9]),std::stod(argv[10]),std::stod(argv[11]),std::stod(argv[12]),std::stod(argv[13]),std::stod(argv[14]),std::stod(argv[15]),std::stod(argv[16]),std::stoi(argv[17]),std::stoi(argv[18]),std::stoi(argv[19])!=0,std::stoi(argv[20])};
 require(o.maxEvents>=0&&o.minRMS>0&&o.minHoughPhotons>0&&o.width>0&&o.height>0,"Invalid plot configuration");style(o);auto rules=readRules(o.out/"axis_rules.txt");std::string mode=argv[4];if(mode!="gas")run(argv[1],"aerogel",o,rules);if(mode!="aerogel")run(argv[2],"gas",o,rules);return 0;
}catch(const std::exception& e){std::cerr<<"[debug ERROR] "<<e.what()<<'\n';return 1;}}
CPP
printf '[debug] Input directory: %s\n[debug] Output directory: %s\n' "$SIM_DIR" "$OUT"
printf '[debug] Aerogel p: %s to %s GeV/c (%s bins); gas p: %s to %s GeV/c (%s bins)\n' "$AERO_P_MIN" "$AERO_P_MAX" "$AERO_P_BINS" "$GAS_P_MIN" "$GAS_P_MAX" "$GAS_P_BINS"
printf '[debug] Minimum Hough-selected clusters for aerogel track angle: %s\n' "$MIN_HOUGH_PHOTONS"
read -r -a RCFLAGS <<< "$(root-config --cflags)"
read -r -a RLIBS <<< "$(root-config --libs)"
echo '[debug] Compiling temporary standalone ROOT program (no O2 rebuild)'
"$CXX_BIN" ${RCFLAGS[@]+"${RCFLAGS[@]}"} -std=c++20 -O2 "$TMP/debug_RICH_reconstruction.cxx" -o "$TMP/debug_RICH_reconstruction" ${RLIBS[@]+"${RLIBS[@]}"} 2>&1 | tee "$OUT/compilation.log"
"$TMP/debug_RICH_reconstruction" "$AERO" "$GAS" "$OUT" "$MODE" "$MAX_EVENTS" "$MIN_ENTRIES_RMS" "$CANVAS_WIDTH" "$CANVAS_HEIGHT" "$TITLE_SIZE" "$LABEL_SIZE" "$Y_TITLE_OFFSET" "$LEFT_MARGIN" "$RIGHT_MARGIN_1D" "$RIGHT_MARGIN_2D" "$BOTTOM_MARGIN" "$TOP_MARGIN" "$LINE_WIDTH" "$PALETTE" "$PDF" "$MIN_HOUGH_PHOTONS" 2>&1 | tee "$OUT/debug.log"
printf '\n[debug] Results: %s\n' "$OUT"
RICH_BASH_BODY
)
