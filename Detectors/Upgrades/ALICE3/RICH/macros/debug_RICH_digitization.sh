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
# Standalone RICH validation for digitization v1. Run in the same O2 environment
# as run_RICH_digitization.sh. This script never modifies simulation files or O2.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SIM_DIR=""; OUT=""; MAX_MAPS=8; MAX_EVENTS=0; MAX_DISPLAY_EVENTS=4; EVENT=-1; MODULE=-1; PDF=1; TRACK_DEBUG=1
usage() {
  cat <<'HELP'
Usage: ./debug_RICH_digitization.sh [simulation_directory] [options]
  Default simulation directory: ./alice3_rich_test_generation
  Default output: <simulation>_debug_digitization (sibling; timestamped if it exists)
  --output DIR     Output directory, relative to the working directory or absolute (must not exist)
  --max-maps N     Maximum detailed event/module displays (default 8; 0 disables)
  --max-events N   Process first N events in ALL plots and checks (default 0 = all)
  --max-display-events N  Restrict detailed module displays to first N processed events (default 4; 0 = all)
  --event N        Display only event N, overriding --max-display-events (all processed events still validated)
  --module N       Restrict detailed displays to module N (all modules in selected events still validated)
  --no-pdf         Save PNGs instead of the default PDF plots
  --skip-tracks    Produce only the original SiPM debug plots (legacy inputs)
  Also reads o2sim_RCHTracks{Aerogel,PhotoPlane}.root by default.
  Track plots and checks are saved under digitization_debug/track_references/.
  --help, -h       Show this help
Reads o2sim_HitsRCH.root, o2sim_Kine.root, o2sim_geometry.root and all four
standard digits_{ideal,active,PDE,full}.root files. All inputs are read-only.
Compiles the embedded C++ program using the installed ROOT and O2 libraries;
no change to O2, no aliBuild, no CMake regeneration, no Python or Cling macro.
HELP
}
fail(){ echo "ERROR: $*" >&2; exit 1; }
while (( $# )); do
  case "$1" in
    --help|-h) usage; exit 0;;
    --output) [[ $# -ge 2 ]] || fail "Missing --output value"; OUT=$2; shift;;
    --max-maps) [[ $# -ge 2 ]] || fail "Missing --max-maps value"; MAX_MAPS=$2; shift;;
    --max-events) [[ $# -ge 2 ]] || fail "Missing --max-events value"; MAX_EVENTS=$2; shift;;
    --max-display-events) [[ $# -ge 2 ]] || fail "Missing --max-display-events value"; MAX_DISPLAY_EVENTS=$2; shift;;
    --event) [[ $# -ge 2 ]] || fail "Missing --event value"; EVENT=$2; shift;;
    --module) [[ $# -ge 2 ]] || fail "Missing --module value"; MODULE=$2; shift;;
    --no-pdf) PDF=0;;
    --skip-tracks) TRACK_DEBUG=0;;
    -*) fail "Unknown option: $1";;
    *) [[ -z "$SIM_DIR" ]] || fail "Specify only one input directory"; SIM_DIR=$1;;
  esac
  shift
done
[[ $MAX_MAPS =~ ^[0-9]+$ ]] || fail "--max-maps must be a nonnegative integer"
[[ $MAX_EVENTS =~ ^[0-9]+$ ]] || fail "--max-events must be a nonnegative integer"
[[ $MAX_DISPLAY_EVENTS =~ ^[0-9]+$ ]] || fail "--max-display-events must be a nonnegative integer"
[[ $EVENT =~ ^(-1|[0-9]+)$ && $MODULE =~ ^(-1|[0-9]+)$ ]] || fail "--event and --module must be nonnegative integers (or -1 for all)"
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
[[ $SIM_DIR == /* ]] || SIM_DIR="$PWD/$SIM_DIR"
[[ -d "$SIM_DIR" ]] || fail "Simulation directory not found: $SIM_DIR"
SIM_DIR=$(CDPATH= cd -- "$SIM_DIR" && pwd -P)
for f in o2sim_HitsRCH.root o2sim_Kine.root o2sim_geometry.root digits_ideal.root digits_active.root digits_PDE.root digits_full.root; do
  [[ -s "$SIM_DIR/$f" ]] || fail "Missing or empty $SIM_DIR/$f. Run run_RICH_digitization.sh first."
done
if (( TRACK_DEBUG )); then
  for f in o2sim_RCHTracksAerogel.root o2sim_RCHTracksPhotoPlane.root; do
    [[ -s "$SIM_DIR/$f" ]] || fail "Missing or empty $SIM_DIR/$f. Run updated run_RICH_digitization.sh first (or --skip-tracks for old data)."
  done
fi
command -v o2-rich-digitize >/dev/null || fail "Load your O2 runtime environment first"
command -v root-config >/dev/null || fail "root-config not found; load O2/ROOT"
: "${O2_ROOT:?Load the O2 environment used for digitization}"
[[ -f "$O2_ROOT/include/RICHBase/Segmentation.h" ]] || fail "Installed RICH segmentation header is missing in $O2_ROOT"
CXX_BIN=${CXX_BIN:-g++}
command -v "$CXX_BIN" >/dev/null || fail "Compiler $CXX_BIN not found"
# Recover header paths from the same loaded runtime environment. The VMC
# header layout varies with the package version (include or include/vmc).
INCS=("-I$O2_ROOT/include")
add_inc(){ [[ -d "$1" ]] && INCS+=("-I$1") || true; }
IFS=: read -r -a ri <<< "${ROOT_INCLUDE_PATH:-}"
for d in ${ri[@]+"${ri[@]}"}; do [[ -n "$d" ]] && add_inc "$d" || true; done
case $(uname -s) in
  Darwin)
    LIB_SUFFIX=dylib
    RICH_LIBRARY_PATH="${DYLD_LIBRARY_PATH:-}:${DYLD_FALLBACK_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"
    LINK_BEFORE=(); LINK_AFTER=()
    ;;
  *)
    LIB_SUFFIX=so
    RICH_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
    LINK_BEFORE=(-Wl,--no-as-needed); LINK_AFTER=(-Wl,--as-needed)
    ;;
esac
IFS=: read -r -a ld <<< "$RICH_LIBRARY_PATH"
for d in ${ld[@]+"${ld[@]}"}; do
  [[ -n "$d" ]] || continue
  add_inc "$d/../include"; add_inc "$d/../include/vmc"
done
if [[ -n ${VMC_ROOT:-} ]]; then add_inc "$VMC_ROOT/include"; add_inc "$VMC_ROOT/include/vmc"; fi
if [[ -n ${MS_GSL_ROOT:-} ]]; then add_inc "$MS_GSL_ROOT/include"; fi
STACK=$(dirname -- "$(dirname -- "$O2_ROOT")")
# Some runtime modules have no library directory (header-only GSL).
for d in "$STACK"/ms_gsl/*/include; do add_inc "$d"; done
for d in "$STACK"/VMC/*/include "$STACK"/VMC/*/include/vmc; do add_inc "$d"; done
# Only add directories that really contain installed RICH libraries.
LIBDIR=""
for d in "$O2_ROOT/lib" "$O2_ROOT/lib64"; do
  if [[ -e "$d/libO2RICHBase.$LIB_SUFFIX" && -e "$d/libO2DataFormatsRICH.$LIB_SUFFIX" ]]; then LIBDIR=$d; break; fi
done
[[ -n "$LIBDIR" ]] || fail "Cannot find the installed RICH libraries in $O2_ROOT/lib or lib64"
for lib in O2ITSMFTSimulation O2SimulationDataFormat O2RICHSimulation O2CommonUtils; do [[ -e "$LIBDIR/lib${lib}.$LIB_SUFFIX" ]] || fail "Missing $LIBDIR/lib${lib}.$LIB_SUFFIX"; done
if [[ -z "$OUT" ]]; then
  OUT="$(dirname -- "$SIM_DIR")/$(basename -- "$SIM_DIR")_debug_digitization"
  if [[ -e "$OUT" || -L "$OUT" ]]; then
    BASE="$OUT"; OUT="${BASE}_$(date +%Y%m%d_%H%M%S)"; i=1
    while [[ -e "$OUT" || -L "$OUT" ]]; do OUT="${BASE}_$(date +%Y%m%d_%H%M%S)_$i"; ((i+=1)); done
  fi
else
  [[ $OUT == /* ]] || OUT="$PWD/$OUT"
fi
[[ ! -e "$OUT" && ! -L "$OUT" ]] || fail "Output path already exists: $OUT"
mkdir -p -- "$(dirname -- "$OUT")"; mkdir -- "$OUT"
OUT=$(CDPATH= cd -- "$OUT" && pwd -P)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/rich-digit-debug.XXXXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
printf '[debug] Simulation: %s\n[debug] Output: %s\n' "$SIM_DIR" "$OUT"
cat > "$TMP/debug_RICH_digitization.cxx" <<'RICH_CPP'
// Standalone, compiled validation of RICH digitization v1. No O2 source changes.
#include "RICHBase/DigitizationGeometry.h"
#include "RICHBase/Segmentation.h"
#include "RICHSimulation/Digitizer.h"
#include "DataFormatsRICH/Digit.h"
#include "ITSMFTSimulation/Hit.h"
#include "SimulationDataFormat/MCTrack.h"
#include "SimulationDataFormat/O2DatabasePDG.h"
#include <TGeoArb8.h>
#include <TGeoVolume.h>
#include <TParameter.h>
#include <cstdlib>
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include <TFile.h>
#include <TTree.h>
#include <TGeoManager.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TGraph.h>
#include <TGraphAsymmErrors.h>
#include <TCanvas.h>
#include <TVirtualPad.h>
#include <TH1F.h>
#include <TLegend.h>
#include <TStyle.h>
#include <TROOT.h>
#include <TNamed.h>
#include <TBox.h>
#include <TMarker.h>
#include <TLatex.h>
#include <TF1.h>
#include <TFitResultPtr.h>
#include <TLine.h>
#include <TColor.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
using namespace o2::rich;
using Truth=o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
namespace fs=std::filesystem;
using U=ULong64_t;
using Key=std::tuple<int,int,int>;
const double pi=std::acos(-1.);
const std::array<const char*,4> names={"ideal","active","PDE","full"};
const std::array<const char*,5> titles={"Raw hits","Ideal","Dead regions","Dead + PDE","Full response"};
const std::array<int,5> colors={kBlack,kBlue+1,kOrange+7,kGreen+2,kMagenta+1};
const std::array<const char*,12> fields={"input","optical","nonOptical","skippedNonOptical","reentries","dead","invalidEnergy","wavelengthCut","pdeRejected","accepted","acceptedOptical","digits"};
enum Field {Input,Optical,NonOptical,Skipped,Reentries,Dead,InvalidEnergy,WavelengthCut,PDERejected,Accepted,AcceptedOptical,Digits};
void require(bool b,const std::string& s){if(!b)throw std::runtime_error(s);}
template<class T>T* object(TFile& f,const char* name){auto* p=f.Get<T>(name);require(p,std::string(f.GetName())+": missing "+name);return p;}
std::unique_ptr<TFile> open(const fs::path& p){std::unique_ptr<TFile> f(TFile::Open(p.c_str(),"READ"));require(f&&!f->IsZombie(),"Cannot open "+p.string());return f;}
template<class T>void bind(TTree* t,const char* n,T* p){require(t->SetBranchAddress(n,p)>=0,std::string("Cannot bind ")+n);}
std::unique_ptr<TH1D> h1(const std::string& n,const std::string& t,int b,double lo,double hi){return std::make_unique<TH1D>(n.c_str(),t.c_str(),b,lo,hi);}
std::unique_ptr<TH2D> h2(const std::string& n,const std::string& t,int bx,double xl,double xh,int by,double yl,double yh){return std::make_unique<TH2D>(n.c_str(),t.c_str(),bx,xl,xh,by,yl,yh);}
struct Mode {
 std::unique_ptr<TFile> file; TTree *tree=nullptr,*stats=nullptr;
 std::vector<Digit> dv; std::vector<Digit>* d=&dv;
 Truth pv,hv; Truth *parents=&pv,*direct=&hv;
 std::array<U,12> v{},total{}; Long64_t event=0;
 TH1D *before=nullptr,*after=nullptr,*res=nullptr,*time=nullptr,*charge=nullptr,*rawTime=nullptr;
 TGraph* pde=nullptr; std::string config; double expectedPDE=0., variancePDE=0.;
 std::unique_ptr<Digitizer> replay; std::array<std::unique_ptr<TH1D>,6> subsetHist;
 std::unique_ptr<TH1D> eventDigits,eventAccepted,labels,parentsCount,truthResidual,offsetX,offsetY;
 std::unique_ptr<TH2D> timeVsCharge,local;
};
struct Raw {int module,row,col,track,parent;bool optical,active;double x,y,z,t,e;};
struct Pixel {int row,col;double x,y;unsigned charge;};
struct Display {Long64_t event;int module;std::vector<Raw> raw;std::array<std::vector<Pixel>,4> digits;};
struct Maps {std::unique_ptr<TH2D> xy,zphi,occupancy;};
struct Candidate {std::vector<const Raw*> hits;};
struct Options {fs::path in,out;int maxMaps=8;Long64_t event=-1;int module=-1;bool pdf=true;Long64_t maxEvents=0;Long64_t maxDisplayEvents=4;bool trackDebug=true;};
struct Report {std::ofstream txt;unsigned long long errors=0;int shown=0;void check(bool ok,const std::string& s){if(!ok){++errors;if(shown++<100)txt<<"FAIL: "<<s<<'\n';}}};
void style(){gROOT->SetBatch(kTRUE);TH1::AddDirectory(kFALSE);gStyle->SetOptStat(0);gStyle->SetOptTitle(0);gStyle->SetPadTickX(1);gStyle->SetPadTickY(1);gStyle->SetCanvasColor(0);gStyle->SetPadColor(0);gStyle->SetFrameFillColor(0);gStyle->SetTitleSize(.052,"XYZ");gStyle->SetLabelSize(.043,"XYZ");gStyle->SetTitleOffset(1.18,"Y");gStyle->SetLegendBorderSize(0);gStyle->SetPalette(kViridis);gStyle->SetNumberContours(100);}
void margins(TVirtualPad* p,bool map=false){p->SetLeftMargin(.14);p->SetRightMargin(map?.16:.045);p->SetBottomMargin(.14);p->SetTopMargin(.065);p->SetTicks(1,1);}
void save(TCanvas& c,const Options& o,const std::string& name){c.Modified();c.Update();if(o.pdf)c.SaveAs((o.out/(name+".pdf")).c_str());else c.SaveAs((o.out/(name+".png")).c_str());}
void lineStyle(TH1* h,int color){h->SetLineColor(color);h->SetLineWidth(2);h->SetMarkerColor(color);h->SetMarkerStyle(20);h->SetMarkerSize(.7);}
void text(double x,double y,const std::string& s,double size=.036){TLatex t;t.SetNDC();t.SetTextSize(size);t.DrawLatex(x,y,s.c_str());}
std::pair<double,double> occupied(const std::vector<TH1*>& hs){double lo=1e99,hi=-1e99;for(auto* h:hs)for(int b=1;b<=h->GetNbinsX();++b)if(h->GetBinContent(b)>0){lo=std::min(lo,h->GetXaxis()->GetBinLowEdge(b));hi=std::max(hi,h->GetXaxis()->GetBinUpEdge(b));}if(hi<=lo)return {hs[0]->GetXaxis()->GetXmin(),hs[0]->GetXaxis()->GetXmax()};double pad=.06*(hi-lo);return {lo-pad,hi+pad};}
void overlay(const Options& o,const std::string& n,const std::vector<TH1*>& hs,const std::vector<std::string>& labels,const std::vector<int>& cols,bool log=false,bool zoom=false){TCanvas c(("c_"+n).c_str(),"",850,700);margins(&c);c.SetLogy(log);double max=0;for(auto*h:hs)max=std::max(max,h->GetMaximum());auto range=occupied(hs);TLegend leg(.55,.72,.93,.92);leg.SetTextSize(.035);for(size_t i=0;i<hs.size();++i){auto*h=hs[i];lineStyle(h,cols[i]);if(i==0){h->SetMaximum(std::max(1.,max*(log?8.:1.4)));h->SetMinimum(log?.5:0.);if(zoom)h->GetXaxis()->SetRangeUser(range.first,range.second);h->Draw("HIST");}else h->Draw("HIST SAME");leg.AddEntry(h,labels[i].c_str(),"l");}leg.Draw();save(c,o,n);hs[0]->GetXaxis()->UnZoom();}
void mapPlot(const Options& o,const std::string& n,const std::array<TH2D*,5>& h){TCanvas c(("c_"+n).c_str(),"",1800,1150);c.Divide(3,2,.002,.002);double mx=0;for(auto* p:h)mx=std::max(mx,p->GetMaximum());for(int i=0;i<5;++i){c.cd(i+1);margins(gPad,true);h[i]->SetMaximum(std::max(1.,mx));h[i]->SetMinimum(0);h[i]->Draw("COLZ");text(.15,.955,titles[i]);}c.cd(6);text(.12,.85,"Common colour scale",.05);text(.12,.76,"Raw: all hit entries",.04);text(.12,.69,"Other panels: fired SiPMs",.04);save(c,o,n);}
void oneMap(const Options& o,const std::string& n,TH2D& h){TCanvas c(("c_"+n).c_str(),"",850,700);margins(&c,true);h.Draw("COLZ");save(c,o,n);}
void stageBar(const Options& o,const std::array<Mode,4>& m){TCanvas c("c_totals","",900,700);margins(&c);TH1D a("totalAccepted",";Configuration;Entries",4,.5,4.5),d("totalDigits","",4,.5,4.5),p("totalPhotons","",4,.5,4.5);for(int i=0;i<4;++i){a.GetXaxis()->SetBinLabel(i+1,titles[i+1]);a.SetBinContent(i+1,m[i].total[Accepted]);d.SetBinContent(i+1,m[i].total[Digits]);p.SetBinContent(i+1,m[i].total[AcceptedOptical]);}a.SetFillColorAlpha(kAzure+1,.30);a.SetLineColor(kAzure+1);a.SetLineWidth(2);a.SetMaximum(1.4*std::max(1.,a.GetMaximum()));a.GetXaxis()->SetLabelSize(.039);a.Draw("HIST");lineStyle(&p,kGreen+2);p.Draw("HIST SAME");lineStyle(&d,kMagenta+1);d.Draw("HIST SAME");TLegend l(.51,.72,.94,.92);l.AddEntry(&a,"Accepted contributions","f");l.AddEntry(&p,"Accepted optical contributions","l");l.AddEntry(&d,"Fired SiPMs","l");l.Draw();save(c,o,"01_stage_totals");}
void moduleDisplay(const Options& o,const Display& d,const Segmentation& seg,const DigitizationGeometry& geo){std::string n="module_ev"+std::to_string(d.event)+"_id"+std::to_string(d.module);TCanvas c(("c_"+n).c_str(),"",1800,1260);c.Divide(3,2,.003,.003);auto&m=geo.modules().at(d.module);double xmin=-9,xmax=9,ymin=-8.5,ymax=8.5;for(int p=0;p<5;++p){c.cd(p+1);margins(gPad);auto* frame=gPad->DrawFrame(xmin,ymin,xmax,ymax,";Local X (longitudinal) [cm];Local Y (transverse) [cm]");frame->GetXaxis()->SetTitleSize(.047);frame->GetYaxis()->SetTitleSize(.047);for(int r=0;r<Segmentation::NRows;++r)for(int col=0;col<Segmentation::NColumns;++col){double x=seg.columnCenter(col),y=seg.rowCenter(r);TBox b(x-.1,y-.1,x+.1,y+.1);b.SetFillColor(kGray);b.SetLineColor(kGray);b.DrawClone();}if(p>0)for(auto& q:d.digits[p-1]){TBox b(q.x-.1,q.y-.1,q.x+.1,q.y+.1);b.SetFillColor(q.charge>1?kMagenta+1:kAzure+2);b.SetLineColor(kBlack);b.SetLineWidth(1);b.DrawClone();}for(auto& r:d.raw){if(p>0)continue;TMarker mark(r.x,r.y,r.optical?20:29);mark.SetMarkerSize(r.optical?.65:1.4);mark.SetMarkerColor(r.optical?(r.active?kGreen+3:kRed+1):kBlack);mark.DrawClone();}gPad->RedrawAxis();text(.15,.955,std::string(titles[p])+" ("+std::to_string(p==0?d.raw.size():d.digits[p-1].size())+")",.033);}c.cd(6);text(.12,.89,"Event "+std::to_string(d.event)+", module "+std::to_string(d.module),.051);text(.12,.79,"Ring "+std::to_string(m.ring)+", tile "+std::to_string(m.tile),.043);text(.12,.66,"Grey: active SiPM area",.04);text(.12,.58,"Green/red: raw optical hit in active/dead area",.032);text(.12,.51,"Black star: raw non-optical hit",.036);text(.12,.43,"Blue: fired SiPM, charge = 1",.037);text(.12,.35,"Magenta: fired SiPM, charge > 1",.037);text(.12,.23,"Identical geometry and axes in every panel",.033);save(c,o,n);}
void efficiency(const Options& o,Mode& m,int k,Report& report){const std::string n=std::string("06_PDE_efficiency_")+names[k];std::unique_ptr<TH1D> b(static_cast<TH1D*>(m.before->Clone((n+"_b").c_str()))),a(static_cast<TH1D*>(m.after->Clone((n+"_a").c_str())));b->Rebin(25);a->Rebin(25);for(int i=0;i<=b->GetNbinsX()+1;++i)require(a->GetBinContent(i)<=b->GetBinContent(i),"Accepted spectrum exceeds active spectrum");TGraphAsymmErrors g(a.get(),b.get(),"cp");TCanvas c(("c_"+n).c_str(),"",850,700);margins(&c);auto* f=c.DrawFrame(100,0,1300,1.05,";Wavelength [nm];Detection probability");(void)f;g.SetMarkerStyle(20);g.SetMarkerSize(.85);g.SetLineColor(kBlue+1);g.SetMarkerColor(kBlue+1);g.Draw("P SAME");TGraph ref;double xmin=0,y=0,xmax=0;m.pde->GetPoint(0,xmin,y);m.pde->GetPoint(m.pde->GetN()-1,xmax,y);ref.SetPoint(ref.GetN(),0,0);ref.SetPoint(ref.GetN(),xmin,0);for(int i=0;i<m.pde->GetN();++i){double x;m.pde->GetPoint(i,x,y);ref.SetPoint(ref.GetN(),x,y);}ref.SetPoint(ref.GetN(),xmax,0);ref.SetPoint(ref.GetN(),1300,0);ref.SetLineColor(kRed+1);ref.SetLineWidth(3);ref.Draw("L SAME");TLegend l(.48,.78,.94,.92);l.AddEntry(&ref,"Reference PDE","l");l.AddEntry(&g,"Measured (25 nm, 68% CP)","pe");l.Draw();save(c,o,n);double expected=0,var=0;for(int i=1;i<=m.before->GetNbinsX();++i){double x=m.before->GetBinCenter(i),p=x>=xmin&&x<=xmax?std::clamp(m.pde->Eval(x),0.,1.):0.;double count=m.before->GetBinContent(i);expected+=count*p;var+=count*p*(1-p);}report.txt<<names[k]<<" PDE expected (exact eligible raw wavelengths)="<<m.expectedPDE<<", observed="<<m.after->GetEntries()<<", sampling sigma="<<std::sqrt(m.variancePDE);if(m.variancePDE>0)report.txt<<", pull="<<(m.after->GetEntries()-m.expectedPDE)/std::sqrt(m.variancePDE);report.txt<<"\n  Cross-check with 1 nm histogram bin centres: expected="<<expected<<", sampling sigma="<<std::sqrt(var)<<"\n";}
// In a limited run, file-level histograms are not valid for the selected prefix.
// Replay the installed response with the recorded configuration and check the
// result against the actual stored digits before using its per-event diagnostics.
std::string configValue(const std::string& config,const std::string& key){
 std::string token=key+"="; auto start=config.find(token);
 require(start!=std::string::npos,"Missing digitizer configuration: "+key);
 start+=token.size(); auto end=config.find(';',start); return config.substr(start,end-start);
}
void prepareSubset(Mode& m,int k,const Options& o){
 DigitizerConfig cfg; cfg.useDeadRegions=k>=1; cfg.usePDE=k>=2;
 cfg.useTimeSmearing=k==3; cfg.rejectPhotonReentries=k==3; cfg.photonsOnly=false;
 cfg.seed=std::stoull(configValue(m.config,"seed"));
 cfg.sptrNs=std::stod(configValue(m.config,"sptrNs"));
 cfg.mipNs=std::stod(configValue(m.config,"mipNs"));
 cfg.minWavelengthNm=std::stod(configValue(m.config,"minWavelengthNm"));
 // Prefer the original embedded curve (no percentage round-trip). If a custom
 // table was used, recover its values from the stored reference graph.
 if(!configValue(m.config,"PDE file").empty()){
   auto path=o.out/(std::string("replay_PDE_")+names[k]+".txt");
   std::ofstream table(path); require(bool(table),"Cannot write replay PDE table");
   table<<std::setprecision(std::numeric_limits<double>::max_digits10);
   for(int i=0;i<m.pde->GetN();++i){double x,y;m.pde->GetPoint(i,x,y);table<<x<<' '<<y*100.<<'\n';}
   table.close();require(bool(table),"Cannot save replay PDE table");cfg.pdeFile=path.string();
 }
 m.replay=std::make_unique<Digitizer>(cfg);
 const auto& curve=m.replay->pdeTable(); require(curve.size()==size_t(m.pde->GetN()),"Replay PDE graph size mismatch");
 for(size_t i=0;i<curve.size();++i){double x,y;m.pde->GetPoint(i,x,y);require(std::abs(curve[i].first-x)<1e-10&&std::abs(curve[i].second-y)<1e-12,"Replay PDE curve mismatch");}
 std::array<TH1D**,6> dest={&m.before,&m.after,&m.res,&m.time,&m.charge,&m.rawTime};
 for(size_t i=0;i<dest.size();++i){auto* original=*dest[i];m.subsetHist[i].reset(static_cast<TH1D*>(original->Clone()));m.subsetHist[i]->SetDirectory(nullptr);m.subsetHist[i]->Reset();*dest[i]=m.subsetHist[i].get();}
}
void fillSubset(Mode& m,const std::vector<Raw>& raw,Long64_t ev){
 std::vector<ResponseHit> input;input.reserve(raw.size());
 for(const auto& r:raw){input.push_back({r.module,r.track,r.parent,r.optical,r.x,r.y,r.t,r.e});m.rawTime->Fill(r.t);}
 auto result=m.replay->process(input);const auto& s=result.stats;
 std::array<U,12> counts={s.input,s.optical,s.nonOptical,s.skippedNonOptical,s.reentries,s.dead,s.invalidEnergy,s.wavelengthCut,s.pdeRejected,s.accepted,s.acceptedOptical,s.digits};
 auto error="Subset replay disagrees with stored digits at event "+std::to_string(ev)+" in "+m.file->GetName();
 require(counts==m.v&&result.channels.size()==m.d->size(),error);
 for(size_t i=0;i<result.channels.size();++i){const auto& c=result.channels[i];const auto& d=m.d->at(i);
   require(c.module==d.getModule()&&c.row==d.getRow()&&c.column==d.getColumn()&&c.charge==d.getCharge()&&std::abs(c.timeNs-d.getTime())<1e-9,error);
   std::set<int> direct,parents;for(const auto& label:m.direct->getLabels(i))direct.insert(label.getTrackID());for(const auto& label:m.parents->getLabels(i))parents.insert(label.getTrackID());
   require(direct==std::set<int>(c.hitTracks.begin(),c.hitTracks.end())&&parents==std::set<int>(c.parentTracks.begin(),c.parentTracks.end()),error+" (truth)");
   m.res->Fill(d.getTime()-c.trueTimeNs);m.time->Fill(d.getTime());m.charge->Fill(d.getCharge());
 }
 for(double w:result.activeWavelengths)m.before->Fill(w);for(double w:result.acceptedWavelengths)m.after->Fill(w);
}
// Auxiliary reference validation. Does not alter the existing SiPM plots.
namespace trackdebug {
using Hit=o2::itsmft::Hit;
const std::array<const char*,2> refNames={"Aerogel","PhotoPlane"};
const std::array<const char*,2> refBranches={"RCHAerogelTrackHit","RCHPhotoPlaneTrackHit"};
const std::array<const char*,2> refPrefixes={"RCHAerogelTrackRef","RCHPhotoPlaneTrackRef"};
#define REF_INT_FIELDS(F) F(label) F(pdg) F(mother) F(sector) F(ring) F(tile) F(isPrimary)
#define REF_REAL_FIELDS(F) F(charge) F(x) F(y) F(z) F(localX) F(localY) F(localZ) F(px) F(py) F(pz) F(p) F(eta) F(phi) F(t_true) F(t) F(vx) F(vy) F(vz) F(pvx) F(pvy) F(pvz)
struct Columns {
 Long64_t event=-1; int n=0;
 #define DECL_I(name) std::vector<int>* name=nullptr;
 #define DECL_D(name) std::vector<double>* name=nullptr;
 REF_INT_FIELDS(DECL_I) REF_REAL_FIELDS(DECL_D)
 #undef DECL_I
 #undef DECL_D
 void attach(TTree* tree){bind(tree,"event",&event);bind(tree,"n",&n);
 #define ATTACH(name) bind(tree,#name,&name);
 REF_INT_FIELDS(ATTACH) REF_REAL_FIELDS(ATTACH)
 #undef ATTACH
 }
 bool sizes() const {if(n<0)return false;
 #define SIZE(name) if(!name||name->size()!=size_t(n))return false;
 REF_INT_FIELDS(SIZE) REF_REAL_FIELDS(SIZE)
 #undef SIZE
 return true;}
};
#undef REF_INT_FIELDS
#undef REF_REAL_FIELDS
struct Ref {int ring,tile; double half; TGeoHMatrix matrix; std::array<double,16> vertices;};
// Tolerant transverse containment test for the convex Arb8 footprint.
bool insideFootprint(const Ref& r,const double* local){
 double f=std::clamp((local[2]+r.half)/(2*r.half),0.,1.);double x[4],y[4];
 for(int i=0;i<4;++i){x[i]=r.vertices[2*i]+f*(r.vertices[2*(i+4)]-r.vertices[2*i]);y[i]=r.vertices[2*i+1]+f*(r.vertices[2*(i+4)+1]-r.vertices[2*i+1]);}
 bool positive=false,negative=false;for(int i=0;i<4;++i){int j=(i+1)%4;double dx=x[j]-x[i],dy=y[j]-y[i];double cross=dx*(local[1]-y[i])-dy*(local[0]-x[i]);double tol=.002*std::hypot(dx,dy);positive|=cross>tol;negative|=cross< -tol;}return !(positive&&negative);
}
struct Surface {
 std::unique_ptr<TFile> f; TTree* tree=nullptr; Columns c;
 std::vector<Hit> raw; std::vector<Hit>* hits=&raw;
 std::map<int,Ref> geometry;
 std::map<std::string,std::unique_ptr<TH1D>> h;
 std::map<std::string,std::unique_ptr<TH2D>> hmap;
 double sigma=0.; U nraw=0,nout=0,nduplicates=0,unknown=0,matchedPhotons=0,matchedParents=0;
 std::map<int,U> species;
 double minp=std::numeric_limits<double>::infinity(),sumdt=0.,sumdt2=0.;
};
bool equal(double a,double b,double tol=1e-8){return a==b||(std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=tol);}
double pdgCharge(int pdg){
 if(auto* p=o2::O2DatabasePDG::Instance()->GetParticle(pdg))return p->Charge()/3.;
 auto code=std::abs(static_cast<long long>(pdg));
 if(code>=1000000000LL&&code<=1099999999LL)return (pdg<0?-1.:1.)*((code/10000)%1000);
 return std::numeric_limits<double>::quiet_NaN();
}
std::map<std::string,std::string> settings(const fs::path& p){
 std::map<std::string,std::string> m;std::ifstream f(p);std::string item;
 while(std::getline(f,item,';')){auto eq=item.find('=');if(eq!=std::string::npos){auto v=item.substr(eq+1);while(!v.empty()&&(v.back()=='\n'||v.back()=='\r'))v.pop_back();m[item.substr(0,eq)]=v;}}
 return m;
}
void makeHist(Surface& s,int k,double xyMax,double zMax){
 const std::string tag=refNames[k];
 auto add=[&](const char* n,const char* title,int b,double lo,double hi){s.h[n]=h1(tag+"_"+n,title,b,lo,hi);};
 auto map=[&](const char* n,const char* title,int bx,double xl,double xh,int by,double yl,double yh){s.hmap[n]=h2(tag+"_"+n,title,bx,xl,xh,by,yl,yh);};
 add("multiplicity",";Reference tracks per event;Events",1000,-.5,999.5);s.h.at("multiplicity")->SetCanExtend(TH1::kXaxis);
 add("momentum",";Crossing momentum [GeV/c];Tracks",250,0,25);add("low_momentum",";Crossing momentum [GeV/c];Tracks",200,0,1);
 add("pt",";Crossing p_{T} [GeV/c];Tracks",250,0,25);add("eta",";Crossing #eta;Tracks",200,-5,5);add("phi",";Crossing #varphi [rad];Tracks",180,-pi,pi);
 add("charge",";PDG charge [e];Tracks",21,-10.5,10.5);add("primary",";MC primary flag;Tracks",2,-.5,1.5);
 add("radius",";Global transverse radius [cm];Tracks",300,0,xyMax);add("z",";Global Z [cm];Tracks",250,-zMax,zMax);
 add("local_depth",";Local Z [#mum];Tracks",200,-std::max(20.,s.geometry.empty()?20.:s.geometry.begin()->second.half*1.5e4),std::max(20.,s.geometry.empty()?20.:s.geometry.begin()->second.half*1.5e4));
 add("true_time",";Arrival time [ns];Tracks",2000,-5,95);add("smeared_time",";Arrival time [ns];Tracks",2000,-5,95);
 const double residualMax=std::max(500.,8*s.sigma);add("time_residual",";Smeared - true time [ps];Tracks",200,-residualMax,residualMax);
 add("photons_per_track",";Raw optical hits with this mother ID;Reference tracks",200,-.5,199.5);s.h.at("photons_per_track")->SetCanExtend(TH1::kXaxis);
 map("global_XY",";Global X [cm];Global Y [cm];Tracks",250,-xyMax,xyMax,250,-xyMax,xyMax);
 map("global_Z_phi",";Global Z [cm];Global #varphi [rad];Tracks",250,-zMax,zMax,180,-pi,pi);
 map("local_XY",";Local X [cm];Local Y [cm];Tracks",240,-12,12,240,-12,12);
 map("production_vertex",";Production Z [cm];Production radius [cm];Tracks",250,-zMax,zMax,250,0,xyMax);
 map("production_vs_crossing_p",";Production p [GeV/c];Crossing p [GeV/c];Tracks",200,0,25,200,0,25);
 map("time_vs_momentum",";Crossing momentum [GeV/c];True arrival time [ns];Tracks",200,0,25,250,-5,45);
 map("ring_tile",";Ring;Tile;Tracks",60,-.5,59.5,100,-.5,99.5);
}
void init(Surface& s,int k,const Options& o,TTree* ht,Long64_t total,TGeoManager& gm,const DigitizationGeometry& geo,Report& r,const std::map<std::string,std::string>& cfg){
 s.f=open(o.in/(std::string("o2sim_RCHTracks")+refNames[k]+".root"));s.tree=object<TTree>(*s.f,"tracks");
 require(s.tree->GetEntries()==total,"Auxiliary output event count differs from simulation");s.c.attach(s.tree);
 require(ht->GetBranch(refBranches[k]),std::string("Missing auxiliary branch ")+refBranches[k]);
 ht->SetBranchStatus((std::string(refBranches[k])+"*").c_str(),1);bind(ht,refBranches[k],&s.hits);
 require(std::string(object<TNamed>(*s.f,"RCHTrackReferenceSource")->GetTitle())==refBranches[k],"Wrong reference source metadata");
 s.sigma=object<TParameter<double>>(*s.f,"trackTimeResolutionPs")->GetVal();require(std::isfinite(s.sigma)&&s.sigma>=0,"Invalid track timing resolution metadata");
 auto* mt=object<TTree>(*s.f,"RCHReferenceGeometry");int sector,ring,tile;double half,tr[3],rot[9];std::string* path=nullptr;
 bind(mt,"sector",&sector);bind(mt,"ring",&ring);bind(mt,"tile",&tile);bind(mt,"halfThickness",&half);bind(mt,"translation",tr);bind(mt,"rotation",rot);bind(mt,"path",&path);
 int nTiles=0;std::set<std::pair<int,int>> expected;for(auto& mod:geo.modules()){nTiles=std::max(nTiles,mod.tile+1);expected.emplace(mod.ring,mod.tile);}
 for(Long64_t i=0;i<mt->GetEntries();++i){require(mt->GetEntry(i)>0&&path,"Cannot read reference geometry metadata");
   require(gm.cd(path->c_str()),"Reference path not found in actual simulation geometry: "+*path);
   auto* v=gm.GetCurrentVolume();auto* mat=gm.GetCurrentMatrix();require(v&&mat,"Missing actual reference volume/matrix");
   require(std::string(v->GetName())==std::string(refPrefixes[k])+"_"+std::to_string(ring)+"_"+std::to_string(tile),"Wrong reference geometry name");
   auto* shape=dynamic_cast<TGeoArb8*>(v->GetShape());require(shape,"Invalid reference geometry shape");
   r.check(equal(half,shape->GetDz(),1e-10)&&half>0,"Reference thickness metadata mismatch");
   const std::string thicknessKey=k==0?"RICHBase.aerogelTrackReferenceThickness":"RICHBase.photoPlaneTrackReferenceThickness";
   if(auto it=cfg.find(thicknessKey);it!=cfg.end())r.check(equal(2*half,std::stod(it->second),1e-10),"Reference thickness differs from simulation configuration");
   r.check(expected.count({ring,tile})&&sector==ring*nTiles+tile,"Invalid reference sector/ring/tile mapping");
   for(int j=0;j<3;++j)r.check(equal(tr[j],mat->GetTranslation()[j],1e-8),"Reference translation mismatch");
   for(int j=0;j<9;++j)r.check(equal(rot[j],mat->GetRotationMatrix()[j],1e-8),"Reference rotation mismatch");
   Ref ref{ring,tile,shape->GetDz(),TGeoHMatrix(*mat),{}};std::copy_n(shape->GetVertices(),16,ref.vertices.begin());require(s.geometry.emplace(sector,std::move(ref)).second,"Duplicate reference geometry sector");
 }
 mt->ResetBranchAddresses();
 const std::string flag=k==0?"RICHBase.enableAerogelTrackReference":"RICHBase.enablePhotoPlaneTrackReference";
 if(auto it=cfg.find(flag);it!=cfg.end())r.check(s.geometry.size()==(it->second=="true"?expected.size():0),"Reference tile count differs from enabled/disabled setting");
 else if(!s.geometry.empty())r.check(s.geometry.size()==expected.size(),"Reference geometry count differs from barrel module count");
 r.txt<<refNames[k]<<": reference tiles="<<s.geometry.size()<<", effective sigma="<<s.sigma<<" ps\n";
}
void timing(const Options& o,Surface& s,int k,Report& r){
 auto* h=s.h.at("time_residual").get();std::string tag=refNames[k];
 overlay(o,tag+"_arrival_times",{s.h.at("true_time").get(),s.h.at("smeared_time").get()},{"True (same tracks)","Smeared (same tracks)"},{kBlack,kRed+1},false,true);
 TCanvas c(("c_trackres_"+tag).c_str(),"",850,700);margins(&c);lineStyle(h,kBlue+1);h->SetMinimum(0);h->SetMaximum(std::max(1.,h->GetMaximum()*1.4));h->Draw("E");
 double width=std::max(20.,5*s.sigma);h->GetXaxis()->SetRangeUser(-width,width);
 TF1 fit(("trackfit_"+tag).c_str(),"gaus",-width,width);
 if(s.sigma>0&&h->GetEntries()>=30&&h->GetStdDev()>0){fit.SetParameters(h->GetMaximum(),0.,s.sigma);auto status=h->Fit(&fit,"Q0RSN");if(int(status)==0){fit.SetLineColor(kRed+1);fit.SetLineWidth(2);fit.Draw("SAME");std::ostringstream t;t<<std::fixed<<std::setprecision(2)<<"Fit #sigma = "<<fit.GetParameter(2)<<" #pm "<<fit.GetParError(2)<<" ps";text(.46,.87,t.str(),.033);r.txt<<tag<<" Gaussian sigma [ps]: "<<fit.GetParameter(2)<<" +/- "<<fit.GetParError(2)<<'\n';}}
 double mean=s.nout?s.sumdt/s.nout:0.,rms=s.nout?std::sqrt(std::max(0.,s.sumdt2/s.nout-mean*mean)):0.;
 std::ostringstream t;t<<std::fixed<<std::setprecision(2)<<"RMS = "<<rms<<" ps; expected "<<s.sigma<<" ps";text(.45,.81,t.str(),.033);save(c,o,tag+"_time_resolution");h->GetXaxis()->UnZoom();
 r.txt<<tag<<" residual mean/RMS [ps]: "<<mean<<" / "<<rms<<"; N="<<s.nout<<"; expected sigma="<<s.sigma<<" ps\n";
 if(s.sigma==0.)r.check(s.sumdt2<1e-14,"Nonzero residual with track smearing disabled");
 else if(s.nout>=30)r.txt<<"  Approximate sampling uncertainty on RMS [ps]: "<<s.sigma/std::sqrt(2.*(s.nout-1))<<" (statistical diagnostic, not a hard cut)\n";
 else r.txt<<"  Limited statistics: no reliable timing-width validation yet.\n";
}
void eventDisplay(const Options& o,Long64_t ev,const std::vector<std::array<double,3>>& optical,const std::array<std::vector<std::array<double,3>>,2>& refs,double xyMax,double zMax){
 TCanvas c(("c_track_ev"+std::to_string(ev)).c_str(),"",1600,720);c.Divide(2,1);
 std::array<std::unique_ptr<TGraph>,6> graphs;
 for(int p=0;p<2;++p){c.cd(p+1);margins(gPad);auto* frame=p==0?gPad->DrawFrame(-xyMax,-xyMax,xyMax,xyMax,";Global X [cm];Global Y [cm]"):gPad->DrawFrame(-zMax,-pi,zMax,pi,";Global Z [cm];Global #varphi [rad]");(void)frame;
   TLegend leg(.47,.75,.94,.91);leg.SetTextSize(.031);
   for(int k=0;k<3;++k){auto& g=graphs[p*3+k];g=std::make_unique<TGraph>();auto& v=k==0?optical:refs[k-1];for(auto& a:v)g->SetPoint(g->GetN(),p==0?a[0]:a[2],p==0?a[1]:std::atan2(a[1],a[0]));g->SetMarkerStyle(k==0?20:k==1?29:24);g->SetMarkerSize(k==0?.35:1.15);g->SetMarkerColor(k==0?kGray+2:k==1?kBlue+1:kRed+1);if(g->GetN())g->Draw("P SAME");std::string label=std::string(k==0?"Raw photons":k==1?"Aerogel tracks":"Photo-plane tracks")+" ("+std::to_string(v.size())+")";leg.AddEntry(g.get(),label.c_str(),"p");}leg.DrawClone();text(.16,.94,"Event "+std::to_string(ev));
 }
 save(c,o,"track_event_"+std::to_string(ev));
}
U run(const Options& parent,Long64_t ne,Long64_t total,TGeoManager& gm,DigitizationGeometry& geo,double xyMax,double zMax){
 Options o=parent;o.out=parent.out/"track_references";fs::create_directory(o.out);Report r;r.txt.open(o.out/"track_validation_summary.txt");require(bool(r.txt),"Cannot open track report");r.txt<<std::setprecision(10)<<"Auxiliary MC tracking reference validation\nProcessed events: "<<ne<<" / "<<total<<'\n';
 auto cfg=settings(o.in/"simulation_config.txt");double threshold=.010;if(const char* env=std::getenv("TRACK_REF_MIN_MOMENTUM_GEV"))threshold=std::stod(env);if(auto it=cfg.find("RICHBase.trackReferenceMinMomentum");it!=cfg.end())threshold=std::stod(it->second);require(std::isfinite(threshold)&&threshold>=0.,"Invalid track momentum threshold");r.txt<<"Momentum threshold [GeV/c]: "<<threshold<<" (simulation_config.txt, or environment/default)\n";
 auto hf=open(o.in/"o2sim_HitsRCH.root"),kf=open(o.in/"o2sim_Kine.root");auto* ht=object<TTree>(*hf,"o2sim");auto* kt=object<TTree>(*kf,"o2sim");require(ht->GetEntries()==total&&kt->GetEntries()==total,"Track debug event count mismatch");
 ht->SetBranchStatus("*",0);kt->SetBranchStatus("*",0);kt->SetBranchStatus("MCTrack*",1);ht->SetBranchStatus("RCHHit*",1);
 std::vector<o2::MCTrack> tv;auto* tracks=&tv;bind(kt,"MCTrack",&tracks);std::vector<Hit> sv;auto* silicon=&sv;bind(ht,"RCHHit",&silicon);
 std::array<Surface,2> surfaces;for(int k=0;k<2;++k){init(surfaces[k],k,o,ht,total,gm,geo,r,cfg);makeHist(surfaces[k],k,xyMax,zMax);}
 std::map<std::pair<int,int>,int> siliconModules;for(size_t i=0;i<geo.modules().size();++i){auto& m=geo.modules()[i];siliconModules[{m.ring,m.tile}]=int(i);}
 Segmentation seg;auto footprint=h1("photo_footprint",";Track position projected onto silicon;Tracks",3,-.5,2.5);footprint->GetXaxis()->SetBinLabel(1,"Active SiPM");footprint->GetXaxis()->SetBinLabel(2,"Dead region");footprint->GetXaxis()->SetBinLabel(3,"Outside rectangle");
 auto pairTime=h1("matched_true_delta_time",";t_{photo,true}-t_{aero,true} [ns];Matched tracks",500,-10,40);
 auto pairTimeSmeared=h1("matched_smeared_delta_time",";t_{photo}-t_{aero} [ns];Matched tracks",500,-10,40);
 auto pairResidual=h1("matched_delta_time_residual",";Smeared - true #Delta t [ps];Matched tracks",200,-std::max(500.,8*std::hypot(surfaces[0].sigma,surfaces[1].sigma)),std::max(500.,8*std::hypot(surfaces[0].sigma,surfaces[1].sigma)));
 auto pairP=h2("matched_momentum",";Aerogel p [GeV/c];Photo-plane p [GeV/c];Matched tracks",200,0,25,200,0,25);
 auto pairDistance=h1("matched_distance",";Straight-line distance between references [cm];Matched tracks",300,0,300);
 auto pairAngle=h1("matched_direction_change",";Angle between crossing momenta [rad];Matched tracks",200,0,pi);
 auto pairSectors=h1("matched_sector",";Same sector flag;Matched tracks",2,-.5,1.5);
 U nmatched=0;int ndisplay=0;std::ofstream csv(o.out/"track_event_statistics.csv");csv<<"event,aerogel_raw,aerogel_tracks,photoplane_raw,photoplane_tracks,matched,raw_optical_hits,aerogel_matched_photon_hits,photoplane_matched_photon_hits\n";
 for(Long64_t ev=0;ev<ne;++ev){require(ht->GetEntry(ev)>0&&kt->GetEntry(ev)>0,"Cannot read reference event");
  const bool display=o.maxMaps>0&&ndisplay<o.maxMaps&&(o.event>=0?ev==o.event:(o.maxDisplayEvents==0||ev<o.maxDisplayEvents));
  std::map<int,U> photons;std::vector<std::array<double,3>> opticalPoints;U rawOptical=0;
  for(auto& h:*silicon){int id=h.GetTrackID();if(id<0||size_t(id)>=tracks->size())continue;auto& mc=tracks->at(id);if(mc.GetPdgCode()!=50000050)continue;++rawOptical;++photons[mc.getMotherTrackId()];if(display){if(o.module>=0){auto loc=geo.locate(h.GetDetectorID(),{h.GetX(),h.GetY(),h.GetZ()});if(loc.module!=o.module)continue;}opticalPoints.push_back({h.GetX(),h.GetY(),h.GetZ()});}}
  std::array<std::map<int,size_t>,2> indices;std::array<std::vector<std::array<double,3>>,2> refPoints;std::array<U,2> photonMatched{};
  for(int k=0;k<2;++k){auto& s=surfaces[k];auto& c=s.c;const std::string tag=std::string(refNames[k])+" event "+std::to_string(ev)+": ";auto check=[&](bool b,const std::string& msg){r.check(b,tag+msg);};
   require(s.tree->GetEntry(ev)>0&&c.sizes(),tag+"invalid track tree vector sizes");check(c.event==ev,"event index mismatch");s.nraw+=s.hits->size();
   std::map<int,const Hit*> first;
   for(auto& h:*s.hits){int id=h.GetTrackID();require(id>=0&&size_t(id)<tracks->size(),tag+"invalid raw MC label");auto& mc=tracks->at(id);double q=pdgCharge(mc.GetPdgCode());check(mc.GetPdgCode()!=50000050,"optical hit in reference branch");check(!std::isfinite(q)||q!=0.,"neutral PDG in reference branch");double p=std::hypot(std::hypot(h.GetPx(),h.GetPy()),h.GetPz());check(std::isfinite(p)&&p>=threshold-std::max(1e-9,threshold*1e-7)&&p>0.,"raw momentum below threshold");check(h.IsEntering()&&h.IsEnteringStart()&&h.GetEnergyLoss()==0.,"reference hit is not an entrance with zero deposit");check(equal(h.GetX(),h.GetStartX())&&equal(h.GetY(),h.GetStartY())&&equal(h.GetZ(),h.GetStartZ()),"raw reference entrance/end position mismatch");auto [it,inserted]=first.emplace(id,&h);if(!inserted){++s.nduplicates;check(false,"duplicate raw reference MC label");if(h.GetTime()<it->second->GetTime())it->second=&h;}}
   check(size_t(c.n)==first.size(),"unique raw / output count mismatch");s.h.at("multiplicity")->Fill(c.n);s.nout+=c.n;
   for(int i=0;i<c.n;++i){int id=c.label->at(i);require(id>=0&&size_t(id)<tracks->size(),tag+"invalid output MC label");check(indices[k].emplace(id,size_t(i)).second,"duplicate output label");auto it=first.find(id);require(it!=first.end(),tag+"output track missing from raw reference branch");const auto& h=*it->second;const auto& mc=tracks->at(id);auto gi=s.geometry.find(c.sector->at(i));require(gi!=s.geometry.end(),tag+"unknown reference sector");const auto& g=gi->second;auto get=[&](std::vector<double>* v){return v->at(i);};
    double x=get(c.x),y=get(c.y),z=get(c.z),px=get(c.px),py=get(c.py),pz=get(c.pz),p=get(c.p),pt=std::hypot(px,py),q=get(c.charge),tt=get(c.t_true),ts=get(c.t),dt=(ts-tt)*1000.;double xyz[3]={x,y,z},local[3];g.matrix.MasterToLocal(xyz,local);
    check(c.pdg->at(i)==mc.GetPdgCode()&&c.mother->at(i)==mc.getMotherTrackId()&&c.isPrimary->at(i)==int(mc.isPrimary()),"MC metadata mismatch");check(c.sector->at(i)==h.GetDetectorID()&&c.ring->at(i)==g.ring&&c.tile->at(i)==g.tile,"sector mapping mismatch");
    double expectedQ=pdgCharge(mc.GetPdgCode());if(std::isfinite(expectedQ))check(equal(q,expectedQ)&&q!=0.,"PDG charge mismatch or neutral");else{++s.unknown;check(std::isnan(q),"unknown PDG charge should be NaN");}
    check(equal(x,h.GetX())&&equal(y,h.GetY())&&equal(z,h.GetZ()),"global position changed");check(equal(px,h.GetPx())&&equal(py,h.GetPy())&&equal(pz,h.GetPz()),"crossing momentum changed");check(equal(p,std::hypot(pt,pz)),"momentum magnitude mismatch");check(equal(get(c.eta),pt>0?std::asinh(pz/pt):std::copysign(std::numeric_limits<double>::infinity(),pz))&&equal(get(c.phi),std::atan2(py,px)),"direction mismatch");
    check(equal(local[0],get(c.localX))&&equal(local[1],get(c.localY))&&equal(local[2],get(c.localZ)),"local transformation mismatch");check(std::abs(local[2])<=g.half+.002,"reference hit outside layer depth tolerance (20 um)");check(insideFootprint(g,local),"reference hit outside transverse footprint tolerance (20 um)");
    check(equal(get(c.vx),mc.Vx())&&equal(get(c.vy),mc.Vy())&&equal(get(c.vz),mc.Vz())&&equal(get(c.pvx),mc.Px())&&equal(get(c.pvy),mc.Py())&&equal(get(c.pvz),mc.Pz()),"production state mismatch");check(equal(tt,double(h.GetTime())*1e9)&&std::isfinite(ts),"true time or smeared time invalid");if(s.sigma==0.)check(equal(tt,ts,1e-12),"unexpected smearing");
    if(std::isfinite(dt)){s.sumdt+=dt;s.sumdt2+=dt*dt;s.h.at("time_residual")->Fill(dt);}s.minp=std::min(s.minp,p);++s.species[mc.GetPdgCode()];auto fill=[&](const char* key,double v){if(std::isfinite(v))s.h.at(key)->Fill(v);};auto map=[&](const char* key,double a,double b){if(std::isfinite(a)&&std::isfinite(b))s.hmap.at(key)->Fill(a,b);};
    fill("momentum",p);fill("low_momentum",p);fill("pt",pt);fill("eta",get(c.eta));fill("phi",get(c.phi));fill("charge",q);fill("primary",c.isPrimary->at(i));fill("radius",std::hypot(x,y));fill("z",z);fill("local_depth",local[2]*1e4);fill("true_time",tt);fill("smeared_time",ts);fill("photons_per_track",photons[id]);
    map("global_XY",x,y);map("global_Z_phi",z,std::atan2(y,x));map("local_XY",local[0],local[1]);map("production_vertex",get(c.vz),std::hypot(get(c.vx),get(c.vy)));map("production_vs_crossing_p",std::hypot(std::hypot(get(c.pvx),get(c.pvy)),get(c.pvz)),p);map("time_vs_momentum",p,tt);map("ring_tile",g.ring,g.tile);
    photonMatched[k]+=photons[id];if(photons[id])++s.matchedParents;
    auto si=siliconModules.find({g.ring,g.tile});if(k==1&&si!=siliconModules.end()){double lp[3];geo.modules().at(si->second).l2g.MasterToLocal(xyz,lp);const bool in=std::abs(lp[0])<=9.&&std::abs(lp[1])<=8.5;footprint->Fill(!in?2:seg.locate(lp[0],lp[1]).active?0:1);}
    if(display&&(o.module<0||(si!=siliconModules.end()&&si->second==o.module)))refPoints[k].push_back({x,y,z});
   }
   s.matchedPhotons+=photonMatched[k];
  }
  U matched=0;auto& a=surfaces[0].c;auto& b=surfaces[1].c;
  for(auto [id,i]:indices[0]){auto it=indices[1].find(id);if(it==indices[1].end())continue;auto j=it->second;++matched;
   double td=b.t_true->at(j)-a.t_true->at(i),sd=b.t->at(j)-a.t->at(i);pairTime->Fill(td);pairTimeSmeared->Fill(sd);pairResidual->Fill((sd-td)*1000.);pairP->Fill(a.p->at(i),b.p->at(j));pairDistance->Fill(std::hypot(std::hypot(b.x->at(j)-a.x->at(i),b.y->at(j)-a.y->at(i)),b.z->at(j)-a.z->at(i)));pairSectors->Fill(a.sector->at(i)==b.sector->at(j));double den=a.p->at(i)*b.p->at(j);if(den>0)pairAngle->Fill(std::acos(std::clamp((a.px->at(i)*b.px->at(j)+a.py->at(i)*b.py->at(j)+a.pz->at(i)*b.pz->at(j))/den,-1.,1.)));
  }nmatched+=matched;csv<<ev<<','<<surfaces[0].hits->size()<<','<<a.n<<','<<surfaces[1].hits->size()<<','<<b.n<<','<<matched<<','<<rawOptical<<','<<photonMatched[0]<<','<<photonMatched[1]<<'\n';
  if(display){eventDisplay(o,ev,opticalPoints,refPoints,xyMax,zMax);++ndisplay;}
 }
 for(int k=0;k<2;++k){auto& s=surfaces[k];std::string tag=refNames[k];r.txt<<"\n"<<tag<<": raw="<<s.nraw<<", output="<<s.nout<<", raw duplicates="<<s.nduplicates<<", unknown PDG charges="<<s.unknown<<"\n";if(s.nout)r.txt<<"Minimum observed p [GeV/c]: "<<s.minp<<"\n";else r.txt<<"WARNING: no reference tracks; cannot establish spatial/timing response.\n";r.txt<<"Raw optical hit entries with a matching mother: "<<s.matchedPhotons<<"; reference tracks with optical hits: "<<s.matchedParents<<"\nPDG counts:";for(auto [pdg,n]:s.species)r.txt<<' '<<pdg<<':'<<n;r.txt<<'\n';
   for(auto& [key,h]:s.h)if(key!="true_time"&&key!="smeared_time"&&key!="time_residual")overlay(o,tag+"_"+key,{h.get()},{tag},{k==0?kBlue+1:kRed+1},key=="momentum"||key=="pt",true);
   for(auto& [key,h]:s.hmap)oneMap(o,tag+"_"+key,*h);
   if(!s.species.empty()){auto species=h1(tag+"_PDG",";PDG code;Tracks",s.species.size(),0,s.species.size());int bin=1;for(auto [pdg,n]:s.species){species->GetXaxis()->SetBinLabel(bin,std::to_string(pdg).c_str());species->SetBinContent(bin++,n);}s.h["PDG"]=std::move(species);overlay(o,tag+"_PDG",{s.h.at("PDG").get()},{tag},{kBlue+1},true,false);}
   timing(o,s,k,r);
   if(ne==total){for(auto name:{"hTrueTime","hSmearedTime","hTimeResidual","hMomentum"})r.check(object<TH1D>(*s.f,name)->GetEntries()==s.nout,tag+" stored histogram count mismatch: "+name);}
 }
 overlay(o,"comparison_multiplicity",{surfaces[0].h.at("multiplicity").get(),surfaces[1].h.at("multiplicity").get()},{"Aerogel","Photo-plane"},{kBlue+1,kRed+1},false,true);
 overlay(o,"comparison_momentum",{surfaces[0].h.at("momentum").get(),surfaces[1].h.at("momentum").get()},{"Aerogel","Photo-plane"},{kBlue+1,kRed+1},true,true);
 overlay(o,"photo_plane_projected_footprint",{footprint.get()},{"Photo-plane tracks"},{kRed+1});
 overlay(o,"matched_arrival_time_difference",{pairTime.get(),pairTimeSmeared.get()},{"True #Delta t","Smeared #Delta t"},{kBlack,kRed+1},false,true);
 overlay(o,"matched_time_difference_residual",{pairResidual.get()},{"Same MC track, both surfaces"},{kBlue+1},false,true);
 overlay(o,"matched_straight_line_distance",{pairDistance.get()},{"Same MC track, both surfaces"},{kBlue+1},false,true);
 overlay(o,"matched_direction_change",{pairAngle.get()},{"Same MC track, both surfaces"},{kBlue+1},false,true);
 overlay(o,"matched_same_sector",{pairSectors.get()},{"Same MC track, both surfaces"},{kBlue+1});oneMap(o,"matched_momentum",*pairP);
 r.txt<<"\nMatched references by (event, MC track ID): "<<nmatched<<"\nPhoto-plane projection counts (active/dead/outside rectangle): "<<footprint->GetBinContent(1)<<" / "<<footprint->GetBinContent(2)<<" / "<<footprint->GetBinContent(3)<<"\nExpected matched #Delta t residual sigma for independent reference errors [ps]: "<<std::hypot(surfaces[0].sigma,surfaces[1].sigma)<<"; observed histogram RMS: "<<pairResidual->GetStdDev()<<"\nNegative true delta times may occur for inward or curling tracks; no positivity cut is applied.\nStraight-line separation is NOT integrated track length.\nGeometry transforms, depth and transverse footprint checked; a transport/overlap study is still required.\nDetailed tracking event displays: "<<ndisplay<<"\nStructural consistency failures: "<<r.errors<<'\n';
 TFile out((o.out/"track_debug_histograms.root").c_str(),"RECREATE");require(!out.IsZombie(),"Cannot create tracking debug ROOT file");for(auto& s:surfaces){for(auto& [key,h]:s.h)h->Write();for(auto& [key,h]:s.hmap)h->Write();s.tree->ResetBranchAddresses();}for(auto* h:{footprint.get(),pairTime.get(),pairTimeSmeared.get(),pairResidual.get(),pairDistance.get(),pairAngle.get(),pairSectors.get()})h->Write();pairP->Write();out.Close();ht->ResetBranchAddresses();kt->ResetBranchAddresses();std::cout<<"[track debug] matched references: "<<nmatched<<"; structural failures: "<<r.errors<<"; output: "<<o.out<<'\n';return r.errors;
}
} // namespace trackdebug

int run(const Options& o){style();Report report;report.txt.open(o.out/"validation_summary.txt");require(bool(report.txt),"Cannot open report");report.txt<<std::setprecision(8)<<"RICH digitization debugging\nInput: "<<o.in<<"\n\n";std::ofstream csv(o.out/"event_statistics.csv");csv<<"configuration,event";for(auto* f:fields)csv<<','<<f;csv<<",charge_sum,truth_labels,truth_errors\n";
 require(o2::itsmft::Hit::Class()&&o2::MCTrack::Class()&&Digit::Class()&&Truth::Class(),"Missing native O2 dictionaries");auto* gm=TGeoManager::Import((o.in/"o2sim_geometry.root").c_str());require(gm,"Cannot import simulation geometry");DigitizationGeometry geo(*gm);Segmentation seg;auto& modules=geo.modules();report.txt<<"Modules: "<<modules.size()<<"; channels: "<<modules.size()*Segmentation::NChannels<<"\n";auto hf=open(o.in/"o2sim_HitsRCH.root"),kf=open(o.in/"o2sim_Kine.root");auto* ht=object<TTree>(*hf,"o2sim"),*kt=object<TTree>(*kf,"o2sim");Long64_t totalEvents=ht->GetEntries();require(totalEvents==kt->GetEntries(),"Hits/kinematics event count mismatch");Long64_t ne=o.maxEvents>0?std::min(totalEvents,o.maxEvents):totalEvents;const bool subset=ne<totalEvents;require(o.event<ne,"Selected event outside processed event range");report.txt<<"Module display event selection: ";if(o.event>=0)report.txt<<"event "<<o.event<<" (explicit selection)\n";else report.txt<<"first "<<(o.maxDisplayEvents>0?std::min(ne,o.maxDisplayEvents):ne)<<" processed events\n";report.txt<<"Maximum module displays: "<<o.maxMaps<<"\n";report.txt<<"Processed events: "<<ne<<" / "<<totalEvents<<" (first events in file order)\n";std::cout<<"[debug] Selected events: "<<ne<<" / "<<totalEvents<<"\n";require(o.module<int(modules.size()),"Selected module out of range");std::vector<o2::itsmft::Hit> hv;auto* hits=&hv;std::vector<o2::MCTrack> tv;auto* tracks=&tv;ht->SetBranchStatus("*",0);ht->SetBranchStatus("RCHHit*",1);kt->SetBranchStatus("*",0);kt->SetBranchStatus("MCTrack*",1);bind(ht,"RCHHit",&hits);bind(kt,"MCTrack",&tracks);
 double xyMax=0,zMax=0;int rmin=modules.front().ring,rmax=rmin,tmin=modules.front().tile,tmax=tmin;for(auto& m:modules){auto* t=m.l2g.GetTranslation();xyMax=std::max({xyMax,std::abs(t[0]),std::abs(t[1])});zMax=std::max(zMax,std::abs(t[2]));rmin=std::min(rmin,m.ring);rmax=std::max(rmax,m.ring);tmin=std::min(tmin,m.tile);tmax=std::max(tmax,m.tile);}xyMax=std::ceil((xyMax+20)/10)*10;zMax=std::ceil((zMax+20)/10)*10;
 std::array<Maps,5> maps;for(int i=0;i<5;++i){auto n=std::to_string(i);maps[i].xy=h2("xy_"+n,";Global X [cm];Global Y [cm];Entries",250,-xyMax,xyMax,250,-xyMax,xyMax);maps[i].zphi=h2("zphi_"+n,";Global Z [cm];Global #varphi [rad];Entries",250,-zMax,zMax,180,-pi,pi);maps[i].occupancy=h2("occupancy_"+n,";Ring index;Tile index;Entries",rmax-rmin+1,rmin-.5,rmax+.5,tmax-tmin+1,tmin-.5,tmax+.5);}
 auto fillMap=[&](int stage,int mod,double x,double y,double z){auto& m=modules.at(mod);maps[stage].xy->Fill(x,y);maps[stage].zphi->Fill(z,std::atan2(y,x));maps[stage].occupancy->Fill(m.ring,m.tile);};
 auto rawLocal=h2("rawLocal",";Local X [cm];Local Y [cm];Raw optical hits",360,-9,9,340,-8.5,8.5);auto activeLocal=h2("rawActiveLocal",";Local X [cm];Local Y [cm];Raw optical hits in active areas",360,-9,9,340,-8.5,8.5);auto localZ=h1("rawLocalZ",";Local Z [mm];Raw hits",200,-10,10);auto energy=h1("rawEnergy",";Photon energy [eV];Raw optical hits",120,0,12);auto wave=h1("rawWavelength",";Wavelength [nm];Raw optical hits",260,0,1300);auto vertex=h2("productionVertex",";Global production Z [cm];Global production radius [cm];Optical hit entries",240,-zMax,zMax,200,0,xyMax);auto radius=h1("productionRadius",";Global photon production radius [cm];Optical hit entries",250,0,xyMax);auto tw=h2("timeWavelength",";Wavelength [nm];Raw hit time [ns];Optical hit entries",130,0,1300,300,-5,25);auto hitPDG=h1("opticalProcess",";VMC creation process;Optical hit entries",100,-.5,99.5);auto dx=h1("rawDistanceX",";Hit X - nearest SiPM centre [mm];Raw hits",200,-2,2);auto dy=h1("rawDistanceY",";Hit Y - nearest SiPM centre [mm];Raw hits",200,-2,2);
 std::array<Mode,4> modes;for(int k=0;k<4;++k){auto& m=modes[k];std::string n=names[k];m.file=open(o.in/("digits_"+n+".root"));m.tree=object<TTree>(*m.file,"o2sim");m.stats=object<TTree>(*m.file,"RCHDigitizationStats");require(m.tree->GetEntries()==totalEvents&&m.stats->GetEntries()==totalEvents,"Event count mismatch in "+n);bind(m.tree,"RCHDigit",&m.d);bind(m.tree,"RCHDigitMCTruth",&m.parents);bind(m.tree,"RCHDigitHitTruth",&m.direct);bind(m.stats,"event",&m.event);for(int j=0;j<12;++j)bind(m.stats,fields[j],&m.v[j]);m.before=object<TH1D>(*m.file,"hWavelengthActive");m.after=object<TH1D>(*m.file,"hWavelengthAccepted");m.res=object<TH1D>(*m.file,"hTimeResidual");m.time=object<TH1D>(*m.file,"hDigitTime");m.charge=object<TH1D>(*m.file,"hDigitCharge");m.rawTime=object<TH1D>(*m.file,"hRawHitTime");m.pde=object<TGraph>(*m.file,"gPDE");require(m.pde->GetN()>=2,"Invalid PDE graph");m.config=object<TNamed>(*m.file,"RCHDigitizerConfig")->GetTitle();report.txt<<"\n"<<n<<": "<<m.config<<"\n";for(const auto& flag:std::vector<std::pair<std::string,bool>>{{"PDE",k>=2},{"dead",k>=1},{"smearing",k==3},{"rejectReentries",k==3},{"photonsOnly",false}})require(m.config.find(flag.first+"="+(flag.second?"1":"0")+";")!=std::string::npos,"Unexpected configuration in "+n+": "+flag.first+" (run run_RICH_digitization.sh first)");require(m.config.find("minWavelengthNm=0;")!=std::string::npos,"This validation expects the standard zero wavelength cut");
 auto* mt=object<TTree>(*m.file,"RCHModules");require(mt->GetEntries()==Long64_t(modules.size()),"Module count mismatch in "+n);int id=-1,ring=-1,tile=-1;double tr[3],rot[9];bind(mt,"module",&id);bind(mt,"ring",&ring);bind(mt,"tile",&tile);bind(mt,"translation",tr);bind(mt,"rotation",rot);for(Long64_t j=0;j<mt->GetEntries();++j){require(mt->GetEntry(j)>0,"Cannot read module tree");require(id==j&&ring==modules[j].ring&&tile==modules[j].tile,"Module index mismatch in "+n);for(int z=0;z<3;++z)require(std::abs(tr[z]-modules[j].l2g.GetTranslation()[z])<1e-8,"Geometry translation mismatch");for(int z=0;z<9;++z)require(std::abs(rot[z]-modules[j].l2g.GetRotationMatrix()[z])<1e-8,"Geometry rotation mismatch");}mt->ResetBranchAddresses();if(subset)prepareSubset(m,k,o);
 m.eventDigits=h1("eventDigits_"+n,";Fired SiPMs per event;Events",20000,-.5,19999.5);m.eventDigits->SetCanExtend(TH1::kXaxis);m.eventAccepted=h1("eventAccepted_"+n,";Accepted contributions per event;Events",20000,-.5,19999.5);m.eventAccepted->SetCanExtend(TH1::kXaxis);m.labels=h1("labels_"+n,";Unique direct MC labels per digit;Digits",51,-.5,50.5);m.parentsCount=h1("parents_"+n,";Unique parent MC labels per digit;Digits",51,-.5,50.5);m.truthResidual=h1("truthResidual_"+n,";Digit time - earliest associated true time [ps];Digits",400,-2000,2000);m.offsetX=h1("centreResidualX_"+n,";Digit local X - expected centre [#mum];Digits",200,-20,20);m.offsetY=h1("centreResidualY_"+n,";Digit local Y - expected centre [#mum];Digits",200,-20,20);m.timeVsCharge=h2("timeVsCharge_"+n,";Digit time [ns];Charge [contributions];Digits",300,-5,25,51,-.5,50.5);m.local=h2("local_"+n,";SiPM column;SiPM row;Digits",75,-.5,74.5,72,-.5,71.5);}
 std::vector<Display> displays;for(Long64_t ev=0;ev<ne;++ev){require(ht->GetEntry(ev)>0&&kt->GetEntry(ev)>0,"Cannot read raw event "+std::to_string(ev));std::vector<Raw> raw;raw.reserve(hits->size());std::map<int,std::vector<Raw>> localDisplay;U optical=0;for(auto& h:*hits){int tid=h.GetTrackID();require(tid>=0&&size_t(tid)<tracks->size(),"Invalid raw track ID");const auto& tr=tracks->at(tid);bool op=tr.GetPdgCode()==50000050;int parent=op&&tr.getMotherTrackId()>=0?tr.getMotherTrackId():tid;auto loc=geo.locate(h.GetDetectorID(),{h.GetX(),h.GetY(),h.GetZ()});require(loc.module>=0,"Raw hit cannot be mapped");auto p=seg.locate(loc.local[0],loc.local[1]);Raw r{loc.module,p.row,p.column,tid,parent,op,p.active,loc.local[0],loc.local[1],loc.local[2],double(h.GetTime())*1e9,h.GetE()};raw.push_back(r);fillMap(0,r.module,h.GetX(),h.GetY(),h.GetZ());localZ->Fill(r.z*10);if(p.row>=0){dx->Fill((r.x-p.x)*10);dy->Fill((r.y-p.y)*10);}if(op){++optical;rawLocal->Fill(r.x,r.y);if(r.active)activeLocal->Fill(r.x,r.y);if(r.e>0){double l=1239.841984/(r.e*1e9);energy->Fill(r.e*1e9);wave->Fill(l);tw->Fill(l,r.t);}double rad=std::hypot(tr.Vx(),tr.Vy());vertex->Fill(tr.Vz(),rad);radius->Fill(rad);hitPDG->Fill(int(tr.getProcess()));}if(o.maxMaps>0&&(o.event>=0?o.event==ev:(o.maxDisplayEvents==0||ev<o.maxDisplayEvents))&&(o.module<0||o.module==r.module))localDisplay[r.module].push_back(r);}
 std::vector<size_t> order(raw.size());std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](size_t i,size_t j){return raw[i].t<raw[j].t;});std::vector<Display> evDisplays;for(auto& [id,v]:localDisplay)evDisplays.push_back({ev,id,std::move(v),{}});auto rank=[](const Display& a,const Display& b){if(a.raw.size()!=b.raw.size())return a.raw.size()>b.raw.size();return std::tie(a.event,a.module)<std::tie(b.event,b.module);};std::sort(evDisplays.begin(),evDisplays.end(),rank);if(evDisplays.size()>size_t(o.maxMaps))evDisplays.resize(o.maxMaps);std::map<int,size_t> displayIndex;for(size_t j=0;j<evDisplays.size();++j)displayIndex[evDisplays[j].module]=j;
 for(int k=0;k<4;++k){auto& m=modes[k];require(m.tree->GetEntry(ev)>0&&m.stats->GetEntry(ev)>0,"Cannot read digit event");auto check=[&](bool ok,const std::string& what){report.check(ok,std::string(names[k])+" event "+std::to_string(ev)+": "+what);};auto errorsBefore=report.errors;auto& v=m.v;for(int j=0;j<12;++j)m.total[j]+=v[j];check(m.event==ev,"stats event index");check(v[Input]==raw.size()&&v[Optical]==optical&&v[NonOptical]==raw.size()-optical,"raw hit totals");check(v[Input]==v[Skipped]+v[Reentries]+v[Dead]+v[InvalidEnergy]+v[WavelengthCut]+v[PDERejected]+v[Accepted],"hit conservation");check(v[Digits]==m.d->size(),"stored digit count");check(m.parents->getIndexedSize()==m.d->size()&&m.direct->getIndexedSize()==m.d->size(),"truth index sizes");if(subset){require(m.parents->getIndexedSize()==m.d->size()&&m.direct->getIndexedSize()==m.d->size(),"Cannot replay invalid truth container sizes");fillSubset(m,raw,ev);}std::map<Key,Candidate> candidates;std::set<int> seen;U repeat=0,dead=0,badE=0,valid=0,validOpt=0;for(auto i:order){auto& r=raw[i];if(k==3&&r.optical&&!seen.insert(r.track).second){++repeat;continue;}if(r.row<0||(k>=1&&!r.active)){++dead;continue;}if(r.optical&&(!std::isfinite(r.e)||r.e<=0)){++badE;continue;}++valid;if(r.optical){++validOpt;if(k>=2){double l=1239.841984/(r.e*1e9);double lo,hi,dummy;m.pde->GetPoint(0,lo,dummy);m.pde->GetPoint(m.pde->GetN()-1,hi,dummy);double p=l>=lo&&l<=hi?std::clamp(m.pde->Eval(l),0.,1.):0.;m.expectedPDE+=p;m.variancePDE+=p*(1-p);}}candidates[{r.module,r.row,r.col}].hits.push_back(&r);}check(v[Reentries]==repeat&&v[Dead]==dead&&v[InvalidEnergy]==badE,"independent dead-region/re-entry/energy counts");check(v[Accepted]+v[PDERejected]==valid&&v[AcceptedOptical]+v[PDERejected]==validOpt,"independent acceptance accounting");if(k<2)check(v[PDERejected]==0&&v[Accepted]==valid&&v[Digits]==candidates.size(),"exact no-PDE reference");U qsum=0,nsum=0;std::set<Key> unique;for(size_t j=0;j<m.d->size();++j){const auto& d=m.d->at(j);int mod=d.getModule(),row=d.getRow(),col=d.getColumn();check(mod>=0&&size_t(mod)<modules.size()&&row>=0&&row<72&&col>=0&&col<75,"digit indices in range");if(mod<0||size_t(mod)>=modules.size()||row<0||row>=72||col<0||col>=75)continue;Key key{mod,row,col};check(unique.insert(key).second,"duplicate digit channel");qsum+=d.getCharge();check(d.getCharge()>0&&std::isfinite(d.getTime()),"positive charge and finite timestamp");auto xyz=geo.global(mod,seg.columnCenter(col),seg.rowCenter(row));double global[3]={d.getX(),d.getY(),d.getZ()},loc[3];modules[mod].l2g.MasterToLocal(global,loc);m.offsetX->Fill((loc[0]-seg.columnCenter(col))*1e4);m.offsetY->Fill((loc[1]-seg.rowCenter(row))*1e4);check(std::hypot(std::hypot(global[0]-xyz[0],global[1]-xyz[1]),global[2]-xyz[2])<.001,"global SiPM centre within 10 um");fillMap(k+1,mod,global[0],global[1],global[2]);m.local->Fill(col,row);m.timeVsCharge->Fill(d.getTime(),d.getCharge());if(auto it=displayIndex.find(mod);it!=displayIndex.end())evDisplays[it->second].digits[k].push_back({row,col,seg.columnCenter(col),seg.rowCenter(row),d.getCharge()});std::set<int> direct,parents,expectedParents;auto readLabels=[&](const Truth& truth,std::set<int>& ids){if(j>=truth.getIndexedSize())return;for(auto& l:truth.getLabels(j)){check(l.isValid()&&l.getEventID()==ev&&l.getSourceID()==0&&l.getTrackID()>=0&&size_t(l.getTrackID())<tracks->size(),"invalid MC label");ids.insert(l.getTrackID());}};readLabels(*m.direct,direct);readLabels(*m.parents,parents);nsum+=direct.size();m.labels->Fill(direct.size());m.parentsCount->Fill(parents.size());check(!direct.empty()&&direct.size()<=d.getCharge(),"direct truth label multiplicity");auto it=candidates.find(key);check(it!=candidates.end(),"digit has no eligible raw hit");if(it==candidates.end())continue;std::set<int> available,nonopt;std::map<int,int> count;double earliest=std::numeric_limits<double>::infinity();size_t maxCharge=0;bool ambiguous=false;for(auto* r:it->second.hits){available.insert(r->track);if(!r->optical)nonopt.insert(r->track);if(direct.count(r->track)){++maxCharge;expectedParents.insert(r->parent);earliest=std::min(earliest,r->t);if(++count[r->track]>1&&r->optical&&k==2)ambiguous=true;}}check(std::includes(available.begin(),available.end(),direct.begin(),direct.end()),"truth not associated to raw hits in this channel");check(std::includes(direct.begin(),direct.end(),nonopt.begin(),nonopt.end()),"non-optical hit lost in retained channel");check(parents==expectedParents,"parent truth differs from raw MC ancestry");check(d.getCharge()<=maxCharge,"charge exceeds associated raw contributions");if(k<2)check(direct==available&&d.getCharge()==it->second.hits.size(),"exact no-PDE digit charge/truth");if(!ambiguous&&std::isfinite(earliest)){double delta=(d.getTime()-earliest)*1000;m.truthResidual->Fill(delta);if(k<3)check(std::abs(delta)<1e-5,"unsmeared timestamp differs from earliest accepted hit");}}
 for(auto& [key,c]:candidates)if(std::any_of(c.hits.begin(),c.hits.end(),[](auto* r){return !r->optical;}))check(unique.count(key),"channel with eligible non-optical hit is missing");check(qsum==v[Accepted],"sum of digit charges equals accepted contributions");m.eventDigits->Fill(m.d->size());m.eventAccepted->Fill(v[Accepted]);csv<<names[k]<<','<<ev;for(auto x:v)csv<<','<<x;csv<<','<<qsum<<','<<nsum<<','<<report.errors-errorsBefore<<'\n';}
 for(auto& d:evDisplays)displays.push_back(std::move(d));std::sort(displays.begin(),displays.end(),rank);if(displays.size()>size_t(o.maxMaps))displays.resize(o.maxMaps);if(ev%100==0||ev+1==ne)std::cout<<"[debug] Processed "<<ev+1<<" / "<<ne<<" events\n";}
 report.txt<<"\nTotals by configuration\nconfiguration";for(auto f:fields)report.txt<<'\t'<<f;report.txt<<'\n';for(int k=0;k<4;++k){auto& m=modes[k];report.txt<<names[k];for(auto v:m.total)report.txt<<'\t'<<v;report.txt<<'\n';report.check(m.res->GetEntries()==m.total[Digits],std::string(names[k])+" residual histogram entries");report.check(m.before->GetEntries()==m.total[AcceptedOptical]+m.total[PDERejected]+m.total[WavelengthCut],std::string(names[k])+" active wavelength entries");report.check(m.after->GetEntries()==m.total[AcceptedOptical],std::string(names[k])+" accepted wavelength entries");report.check(m.charge->GetEntries()==m.total[Digits],std::string(names[k])+" charge histogram entries");}
 report.txt<<"\nObserved geometrical optical acceptance (active/ideal): "<<(modes[0].total[AcceptedOptical]?double(modes[1].total[AcceptedOptical])/modes[0].total[AcceptedOptical]:0.)<<"\nObserved effective PDE (PDE/active): "<<(modes[1].total[AcceptedOptical]?double(modes[2].total[AcceptedOptical])/modes[1].total[AcceptedOptical]:0.)<<"\nNominal uniform illumination geometry acceptance: "<<5400*.2*.2/(18*17)<<"\n";
 stageBar(o,modes);for(auto what:{0,1,2}){std::array<TH2D*,5> hs{};for(int i=0;i<5;++i)hs[i]=what==0?maps[i].xy.get():what==1?maps[i].zphi.get():maps[i].occupancy.get();mapPlot(o,what==0?"02_global_XY":what==1?"03_global_Z_phi":"04_module_occupancy",hs);}
 std::vector<TH1*> times={modes[0].rawTime},charges,labels,parents,resids,evDigits,evAccepted,offX,offY;std::vector<std::string> allLabels={titles[0]},modeLabels;std::vector<int> allColors={colors[0]},modeColors;for(int k=0;k<4;++k){auto& m=modes[k];modeLabels.push_back(titles[k+1]);allLabels.push_back(titles[k+1]);modeColors.push_back(colors[k+1]);allColors.push_back(colors[k+1]);times.push_back(m.time);charges.push_back(m.charge);labels.push_back(m.labels.get());parents.push_back(m.parentsCount.get());resids.push_back(m.truthResidual.get());evDigits.push_back(m.eventDigits.get());evAccepted.push_back(m.eventAccepted.get());offX.push_back(m.offsetX.get());offY.push_back(m.offsetY.get());}
 overlay(o,"05_detection_times",times,allLabels,allColors,true,true);overlay(o,"07_charge",charges,modeLabels,modeColors,true,true);overlay(o,"08_direct_truth_multiplicity",labels,modeLabels,modeColors,true,true);overlay(o,"09_parent_truth_multiplicity",parents,modeLabels,modeColors,true,true);overlay(o,"10_digit_multiplicity",evDigits,modeLabels,modeColors,false,true);overlay(o,"11_accepted_multiplicity",evAccepted,modeLabels,modeColors,false,true);overlay(o,"12_independent_time_residuals",resids,modeLabels,modeColors,true,true);overlay(o,"13_digit_centre_X_residual",offX,modeLabels,modeColors,false,true);overlay(o,"14_digit_centre_Y_residual",offY,modeLabels,modeColors,false,true);
 for(int k=2;k<4;++k){auto& m=modes[k];efficiency(o,m,k,report);overlay(o,std::string("15_wavelength_")+names[k],{m.before,m.after},{"On active area (before PDE)","Accepted (after PDE)"},{kBlack,kBlue+1},false,false);}
 {auto& m=modes[3];TCanvas c("c_timeRes","",850,700);margins(&c);auto* h=m.res;lineStyle(h,kBlue+1);h->GetXaxis()->SetRangeUser(-.6,.6);h->SetMinimum(0);h->SetMaximum(std::max(1.,h->GetMaximum()*1.35));h->Draw("E");TF1 fit("time_gaussian","gaus",-.5,.5);if(h->GetEntries()>=30&&h->GetStdDev()>0){fit.SetParameters(h->GetMaximum(),h->GetMean(),h->GetStdDev());auto status=h->Fit(&fit,"Q0RSN");if(int(status)==0){fit.SetLineColor(kRed+1);fit.SetLineWidth(2);fit.Draw("SAME");std::ostringstream s;s<<std::fixed<<std::setprecision(1)<<"Gaussian fit #sigma = "<<fit.GetParameter(2)*1000<<" #pm "<<fit.GetParError(2)*1000<<" ps";text(.48,.88,s.str(),.033);report.txt<<"Full residual Gaussian sigma [ps]: "<<fit.GetParameter(2)*1000<<" +/- "<<fit.GetParError(2)*1000<<'\n';}}std::ostringstream s;s<<std::fixed<<std::setprecision(1)<<"RMS = "<<h->GetStdDev()*1000<<" ps, N = "<<h->GetEntries();text(.48,.82,s.str(),.033);report.check(m.truthResidual->GetEntries()==m.total[Digits],"full independent truth residual entries");report.txt<<"Full residual mean/RMS [ps]: "<<h->GetMean()*1000<<" / "<<h->GetStdDev()*1000<<"; entries="<<h->GetEntries()<<"\nIndependent truth residual RMS [ps]: "<<m.truthResidual->GetStdDev()<<"; entries="<<m.truthResidual->GetEntries()<<'\n';save(c,o,"16_time_resolution_full");h->GetXaxis()->UnZoom();}
 oneMap(o,"17_folded_raw_optical_hits",*rawLocal);oneMap(o,"18_folded_active_optical_hits",*activeLocal);oneMap(o,"19_photon_production_vertices",*vertex);oneMap(o,"20_raw_time_vs_wavelength",*tw);overlay(o,"21_photon_energy",{energy.get()},{"Raw optical hits"},{kBlue+1});overlay(o,"22_raw_wavelength",{wave.get()},{"Raw optical hits"},{kBlue+1});overlay(o,"23_photon_production_radius",{radius.get()},{"Raw optical hits"},{kBlue+1},false,true);overlay(o,"24_photon_creation_process",{hitPDG.get()},{"Raw optical hits"},{kBlue+1},false,true);overlay(o,"25_raw_local_depth",{localZ.get()},{"Raw hits"},{kBlue+1},false,true);overlay(o,"26_distance_to_SiPM_centre_X",{dx.get()},{"Raw hits"},{kBlue+1});overlay(o,"27_distance_to_SiPM_centre_Y",{dy.get()},{"Raw hits"},{kBlue+1});for(int k=0;k<4;++k){oneMap(o,std::string("28_folded_channels_")+names[k],*modes[k].local);oneMap(o,std::string("29_time_vs_charge_")+names[k],*modes[k].timeVsCharge);}for(auto& d:displays)moduleDisplay(o,d,seg,geo);
 TFile out((o.out/"debug_histograms.root").c_str(),"RECREATE");require(!out.IsZombie(),"Cannot create debug_histograms.root");for(auto& m:maps){m.xy->Write();m.zphi->Write();m.occupancy->Write();}for(auto* h:std::vector<TH1*>{rawLocal.get(),activeLocal.get(),localZ.get(),energy.get(),wave.get(),vertex.get(),radius.get(),tw.get(),hitPDG.get(),dx.get(),dy.get()})h->Write();for(int k=0;k<4;++k){auto& m=modes[k];for(auto* h:std::vector<TH1*>{m.eventDigits.get(),m.eventAccepted.get(),m.labels.get(),m.parentsCount.get(),m.truthResidual.get(),m.offsetX.get(),m.offsetY.get(),m.timeVsCharge.get(),m.local.get()})h->Write();for(auto* h:{m.before,m.after,m.res,m.time,m.charge,m.rawTime})h->Write((std::string(h->GetName())+"_"+names[k]).c_str());m.pde->Write((std::string("gPDE_")+names[k]).c_str());}out.Close();for(auto& m:modes){m.tree->ResetBranchAddresses();m.stats->ResetBranchAddresses();}ht->ResetBranchAddresses();kt->ResetBranchAddresses();if(o.trackDebug){auto errors=trackdebug::run(o,ne,totalEvents,*gm,geo,xyMax,zMax);report.txt<<"\nAuxiliary tracking structural failures: "<<errors<<" (see track_references/track_validation_summary.txt)\n";report.errors+=errors;}report.txt<<"\nStructural consistency failures: "<<report.errors<<"\nModule displays: "<<displays.size()<<" (largest raw multiplicity, subject to filters)\n";report.txt<<"PDE and timing statistical compatibility must be assessed from the reported distributions; zero structural failures does not establish complete physics validation.\n";std::cout<<"[debug] Structural consistency failures: "<<report.errors<<"\n[debug] Results: "<<o.out<<'\n';return report.errors?2:0;}
int main(int argc,char** argv){try{require(argc==10,"Internal usage: executable INPUT OUTPUT MAX_MAPS EVENT MODULE PDF MAX_EVENTS MAX_DISPLAY_EVENTS TRACK_DEBUG");Options o{argv[1],argv[2],std::stoi(argv[3]),std::stoll(argv[4]),std::stoi(argv[5]),std::stoi(argv[6])!=0,std::stoll(argv[7]),std::stoll(argv[8]),std::stoi(argv[9])!=0};require(o.maxEvents>=0,"Negative max events");require(o.maxDisplayEvents>=0,"Negative max display events");return run(o);}catch(const std::exception& e){std::cerr<<"[debug ERROR] "<<e.what()<<'\n';return 1;}}
RICH_CPP
# Use arrays to retain arguments without shell evaluation. ROOT's own C++
# standard option is followed by C++20, matching the compiled O2 snapshot.
read -r -a RCFLAGS <<< "$(root-config --cflags)"
read -r -a RLIBS <<< "$(root-config --libs)"
echo '[debug] Compiling standalone ROOT/O2 validation program (not O2 itself)'
"$CXX_BIN" ${RCFLAGS[@]+"${RCFLAGS[@]}"} -std=c++20 -O2 ${INCS[@]+"${INCS[@]}"} \
  "$TMP/debug_RICH_digitization.cxx" -o "$TMP/debug_RICH_digitization" \
  "-L$LIBDIR" "-Wl,-rpath,$LIBDIR" ${LINK_BEFORE[@]+"${LINK_BEFORE[@]}"} \
  -lO2RICHBase -lO2DataFormatsRICH -lO2SimulationDataFormat -lO2ITSMFTSimulation -lO2RICHSimulation -lO2CommonUtils \
  ${RLIBS[@]+"${RLIBS[@]}"} -lGeom -lPhysics -lEG ${LINK_AFTER[@]+"${LINK_AFTER[@]}"} \
  2>&1 | tee "$OUT/compilation.log"
echo '[debug] Reading ROOT files and generating plots'
# No environment changes are applied to the input data or to installed O2.
"$TMP/debug_RICH_digitization" "$SIM_DIR" "$OUT" "$MAX_MAPS" "$EVENT" "$MODULE" "$PDF" "$MAX_EVENTS" "$MAX_DISPLAY_EVENTS" "$TRACK_DEBUG" \
  2>&1 | tee "$OUT/debug.log"
printf '\n[debug] Plots and validation results saved in:\n%s\n' "$OUT"
RICH_BASH_BODY
)
