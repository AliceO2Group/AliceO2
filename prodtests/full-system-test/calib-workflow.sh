#!/bin/bash

source $O2DPG_ROOT/DATA/common/setenv.sh || { echo "setenv.sh failed" 1>&2 && exit 1; }
source $O2DPG_ROOT/DATA/common/setenv_calib.sh || { echo "setenv_calib.sh failed" 1>&2 && exit 1; }

if [[ -z "$WORKFLOW" ]] || [[ -z "$GEN_TOPO_MYDIR" ]]; then
  echo This script must be called from the dpl-workflow.sh and not standalone 1>&2
  exit 1
fi

# you cannot have a locally integrated aggregator with the proxies
if workflow_has_parameters CALIB_LOCAL_INTEGRATED_AGGREGATOR CALIB_PROXIES; then
  echo "you cannot have a locally integrated aggregator with the proxies" 1>&2
  exit 2
fi

if [[ -z ${TPC_IDCCALIB_NSLICESPERTF:-} ]]; then
  TPC_IDCCALIB_NSLICESPERTF=$(echo "scale=2;$NHBPERTF/128*11" | bc)
  TPC_IDCCALIB_NSLICESPERTF=$(echo $TPC_IDCCALIB_NSLICESPERTF | awk '{print int($1 + 0.5)}')
fi


if [[ "${CALIB_TPC_SCDCALIB_SENDTRKDATA:-}" == "1" ]]; then ENABLE_TRKDATA_OUTPUT="--send-track-data"; else ENABLE_TRKDATA_OUTPUT=""; fi

# specific calibration workflows
if [[ $CALIB_TPC_SCDCALIB == 1 ]]; then add_W o2-tpc-scdcalib-interpolation-workflow "--vtx-sources $VERTEX_TRACK_MATCHING_SOURCES --tracking-sources $TRACK_SOURCES ${CALIB_TPC_SCDCALIB_SLOTLENGTH:+"--sec-per-slot $CALIB_TPC_SCDCALIB_SLOTLENGTH"} $ENABLE_TRKDATA_OUTPUT $DISABLE_ROOT_OUTPUT $DISABLE_ROOT_INPUT --pipeline $(get_N tpc-track-interpolation TPC REST)"; fi
if [[ $CALIB_TPC_TIMEGAIN == 1 ]]; then
  : ${SCALEEVENTS_TPC_TIMEGAIN:=40}
  : ${SCALETRACKS_TPC_TIMEGAIN:=1000}
  add_W o2-tpc-miptrack-filter "--processEveryNthTF $SCALEEVENTS_TPC_TIMEGAIN --maxTracksPerTF $SCALETRACKS_TPC_TIMEGAIN --track-sources $TRACK_SOURCES" "" 0
fi
if [[ $CALIB_TPC_RESPADGAIN == 1 ]]; then
  : ${SCALEEVENTS_TPC_RESPADGAIN:=40}
  add_W o2-tpc-calib-gainmap-tracks "--publish-after-tfs 30 --useEveryNthTF $SCALEEVENTS_TPC_RESPADGAIN $TPC_CORR_OPT" "$TPC_CORR_KEY"
fi
if [[ $CALIB_ZDC_TDC == 1 ]]; then add_W o2-zdc-tdccalib-epn-workflow "" "" 0; fi
if [[ $CALIB_FT0_TIMEOFFSET == 1 ]]; then add_W o2-calibration-ft0-time-spectra-processor; fi

# current integration
: ${INTEGRATED_CURR_OPTIONS:=""}
if [[ $SYNCMODE == 1 ]]; then INTEGRATED_CURR_OPTIONS="$DISABLE_ROOT_OUTPUT --nSlicesTF $TPC_IDCCALIB_NSLICESPERTF"; fi
if [[ $CALIB_FT0_INTEGRATEDCURR == 1 ]]; then add_W o2-ft0-integrate-cluster-workflow "$INTEGRATED_CURR_OPTIONS"; fi
if [[ $CALIB_FV0_INTEGRATEDCURR == 1 ]]; then add_W o2-fv0-integrate-cluster-workflow "$INTEGRATED_CURR_OPTIONS"; fi
if [[ $CALIB_FDD_INTEGRATEDCURR == 1 ]]; then add_W o2-fdd-integrate-cluster-workflow "$INTEGRATED_CURR_OPTIONS"; fi
if [[ $CALIB_TOF_INTEGRATEDCURR == 1 ]]; then add_W o2-tof-integrate-cluster-workflow "$INTEGRATED_CURR_OPTIONS"; fi

# for async calibrations
if [[ $CALIB_EMC_ASYNC_RECALIB == 1 ]]; then add_W o2-emcal-emc-offline-calib-workflow "--input-subspec 1 --applyGainCalib"; fi
if [[ $CALIB_ASYNC_EXTRACTTPCCURRENTS == 1 ]]; then
  CONFIG_CTPTPC=
  if [[ $CALIB_ASYNC_DISABLE3DCURRENTS != 1 ]]; then
    CONFIG_CTPTPC="--process-3D-currents --nSlicesTF 1"
  fi
  add_W o2-tpc-integrate-cluster-workflow "${CONFIG_CTPTPC}"
fi
if [[ $CALIB_ASYNC_EXTRACTTIMESERIES == 1 ]] ; then
  : ${CALIB_ASYNC_SAMPLINGFACTORTIMESERIES:=0.001}
  : ${TPCTIMESERIES_MIN_MOMENTUM:=0.2}
  : ${TPCTIMESERIES_MIN_CLUSTER:=80}
  : ${TPCTIMESERIES_MAX_TGL:=1.4}
  : ${TPCTIMESERIES_MULT_MAX:=50000}
  if [[ -n ${CALIB_ASYNC_ENABLEUNBINNEDTIMESERIES:-} ]]; then
    CONFIG_TPCTIMESERIES+=" --enable-unbinned-root-output --sample-unbinned-tsallis --threads ${TPCTIMESERIES_THREADS:-1}"
  fi
  if [[ $ON_SKIMMED_DATA == 1 ]] || [[ -n "$CALIB_ASYNC_SAMPLINGFACTORTIMESERIES" ]]; then
    if [[ $ON_SKIMMED_DATA == 1 ]]; then
      SAMPLINGFACTORTIMESERIES=0.1
    fi
    if [[ -n "$CALIB_ASYNC_SAMPLINGFACTORTIMESERIES" ]]; then # this takes priority, even if we were on skimmed data
      SAMPLINGFACTORTIMESERIES=${CALIB_ASYNC_SAMPLINGFACTORTIMESERIES}
    fi
    CONFIG_TPCTIMESERIES+=" --sampling-factor ${SAMPLINGFACTORTIMESERIES}"
  fi
  : ${TPCTIMESERIES_SOURCES:=$TRACK_SOURCES}
  CONFIG_TPCTIMESERIES+=" --track-sources $TPCTIMESERIES_SOURCES"
  CONFIG_TPCTIMESERIES+=" --min-momentum ${TPCTIMESERIES_MIN_MOMENTUM}"
  CONFIG_TPCTIMESERIES+=" --min-cluster ${TPCTIMESERIES_MIN_CLUSTER}"
  CONFIG_TPCTIMESERIES+=" --max-tgl ${TPCTIMESERIES_MAX_TGL}"
  CONFIG_TPCTIMESERIES+=" --mult-max ${TPCTIMESERIES_MULT_MAX}"
  add_W o2-tpc-time-series-workflow "$DISABLE_ROOT_INPUT ${CONFIG_TPCTIMESERIES}"
fi
if [[ ${CALIB_ASYNC_EXTRACTCOSMICS:-0} == 1 ]] ; then
  # cosmic muons: TPC-only legs, raw clusters of each cosmic -> o2_cosmics_full.root. In collision data the legs are selected against collision
  # tracks by the preset (default physics-v1); in cosmics runs no preset (the matcher's defaults). COSMICS_PRESET=none: no preset in any run
  [[ $BEAMTYPE == "cosmic" ]] && : ${COSMICS_PRESET:=none}
  : ${COSMICS_PRESET:=physics-v1}
  COSMICS_OPT=
  [[ $COSMICS_PRESET != "none" ]] && COSMICS_OPT+=" --cosmics-preset $COSMICS_PRESET"
  # cosmics runs reconstruct the TPC without corrections: the legs miss their ITS hits by mm to cm, wider ITS road than the default 1.5 cm
  [[ $BEAMTYPE == "cosmic" ]] && : ${COSMICS_ITS_ROAD_WIDTH:=2.5}
  [[ -n ${COSMICS_ITS_ROAD_WIDTH:-} ]] && COSMICS_OPT+=" --its-road-width $COSMICS_ITS_ROAD_WIDTH"
  # road search in ITS if it is in the input (its clusters come from the CTF decoding, the ITS reco is not needed) and in TOF, TRD if they are
  # reconstructed (TOF clusters, calibrated TRD tracklets)
  COSMICS_ROAD_DETECTORS=
  has_detector ITS && COSMICS_ROAD_DETECTORS=ITS
  for det in TOF TRD; do
    has_detector_reco $det && COSMICS_ROAD_DETECTORS+="${COSMICS_ROAD_DETECTORS:+,}$det"
  done
  COSMICS_CONFIG=
  has_detector_reco TOF || COSMICS_CONFIG="cosmicsMatch.tofFlightSelection=false" # the TOF flight selection of the preset needs TOF clusters
  # the TPC part of a primary-vertex contributor comes from a collision: veto it as a leg, with the vertexing sources (those without TPC are ignored)
  : ${COSMICS_PV_SOURCES:=${VERTEXING_SOURCES:-}}
  if [[ ${COSMICS_PV_VETO:-1} == 1 ]] && [[ $BEAMTYPE != "cosmic" ]] && has_detector_matching PRIMVTX && [[ -n ${VERTEXING_SOURCES:-} ]] && [[ -n $COSMICS_PV_SOURCES ]]; then
    COSMICS_OPT+=" --pv-contributor-sources $COSMICS_PV_SOURCES"
  fi
  add_W o2-cosmics-match-workflow "$DISABLE_ROOT_INPUT $DISABLE_MC --track-sources TPC --enable-cluster-output --road-detectors ${COSMICS_ROAD_DETECTORS:-none}$COSMICS_OPT" "$COSMICS_CONFIG"
fi
if [[ ${CALIB_ASYNC_EXTRACTV0S:-0} == 1 ]] ; then
  # V0s (K0s, Lambda, photon conversions) with the raw TPC / ITS / TOF clusters and TRD tracklets of their prongs -> o2_v0s_full.root
  # (selection and downsampling: svFullOutput.*). It takes the V0 finder's V0s from the chain, without a refit if the finder sends the
  # full V0s (svertexer.createFullV0s=true; the refit otherwise uses only this workflow's svertexer.* keys). With staggered ITS the
  # prongs' ITS clusters are not stored
  : ${V0S_TRACK_SOURCES:=$TRACK_SOURCES}
  add_W o2-sv-study-workflow "$DISABLE_ROOT_INPUT $DISABLE_MC ${ITS_STAGGERED:-} --disable-study-tree --full-output --track-sources $V0S_TRACK_SOURCES $TPC_CORR_OPT" "$TPC_CORR_KEY"
fi

# output-proxy for aggregator
if workflow_has_parameter CALIB_PROXIES; then
  if [[ -n ${CALIBDATASPEC_BARREL_TF:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_BARREL_TF\" $(get_proxy_connection barrel_tf output timeframe)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_BARREL_SPORADIC:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_BARREL_SPORADIC\" $(get_proxy_connection barrel_sp output sporadic)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_CALO_TF:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_CALO_TF\" $(get_proxy_connection calo_tf output timeframe)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_CALO_SPORADIC:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_CALO_SPORADIC\" $(get_proxy_connection calo_sp output sporadic)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_MUON_TF:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_MUON_TF\" $(get_proxy_connection muon_tf output timeframe)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_MUON_SPORADIC:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_MUON_SPORADIC\" $(get_proxy_connection muon_sp output sporadic)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_FORWARD_TF:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_FORWARD_TF\" $(get_proxy_connection fwd_tf output timeframe)" "" 0
  fi
  if [[ -n ${CALIBDATASPEC_FORWARD_SPORADIC:-} ]]; then
    add_W o2-dpl-output-proxy "--dataspec \"$CALIBDATASPEC_FORWARD_SPORADIC\" $(get_proxy_connection fwd_sp output sporadic)" "" 0
  fi
fi

true # everything OK up to this point, so the script should return 0 (it is !=0 already if a has_detector check fails)
