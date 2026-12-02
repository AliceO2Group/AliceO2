#!/bin/bash

set -e
set -o pipefail

########################################
# Configuration
########################################

nEvents=${nEvents:-10}
PERFORM_RECO=${PERFORM_RECO:-0}

########################################
# Common execution function
########################################

run_step() {
    local STEP="$1"
    shift

    local LOG="${STEP}.log"
    local DONE="${STEP}.done"

    if [[ -f "$DONE" ]]; then
        echo "=== $STEP already completed, skipping ==="
        return 0
    fi

    echo "=== Running $STEP ==="

    if "$@" >"$LOG" 2>&1; then
        touch "$DONE"
        echo "=== $STEP completed successfully ==="
    else
        local STATUS=$?
        echo "ERROR: $STEP failed (exit code $STATUS)"
        echo "Check $LOG for details"
        tail -n 30 "$LOG"
        exit "$STATUS"
    fi
}

########################################
# Simulation
########################################

run_step sim_TRK \
    o2-sim-serial-run5 \
    -n "$nEvents" \
    -g pythia8hi \
    -m TRK \
    --configKeyValues "TRKBase.layoutMLOT=kSegmented"

########################################
# Digitization
########################################

run_step digiTRK \
    o2-sim-digitizer-workflow \
    -b \
    --interactionRate 93e3 \
    --shm-segment-size 16000000000 \
    --condition-timestamp 1635659148972 \
    --configKeyValues="ITSAlpideParam.roFrameLengthInBC=322;"

########################################
# Check digits
########################################

run_step CheckDigitsTRK \
    root.exe -b -q CheckDigitsTRK.C+

########################################
# Optional reconstruction
########################################

if [[ "$PERFORM_RECO" -eq 0 ]]; then
    exit 0
fi

OPT=""
OPT="$OPT -b "
OPT="$OPT --shm-segment-size 16000000000 "
# OPT="$OPT --severity debug"

########################################
# Clusterization
########################################

run_step clus \
    time o2-alice3-trk-reco-workflow \
    $OPT \
    --outfile o2clus_trk.root

########################################
# Check clusters
########################################

run_step CheckClusters \
    root -l -b -q 'CheckClusters.C("o2clus_trk.root")'

########################################
# Reconstruction with CA
########################################

reconstruct_ca() {
    o2-alice3-trk-reco-workflow --disable-root-output |
        o2-alice3-global-reconstruction-reco-workflow \
            --tracking-from-clusters-config trkft3_reco.json \
            -b || return $?

    mv o2trac_trk.root o2trac_trk_ca.root
}

run_step reco_ca reconstruct_ca

run_step CheckTracksCA_ca \
    root -b -q 'CheckTracksCA.C+("o2trac_trk_ca.root")'

########################################
# Reconstruction with ACTS
########################################

reconstruct_acts() {
    o2-alice3-trk-reco-workflow --disable-root-output |
        o2-alice3-global-reconstruction-reco-workflow \
            --useACTS \
            --tracking-from-clusters-config trkft3_reco.json \
            -b || return $?

    mv o2trac_trk.root o2trac_trk_acts.root
}

run_step reco_acts reconstruct_acts

run_step CheckTracksCA_acts \
    root -b -q 'CheckTracksCA.C+("o2trac_trk_acts.root")'

echo "=== All steps completed successfully ==="
