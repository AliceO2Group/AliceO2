// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file trackBench.cxx
/// \brief o2-gtrk-track-bench: the tracker on a tracking input the sink
///        dumped, without DPL.
///
/// Reads what the sink wrote with `--dump-tracking-input`, builds the tracker
/// as the sink builds it, and runs it --repeat times on the host or, with
/// `--backend cuda|hip`, on a GPU through the backend's device tracker
/// (`--host-reference` then compares the last run's tracks with the host's).
/// Each run prints its digests, its score against the MC truth and the profile
/// of every phase; `--json` appends one line per run for the scripts, and the
/// studies the options ask for watch the last run. `--dump-tracks` writes the
/// last run's tracks as the primary vertexer reads them; `--tracks-from` reads
/// such a file instead of tracking, for the vertexing studies alone.

#include "TrackBench.h"

#include "GenericTracking/WorkflowTRK/TRK.h"

#include "CCDB/BasicCCDBManager.h"
#include "CommonUtils/NameConf.h"
#include "DataFormatsParameters/GRPMagField.h"
#include "DetectorsRaw/HBFUtils.h"
#include "IOTOFSimulation/DPLDigitizerParam.h"

#include <fairlogger/Logger.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <format>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace o2::gtrk::study
{

/// Load the field of the run's GRPMagField (`GLO/Config/GRPMagField` from the
/// CCDB) into o2::base::Propagator, as a workflow's GRPGeomHelper would.
/// Returns the nominal Bz.
static double loadField(const std::string& url)
{
  const auto* grp = o2::ccdb::BasicCCDBManager::instance().get<o2::parameters::GRPMagField>("GLO/Config/GRPMagField");
  if (grp == nullptr) {
    throw std::runtime_error("no GLO/Config/GRPMagField at " + url);
  }
  o2::base::Propagator::initFieldFromGRP(grp);
  return workflow::nominalBzKiloGauss();
}

static std::int32_t run(std::int32_t argc, char** argv)
{
  // A fatal line ends the run, as in a DPL device: on its own the logger goes on.
  fair::Logger::OnFatal([]() { throw std::runtime_error("a fatal error, the line above"); });
  Options options;
  bpo::options_description description("Track a dumped tracking input");
  description.add_options()                                                                                                                                                       //
    ("help,h", "this message")                                                                                                                                                    //
    ("detector,d", bpo::value(&options.detector)->required(), "its, its3, mft, trk or trktof: the ITS, ITS3, the MFT, ALICE 3's barrel on O2's clusters, or with its TOF layers") //
    ("ccdb-url", bpo::value(&options.ccdbUrl)->default_value(o2::base::NameConf::getCCDBServer()),
     "the conditions' CCDB, e.g. file://<sample>/ccdb for its snapshots: the aligned geometry (GLO/Config/GeometryAligned), the field (GLO/Config/GRPMagField, not "
     "for trk) and the material LUT (ITS/Param/MatLUT, MFT/Param/MatLUT, TRK/Param/MatLUT, for trktof TRK/Param/MatLUTTOF), the sink's conditions; the track selection model at GTRKReco<DET>.mlTrackSelectionModel and the cluster judge's in GTRKReco<DET>.mlClusterJudge, if set") //
    ("input,i", bpo::value(&options.input)->default_value("tracking-input.bin"),
     "the sink's --dump-tracking-input file")                                                                                                          //
    ("truth", bpo::value(&options.truth)->default_value(""), "its MC truth; <input>.truth if empty and that exists")                                   //
    ("configKeyValues", bpo::value(&options.keyValues)->default_value(""), "GTRKReco<DET> keys to change on top of the parameters, as the workflow's") //
    ("config", bpo::value(&options.config)->default_value(""), "the parameters it ran with; <input>.ini if empty")                                     //
    ("threads,t", bpo::value(&options.threads)->default_value(-1), "the task arena's threads; the configuration's GTRKReco<DET>.threads if negative")  //
    ("repeat,n", bpo::value(&options.repeat)->default_value(3U), "runs; the first is cold, the others warm")                                           //
    ("tree", bpo::value(&options.tree)->default_value(true), "print each run's phase tree")                                                            //
    ("iteration-trees", bpo::bool_switch(&options.iterationTrees), "print each iteration's phase tree too")                                            //
    ("no-profile", bpo::bool_switch(&options.noProfile), "run without the profile, to measure what it costs")                                          //
    ("dram", bpo::bool_switch(&options.dram), "count each phase's DRAM traffic (AMD memory-controller counters, system-wide: a quiet machine)")        //
    ("digest-stages", bpo::bool_switch(&options.digestStages), "print every slice's stage-output digests (an observer; it adds to the time)")          //
    ("findable-min-pt", bpo::value(&options.findableMinPtGeV)->default_value(0.1), "the score's findable floor [GeV]")                                 //
    ("findable-all-layers", bpo::value(&options.findableAllLayers)->default_value(0U),
     "the layers the score's \"on every layer\" classes ask, a bit per layer; 0 for all") //
    ("seed-coverage", bpo::value(&options.seedCoverage)->default_value(""),
     "layer masks, comma separated: the findable with a measurement on every layer of each, and on all but one") //
    ("seeding-strategy", bpo::value(&options.seedingStrategy)->default_value(""),
     "instead of the runs: each iteration's graph alone, on the rows the earlier ones' seeded particles left, its coverage and cost; one JSON line per pass "
     "here") //
    ("seeding-steps", bpo::value(&options.seedingSteps)->default_value("1.0,0.7,0.5,0.4,0.3,0.25,0.2,0.15,0.13,0.12,0.11,0.1"),
     "with --seeding-strategy: the pT steps its coverage is counted at [GeV]")                                                                  //
    ("seeding-no-removal", bpo::bool_switch(&options.seedingNoRemoval), "with --seeding-strategy: hold no rows, every pass on the whole frame") //
    ("seeding-shadow", bpo::value(&options.seedingShadow)->default_value(""),
     "with --seeding-strategy: these passes (comma separated) hold nothing, and the pass after each is compared with it on the same rows") //
    ("seeding-fit", bpo::bool_switch(&options.seedingFit),
     "with --seeding-strategy: a particle is seeded by a pure record of the road fit, not by a pure road") //
    ("seeding-real", bpo::value(&options.seedingReal)->default_value(""),
     "the real run's iterations scored as --seeding-strategy's passes (good tracks seed, the used mask holds), one JSON line per iteration here") //
    ("save-state", bpo::value(&options.saveState)->default_value(""),
     "run only the first --state-iterations iterations and write what they leave (tracks, used mask, summaries) here, for --resume-state") //
    ("state-iterations", bpo::value(&options.stateIterations)->default_value(0U), "with --save-state: the iterations it runs")             //
    ("hold-clusters", bpo::value(&options.holdClusters)->default_value(""),
     "a file of cluster numbers, one per line, whose rows the run takes before its first iteration: the host tracker, the observers on "
     "(the seeding-vertex study's --seeding-vertex-replay <prefix>-owned.txt)") //
    ("resume-state", bpo::value(&options.resumeState)->default_value(""),
     "go on from this --save-state checkpoint: its iterations must be the configuration's first; the host tracker, no observers; with "
     "--seeding-strategy the real run before the study's passes") //
    ("seeding-particles", bpo::value(&options.seedingParticles)->default_value(""),
     "with --seeding-strategy or --seeding-real: per findable particle (--seeding-population), the passes that seeded it, as CSV here") //
    ("seeding-population", bpo::value(&options.seedingPopulation)->default_value("primary"),
     "with --seeding-strategy: the findable particles it scores: primary (physical primaries), decay (decay daughters), v0 (those of a K0S or a "
     "hyperon)") //
    ("step-anatomy", bpo::value(&options.stepAnatomy)->default_value(""),
     "with --complete-anatomy: a CSV of every short track's refused step and of the complete tracks' inner steps, replayed") //
    ("hits", bpo::value(&options.hits)->default_value(""),
     "the MC hits (sgn_HitsTRK.root): the particles' path order, and every anatomy and truth study against the MC") //
    ("truth-study", bpo::value(&options.truthStudies)->composing(),
     "a truth study, <module>:<source>:<path>: module gsf, species, clusters, overlaps, overlapFit, decaycensus, decayfit, decayprecision, primaryvertex, decaycandidates or decayfinder, source truth (the particles' own rows) or tracks (the good tracks' rows), a .csv or "
     ".root path; repeatable; with --hits") //
    ("decay-backend", bpo::value(&options.decayBackend)->default_value("cpu"),
     "the GPU backend of the decayfinder study's secondary vertexing fits (cpu: on the host): cpu, cuda or hip, on --gpu-device with --gpu-arena-mb") //
    ("truth-select", bpo::value(&options.truthSelect)->default_value(""),
     "the truth studies' particles: key=value items separated by ';' -- origins=primary+decay+material, pdg=11+211, minPt=<GeV>, minRows=<n>, "
     "layers=<mask>, findable; default physical primaries and decay daughters") //
    ("no-tracking", bpo::bool_switch(&options.noTracking),
     "run the truth studies of the truth source and stop, without tracking")                                                                                               //
    ("ft3-hits", bpo::value(&options.ft3Hits)->default_value("sgn_HitsFT3.root"), "TRKFT3: FT3's MC hits beside --hits (the disc crossings)")                              //
    ("tof-hits", bpo::value(&options.tofHits)->default_value("sgn_HitsTF3.root"), "TRKFT3TOF: the TOF's MC hits beside --hits and --ft3-hits (the TOF layers' crossings)") //
    ("kine", bpo::value(&options.kine)->default_value(""),
     "--complete-anatomy with --hits: the MC kinematics, a <prefix>_Kine.root (sgn_Kine.root), for the clutter test of the follow's steps") //
    ("truth-walk", bpo::value(&options.truthWalk)->default_value(""),
     "with --complete-anatomy and --hits: a CSV of every step of the truth walks, the step's prediction at the particle's own next row against the cluster and "
     "the MC crossing") //
    ("inner-loss", bpo::value(&options.innerLoss)->default_value(""),
     "with --complete-anatomy: a CSV of every good track lacking rows its particle has before its first, with its inward walk as replayed") //
    ("dropped-follow", bpo::value(&options.droppedFollow)->default_value(""),
     "with --complete-anatomy: a CSV of every row a track the cut after the follow dropped lacks of its record's particle, with the follow's "
     "verdict on it as replayed") //
    ("truth-walk-iteration", bpo::value(&options.truthWalkIteration)->default_value(-1),
     "with --complete-anatomy and --hits: the iteration the truth walk runs on (-1: the first whose layers hold the class's mask)") //
    ("inward-history", bpo::value(&options.inwardHistory)->default_value(""),
     "with --complete-anatomy and --hits: a CSV of the inward refit's states, the failing passes' and a control's, against the MC truth") //
    ("end-decisions", bpo::value(&options.endDecisions)->default_value(""),
     "with --complete-anatomy: a CSV of every follow walk's end -- how it ended, the unconfirmed drop's verdict, its last and dropped rows against the truth, "
     "whether the last row stayed on the track") //
    ("anatomy-inactive", bpo::value(&options.anatomyInactive)->default_value(""),
     "with --complete-anatomy and --hits: a CSV of the inactive layers' census -- per correct road's outward walk and inactive layer the particle has a row "
     "on, how the walk ended (the hole call against the MC hit and row), whether a step or the tail searched the layer and the particle's row's outcome there") //
    ("end-edits", bpo::value(&options.endEdits)->default_value(""),
     "with --end-decisions: a CSV of each track as it is and its truth-free end edits -- the last row refused, the unconfirmed drop's row put back -- "
     "refitted and floored") //
    ("anatomy-findable", bpo::bool_switch(&options.anatomyFindable),
     "with --complete-anatomy: only the particles findable by the QA's rule (a chain of 4 layers, --findable-min-pt)") //
    ("anatomy-beam-line", bpo::value(&options.anatomyBeamLine)->default_value(""),
     "with --complete-anatomy: a CSV of the beam-line test on the class's own roads, every iteration with the beam constraint, against the MC") //
    ("anatomy-follow-loss", bpo::value(&options.anatomyFollowLoss)->default_value(""),
     "with --complete-anatomy and --hits: a CSV of the class's selected records dropped or kept as a fake, against the MC momentum along the leg") //
    ("anatomy-retry", bpo::bool_switch(&options.anatomyRetry),
     "with --complete-anatomy: a second selection round on the rows each iteration's length cut released, replayed and scored") //
    ("anatomy-pair-loss", bpo::value(&options.anatomyPairLoss)->default_value(""),
     "with --complete-anatomy and --hits: a CSV of the pair cut on the class's consecutive own pairs, by particle and link, against the MC momentum") //
    ("anatomy-pair-sample", bpo::value(&options.anatomyPairSample)->default_value(1U),
     "with --anatomy-pair-loss: only the particles whose MC ID is a multiple of it") //
    ("anatomy-pdg", bpo::value(&options.anatomyPdg)->default_value(0),
     "with --complete-anatomy: the class's species, |PDG code|; 0, every species") //
    ("breakdown", bpo::value(&options.breakdown)->default_value(""),
     "a JSON line appended: the last run's tracks by length (fakes, clones, complete), the findable particles of --breakdown-population complete, incomplete "
     "and where the missing layers' rows went") //
    ("breakdown-particles", bpo::value(&options.breakdownParticles)->default_value(""),
     "a CSV appended: --breakdown's findable particles one by one, their layers, status, best track (layers, iteration) and missing layers by fate and "
     "place; a particle not found, every layer's fate") //
    ("breakdown-population", bpo::value(&options.breakdownPopulation)->default_value("primary"),
     "--breakdown's class: primary (physical primaries), decay (decay daughters), v0 (those of a K0S or a hyperon)") //
    ("fate-out", bpo::value(&options.fateOut)->default_value(""),
     "with --complete-anatomy: a CSV of every class particle's fate after the last iteration, for a comparison between runs") //
    ("complete-anatomy", bpo::bool_switch(&options.completeAnatomy),
     "the findable on every layer of --findable-all-layers: found whole, short and why, not found and why") //
    ("follow-stops", bpo::bool_switch(&options.followStops),
     "the last run's follow ends of the correct roads against the truth, by direction and why")                                                      //
    ("funnel", bpo::bool_switch(&options.funnel), "the last run's stage funnel of the findable against the truth (observers; they add to the time)") //
    ("row-rate", bpo::value(&options.rowRate)->default_value(""),
     "every row of the last run's tracks from --row-rate-from on: the follow trim's evidence from each side of the track, its size ratio "
     "and its layer's density, against the truth, as CSV here")                                                      //
    ("row-rate-from", bpo::value(&options.rowRateFrom), "the first iteration --row-rate reads; --row-rate needs it") //
    ("record-fates", bpo::value(&options.recordFates)->default_value(""),
     "with --funnel: per findable particle and iteration with a record of its own, what the selection, the refit, the follow and the cut after "
     "it did with it, as CSV here") //
    ("beam-width", bpo::value(&options.beamWidthCM)->default_value(0.),
     "the beam's transverse width the windows and the seeding vertexer take [cm], instead of the dump's beam line's; 0 for the dump's") //
    ("seeding-vertex-study", bpo::bool_switch(&options.vertexStudy),
     "the seeding-vertex study on the last run's seeding-vertex pass (GTRKReco<DET>.seedingVertexer): the seeding vertexer against the truth and its replay") //
    ("seeding-vertices-only", bpo::bool_switch(&options.verticesOnly),
     "the seeding-vertex pass alone (GTRKReco<DET>.seedingVertexer), no tracking: every run timed, the first's vertices against the MC collisions") //
    ("score-sources", bpo::value(&options.scoreSources)->multitoken(),
     "the score again over the particles of these MC sources alone (the collisions added to a mixed timeframe), against every track") //
    ("seeding-vertex-list", bpo::value(&options.vertexList)->default_value(""),
     "the seeding-vertex study's vertices here, one CSV line each with its collision and makeup, for tools/vertexMakeup.py") //
    ("overlay-dz", bpo::value(&options.overlayDzUM),
     "with --seeding-vertices-only: close collisions from the timeframe's own, pairs of collisions alone in their frame, the smaller moved into "
     "the larger's frame at this true z distance [um] (signed) from it; the global coordinates only") //
    ("overlay-list", bpo::value(&options.overlayList)->default_value(""),
     "with --overlay-dz: the pairs as CSV (the collisions, their true z before and after, the rows, the frames)") //
    ("mock-upc", bpo::value(&options.mockUpc)->default_value(""),
     "with --seeding-vertices-only: few-prong vertices of soft primaries moved out of the densest collisions, at this true z distance [um] "
     "from a collision alone in its frame, or \"empty\": into frames without a collision, at their own z; the global coordinates only") //
    ("mock-prongs", bpo::value(&options.mockProngs)->default_value(2), "with --mock-upc: the prongs a vertex")                          //
    ("mock-pt", bpo::value(&options.mockPt)->default_value("0.1,0.5"), "with --mock-upc: the prongs' pT range, low,high [GeV]")         //
    ("mock-count", bpo::value(&options.mockCount)->default_value(20), "with --mock-upc: at most this many vertices a timeframe")        //
    ("mock-list", bpo::value(&options.mockList)->default_value(""), "with --mock-upc: the mock vertices as CSV")                        //
    ("seeding-vertex-trace", bpo::value(&options.vertexTrace)->default_value(""),
     "the seeding-vertex study's pass on the particles of the collisions of at most 10 particles: their layer 0-2 measurements, true tracklets and triplets "
     "and their states, as CSV") //
    ("seeding-vertex-candidates", bpo::value(&options.vertexCandidates)->default_value(""),
     "the seeding-vertex study's true triplets as candidates here, one CSV line each: truth, state, z at the beam against the collision's, "
     "its z0 error as the seeding vertexer has it, with the true pT, and layer 1's kick on the intercept") //
    ("seeding-vertex-prior", bpo::value(&options.vertexPrior)->default_value(""),
     "an earlier pass's --seeding-vertex-replay <prefix>-vertices.csv: the replay's prior-* variants start each frame from its stage vertices") //
    ("seeding-vertex-replay", bpo::value(&options.vertexReplay)->default_value(""),
     "the seeding-vertex study's replay of the seeding vertexer and its ownership variants: <prefix>-vertices.csv, <prefix>-collisions.csv, "
     "<prefix>-dropped.csv and <prefix>-owned.txt, for tools/vertexReplay.py")                                                                                                      //
    ("fit-inputs", bpo::value(&options.fitInputs)->default_value(""), "write the last run's triplet and neighbour fit inputs here, for o2-gtrk-fit-bench")                          //
    ("trace", bpo::value(&options.trace)->default_value(""), "write the last run's zones and chunks here, as a Chrome trace")                                                       //
    ("json", bpo::value(&options.json)->default_value(""), "append one JSON line per run here")                                                                                     //
    ("fit-results", bpo::value(&options.fitResults)->default_value(""), "write the last run's fit parameters, covariance, cluster identities and MC labels as CSV, outside timing") //
    ("tracks-out", bpo::value(&options.tracksOut)->default_value(""), "write the last run's tracks here, one line each: iteration, clusters, chi2")                                 //
    ("follow-steps", bpo::value(&options.followSteps)->default_value(""),
     "write the follow's steps on correct roads against the truth here, replayed after each iteration") //
    ("fakes-out", bpo::value(&options.fakesOut)->default_value(""),
     "write the last run's tracks against the truth here: where each one's wrong rows are, road, follow or the earlier iterations' follow") //
    ("clones-out", bpo::value(&options.clonesOut)->default_value(""),
     "write the last run's findable physical primaries, their good tracks and the cloned ones' rows here") //
    ("legs-out", bpo::value(&options.legsOut)->default_value(""),
     "with --hits: write the last run's tracks, the rows they hold with each label's leg and the particles labelled there (a looper census) "
     "here") //
    ("track-selection-candidates", bpo::value(&options.trackSelectionCandidates)->default_value(""),
     "every record each iteration's selection had, in the quality order, with its rows' states in the used mask it found, its terms, whether it was accepted, "
     "and its truth, as CSV into <this>-records.csv; the particles its rows carry into <this>-particles.csv (study/tools/TrackSelectionStudy.h)") //
    ("followed-tracks", bpo::value(&options.followedTracks)->default_value(""),
     "every track each iteration's follow left, before the cut after it: its inputs of a trained score into <this>-inputs.f32, its truth into "
     "<this>-tracks.csv, the particles into <this>-particles.csv (study/tools/FollowedTrackStudy.h)") //
    ("trim-versions", bpo::bool_switch(&options.trimVersions),
     "with --followed-tracks: also every version of each track the follow's trim could leave (<this>-versions.*), each version's clusters against the rest of it "
     "(<this>-clusters.bin), and the truth's repair of each track (<this>-repairs.*)") //
    ("judge-models", bpo::value(&options.judgeModels)->multitoken(),
     "with --followed-tracks: ONNX models that give the chance of each cluster of a track; every track the follow left is shortened by each, its least likely cluster "
     "dropped and the rest fitted and judged again, all steps into <this>-<the model's name>-steps*") //
    ("cluster-judge-tof-rows", bpo::value(&options.clusterJudgeTofRows)->default_value(""),
     "with GTRKReco<DET>.mlClusterJudge and the MC truth: the inactive layers' rows it judged after their matching, their chance and truth into <this>.bin, what the model read into <this>.f32") //
    ("track-selection-model-on-host", bpo::bool_switch(&options.hostScores),
     "GTRKReco<DET>.mlTrackSelectionModel with a GPU backend: the host scores the device's records, equal inputs then have equal scores on every backend") //
    ("join-study", bpo::value(&options.joinStudy)->default_value(""),
     "write the track join run again after each iteration here, nothing applied: every pair its search lists, why it refuses one, and the truth's pairs "
     "it does not list") //
    ("tof-rows", bpo::value(&options.tofRows)->default_value(""),
     "write the last run's tracks holding a row on an inactive layer (ALICE 3's TOF) here: the track's particle and state, each such row's position, "
     "time and truth -- for a time check between them") //
    ("rows-out", bpo::value(&options.rowsOut)->default_value(""),
     "write every row of the last run's frame here with its first particle's origin, kinematics and production point") //
    ("clone-joins", bpo::value(&options.cloneJoins)->default_value(""),
     "write the last run's clones here as the track join takes a pair: each findable physical primary's good tracks, each with the next outward, "
     "the join's tests, fit and score and its search's reach") //
    ("primary-vertex-study", bpo::value(&options.primaryVertexStudy)->default_value(""),
     "trk and trktof: the primary vertexer on the last run's tracks (or --tracks-from's), as its device runs it, its products' digests printed; its vertices, contributors, perigees, "
     "track times and candidates as CSV with this prefix, with the MC truth the collisions, tracks and particles too (PrimaryVertexingStudy.h)") //
    ("primary-vertex-density", bpo::bool_switch(&options.primaryVertexDensity),
     "with --primary-vertex-study: the seeder's weighted z and BC intervals and its fine-time samples as CSV too") //
    ("pv-anatomy", bpo::value(&options.pvAnatomy)->default_value(""),
     "with --primary-vertex-study and the MC truth: the vertex finder's course against the truth -- its candidates, duplicate tests, tracks' claims and owners, "
     "the tracks of vertices labelled with one collision against each other -- as CSV with this prefix (PVFragmentAnatomy.h)") //
    ("perigee-pulls", bpo::value(&options.perigeePulls)->default_value(""),
     "with --primary-vertex-study and the MC truth: each matched track's perigee -- the vertexer's and its rows refitted as a pion and as its true species -- "
     "against its particle's true helix on the same plane, d0 and z residuals with their stated covariance, as CSV with this prefix (PerigeePulls.h); with --hits, the first two rows against "
     "the particle's MC crossings") //
    ("dump-tracks", bpo::value(&options.dumpTracks)->default_value(""),
     "trk and trktof: write the last run's tracks as the primary vertexer reads them here, with what they belong to -- the input, its parameters, the "
     "tracking's configuration -- and their digests, for --tracks-from (TrackDump.h)") //
    ("tracks-from", bpo::value(&options.tracksFrom)->default_value(""),
     "trk and trktof: no tracking; the vertexing studies (--primary-vertex-study and those with it, --pv-association-study) on the tracks of this --dump-tracks file, which must "
     "belong to this input and configuration") //
    ("dump-vertices", bpo::value(&options.dumpVertices)->default_value(""),
     "with --primary-vertex-study: write its vertices and their contributors here, with what they belong to -- the tracks' count and digests, the beam "
     "line, the vertexer's configuration (VertexDump.h)") //
    ("vertices-from", bpo::value(&options.verticesFrom)->default_value(""),
     "with --tracks-from and --pv-association-study: the vertices of a --dump-vertices file, which must belong to those tracks and this vertexer configuration") //
    ("pv-association-study", bpo::value(&options.pvAssociationStudy)->default_value(""),
     "with --tracks-from, --vertices-from and the MC truth: each track's candidate primary vertices, every vertex whose bunch crossing lies in its silicon box with "
     "the early-collision margin, with each track's boxes, perigee, TOF times and truth and each vertex's collision, as CSV with this prefix (PVAssociationStudy.h)") //
    ("collision-context", bpo::value(&options.collisionContext)->default_value(""),
     "with --primary-vertex-study and the MC truth: the simulation's collisioncontext.root, the collisions' bunch crossings and times; the timeframe starts at "
     "the input's HBFUtils.orbitFirstSampled") //
    ("material-check", bpo::bool_switch(&options.materialCheck),
     "compare the material tables with the LUT on the last run's tracks: per layer pair, each step between consecutive rows, the tables' halves against the "
     "LUT walk's")                                                                                                                         //
    ("backend", bpo::value(&options.backend)->default_value("cpu"), "cpu, or cuda or hip: run each planned timeframe on that GPU backend") //
    ("gpu-device", bpo::value(&options.gpuDevice)->default_value(0), "the GPU backend's device index")                                     //
    ("gpu-arena-mb", bpo::value(&options.gpuArenaMB)->default_value(0U), "the device arena [MB], in O2's GPU pool; 0: the whole device")   //
    ("host-reference", bpo::bool_switch(&options.hostReference), "after the GPU runs, track on the host once and compare the tracks")      //
    ("rebin", bpo::bool_switch(&options.rebin), "rebin the rows even when they are binned by this grid already, which must change nothing");

  bpo::variables_map vm;
  if (const auto exit = parseCommandLine(argc, argv, description, vm)) {
    return *exit;
  }
  if (!options.primaryVertexStudy.empty() && options.detector != "trk" && options.detector != "trktof") {
    std::cerr << "--primary-vertex-study runs on trk and trktof\n";
    return 1;
  }
  if (options.primaryVertexDensity && options.primaryVertexStudy.empty()) {
    std::cerr << "--primary-vertex-density needs --primary-vertex-study\n";
    return 1;
  }
  if ((!options.pvAnatomy.empty() || !options.perigeePulls.empty() || !options.dumpVertices.empty()) && options.primaryVertexStudy.empty()) {
    std::cerr << "--pv-anatomy, --perigee-pulls and --dump-vertices need --primary-vertex-study\n";
    return 1;
  }
  if ((!options.dumpTracks.empty() || !options.tracksFrom.empty()) && options.detector != "trk" && options.detector != "trktof") {
    std::cerr << "--dump-tracks and --tracks-from run on trk and trktof\n";
    return 1;
  }
  if ((!options.pvAssociationStudy.empty() || !options.verticesFrom.empty()) && (options.pvAssociationStudy.empty() || options.verticesFrom.empty() || options.tracksFrom.empty())) {
    std::cerr << "--pv-association-study and --vertices-from go together, with --tracks-from\n";
    return 1;
  }
  if (!options.tracksFrom.empty()) {
    // The run reads its tracks: nothing else of the bench's runs may be asked.
    static const std::set<std::string> kWithTracksFrom{"detector", "ccdb-url", "input", "truth", "configKeyValues", "config", "threads", "tracks-from", "primary-vertex-study", "primary-vertex-density", "pv-anatomy", "perigee-pulls", "hits", "ft3-hits", "tof-hits", "dump-vertices", "repeat", "collision-context", "vertices-from", "pv-association-study"};
    for (const auto& [name, value] : vm) {
      if (!value.defaulted() && !kWithTracksFrom.contains(name)) {
        std::cerr << "--tracks-from runs the vertexing studies alone, not --" << name << '\n';
        return 1;
      }
    }
    if (options.primaryVertexStudy.empty() && options.pvAssociationStudy.empty()) {
      std::cerr << "--tracks-from needs --primary-vertex-study or --pv-association-study\n";
      return 1;
    }
    // The vertexing once, unless runs are asked for (a timing: the first cold).
    if (vm["repeat"].defaulted()) {
      options.repeat = 1U;
    }
  }
  if (!options.rowRate.empty() && !vm.contains("row-rate-from")) {
    std::cerr << "--row-rate needs --row-rate-from\n";
    return 1;
  }

  // The trial's keys and --threads go on in track, after the dump's own grid
  // is known.
  std::string detector = options.detector;
  std::ranges::transform(detector, detector.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  const auto configuration = configurationPath(options);
  loadConfiguration(configuration, "GTRKReco" + detector);
  if (options.detector == "trktof") {
    // A TOF hit's time resolution, the primary vertex study's: the sink's.
    static_cast<void>(o2::iotof::DPLDigitizerParam::Instance());
    o2::conf::ConfigurableParam::updateFromFile(configuration, "TF3DigitizerParam");
  }
  // The conditions' CCDB: TrackBench.h reads the geometry and the material LUT from it too.
  o2::ccdb::BasicCCDBManager::instance().setURL(options.ccdbUrl);
  if (const auto start = o2::raw::HBFUtils::Instance().startTime; start != 0U) {
    // The objects valid at the dump's time, not today's.
    o2::ccdb::BasicCCDBManager::instance().setTimestamp(static_cast<std::int64_t>(start));
  }
  double bz = 0.;
  if (options.detector == "trk" || options.detector == "trktof") {
    // ALICE 3's field is not in its GRP: O2's ALICE 3 field, as the workflow's conditions take it.
    bz = alice::alice3BzKiloGauss();
    o2::base::Propagator::Instance(true)->setNominalBz(static_cast<float>(bz));
    std::cout << std::format("the field: nominal Bz {} kG, O2's ALICE 3 field\n", bz);
  } else {
    bz = loadField(options.ccdbUrl);
    std::cout << std::format("the field: nominal Bz {} kG, from {}\n", bz, options.ccdbUrl);
  }
  if (options.detector == "its") {
    return track<detectors::ITS>(options);
  }
  if (options.detector == "its3") {
    return track<detectors::ITS3>(options);
  }
  if (options.detector == "mft") {
    return track<detectors::MFT>(options);
  }
  if (options.detector == "trk") {
    return track<detectors::TRKFT3>(options);
  }
  if (options.detector == "trktof") {
    return track<detectors::TRKFT3TOF>(options);
  }
  throw std::runtime_error("no detector called '" + options.detector + "'; its, its3, mft, trk or trktof");
}

} // namespace o2::gtrk::study

int main(int argc, char** argv)
{
  return o2::gtrk::runTool(argc, argv, o2::gtrk::study::run);
}
