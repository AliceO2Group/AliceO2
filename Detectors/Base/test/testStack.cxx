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

#define BOOST_TEST_MODULE Test MCStack class
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include "DetectorsBase/Detector.h"
#include "DetectorsBase/Stack.h"
#include "DetectorsBase/TrackTransportUtils.h"
#include "SimulationDataFormat/BaseHits.h"
#include "TFile.h"
#include "TBufferFile.h"
#include "SimulationDataFormat/PrimaryChunk.h"
#include "TMCProcess.h"
#include "TGeoManager.h"
#include "TGeoNavigator.h"
#include "TGeoCache.h"
#include "TGeoMaterial.h"
#include "TGeoMedium.h"
#include "TGeoMatrix.h"
#include "TGeoVolume.h"
#include "TRefArray.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace o2;

// unit tests on MC stack
BOOST_AUTO_TEST_CASE(Stack_test)
{
  o2::data::Stack st;
  int a;
  TMCProcess proc{kPPrimary};
  // add a 2 primary particles
  st.PushTrack(1, -1, 0, 0, 0., 0., 10., 5., 5., 5., 0.1, 0., 0., 0., proc, a, 1., 1);
  st.PushTrack(1, -1, 0, 0, 0., 0., 10., 5., 5., 5., 0.1, 0., 0., 0., proc, a, 1., 1);
  BOOST_CHECK(st.getPrimaries().size() == 2);

  {
    // serialize it
    TFile f("StackOut.root", "RECREATE");
    f.WriteObject(&st, "Stack");
    f.Close();
  }

  {
    o2::data::Stack* inst = nullptr;
    TFile f("StackOut.root", "OPEN");
    f.GetObject("Stack", inst);
    BOOST_CHECK(inst->getPrimaries().size() == 2);
  }
}

// convenience wrapper to push a track and return the assigned trackID
static int pushTrack(o2::data::Stack& st, int parentId, TMCProcess proc)
{
  int trackId;
  st.PushTrack(1, parentId, 0, 0., 0., 0., 10., 5., 5., 5., 0.1, 0., 0., 0., proc, trackId, 1., 1);
  return trackId;
}

// unit test for the radioactive-decay ancestry query
BOOST_AUTO_TEST_CASE(Stack_isFromRadDecay_test)
{
  o2::data::Stack st;

  // two primaries; note that primaries do not enter mParticles, only secondaries do
  const auto prim0 = pushTrack(st, -1, kPPrimary);
  const auto prim1 = pushTrack(st, -1, kPPrimary);

  // a radioactive decay product of the second primary, and its descendants.
  // this is deliberately the *first* secondary of the primary, so that it lands
  // in the first entry of the particle buffer
  const auto radDecay = pushTrack(st, prim1, kPRadDecay);
  const auto radChild = pushTrack(st, radDecay, kPHadronic);
  const auto radGrandChild = pushTrack(st, radChild, kPHadronic);

  // a plain secondary of the second primary: no radioactive decay anywhere in its history
  const auto ordinary = pushTrack(st, prim1, kPHadronic);

  // primaries can never come from a radioactive decay
  BOOST_CHECK(!st.isFromRadDecay(prim0));
  BOOST_CHECK(!st.isFromRadDecay(prim1));

  // a secondary whose ancestry ends in a primary must terminate the search with false
  BOOST_CHECK(!st.isFromRadDecay(ordinary));

  // directly and indirectly from a radioactive decay
  BOOST_CHECK(st.isFromRadDecay(radDecay));
  BOOST_CHECK(st.isFromRadDecay(radChild));
  BOOST_CHECK(st.isFromRadDecay(radGrandChild));

  // out-of-range track IDs are rejected rather than looked up
  BOOST_CHECK(!st.isFromRadDecay(-1));
  BOOST_CHECK(!st.isFromRadDecay(1000000000));
}

namespace
{
// A test detector to exercise hit creation and its interaction with the MCStack
class TestDetector : public o2::base::Detector
{
 public:
  // the name is turned into a DetID, so it has to be one of the real detectors
  TestDetector() : o2::base::Detector("ITS", true) {}

  void updateHitTrackIndices(std::map<int, int> const& indexmapping) override
  {
    for (auto& hit : mHits) {
      hit.SetTrackID(updatedTrackIndex(indexmapping, hit.GetTrackID()));
    }
  }

  std::vector<o2::BaseHit> mHits;

  // rest of the interface, unused here
  std::string getHitBranchNames(int) const override { return {}; }
  void attachHits(fair::mq::Channel&, fair::mq::Parts&) override {}
  void fillHitBranch(TTree&, fair::mq::Parts&, int&) override {}
  void collectHits(int, fair::mq::Parts&, int&, bool) override {}
  void mergeHitEntriesAndFlush(int, TTree&, std::vector<int> const&, std::vector<int> const&,
                               std::vector<int> const&) override {}
  void mergeHitEntries(TTree&, TTree&, std::vector<int> const&, std::vector<int> const&,
                       std::vector<int> const&) override {}
  void InitializeO2Detector() override {}
  void initializeLate() override {}
  Bool_t ProcessHits(FairVolume* = nullptr) override { return kFALSE; }
  void Register() override {}
  void Reset() override {}
  void ConstructGeometry() override {}
};

// Transport one primary with n secondaries, so that the stack builds its mapping
void transportOnePrimary(o2::data::Stack& st, int nsecondaries)
{
  int ntr = 0;
  st.PushTrack(1, -1, 11, 0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 0., kPPrimary, ntr, 1., 1);
  st.SetCurrentTrack(0);
  for (int i = 0; i < nsecondaries; ++i) {
    st.PushTrack(1, 0, 11, 0., 0., 0.1, 0.1, 0., 0., 0., 0., 0., 0., 0., kPHadronic, ntr, 1., 1);
  }
  st.FinishPrimary();
}
} // namespace

// A pruned track has no entry in the mapping
BOOST_AUTO_TEST_CASE(Unmapped_trackID_yields_invalid_index)
{
  const std::map<int, int> indexmapping{{0, 0}, {1, 1}};

  BOOST_CHECK_EQUAL(o2::base::Detector::updatedTrackIndex(indexmapping, 1), 1);
  BOOST_CHECK_EQUAL(o2::base::Detector::updatedTrackIndex(indexmapping, 99), -1);
}

// The mapping is per event and must not survive Reset()
BOOST_AUTO_TEST_CASE(Stack_does_not_reuse_index_map_of_previous_event)
{
  TestDetector det;
  TRefArray detlist;
  detlist.Add(&det);

  o2::data::Stack st;
  transportOnePrimary(st, 20); // event 1: trackIDs 0 to 20
  st.UpdateTrackIndex(&detlist);
  st.Reset();

  transportOnePrimary(st, 1); // event 2: trackIDs 0 and 1 only
  det.mHits.emplace_back(15); // only valid in event 1
  st.UpdateTrackIndex(&detlist);

  BOOST_CHECK_EQUAL(det.mHits[0].GetTrackID(), -1);
}

// An invalid index must not be offset when sub-events are merged
BOOST_AUTO_TEST_CASE(Offsetting_keeps_an_invalid_index_invalid)
{
  const int nprimaries = 5, primaryOffset = 10, secondaryOffset = 100;

  BOOST_CHECK_EQUAL(o2::base::Detector::offsetTrackIndex(3, nprimaries, primaryOffset, secondaryOffset), 13);
  BOOST_CHECK_EQUAL(o2::base::Detector::offsetTrackIndex(7, nprimaries, primaryOffset, secondaryOffset), 107);
  BOOST_CHECK_EQUAL(o2::base::Detector::offsetTrackIndex(-1, nprimaries, primaryOffset, secondaryOffset), -1);
}

BOOST_AUTO_TEST_CASE(Track_transport_features_match_birth_v1)
{
  using namespace o2::data::detail;
  TParticle p(211, 0, 0, -1, -1, -1, 0., -2., 1., 2.5, 0., 0., 3., 7.e-9);
  auto f = makeTrackTransportFeatures(p, 2212, trackTransportMediumCode("TPC_DriftGas2"));
  BOOST_REQUIRE_EQUAL(f.size(), 34);
  BOOST_CHECK(validTrackTransportFeatures(f));
  BOOST_CHECK_EQUAL(f[0], 1.f);
  BOOST_CHECK_CLOSE(f[1], 0.13957039f, 0.01f);
  BOOST_CHECK_CLOSE(f[2], std::sqrt(5.f + f[1] * f[1]) - f[1], 1.e-4f);
  BOOST_CHECK_EQUAL(f[3], 2.f);
  BOOST_CHECK_CLOSE(f[4], std::asinh(0.5f), 1.e-4f);
  BOOST_CHECK_CLOSE(f[5], -std::acos(-1.f) / 2.f, 1.e-4f);
  BOOST_CHECK_CLOSE(f[6], std::acos(1.f / std::sqrt(5.f)), 1.e-4f);
  BOOST_CHECK_EQUAL(f[7], 0.f);
  BOOST_CHECK_EQUAL(f[8], 0.f);
  BOOST_CHECK_EQUAL(f[9], 3.f);
  BOOST_CHECK_EQUAL(f[10], 0.f);
  BOOST_CHECK_CLOSE(f[11], 7.f, 1.e-4f);
  BOOST_CHECK_EQUAL(f[12], 4.f);
  BOOST_CHECK(f[13] > 0.f);
  BOOST_CHECK_CLOSE(f[14], 2.f / 0.15f * 100.f, 1.e-4f);
  BOOST_CHECK_EQUAL(f[15], 23.f);
  BOOST_CHECK_EQUAL(f[16], 128.f);
  BOOST_CHECK_EQUAL(f[17], 2.f);
  BOOST_CHECK_EQUAL(f[18], 1.f);
  BOOST_CHECK_EQUAL(f[19], 211.f);
  BOOST_CHECK_EQUAL(f[20], 211.f);
  BOOST_CHECK_EQUAL(f[22], 0.f);
  BOOST_CHECK_EQUAL(f[23], -2.f);
  BOOST_CHECK_EQUAL(f[24], 1.f);
  BOOST_CHECK_EQUAL(f[32], 2212.f);
  BOOST_CHECK_EQUAL(f[33], 2212.f);
  const auto displaced = makeTrackTransportFeatures(p, 0., 0.f, 1., 2., 3.);
  BOOST_CHECK_EQUAL(displaced[27], -1.f);
  BOOST_CHECK_EQUAL(displaced[28], -2.f);
  BOOST_CHECK_EQUAL(displaced[29], 0.f);
  BOOST_CHECK_EQUAL(makeTrackTransportFeatures(p, 0, 0.f)[18], 0.f);
  BOOST_CHECK_EQUAL(trackTransportMediumCode("PIPE_VACUUM"), 1.f);
  BOOST_CHECK_EQUAL(trackTransportMediumCode("TPC_Air"), 3.f);
  BOOST_CHECK_EQUAL(trackTransportMediumCode("other"), 0.f);

  p.SetPdgCode(22);
  f = makeTrackTransportFeatures(p, 0, 0.f);
  BOOST_CHECK_EQUAL(f[0], 0.f);
  BOOST_CHECK_EQUAL(f[12], 0.f);
  BOOST_CHECK_EQUAL(f[14], 0.f);
  p.SetPdgCode(-211);
  f = makeTrackTransportFeatures(p, 0, 0.f);
  BOOST_CHECK_EQUAL(f[0], -1.f);
  BOOST_CHECK_EQUAL(f[12], 4.f);
  p.SetProductionVertex(300., 0., 3., 0.);
  BOOST_CHECK_EQUAL(trackTransportZAtRadius(p, 40.), 3.);
}

BOOST_AUTO_TEST_CASE(Track_transport_passes_unused_nonfinite_inputs_to_graph)
{
  using namespace o2::data::detail;
  TParticle p(211, 0, -1, -1, -1, -1, 1., 0., 0., 1.1, 0., 0., 0., 0.);
  auto f = makeTrackTransportFeatures(p, 0, 0.f);
  BOOST_REQUIRE(validTrackTransportFeatures(f));
  f[3] = 21.f;
  BOOST_CHECK(validTrackTransportFeatures(f));
  f[3] = std::numeric_limits<float>::quiet_NaN();
  BOOST_CHECK(validTrackTransportFeatures(f));
  f[3] = std::numeric_limits<float>::infinity();
  BOOST_CHECK(validTrackTransportFeatures(f));
  f.pop_back();
  BOOST_CHECK(!validTrackTransportFeatures(f));
  p.SetMomentum(0., 0., 0., 0.);
  f = makeTrackTransportFeatures(p, 0, 0.f);
  BOOST_CHECK(std::isnan(f[4]));
  BOOST_CHECK(std::isnan(f[6]));
  BOOST_CHECK(std::isnan(f[15]));
  BOOST_CHECK(validTrackTransportFeatures(f)); // graph selects/checks its own inputs
}

BOOST_AUTO_TEST_CASE(Track_transport_accepts_existing_squeezed_nn_output)
{
  using o2::data::detail::validTrackTransportOutput;
  BOOST_CHECK(validTrackTransportOutput({{-1}}, 0));
  BOOST_CHECK(validTrackTransportOutput({{1}}, 0));
  BOOST_CHECK(validTrackTransportOutput({{-1, 1}}, 0));
  BOOST_CHECK(validTrackTransportOutput({{-1, 2}}, 1));
  BOOST_CHECK(!validTrackTransportOutput({{-1}}, 1));
  BOOST_CHECK(!validTrackTransportOutput({{-1, 1}}, 1));
  BOOST_CHECK(!validTrackTransportOutput({{-1, -1}}, 0));
  BOOST_CHECK(!validTrackTransportOutput({{2}}, 0));
  BOOST_CHECK(!validTrackTransportOutput({{}}, 0));
  BOOST_CHECK(!validTrackTransportOutput({}, 0));
  BOOST_CHECK(!validTrackTransportOutput({{-1}, {-1}}, 0));
  BOOST_CHECK(!validTrackTransportOutput({{-1, 1, 1}}, 0));
  BOOST_CHECK(!validTrackTransportOutput({{-1}}, -1));
}

BOOST_AUTO_TEST_CASE(Track_transport_class_one_rejects_and_invalid_scores_keep)
{
  using o2::data::detail::transportFromOnnxScore;
  BOOST_CHECK(transportFromOnnxScore(0.1f, 0.5f, false));
  BOOST_CHECK(!transportFromOnnxScore(0.9f, 0.5f, false));
  BOOST_CHECK(transportFromOnnxScore(0.5f, std::nextafter(0.5, 1.), false));
  BOOST_CHECK(transportFromOnnxScore(1.f, std::nextafter(1., 2.), false));
  BOOST_CHECK(!transportFromOnnxScore(0.f, 0.5f, true));
  BOOST_CHECK(transportFromOnnxScore(-1000.f, 0.5f, true));
  BOOST_CHECK(!transportFromOnnxScore(1000.f, 0.5f, true));
  BOOST_CHECK(transportFromOnnxScore(0.9f, 0.5f, false, true));
  for (const bool invert : {false, true}) {
    BOOST_CHECK(transportFromOnnxScore(std::numeric_limits<float>::quiet_NaN(), 0.5f, false, invert));
    BOOST_CHECK(transportFromOnnxScore(std::numeric_limits<float>::infinity(), 0.5f, true, invert));
    BOOST_CHECK(transportFromOnnxScore(2.f, 0.5f, false, invert));
    BOOST_CHECK(transportFromOnnxScore(-0.1f, 0.5f, false, invert));
  }
  BOOST_CHECK_THROW(transportFromOnnxScore(0.5f, -1.f, false), std::runtime_error);
  BOOST_CHECK_THROW(transportFromOnnxScore(0.5f, std::numeric_limits<float>::quiet_NaN(), false), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(Track_transport_private_navigator_preserves_transport_state)
{
  TGeoManager geometry("pruning_test", "birth medium lookup");
  auto* material = new TGeoMaterial("material", 0., 0., 0.);
  auto* air = new TGeoMedium("TPC_Air", 1, material);
  auto* gas = new TGeoMedium("TPC_DriftGas2", 2, material);
  auto* world = geometry.MakeBox("world", air, 100., 100., 100.);
  auto* inner = geometry.MakeBox("inner", gas, 10., 10., 10.);
  world->AddNode(inner, 1);
  geometry.SetTopVolume(world);
  geometry.CloseGeometry();
  auto* transportNode = geometry.FindNode(50., 0., 0.);
  auto* transportNavigator = geometry.GetCurrentNavigator();
  TGeoNavigator lookup(&geometry);
  lookup.BuildCache();
  lookup.GetCache()->BuildInfoBranch();
  lookup.CdTop();
  auto* birthNode = lookup.FindNode(0., 0., 0.);
  BOOST_REQUIRE(birthNode);
  BOOST_CHECK_EQUAL(o2::data::detail::trackTransportMediumCode(birthNode->GetVolume()->GetMedium()->GetName()), 2.f);
  BOOST_CHECK(geometry.GetCurrentNavigator() == transportNavigator);
  BOOST_CHECK(geometry.GetCurrentNode() == transportNode);
  BOOST_CHECK_EQUAL(transportNavigator->GetCurrentPoint()[0], 50.);
}

BOOST_AUTO_TEST_CASE(Transport_model_score_survives_track_copy)
{
  o2::MCTrack track;
  BOOST_CHECK_EQUAL(track.getTransportModelScore(), -1.f);
  BOOST_CHECK(!track.getTransportModelShadow());
  track.setTransportModelScore(0.875f, true);
  const o2::MCTrack copy(track);
  BOOST_CHECK_EQUAL(copy.getTransportModelScore(), 0.875f);
  BOOST_CHECK(copy.getTransportModelShadow());
  track.setTransportModelScore(std::numeric_limits<float>::quiet_NaN(), true);
  BOOST_CHECK(std::isnan(track.getTransportModelScore()));
  BOOST_CHECK(track.getTransportModelShadow());
}

BOOST_AUTO_TEST_CASE(Transport_model_score_root_roundtrip)
{
  std::vector<o2::MCTrack> tracks(2);
  tracks[0].setTransportModelScore(0.875f, true);
  tracks[1].setTransportModelScore(std::numeric_limits<float>::quiet_NaN(), true);
  {
    TFile file("TransportScoreRoundtrip.root", "RECREATE");
    file.WriteObject(&tracks, "tracks");
  }
  TFile file("TransportScoreRoundtrip.root", "READ");
  std::vector<o2::MCTrack>* restored = nullptr;
  file.GetObject("tracks", restored);
  BOOST_REQUIRE(restored != nullptr);
  BOOST_REQUIRE_EQUAL(restored->size(), 2);
  BOOST_CHECK_EQUAL((*restored)[0].getTransportModelScore(), 0.875f);
  BOOST_CHECK((*restored)[0].getTransportModelShadow());
  BOOST_CHECK(std::isnan((*restored)[1].getTransportModelScore()));
  BOOST_CHECK((*restored)[1].getTransportModelShadow());
}

BOOST_AUTO_TEST_CASE(Primary_mother_context_survives_event_chunking)
{
  using o2::data::detail::trackTransportPrimaryMotherPdg;
  auto particle = [](int pdg, int mother) {
    TParticle p(pdg, 0, mother, -1, -1, -1, 1., 0., 1., 2., 0., 0., 0., 0.);
    p.SetBit(ParticleStatus::kPrimary);
    return p;
  };
  std::vector<TParticle> event(1100);
  event[0] = particle(2212, -1);
  event[502] = particle(113, -1);
  event[1000] = particle(22, 0);
  event[1001] = particle(211, 502);
  std::vector<TParticle> chunk{event[1000], event[1001]};
  std::vector<double> context;
  for (const auto& p : chunk)
    context.push_back(trackTransportPrimaryMotherPdg(p, event));
  BOOST_CHECK_EQUAL(context[0], 2212.);
  BOOST_CHECK_EQUAL(context[1], 113.);
  // Old chunk-local lookup silently returns the photon for mother 0 and misses 502.
  BOOST_CHECK_EQUAL(trackTransportPrimaryMotherPdg(chunk[0], chunk), 22.);
  BOOST_CHECK(std::isnan(trackTransportPrimaryMotherPdg(chunk[1], chunk)));
  o2::data::Stack stack;
  stack.initFromPrimaries(chunk, context);
  BOOST_CHECK_EQUAL(stack.getPrimaryMotherPdg(0), 2212.);
  BOOST_CHECK_EQUAL(stack.getPrimaryMotherPdg(1), 113.);
  BOOST_CHECK_EQUAL(stack.getPrimaries()[1].GetFirstMother(), 502); // merge ancestry unchanged
  BOOST_CHECK_THROW(stack.initFromPrimaries(chunk, {113.}), std::invalid_argument);
  stack.Reset();
  std::vector<TParticle> serial{particle(321, -1), particle(211, 0)};
  stack.initFromPrimaries(serial);
  BOOST_CHECK_EQUAL(stack.getPrimaryMotherPdg(0), 0.);
  BOOST_CHECK_EQUAL(stack.getPrimaryMotherPdg(1), 321.); // no stale chunk context
  BOOST_CHECK(std::isnan(trackTransportPrimaryMotherPdg(particle(211, 9999), serial)));
}

BOOST_AUTO_TEST_CASE(Primary_mother_context_survives_chunk_serialization)
{
  o2::data::PrimaryChunk chunk;
  chunk.mParticles.resize(2);
  chunk.mPrimaryMotherPdgs = {113., std::numeric_limits<double>::quiet_NaN()};
  TBufferFile buffer(TBuffer::kWrite);
  buffer.WriteObjectAny(&chunk, o2::data::PrimaryChunk::Class());
  buffer.SetReadMode();
  buffer.SetBufferOffset(0);
  std::unique_ptr<o2::data::PrimaryChunk> restored(static_cast<o2::data::PrimaryChunk*>(buffer.ReadObjectAny(o2::data::PrimaryChunk::Class())));
  BOOST_REQUIRE(restored);
  BOOST_REQUIRE_EQUAL(restored->mPrimaryMotherPdgs.size(), 2);
  BOOST_CHECK_EQUAL(restored->mPrimaryMotherPdgs[0], 113.);
  BOOST_CHECK(std::isnan(restored->mPrimaryMotherPdgs[1]));
}

// Secondaries are scored together with their siblings at the first PreTrack that needs a score; protected tracks are never scored.
BOOST_AUTO_TEST_CASE(Track_scoring_batches_siblings_and_skips_protected_tracks)
{
  std::vector<std::vector<double>> batches; // px of the tracks of every model evaluation
  auto scorer = [&batches](const std::vector<TParticle>& particles, const std::vector<double>& mothers, double, double, double,
                           std::vector<float>& scores) {
    BOOST_CHECK_EQUAL(particles.size(), mothers.size());
    batches.emplace_back();
    scores.clear();
    for (const auto& p : particles) {
      batches.back().push_back(p.Px());
      scores.push_back(static_cast<float>(p.Px())); // the "score" is px: tracks with px >= 0.5 are rejected
    }
  };
  auto makeStack = [&](bool shadow) {
    auto stack = std::make_unique<o2::data::Stack>();
    stack->setTrackScorer(scorer, 0.5, true, shadow, true, false);
    TParticle root(211, 1, -1, -1, -1, -1, 0.1, 0., 1., 2., 0., 0., 0., 0.);
    root.SetBit(ParticleStatus::kPrimary);
    root.SetBit(ParticleStatus::kToBeDone);
    std::vector<TParticle> primaries{root};
    stack->initFromPrimaries(primaries);
    return stack;
  };
  auto push = [](o2::data::Stack& stack, int pdg, double px) {
    int ntr = -1;
    stack.PushTrack(1, 0, pdg, px, 0., 1., 2., 0., 0., 0., 0., 0., 0., 0., kPDeltaRay, ntr, 1., 0);
    return ntr;
  };
  // the engine state at PreTrack: its PDG code decides the protection, the model features come from the queued birth states
  const TParticle engine(11, 0, -1, -1, -1, -1, 0., 0., 0., 0., 0., 0., 0., 0.);
  const TParticle photonEngine(50000050, 0, -1, -1, -1, -1, 0., 0., 0., 0., 0., 0., 0., 0.);

  {
    auto stack = makeStack(false);
    const int a = push(*stack, 11, 0.1), b = push(*stack, 11, 0.9), c = push(*stack, 22, 0.2);
    const int photon = push(*stack, 50000050, 0.9);
    // the last created secondary is popped first and triggers one evaluation of all its unprotected siblings
    stack->SetCurrentTrack(c);
    BOOST_CHECK(stack->transportTrack(engine, 0., 0., 0.));
    BOOST_REQUIRE_EQUAL(batches.size(), 1u);
    BOOST_CHECK_EQUAL(batches[0].size(), 3u);
    stack->SetCurrentTrack(b);
    BOOST_CHECK(!stack->transportTrack(engine, 0., 0., 0.)); // rejected, from the stored score
    stack->SetCurrentTrack(a);
    BOOST_CHECK(stack->transportTrack(engine, 0., 0., 0.));
    BOOST_CHECK_EQUAL(batches.size(), 1u); // siblings did not trigger another evaluation
    // an optical photon is protected: kept without being scored
    stack->SetCurrentTrack(photon);
    BOOST_CHECK(stack->transportTrack(photonEngine, 0., 0., 0.));
    BOOST_CHECK_EQUAL(batches.size(), 1u);
    // a root is scored on its own
    stack->SetCurrentTrack(0);
    BOOST_CHECK(stack->transportTrack(TParticle(211, 0, -1, -1, -1, -1, 0.1, 0., 1., 2., 0., 0., 0., 0.), 0., 0., 0.));
    BOOST_REQUIRE_EQUAL(batches.size(), 2u);
    BOOST_CHECK_EQUAL(batches[1].size(), 1u);
  }
  batches.clear();
  {
    // shadow mode scores everything, protected tracks included, and never rejects
    auto stack = makeStack(true);
    const int photon = push(*stack, 50000050, 0.9);
    stack->SetCurrentTrack(photon);
    BOOST_CHECK(stack->transportTrack(photonEngine, 0., 0., 0.));
    BOOST_REQUIRE_EQUAL(batches.size(), 1u);
    BOOST_CHECK_EQUAL(batches[0].size(), 1u);
  }
}

BOOST_AUTO_TEST_CASE(Track_transport_selected_features_equal_the_full_vector)
{
  using namespace o2::data::detail;
  // every column, over a spread of particles including invalid ones: the selected-only path must give the same floats
  std::vector<uint32_t> all(34);
  for (uint32_t i = 0; i < all.size(); ++i) {
    all[i] = i;
  }
  const int codes[] = {22, 11, -11, 13, 211, -2212, 2112, 50000050, 1000020040, 421, 12, 999999};
  double seed = 0.37;
  auto next = [&seed]() { seed = std::fmod(seed * 7.31 + 0.113, 1.); return seed; };
  int checked = 0;
  for (const int code : codes) {
    for (int k = 0; k < 40; ++k) {
      const double px = (next() - 0.5) * 40., py = (next() - 0.5) * 40., pz = (next() - 0.5) * 400.;
      TParticle p(code, 0, -1, -1, -1, -1, px, py, pz, std::sqrt(px * px + py * py + pz * pz) + 0.1, (next() - 0.5) * 300.,
                  (next() - 0.5) * 300., (next() - 0.5) * 900., next() * 1e-6);
      const double mother = k % 3 == 0 ? 0. : (k % 3 == 1 ? 211. : std::numeric_limits<double>::quiet_NaN());
      const float medium = k % 2 ? 2.f : 0.f;
      const auto full = makeTrackTransportFeatures(p, mother, medium, 0.1, -0.2, 3.);
      std::vector<float> part(34, -777.f);
      fillSelectedTrackTransportFeatures(p, mother, medium, 0.1, -0.2, 3., all.data(), all.size(), part.data());
      for (size_t c = 0; c < 34; ++c) {
        BOOST_CHECK_MESSAGE((std::isnan(full[c]) && std::isnan(part[c])) || full[c] == part[c],
                            "column " << c << " code " << code << ": " << full[c] << " vs " << part[c]);
        ++checked;
      }
    }
  }
  BOOST_CHECK_EQUAL(checked, 12 * 40 * 34);
  // a subset in a different order
  const uint32_t subset[] = {19, 0, 12, 5};
  const TParticle p(11, 0, -1, -1, -1, -1, 1., 2., 3., 4., 0., 0., 0., 0.);
  const auto full = makeTrackTransportFeatures(p, 0., 0.f);
  float out[4];
  fillSelectedTrackTransportFeatures(p, 0., 0.f, 0., 0., 0., subset, 4, out);
  for (int i = 0; i < 4; ++i) {
    BOOST_CHECK_EQUAL(out[i], full[subset[i]]);
  }
}

BOOST_AUTO_TEST_CASE(Track_transport_rules_cones_and_thresholds)
{
  using namespace o2::data::detail;
  ConeProtection cones("335:40;-84.5:40");
  BOOST_CHECK_EQUAL(cones.size(), 2u);
  BOOST_CHECK(cones.protects(0., 0., 0., 0.1, 0., 10.));  // reaches z=335 at R = 3.35
  BOOST_CHECK(!cones.protects(0., 0., 0., 2., 0., 10.));  // R = 67 at the plane
  BOOST_CHECK(cones.protects(0., 0., 0., 0., 0.1, -5.));  // towards the C side
  BOOST_CHECK(!cones.protects(0., 0., 400., 0., 0., 5.)); // already behind the A plane
  BOOST_CHECK(!cones.protects(0., 0., 0., 1., 0., 0.));   // no longitudinal motion
  BOOST_CHECK(!ConeProtection().protects(0., 0., 0., 0., 0., 1.));
  BOOST_CHECK_THROW(ConeProtection("335"), std::runtime_error);
  BOOST_CHECK_THROW(ConeProtection("0:40"), std::runtime_error);
  BOOST_CHECK_THROW(ConeProtection("335:-1"), std::runtime_error);

  const std::string path = "testStack_thresholds.txt";
  {
    std::ofstream out(path);
    out << "simnet-thresholds-v1 5 2\n0 0.1 1e9\n"
        << "0.9 0.8\n"                  // gamma
        << "0.7 0.6\n"                  // e+-
        << "0.5 0.4\n"                  // mu
        << "0.3 0.2\n"                  // hadrons
        << "0.15 1.0000000000000002\n"; // other, nothing rejected at high momentum
  }
  const ThresholdTable table(path);
  BOOST_CHECK_EQUAL(table.bins(), 2u);
  BOOST_CHECK_EQUAL(table.lookup(22, 0.01, 0., 0., -1.), 0.9);
  BOOST_CHECK_EQUAL(table.lookup(-11, 0., 0., 5., -1.), 0.6);
  BOOST_CHECK_EQUAL(table.lookup(211, 0.05, 0., 0., -1.), 0.3);
  BOOST_CHECK_EQUAL(table.lookup(1000020040, 0.1, 0., 0., -1.), 1.0000000000000002); // edge value belongs to the upper bin
  BOOST_CHECK_EQUAL(table.lookup(22, 0., 0., 0., -1.), 0.9);                         // p = 0 is the first bin
  BOOST_CHECK_EQUAL(ThresholdTable().lookup(22, 1., 0., 0., 0.42), 0.42);
  {
    std::ofstream out(path);
    out << "simnet-thresholds-v1 5 1\n0 1e9\n0.9 0.9 0.9 0.9 1.5\n";
  }
  BOOST_CHECK_THROW(ThresholdTable{path}, std::runtime_error);
  std::remove(path.c_str());

  // inside the stack: score 0.8 for every track
  auto scorer = [](const std::vector<TParticle>& particles, const std::vector<double>&, double, double, double, std::vector<float>& scores) {
    scores.assign(particles.size(), 0.8f);
  };
  auto makeStack = []() {
    auto stack = std::make_unique<o2::data::Stack>();
    TParticle root(211, 1, -1, -1, -1, -1, 0.1, 0., 1., 2., 0., 0., 0., 0.);
    root.SetBit(ParticleStatus::kPrimary);
    root.SetBit(ParticleStatus::kToBeDone);
    std::vector<TParticle> primaries{root};
    stack->initFromPrimaries(primaries);
    return stack;
  };
  auto push = [](o2::data::Stack& stack, int pdg, double px, double py, double pz) {
    int ntr = -1;
    stack.PushTrack(1, 0, pdg, px, py, pz, std::sqrt(px * px + py * py + pz * pz), 0., 0., 0., 0., 0., 0., 0., kPDeltaRay, ntr, 1., 0);
    return ntr;
  };
  auto engineOf = [](int pdg, double px, double py, double pz) {
    return TParticle(pdg, 0, -1, -1, -1, -1, px, py, pz, std::sqrt(px * px + py * py + pz * pz), 0., 0., 0., 0.);
  };
  {
    auto stack = makeStack();
    stack->setTrackScorer(scorer, 0.5, true, false, true, false);
    stack->setTrackRules("335:40");
    const int toward = push(*stack, 22, 0.1, 0., 10.), away = push(*stack, 22, 5., 0., 1.);
    stack->SetCurrentTrack(away);
    BOOST_CHECK(!stack->transportTrack(engineOf(22, 5., 0., 1.), 0., 0., 0.)); // rejected: 0.8 >= 0.5
    stack->SetCurrentTrack(toward);
    BOOST_CHECK(stack->transportTrack(engineOf(22, 0.1, 0., 10.), 0., 0., 0.)); // flies at FT0: protected
    BOOST_CHECK_EQUAL(stack->GetCurrentTrackNumber(), toward);
  }
  {
    // several planes as given on the command line: -confKey splits on ';', so they are separated by ','
    auto stack = makeStack();
    stack->setTrackScorer(scorer, 0.5, true, false, true, false);
    stack->setTrackRules("335:40,-84.5:40");
    const int toC = push(*stack, 22, 0., 0.1, -5.), toA = push(*stack, 22, 0.1, 0., 10.), side = push(*stack, 22, 5., 0., 1.);
    stack->SetCurrentTrack(side);
    BOOST_CHECK(!stack->transportTrack(engineOf(22, 5., 0., 1.), 0., 0., 0.));
    stack->SetCurrentTrack(toA);
    BOOST_CHECK(stack->transportTrack(engineOf(22, 0.1, 0., 10.), 0., 0., 0.));
    stack->SetCurrentTrack(toC);
    BOOST_CHECK(stack->transportTrack(engineOf(22, 0., 0.1, -5.), 0., 0., 0.));
  }
  {
    // the table replaces the single threshold: gamma threshold 0.9 keeps a 0.8 score, e+- threshold 0.7 rejects it
    const std::string tablePath = "testStack_thresholds2.txt";
    {
      std::ofstream out(tablePath);
      out << "simnet-thresholds-v1 5 1\n0 1e9\n0.9 0.7 0.5 0.5 0.5\n";
    }
    auto stack = makeStack();
    stack->setTrackScorer(scorer, 0.5, true, false, true, false);
    stack->setTrackRules("", ThresholdTable(tablePath));
    std::remove(tablePath.c_str());
    const int gamma = push(*stack, 22, 1., 0., 1.), electron = push(*stack, 11, 1., 0., 1.);
    stack->SetCurrentTrack(electron);
    BOOST_CHECK(!stack->transportTrack(engineOf(11, 1., 0., 1.), 0., 0., 0.));
    stack->SetCurrentTrack(gamma);
    BOOST_CHECK(stack->transportTrack(engineOf(22, 1., 0., 1.), 0., 0., 0.));
  }
}

// modifiesHit flags the current track without touching hit mask or pruning
BOOST_AUTO_TEST_CASE(Stack_modifiesHit_test)
{
  const int iDet = o2::detectors::DetID::EMC;
  for (bool prune : {false, true}) {
    o2::data::Stack st;
    st.pruneKinematics(prune);
    const auto prim = pushTrack(st, -1, kPPrimary);
    st.SetCurrentTrack(prim);
    // use grandchildren, since direct daughters of primaries are always kept
    const auto sec = pushTrack(st, prim, kPHadronic);
    const auto flagged = pushTrack(st, sec, kPHadronic);
    const auto other = pushTrack(st, sec, kPHadronic);

    st.modifiesHit(iDet);
    st.SetCurrentTrack(flagged);
    st.modifiesHit(iDet);
    BOOST_CHECK(!st.currentTrackLeftHit());
    st.SetCurrentTrack(other);
    st.FinishPrimary();

    auto const& tracks = *st.getMCTracks();
    if (prune) {
      // a flagged track without hits is still pruned
      BOOST_CHECK_EQUAL(tracks.size(), 2);
    } else {
      BOOST_REQUIRE_EQUAL(tracks.size(), 4);
      BOOST_CHECK(!tracks[sec].getContributesToAHit());
      BOOST_CHECK(tracks[flagged].getContributesToAHit());
      BOOST_CHECK(!tracks[other].getContributesToAHit());
    }
    BOOST_CHECK(tracks[prim].getContributesToAHit());
    for (auto const& t : tracks) {
      BOOST_CHECK_EQUAL(t.getHitMask(), 0);
      BOOST_CHECK(!t.hasHits());
    }
  }
}
