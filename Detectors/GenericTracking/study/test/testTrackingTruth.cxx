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

/// \file testTrackingTruth.cxx
/// \brief The MC truth beside a tracking input (TrackingInput.h): it reads
///        back as written, and only for its own tracking input.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK tracking truth
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Study/TrackingInput.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace o2::gtrk::study
{

namespace
{

/// A file in the temporary directory, removed with the object.
struct TemporaryFile {
  std::filesystem::path file = std::filesystem::temp_directory_path() / ("gtrk-test-truth-" + std::to_string(getpid()));
  std::string path = file.string();
  TemporaryFile() = default;
  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;
  TemporaryFile(TemporaryFile&&) = delete;
  TemporaryFile& operator=(TemporaryFile&&) = delete;
  ~TemporaryFile()
  {
    std::error_code ignored;                // a file that cannot be removed stays behind
    std::filesystem::remove(file, ignored); // the path as it is: building one could throw
  }
};

/// A tracking input of \a clusterIndex's rows, only their cluster indices set.
TrackingInput inputOf(std::span<const std::uint32_t> clusterIndex)
{
  TrackingInput input;
  resizeMeasurementColumns(input.columns, static_cast<std::uint32_t>(clusterIndex.size()));
  std::ranges::copy(clusterIndex, input.columns.clusterIndex.begin());
  return input;
}

constexpr std::array<std::uint32_t, 3> kClusters{7U, 3U, 11U};

std::vector<TruthRow> someRows()
{
  return {{{.particles = {5U, 9U}, .count = 2, .firstLabelCounts = true}, 0}, {{.particles = {9U}, .count = 1, .firstLabelCounts = false}, 1}, {{.count = 0, .firstLabelCounts = false}, 6}}; // noise
}

ParticleTable someParticles()
{
  return {{5U, {.pt = 0.25F, .primary = true, .eta = -0.5F, .phi = 1.5F, .origin = ParticleOrigin::kPhysicalPrimary, .pdg = 211}},
          {9U,
           {
             .pt = 3.F,
             .primary = false,
             .eta = 0.75F,
             .phi = -2.F,
             .origin = ParticleOrigin::kDecay,
             .pdg = -2212,
             .motherPdg = -3122,
             .process = 4,
             .vx = 1.5F,
             .vy = -2.25F,
             .vz = 7.F,
           }}};
}

CollisionTable someCollisions() { return {{0U, {0.01, -0.02, 3.5}}, {1U, {-0.003, 0.004, -12.25}}}; }

/// A Lambda (no rows) decayed into the rows' antiproton 9 and a pion 12.
DecayTrees someTrees()
{
  return {
    .particles = {
      {.id = 4U, .pdg = -3122, .process = 0, .vertex = {0.01, -0.02, 3.5}, .momentum = {1.25, -0.5, 2.}, .firstDaughter = 0, .daughterCount = 2},
      {.id = 9U, .pdg = -2212, .process = 4, .mother = 4U, .vertex = {1.5, -2.25, 7.}, .momentum = {1., -0.25, 1.75}},
      {.id = 12U, .pdg = 211, .process = 4, .mother = 4U, .vertex = {1.5, -2.25, 7.}, .momentum = {0.25, -0.25, 0.25}},
    },
    .daughters = {9U, 12U},
  };
}

} // namespace

BOOST_AUTO_TEST_CASE(ItReadsBackAsWritten)
{
  const TemporaryFile file;
  const auto rows = someRows();
  const auto particles = someParticles();
  const auto collisions = someCollisions();
  writeTrackingTruth(file.path, kClusters, rows, particles, collisions, someTrees());
  const auto truth = readTrackingTruth(file.path, inputOf(kClusters));

  BOOST_REQUIRE_EQUAL(truth.rows.size(), rows.size());
  for (std::size_t row = 0; row < rows.size(); ++row) {
    BOOST_TEST(truth.rows[row].particles == rows[row].particles);
    BOOST_TEST(truth.rows[row].count == rows[row].count);
    BOOST_TEST(truth.rows[row].layer == rows[row].layer);
    BOOST_TEST(truth.rows[row].firstLabelCounts == rows[row].firstLabelCounts);
  }
  BOOST_REQUIRE_EQUAL(truth.particles.size(), particles.size());
  for (const auto& [id, particle] : particles) {
    const auto& read = truth.particles.at(id);
    BOOST_TEST(read.pt == particle.pt);
    BOOST_TEST(read.primary == particle.primary);
    BOOST_TEST(read.eta == particle.eta);
    BOOST_TEST(read.phi == particle.phi);
    BOOST_TEST((read.origin == particle.origin));
    BOOST_TEST(read.pdg == particle.pdg);
    BOOST_TEST(read.motherPdg == particle.motherPdg);
    BOOST_TEST(read.process == particle.process);
    BOOST_TEST(read.vx == particle.vx);
    BOOST_TEST(read.vy == particle.vy);
    BOOST_TEST(read.vz == particle.vz);
  }
  BOOST_TEST(truth.collisions == collisions);
  const auto trees = someTrees();
  BOOST_REQUIRE_EQUAL(truth.trees.particles.size(), trees.particles.size());
  for (std::size_t index = 0; index < trees.particles.size(); ++index) {
    const auto& read = truth.trees.particles[index];
    const auto& written = trees.particles[index];
    BOOST_TEST(read.id == written.id);
    BOOST_TEST(read.pdg == written.pdg);
    BOOST_TEST(read.process == written.process);
    BOOST_TEST(read.mother == written.mother);
    BOOST_TEST(read.vertex == written.vertex);
    BOOST_TEST(read.momentum == written.momentum);
    BOOST_TEST(read.firstDaughter == written.firstDaughter);
    BOOST_TEST(read.daughterCount == written.daughterCount);
  }
  BOOST_TEST(truth.trees.daughters == trees.daughters);
}

/// Trees whose members are out of order or whose daughters run past the
/// list are refused.
BOOST_AUTO_TEST_CASE(ItRefusesBrokenTrees)
{
  const TemporaryFile file;
  auto unsorted = someTrees();
  std::swap(unsorted.particles[0], unsorted.particles[1]);
  BOOST_CHECK_THROW(writeTrackingTruth(file.path, kClusters, someRows(), someParticles(), someCollisions(), unsorted), std::runtime_error);
  auto overrun = someTrees();
  overrun.particles[0].daughterCount = 3;
  BOOST_CHECK_THROW(writeTrackingTruth(file.path, kClusters, someRows(), someParticles(), someCollisions(), overrun), std::runtime_error);
}

/// A tracking input keeps each layer's readout frames and the boxes its
/// producer made -- widened by the margin it applied -- whatever margin the
/// reader is configured with: the slices' reach reads the boxes against the
/// frames; and the depths its
/// rows were placed at.
BOOST_AUTO_TEST_CASE(TheInputKeepsEachLayersFramesAndItsBoxes)
{
  const TemporaryFile file;
  auto input = inputOf(kClusters);
  const std::vector<FrameTiming> frames{{.lengthBC = 22, .firstStartBC = 0}, {.lengthBC = 22, .firstStartBC = 0}, {.lengthBC = 81, .firstStartBC = 3}};
  const std::array<TimeEstPS, 3> boxes{frameBox(154, 176, 0), frameBox(154, 176, 30), frameBox(165, 246, 0)};
  for (std::size_t row = 0; row < boxes.size(); ++row) {
    input.columns.timePS[row] = boxes[row].start;
    input.columns.widthPS[row] = boxes[row].width;
  }
  const std::vector<std::uint32_t> offsets{0U, 3U};
  const std::vector<double> depths{8.25e-4, -41.25e-4, -40.73e-4};
  writeTrackingInput(file.path, measurementView(input.columns), static_cast<std::uint32_t>(kClusters.size()), offsets, {}, workflow::nominalBeamLine(), frames, depths, {});
  const auto read = readTrackingInput(file.path);
  BOOST_TEST(read.frames == frames);
  BOOST_TEST(read.depths == depths);
  for (std::size_t row = 0; row < boxes.size(); ++row) {
    BOOST_TEST(read.columns.timePS[row] == boxes[row].start);
    BOOST_TEST(read.columns.widthPS[row] == boxes[row].width);
  }
}

/// Frames for another count than the layout's layers are refused.
BOOST_AUTO_TEST_CASE(ItReadsOnlyForItsOwnInput)
{
  const TemporaryFile file;
  writeTrackingTruth(file.path, kClusters, someRows(), someParticles(), someCollisions(), someTrees());
  BOOST_CHECK_THROW((void)readTrackingTruth(file.path, inputOf(std::array<std::uint32_t, 2>{7U, 3U})), std::runtime_error);
  BOOST_CHECK_THROW((void)readTrackingTruth(file.path, inputOf(std::array<std::uint32_t, 3>{7U, 11U, 3U})), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(ItRefusesAShortOrForeignFile)
{
  const TemporaryFile file;
  BOOST_CHECK_THROW(writeTrackingTruth(file.path, std::span{kClusters}.first(2), someRows(), someParticles(), someCollisions(), someTrees()), std::runtime_error);

  writeTrackingTruth(file.path, kClusters, someRows(), someParticles(), someCollisions(), someTrees());
  const auto size = std::filesystem::file_size(file.path);
  std::filesystem::resize_file(file.path, size - 1U);
  BOOST_CHECK_THROW((void)readTrackingTruth(file.path, inputOf(kClusters)), std::runtime_error);

  {
    std::ofstream out{file.path, std::ios::binary | std::ios::trunc};
    out << "GTRKTIN1 not a truth";
  }
  BOOST_CHECK_THROW((void)readTrackingTruth(file.path, inputOf(kClusters)), std::runtime_error);
}

} // namespace o2::gtrk::study
