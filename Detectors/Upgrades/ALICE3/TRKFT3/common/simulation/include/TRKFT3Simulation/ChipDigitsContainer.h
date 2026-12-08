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

#ifndef ALICEO2_TRK_CHIPDIGITSCONTAINER_
#define ALICEO2_TRK_CHIPDIGITSCONTAINER_

#include "TRKFT3Simulation/PreDigit.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "DataFormatsITSMFT/NoiseMap.h"
#include "TRKBase/SegmentationChip.h"
#include "TRKBase/Specs.h"
#include "TRKFT3Simulation/DigiParams.h"
#include <fairlogger/Logger.h>
#include <TRandom.h>
#include <unordered_map>
#include <vector>

namespace o2::trkft3
{

/// State of the analog signal of a pixel, surviving the flush of the ROFs (edge detection)
struct PixelState {
  double tStart = 0.;                  ///< signal start (first contribution), absolute time in ns
  double tEnd = 0.;                    ///< tStart + ToT(charge), absolute time in ns
  int charge = 0;                      ///< total charge of the signal (N electrons)
  std::vector<o2::MCCompLabel> labels; ///< labels of the contributions up to the threshold crossing
  uint32_t lastDigitROF = ~0u;         ///< ROF of the last digit written (one digit per pixel per ROF)
  bool pending = false;                ///< a digit is waiting to be written in a later ROF
  uint32_t pendingROF = 0;             ///< ROF of the pending digit (ROF of its leading edge)
  float pendingToA = 0.f;              ///< leading edge of the pending digit w.r.t. pendingROF start (ns)
  int pendingCharge = 0;               ///< charge of the pending digit
};

/// @class ChipDigitsContainer
/// @brief Container for simulated points connected to a given chip

class ChipDigitsContainer
{
 public:
  /// Default constructor
  explicit ChipDigitsContainer(UShort_t idx = 0);

  /// Destructor
  ~ChipDigitsContainer() = default;

  std::map<ULong64_t, o2::trkft3::PreDigit>& getPreDigits() { return mDigits; }
  bool isEmpty() const { return mDigits.empty(); }
  void setNoiseMap(const o2::itsmft::NoiseMap* mp) { mNoiseMap = mp; }
  void setDeadChanMap(const o2::itsmft::NoiseMap* mp) { mDeadChanMap = mp; }
  void setChipIndex(UShort_t ind) { mChipIndex = ind; }
  UShort_t getChipIndex() const { return mChipIndex; }

  o2::trkft3::PreDigit* findDigit(ULong64_t key);
  void addDigit(ULong64_t key, UInt_t roframe, UShort_t row, UShort_t col, int charge, o2::MCCompLabel lbl, float toa = 0.f);
  void addContribution(ULong64_t key, UInt_t roframe, UShort_t row, UShort_t col, int charge, o2::MCCompLabel lbl, float toa, std::vector<o2::trkft3::PreDigitContribution>& extra);
  template <int DetID>
  void addNoise(UInt_t rof, const o2::trkft3::DigiParams<DetID>* params, int subDetID, int layer, float rofLengthNS, std::vector<o2::trkft3::PreDigitContribution>& extra);

  /// Get global ordering key made of readout frame, column and row
  static ULong64_t getOrderingKey(UInt_t roframe, UShort_t row, UShort_t col)
  {
    return (static_cast<ULong64_t>(roframe) << (8 * sizeof(UInt_t))) + (static_cast<ULong64_t>(col) << (8 * sizeof(Short_t))) + row;
  }

  bool isDisabled() const { return mDisabled; }
  void disable(bool v) { mDisabled = v; }

  std::unordered_map<uint32_t, PixelState>& getPixelStates() { return mPixelStates; }
  /// Key of the pixel in the pixel state map
  static uint32_t getPixelKey(UShort_t row, UShort_t col) { return (static_cast<uint32_t>(col) << 16) | row; }

 protected:
  UShort_t mChipIndex = 0; ///< chip index
  bool mDisabled = false;
  const o2::itsmft::NoiseMap* mNoiseMap = nullptr;
  const o2::itsmft::NoiseMap* mDeadChanMap = nullptr;
  std::map<ULong64_t, o2::trkft3::PreDigit> mDigits;     ///< Map of fired pixels, possibly in multiple frames
  std::unordered_map<uint32_t, PixelState> mPixelStates; //! pixel signal states, surviving the flush

  ClassDefNV(ChipDigitsContainer, 2);
};

//_______________________________________________________________________
inline o2::trkft3::PreDigit* ChipDigitsContainer::findDigit(ULong64_t key)
{
  // finds the digit corresponding to global key
  auto digitentry = mDigits.find(key);
  return digitentry != mDigits.end() ? &(digitentry->second) : nullptr;
}

//_______________________________________________________________________
inline void ChipDigitsContainer::addDigit(ULong64_t key, UInt_t roframe, UShort_t row, UShort_t col,
                                          int charge, o2::MCCompLabel lbl, float toa)
{
  mDigits.emplace(key, o2::trkft3::PreDigit(roframe, row, col, charge, lbl, toa));
}

//_______________________________________________________________________
inline void ChipDigitsContainer::addContribution(ULong64_t key, UInt_t roframe, UShort_t row, UShort_t col, int charge, o2::MCCompLabel lbl, float toa, std::vector<o2::trkft3::PreDigitContribution>& extra)
{
  // add a contribution to the pixel in the given ROF: the first one is stored in the PreDigit,
  // the following ones at the end of its chain in the extra buffer of that ROF
  auto* pd = findDigit(key);
  if (!pd) {
    addDigit(key, roframe, row, col, charge, lbl, toa);
    return;
  }
  int* nxt = &pd->contrib.next; // "next" index of the last element of the chain
  while (*nxt >= 0) {
    nxt = &extra[*nxt].next;
  }
  *nxt = extra.size(); // index set before emplace_back, which may reallocate the vector
  extra.emplace_back(lbl, toa, charge);
}

} // namespace o2::trkft3

template <int DetID>
void o2::trkft3::ChipDigitsContainer::addNoise(UInt_t rof, const o2::trkft3::DigiParams<DetID>* params, int subDetID, int layer, float rofLengthNS, std::vector<o2::trkft3::PreDigitContribution>& extra)
{
  UInt_t row = 0;
  UInt_t col = 0;
  Int_t nhits = 0;
  float mean = 0.f;
  int nel = 0;
  int maxRows = 0;
  int maxCols = 0;

  if (subDetID == 0) {
    maxRows = o2::trk::SegmentationChip::getNRowsVD(layer);
    maxCols = o2::trk::constants::VD::petal::layer::nCols;
  } else {
    maxRows = o2::trk::constants::moduleMLOT::chip::nRows;
    maxCols = o2::trk::constants::moduleMLOT::chip::nCols;
  }
  mean = params->getNoisePerPixel() * rofLengthNS * 1e-9 * maxRows * maxCols; // hits per ROF in the chip, calculated from the noise rate in hits/s
  nel = static_cast<int>(params->getChargeThreshold() * 1.1);

  LOG(debug) << "Adding noise for chip " << mChipIndex << " with mean " << mean << " and charge " << nel;

  nhits = gRandom->Poisson(mean);
  for (Int_t i = 0; i < nhits; ++i) {
    row = gRandom->Integer(maxRows);
    col = gRandom->Integer(maxCols);
    LOG(debug) << "Generated noise hit at ROF " << rof << ", row " << row << ", col " << col;
    if (mNoiseMap && mNoiseMap->isNoisy(mChipIndex, row, col)) {
      continue;
    }
    if (mDeadChanMap && mDeadChanMap->isNoisy(mChipIndex, row, col)) {
      continue;
    }
    if (!o2::trk::SegmentationChip::isInPixelMacro(row, col, subDetID, layer)) {
      continue; // TEMPORARY dead zone outside the Pixel Macros (see SegmentationChip::isInPixelMacro)
    }
    auto key = getOrderingKey(rof, row, col);
    // provisional noise model (to be revised with the ALMIRA noise model): noise hits are ordinary
    // contributions with charge 1.1 x threshold, going through the same TW/ToT/pixel-state logic as particles
    float toa = gRandom->Uniform(0.f, rofLengthNS); // noise arrives uniformly in the ROF
    addContribution(key, rof, row, col, nel, o2::MCCompLabel(true), toa, extra);
  }
}

#endif /* defined(ALICEO2_TRK_CHIPDIGITSCONTAINER_) */
