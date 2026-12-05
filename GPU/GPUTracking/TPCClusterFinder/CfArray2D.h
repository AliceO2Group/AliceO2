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

/// \file PackedCharge.h
/// \author Felix Weiglhofer

#ifndef O2_GPU_ARRAY2D_H
#define O2_GPU_ARRAY2D_H

#include "clusterFinderDefs.h"
#include "CfChargePos.h"
#include "GPUCommonTypeTraits.h"
#ifndef GPUCA_GPUCODE_DEVICE
#include <type_traits>
#endif

namespace o2::gpu
{

template <typename T, typename Layout>
class AbstractCfArray2D
{

 public:
  GPUdi() explicit AbstractCfArray2D(T* d) : data(d) {}

  GPUdi() T& operator[](const CfChargePos& p) { return data[Layout::idx(p)]; }
  GPUdi() const T& operator[](const CfChargePos& p) const { return data[Layout::idx(p)]; }

  GPUdi() void safeWrite(const CfChargePos& p, const T& v)
  {
    if (data != nullptr) {
      (*this)[p] = v;
    }
  }

 private:
  T* data;
};

template <typename Grid>
class TilingLayout
{
 public:
  enum {
    Height = Grid::Height,
    Width = Grid::Width,
    WidthInTiles = (tpccf::TPC_CLUSTERER_STRIDED_PAD_COUNT + Width - 1) / Width,
  };

  GPUdi() static tpccf::SizeT idx(const CfChargePos& p)
  {
    const tpccf::SizeT tilePad = p.gpad / Width;
    const tpccf::SizeT tileTime = p.timePadded / Height;

    const tpccf::SizeT inTilePad = p.gpad % Width;
    const tpccf::SizeT inTileTime = p.timePadded % Height;

    return (tileTime * WidthInTiles + tilePad) * (Width * Height) + inTileTime * Width + inTilePad;
  }

  GPUd() static size_t items(size_t fragmentLen)
  {
    return (tpccf::TPC_CLUSTERER_STRIDED_PAD_COUNT + Width - 1) / Width * Width * (tpccf::TPC_MAX_FRAGMENT_LEN_PADDED(fragmentLen) + Height - 1) / Height * Height;
  }
};

class LinearLayout
{
 public:
  GPUdi() static tpccf::SizeT idx(const CfChargePos& p)
  {
    return tpccf::TPC_CLUSTERER_STRIDED_PAD_COUNT * p.timePadded + p.gpad;
  }

  GPUd() static size_t items(size_t fragmentLen)
  {
    return tpccf::TPC_CLUSTERER_STRIDED_PAD_COUNT * tpccf::TPC_MAX_FRAGMENT_LEN_PADDED(fragmentLen);
  }
};

template <tpccf::SizeT S>
struct GridSize {
  static_assert(S == 1 || S == 2 || S == 4, "Invalid element size for tiling layout");
  enum {
    Width = S == 4 ? 4 : 8,
    Height = S == 1 ? 8 : 4,
  };
};

template <typename T>
using TPCMapMemoryLayout = std::conditional_t<tpccf::CHARGEMAP_TILING_LAYOUT != 0, TilingLayout<GridSize<sizeof(T)>>, LinearLayout>;

template <typename T>
using CfArray2D = AbstractCfArray2D<T, TPCMapMemoryLayout<T>>;

} // namespace o2::gpu

#endif
