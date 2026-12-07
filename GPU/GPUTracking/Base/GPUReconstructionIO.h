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

/// \file GPUReconstructionIO.h
/// \author David Rohr

#if !defined(GPURECONSTRUCTIONIO_H)
#define GPURECONSTRUCTIONIO_H

#include "GPUReconstruction.h"
#include "GPUSettings.h"
#include "utils/unique_file.h"
#include <type_traits>
#include <memory>
#include <new>
#include <stdexcept>

namespace o2::gpu
{

template <class T, class D>
inline T* GPUReconstruction::AllocateIOMemoryHelper(size_t n, const T*& ptr, std::unique_ptr<T[], D>& u)
{
  if (n == 0) {
    u.reset(nullptr);
    return nullptr;
  }
  T* retVal;
  if (mInputControl.useExternal()) {
    u.reset(nullptr);
    mInputControl.checkCurrent();
    GPUProcessor::computePointerWithAlignment(mInputControl.ptrCurrent, retVal, n);
    if ((size_t)((char*)mInputControl.ptrCurrent - (char*)mInputControl.ptrBase) > mInputControl.size) {
      throw std::bad_alloc();
    }
  } else {
    if constexpr (std::is_same_v<D, std::default_delete<T[]>>) {
      u = std::make_unique_for_overwrite<T[]>(n);
    } else {
      u.reset(alignedAllocator<T, D::alignment>::allocate(n * sizeof(T)));
    }
    retVal = u.get();
    if (GetProcessingSettings().registerStandaloneInputMemory) {
      if (registerMemoryForGPU(u.get(), n * sizeof(T))) {
        GPUError("Error registering memory for GPU: %p - %zu bytes\n", (void*)u.get(), n * sizeof(T));
        throw std::bad_alloc();
      }
    }
  }
  ptr = retVal;
  return retVal;
}

template <class T, class S>
inline uint32_t GPUReconstruction::DumpData(FILE* fp, const T* const* entries, const S* num, InOutPointerType type)
{
  int32_t count = getNIOTypeMultiplicity(type);
  uint32_t numTotal = 0;
  for (int32_t i = 0; i < count; i++) {
    numTotal += num[i];
  }
  if (numTotal == 0) {
    return 0;
  }
  fwrite(&type, sizeof(type), 1, fp);
  for (int32_t i = 0; i < count; i++) {
    fwrite(&num[i], sizeof(num[i]), 1, fp);
    if (num[i]) {
      fwrite(entries[i], sizeof(*entries[i]), num[i], fp);
    }
  }
  if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
    GPUInfo("Dumped %u %s", numTotal, IOTYPENAMES[type]);
  }
  return numTotal;
}

template <class T, class S, class D>
inline size_t GPUReconstruction::ReadData(FILE* fp, const T** entries, S* num, std::unique_ptr<T[], D>* mem, InOutPointerType type, T** nonConstPtrs)
{
  if (feof(fp)) {
    return 0;
  }
  InOutPointerType inType;
  size_t pos = ftell(fp);
  if (fread(&inType, sizeof(inType), 1, fp) != 1 || inType != type) {
    fseek(fp, pos, SEEK_SET);
    return 0;
  }

  int32_t count = getNIOTypeMultiplicity(type);
  size_t numTotal = 0;
  for (int32_t i = 0; i < count; i++) {
    if (fread(&num[i], sizeof(num[i]), 1, fp) != 1) {
      num[i] = 0;
      GPUError("Error reading %s, file truncated", IOTYPENAMES[type]);
      throw std::runtime_error("invalid file");
    }
    T* m = AllocateIOMemoryHelper(num[i], entries[i], mem[i]);
    if (nonConstPtrs) {
      nonConstPtrs[i] = m;
    }
    if (num[i] && fread(m, sizeof(*entries[i]), num[i], fp) != (size_t)num[i]) {
      GPUError("Error reading %s, file truncated", IOTYPENAMES[type]);
      throw std::runtime_error("invalid file");
    }
    numTotal += num[i];
  }
  if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
    GPUInfo("Read %zu %s", numTotal, IOTYPENAMES[type]);
  }
  return numTotal;
}

template <class T>
inline void GPUReconstruction::DumpFlatObjectToFile(const T* obj, const char* file)
{
  unique_file fp(fopen(file, "w+b"));
  if (!fp) {
    return;
  }
  size_t size[2] = {sizeof(*obj), obj->getFlatBufferSize()};
  fwrite(size, sizeof(size[0]), 2, fp.get());
  fwrite(obj, 1, size[0], fp.get());
  fwrite(obj->getFlatBufferPtr(), 1, size[1], fp.get());
}

template <class T>
inline std::unique_ptr<T> GPUReconstruction::ReadFlatObjectFromFile(const char* file)
{
  unique_file fp(fopen(file, "rb"));
  if (!fp) {
    return nullptr;
  }
  size_t size[2] = {0}, r;
  r = fread(size, sizeof(size[0]), 2, fp.get());
  if (r == 0 || size[0] != sizeof(T)) {
    GPUError("ERROR reading %s, invalid size: %zu (%zu expected)", file, size[0], sizeof(T));
    throw std::runtime_error("invalid size");
  }
  std::unique_ptr<T> retVal = std::make_unique_for_overwrite<T>();
  retVal->destroy();
  char* buf = new char[size[1]]; // Not deleted as ownership is transferred to FlatObject
  r = fread((void*)retVal.get(), 1, size[0], fp.get());
  r = fread(buf, 1, size[1], fp.get());
  if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
    GPUInfo("Read %zu bytes from %s", r, file);
  }
  retVal->clearInternalBufferPtr();
  retVal->setActualBufferAddress(buf);
  retVal->adoptInternalBuffer(buf);
  return retVal;
}

template <class T>
inline void GPUReconstruction::DumpStructToFile(const T* obj, const char* file)
{
  unique_file fp(fopen(file, "w+b"));
  if (!fp) {
    return;
  }
  size_t size = sizeof(*obj);
  fwrite(&size, sizeof(size), 1, fp.get());
  fwrite(obj, 1, size, fp.get());
}

template <class T>
inline std::unique_ptr<T> GPUReconstruction::ReadStructFromFile(const char* file, T* obj, bool* errorOnMissing, bool allowSmaller)
{
  unique_file fp(fopen(file, "rb"));
  if (!fp) {
    if (errorOnMissing) {
      *errorOnMissing = true;
    }
    return nullptr;
  }
  size_t size, r;
  r = fread(&size, sizeof(size), 1, fp.get());
  if (r == 0 || (!allowSmaller && size != sizeof(T))) {
    GPUError("ERROR reading %s, invalid size: %zu (%zu expected)", file, size, sizeof(T));
    throw std::runtime_error("invalid size");
  }
  std::unique_ptr<T> retVal(nullptr);
  if (obj == nullptr) {
    retVal = std::make_unique<T>();
    obj = retVal.get();
  }
  r = fread(obj, 1, size, fp.get());
  if (r != size) {
    GPUError("ERROR reading %s, read %zu (%zu expected)", file, r, size);
    throw std::runtime_error("invalid size");
  }
  if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
    GPUInfo("Read %zu bytes from %s", r, file);
  }
  if (errorOnMissing) {
    *errorOnMissing = false;
  }
  return retVal;
}

template <class T>
inline void GPUReconstruction::DumpDynamicStructToFile(const T* obj, size_t dynamicSize, const char* file)
{
  unique_file fp(fopen(file, "w+b"));
  if (!fp) {
    return;
  }
  size_t size = sizeof(*obj);
  fwrite(&size, sizeof(size), 1, fp.get());
  fwrite(&dynamicSize, sizeof(dynamicSize), 1, fp.get());
  fwrite(obj, 1, dynamicSize, fp.get());
}

template <class T, auto F>
inline aligned_unique_buffer_ptr<T> GPUReconstruction::ReadDynamicStructFromFile(const char* file)
{
  unique_file fp(fopen(file, "rb"));
  if (!fp) {
    return nullptr;
  }
  size_t size, dynsize, r, r2;
  r = fread(&size, sizeof(size), 1, fp.get());
  r2 = fread(&dynsize, sizeof(dynsize), 1, fp.get());
  if (r == 0 || r2 == 0 || size != sizeof(T) || dynsize < size) {
    GPUError("ERROR reading %s, invalid size: %zu (%zu buffer size, %zu object size expected)", file, size, dynsize, sizeof(T));
    throw std::runtime_error("invalid size");
  }
  std::unique_ptr<T> tmp = std::make_unique<T>();
  r = fread(tmp.get(), sizeof(T), 1, fp.get());
  if (r == 0) {
    GPUError("ERROR reading %s %zu (%zu expected)", file, size, sizeof(T));
    throw std::runtime_error("read error");
  }
  if ((tmp.get()->*F)() != dynsize) {
    GPUError("ERROR in %s: invalid size: %zu (%zu expected)", file, dynsize, (tmp.get()->*F)());
    throw std::runtime_error("invalid size");
  }
  aligned_unique_buffer_ptr<T> newObj(dynsize);
  memcpy(newObj.get(), tmp.get(), sizeof(T));
  r = fread(newObj.getraw() + sizeof(T), 1, dynsize - sizeof(T), fp.get());
  if (r != dynsize - sizeof(T)) {
    GPUError("ERROR in %s: File Read error: %zu (%zu expected)", file, r, dynsize - sizeof(T));
    throw std::runtime_error("invalid size");
  }
  if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
    GPUInfo("Read %zu bytes from %s", r + dynsize, file);
  }
  return newObj;
}

} // namespace o2::gpu

#endif
