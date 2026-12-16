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

#ifndef O2_RICH_CONTINUOUS_PULSE_SPOOL_H
#define O2_RICH_CONTINUOUS_PULSE_SPOOL_H
#include "RICHSimulation/Readout.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <type_traits>
#include <unistd.h>

namespace o2::rich
{
// Private, native-format scratch storage, not a persistent data format. Each
// module contributes a contiguous chunk per event. Only one module and one
// event's recorded pulses are needed in memory, not the whole detector stream.
// The unlinked POSIX temporary file is automatically reclaimed on close/exit,
// including exceptions and killed jobs. Use a single descriptor for all events.
class ContinuousPulseSpool
{
 public:
  ContinuousPulseSpool(const std::filesystem::path& directory, size_t events, size_t eventLimit)
    : mChunks(events), mCounts(events, 0), mEventLimit(eventLimit)
  {
    auto pattern = (directory / "rich-continuous-pulses-XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    int fd = ::mkstemp(name.data());
    if (fd < 0) {
      throw std::runtime_error("Cannot create continuous pulse scratch file in " + directory.string() + ": " + std::strerror(errno));
    }
    auto* f = ::fdopen(fd, "w+b");
    if (!f) {
      int error = errno;
      ::close(fd);
      ::unlink(name.data());
      throw std::runtime_error(std::string("Cannot open continuous pulse scratch file: ") + std::strerror(error));
    }
    mFile.reset(f);
    if (::unlink(name.data()) != 0) {
      throw std::runtime_error(std::string("Cannot unlink continuous pulse scratch file: ") + std::strerror(errno));
    }
    // Buffer sequential writes and chunk reads; no per-pulse filesystem open.
    mBuffer.resize(256 * 1024);
    if (std::setvbuf(mFile.get(), mBuffer.data(), _IOFBF, mBuffer.size()) != 0) {
      throw std::runtime_error("Cannot buffer continuous pulse scratch file");
    }
  }
  ContinuousPulseSpool(const ContinuousPulseSpool&) = delete;
  ContinuousPulseSpool& operator=(const ContinuousPulseSpool&) = delete;

  // Input contains only retained pulses, all from one module. Calls must be
  // in the original module order. Stable sorting preserves tie order and the
  // original physical pulse IDs. The electronics are already fully simulated.
  void appendModule(std::vector<Pulse>& pulses, const std::vector<double>& collisions,
                    double centre, double width, double offset, bool overlap,
                    double minGate, double maxGate)
  {
    if (mFinished || collisions.size() != mChunks.size()) {
      throw std::logic_error("Invalid continuous pulse spool append");
    }
    if (pulses.empty()) {
      return;
    }
    std::stable_sort(pulses.begin(), pulses.end(), [](const Pulse& a, const Pulse& b) {
      return a.channel.timeNs < b.channel.timeNs;
    });
    double maxOverlap = 0.;
    if (overlap) {
      for (const auto& q : pulses) {
        maxOverlap = std::max(maxOverlap, q.highUntilNs - q.channel.trueTimeNs);
      }
    }
    mRetained += pulses.size();
    // Same event windows and final acceptance predicate as the original
    // detector-wide sorted stream. A module's maximum overlap suffices for
    // that module. A physical pulse can be copied to multiple overlapping
    // gates; its ID and source-event labels are preserved in each copy.
    for (size_t ev = 0; ev < collisions.size(); ++ev) {
      const double t0 = collisions[ev];
      const double next = ev + 1 < collisions.size() ? collisions[ev + 1] : std::numeric_limits<double>::infinity();
      const double lo = width > 0 ? t0 + minGate - maxOverlap : t0;
      const double hi = width > 0 ? std::max(next, t0 + maxGate) : next;
      auto it = std::lower_bound(pulses.begin(), pulses.end(), lo, [](const Pulse& q, double t) {
        return q.channel.timeNs < t;
      });
      Chunk chunk{};
      for (; it != pulses.end() && it->channel.timeNs < hi; ++it) {
        const auto& q = *it;
        if (width > 0 && !acquired(q.channel.timeNs, t0, centre, width, offset, q.highUntilNs - q.channel.trueTimeNs, overlap)) {
          continue;
        }
        if (mCounts[ev] >= mEventLimit) {
          throw std::runtime_error("Acquired pulse limit exceeded for one continuous output event; increase --max-pulses or narrow acquisition gate");
        }
        if (!chunk.count) {
          chunk.offset = position();
        }
        writePulse(q);
        ++chunk.count;
        ++mCounts[ev];
        ++mCopies;
      }
      if (chunk.count) {
        chunk.bytes = size_t(position() - chunk.offset);
        mChunks[ev].push_back(chunk);
      }
    }
  }

  void finish()
  {
    if (std::fflush(mFile.get()) != 0) {
      ioError("flush");
    }
    mBytes = position();
    mFinished = true;
  }

  std::vector<Pulse> readEvent(size_t ev)
  {
    if (!mFinished) {
      throw std::logic_error("Continuous pulse spool must be finalized before reading");
    }
    std::vector<Pulse> pulses;
    pulses.reserve(mCounts.at(ev));
    for (const auto& chunk : mChunks.at(ev)) {
      // Read exactly this chunk, avoiding large stdio read-ahead on the
      // interleaved module/event layout (especially on shared filesystems).
      mReadBuffer.resize(chunk.bytes);
      size_t done = 0;
      while (done < chunk.bytes) {
        auto n = ::pread(::fileno(mFile.get()), mReadBuffer.data() + done,
                         std::min(chunk.bytes - done, size_t(std::numeric_limits<ssize_t>::max())),
                         chunk.offset + off_t(done));
        if (n < 0 && errno == EINTR) {
          continue;
        }
        if (n < 0) {
          ioError("read");
        }
        if (!n) {
          throw std::runtime_error("Unexpected EOF in continuous pulse scratch file");
        }
        done += size_t(n);
      }
      mReadPosition = 0;
      for (size_t i = 0; i < chunk.count; ++i) {
        pulses.push_back(readPulse());
      }
      if (mReadPosition != chunk.bytes) {
        throw std::runtime_error("Continuous pulse scratch chunk size mismatch");
      }
    }
    // Chunks arrive in module order, with stable time ordering within each
    // module. Stable sort reproduces the original global stream tie ordering.
    std::stable_sort(pulses.begin(), pulses.end(), [](const Pulse& a, const Pulse& b) {
      return a.channel.timeNs < b.channel.timeNs;
    });
    return pulses;
  }

  uint64_t retained() const { return mRetained; }
  uint64_t copies() const { return mCopies; }
  uint64_t bytes() const { return uint64_t(mBytes); }

 private:
  struct Chunk {
    off_t offset = 0;
    size_t count = 0, bytes = 0;
  };
  // Fixed-sized scalar header plus variable-sized truth arrays. No pointers,
  // vector internals or ROOT dictionaries are serialized into scratch storage.
  struct Record {
    uint64_t id;
    double trueTimeNs, timeNs, highUntilNs;
    int module, row, column, event;
    uint32_t charge;
    unsigned dark;
    bool earliestOptical, leadingPrimary;
    uint32_t hits, parents, direct, parentExtra;
  };
  struct CloseFile {
    void operator()(std::FILE* f) const { std::fclose(f); }
  };
  // Buffer must outlive the FILE (members are destroyed in reverse order).
  std::vector<char> mBuffer;
  std::unique_ptr<std::FILE, CloseFile> mFile;
  std::vector<char> mReadBuffer;
  size_t mReadPosition = 0;
  std::vector<std::vector<Chunk>> mChunks;
  std::vector<size_t> mCounts;
  size_t mEventLimit;
  uint64_t mRetained = 0, mCopies = 0;
  off_t mBytes = 0;
  bool mFinished = false;

  [[noreturn]] void ioError(const char* operation) const
  {
    throw std::runtime_error(std::string("Continuous pulse scratch ") + operation + " failed (check free disk space and filesystem): " + (std::feof(mFile.get()) ? "unexpected EOF" : std::strerror(errno)));
  }
  off_t position() const
  {
    auto p = ::ftello(mFile.get());
    if (p < 0) {
      ioError("tell");
    }
    return p;
  }
  template <typename T>
  void write(const T* data, size_t n)
  {
    static_assert(std::is_trivially_copyable_v<T>);
    if (n && std::fwrite(data, sizeof(T), n, mFile.get()) != n) {
      ioError("write");
    }
  }
  template <typename T>
  void read(T* data, size_t n)
  {
    static_assert(std::is_trivially_copyable_v<T>);
    if (n > (mReadBuffer.size() - mReadPosition) / sizeof(T)) {
      throw std::runtime_error("Truncated continuous pulse scratch record");
    }
    if (n) {
      std::memcpy(data, mReadBuffer.data() + mReadPosition, n * sizeof(T));
      mReadPosition += n * sizeof(T);
    }
  }
  static uint32_t length(size_t n)
  {
    if (n > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("Continuous pulse truth list too large");
    }
    return uint32_t(n);
  }
  void writePairs(const std::vector<std::pair<int, int>>& v)
  {
    for (auto [ev, track] : v) {
      int pair[2]{ev, track};
      write(pair, 2);
    }
  }
  void readPairs(std::vector<std::pair<int, int>>& v, uint32_t n)
  {
    v.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
      int pair[2];
      read(pair, 2);
      v.emplace_back(pair[0], pair[1]);
    }
  }
  void writePulse(const Pulse& q)
  {
    const auto& c = q.channel;
    Record r{};
    r.id = q.id;
    r.trueTimeNs = c.trueTimeNs;
    r.timeNs = c.timeNs;
    r.highUntilNs = q.highUntilNs;
    r.module = c.module;
    r.row = c.row;
    r.column = c.column;
    r.event = q.event;
    r.charge = c.charge;
    r.dark = q.dark;
    r.earliestOptical = c.earliestOptical;
    r.leadingPrimary = q.leadingPrimary;
    r.hits = length(c.hitTracks.size());
    r.parents = length(c.parentTracks.size());
    r.direct = length(q.directExtra.size());
    r.parentExtra = length(q.parentExtra.size());
    write(&r, 1);
    write(c.hitTracks.data(), r.hits);
    write(c.parentTracks.data(), r.parents);
    writePairs(q.directExtra);
    writePairs(q.parentExtra);
  }
  Pulse readPulse()
  {
    Record r{};
    read(&r, 1);
    Pulse q;
    auto& c = q.channel;
    q.id = r.id;
    c.trueTimeNs = r.trueTimeNs;
    c.timeNs = r.timeNs;
    q.highUntilNs = r.highUntilNs;
    c.module = r.module;
    c.row = r.row;
    c.column = r.column;
    q.event = r.event;
    c.charge = r.charge;
    q.dark = r.dark;
    c.earliestOptical = r.earliestOptical;
    q.leadingPrimary = r.leadingPrimary;
    c.hitTracks.resize(r.hits);
    c.parentTracks.resize(r.parents);
    read(c.hitTracks.data(), r.hits);
    read(c.parentTracks.data(), r.parents);
    readPairs(q.directExtra, r.direct);
    readPairs(q.parentExtra, r.parentExtra);
    return q;
  }
};
} // namespace o2::rich
#endif
