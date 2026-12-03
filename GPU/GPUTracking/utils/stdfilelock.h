// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file stdfilelock.h
/// \author David Rohr

#ifndef Q_STDFILELOCK_H
#define Q_STDFILELOCK_H

#include <filesystem>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

// Lock between processes (and threads) via an exclusive lock on a file, which is created if needed. Blocks until the lock is available, throws std::runtime_error on failure.
// The kernel releases the lock when the process ends, also if it crashes.
class stdfilelock
{
 public:
  stdfilelock(const char* file)
  {
    const mode_t mask = S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH;
    mFd = open(file, (std::filesystem::exists(file) ? 0 : O_CREAT) | O_RDWR | O_CLOEXEC | O_NOFOLLOW, mask);
    if (mFd == -1) {
      throw std::runtime_error(std::string("Error opening lock file ") + file);
    }
    fchmod(mFd, mask); // The umask might have removed permissions, other users must be able to lock the file as well
    if (flock(mFd, LOCK_EX)) {
      close(mFd);
      mFd = -1;
      throw std::runtime_error(std::string("Error locking lock file ") + file);
    }
  }
  stdfilelock(const stdfilelock&) = delete;
  stdfilelock& operator=(const stdfilelock&) = delete;
  void release()
  {
    if (mFd != -1) {
      close(mFd); // Releases the lock
      mFd = -1;
    }
  }
  ~stdfilelock()
  {
    release();
  }

 private:
  int mFd = -1;
};

#endif // Q_STDFILELOCK_H
