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

#include "Framework/DataProcessingStats.h"
#include "Framework/RuntimeError.h"
#include "Framework/Logger.h"
#include <uv.h>
#include <atomic>
#include <thread>

namespace o2::framework
{

DataProcessingStats::DataProcessingStats(std::function<void(int64_t& base, int64_t& offset)> getRealtimeBase_,
                                         std::function<int64_t(int64_t base, int64_t offset)> getTimestamp_,
                                         DefaultConfig config_)
  : getTimestamp(getTimestamp_),
    getRealtimeBase(getRealtimeBase_),
    config(config_)
{
  getRealtimeBase(realTimeBase, initialTimeOffset);
}

char const* DataProcessingStats::findMetricNameById(ProcessingStatsId id) const
{
  for (auto& spec : metricSpecs) {
    if (spec.metricId == (int)id) {
      return spec.name.c_str();
    }
  }
  return nullptr;
}

void DataProcessingStats::updateStats(CommandSpec cmd)
{
  if (metricSpecs[cmd.id].name.empty()) {
    throw runtime_error_f("MetricID %d was not registered", (int)cmd.id);
  }
  if (metricSpecs[cmd.id].enabled == false) {
    LOGP(debug, "MetricID {} is disabled", (int)cmd.id);
    return;
  }
  if (cmd.id >= metrics.size()) {
    throw runtime_error_f("MetricID %d is out of range", (int)cmd.id);
  }
  if (cmd.id >= updateInfos.size()) {
    throw runtime_error_f("MetricID %d is out of range", (int)cmd.id);
  }
  pendingCmds++;
  // Add a static mutex to protect the queue
  // Get the next available operation in an atomic way.
  // Sequentially consistent, like the increment of pendingCmds above and, in
  // processCommandQueue, the close of the queue and the read of pendingCmds which
  // follows: either the flush sees this command pending and waits for it, or this
  // thread sees the queue closed. It also acquires the release which reopens the
  // queue, so that a command taken from a fresh queue is counted after
  // insertedCmds was reset.
  auto idx = nextCmd.fetch_add(1);
  while (idx >= cmds.size()) {
    // Full, or being flushed. Flush it, unless whoever was flushing it already
    // has reopened it by the time we get the lock, and go round again. Not
    // pending meanwhile: the flush waits for every pending command.
    pendingCmds--;
    processCommandQueue(true);
    pendingCmds++;
    idx = nextCmd.fetch_add(1);
  }
  // Save the command.
  assert(idx < cmds.size());
  assert(cmd.id < metrics.size());
  cmds[idx] = Command{cmd.id, cmd.value, getTimestamp(realTimeBase, initialTimeOffset), cmd.op};
  insertedCmds++;
  pendingCmds--;
  // Keep track of the number of commands we have received.
  updatedMetricsLapse++;
}

void DataProcessingStats::processCommandQueue(bool onlyIfFull)
{
  // With a thread pool, commands are added while this runs, and more than one
  // thread may want to flush. So one flush at a time, and close the queue first:
  // whoever takes a command from now on finds it full and waits here, while
  // those who took one already finish writing it.
  std::scoped_lock lock(flushMutex);
  if (onlyIfFull && nextCmd.load() < cmds.size()) {
    return;
  }
  nextCmd.exchange(cmds.size());
  while (pendingCmds.load() > 0) {
    std::this_thread::yield();
  }
  // Reopen in this order, so that nothing counted in the new queue is lost, and
  // also if a command throws.
  struct Reopen {
    DataProcessingStats& stats;
    ~Reopen()
    {
      stats.insertedCmds.store(0, std::memory_order_relaxed);
      stats.nextCmd.store(0, std::memory_order_release);
    }
  } reopen{*this};
  std::array<char, MAX_CMDS> order;
  // The range cannot be larger than the number of commands we have.
  auto range = insertedCmds.load(std::memory_order_relaxed);
  if (range == 0) {
    return;
  }

  std::iota(order.begin(), order.begin() + range, 0);
  // Shuffle the order in which we will process the commands based
  // on their timestamp. If two commands are inserted at the same
  // time, we expect to process them in the order they were inserted.
  std::stable_sort(order.begin(), order.begin() + range, [this](char a, char b) {
    return cmds[a].timestamp < cmds[b].timestamp;
  });

  // Process the commands in the order we have just computed.
  for (int i = 0; i < range; ++i) {
    auto& cmd = cmds[order[i]];
    assert(cmd.id < updateInfos.size());
    auto& update = updateInfos[cmd.id];
    switch (cmd.op) {
      case Op::Nop:
        break;
      case Op::Set:
        if (cmd.value != metrics[cmd.id] && cmd.timestamp >= update.timestamp) {
          metrics[cmd.id] = cmd.value;
          updated[cmd.id] = true;
          update.timestamp = cmd.timestamp;
          pushedMetricsLapse++;
        }
        break;
      case Op::Add:
        if (cmd.value) {
          metrics[cmd.id] += cmd.value;
          updated[cmd.id] = true;
          update.timestamp = cmd.timestamp;
          pushedMetricsLapse++;
        }
        break;
      case Op::Sub:
        if (cmd.value) {
          metrics[cmd.id] -= cmd.value;
          updated[cmd.id] = true;
          update.timestamp = cmd.timestamp;
          pushedMetricsLapse++;
        }
        break;
      case Op::Max:
        if (cmd.value > metrics[cmd.id]) {
          metrics[cmd.id] = cmd.value;
          updated[cmd.id] = true;
          update.timestamp = cmd.timestamp;
          pushedMetricsLapse++;
        }
        break;
      case Op::Min:
        if (cmd.value < metrics[cmd.id]) {
          metrics[cmd.id] = cmd.value;
          updated[cmd.id] = true;
          update.timestamp = cmd.timestamp;
          pushedMetricsLapse++;
        }
        break;
      case Op::SetIfPositive:
        if (cmd.value > 0 && cmd.timestamp >= update.timestamp) {
          metrics[cmd.id] = cmd.value;
          updated[cmd.id] = true;
          update.timestamp = cmd.timestamp;
          pushedMetricsLapse++;
        }
        break;
      case Op::InstantaneousRate: {
        if (metricSpecs[cmd.id].kind != Kind::Rate) {
          throw runtime_error_f("MetricID %d is not a rate", (int)cmd.id);
        }
        // We keep setting the value to the time average of the previous
        // update period. so that we can compute the average over time
        // at the moment of publishing.
        metrics[cmd.id] = cmd.value;
        updated[cmd.id] = true;
        if (update.timestamp == 0) {
          update.timestamp = cmd.timestamp;
        }
        pushedMetricsLapse++;
      } break;
      case Op::CumulativeRate: {
        if (metricSpecs[cmd.id].kind != Kind::Rate) {
          throw runtime_error_f("MetricID %d is not a rate", (int)cmd.id);
        }
        // We keep setting the value to the time average of the previous
        // update period. so that we can compute the average over time
        // at the moment of publishing.
        metrics[cmd.id] += cmd.value;
        updated[cmd.id] = true;
        if (update.timestamp == 0) {
          update.timestamp = cmd.timestamp;
        }
        pushedMetricsLapse++;
      } break;
    }
  }
  // No one should have tried to insert more commands while processing.
  assert(range == insertedCmds.load(std::memory_order_relaxed));
}

void DataProcessingStats::flushChangedMetrics(std::function<void(DataProcessingStats::MetricSpec const&, int64_t, int64_t)> const& callback)
{
  // Pool threads flushing the command queue write the same metrics.
  std::scoped_lock lock(flushMutex);
  publishingInvokedTotal++;
  bool publish = false;
  auto currentTimestamp = getTimestamp(realTimeBase, initialTimeOffset);
  for (size_t ami = 0; ami < availableMetrics.size(); ++ami) {
    int mi = availableMetrics[ami];
    auto& update = updateInfos[mi];
    MetricSpec& spec = metricSpecs[mi];
    if (spec.name.empty()) {
      continue;
    }
    if (spec.enabled == false) {
      LOGP(debug, "Metric {} is disabled", spec.name);
      continue;
    }
    if (updated[mi] == false && currentTimestamp - update.timestamp > spec.maxRefreshLatency) {
      updated[mi] = true;
      update.timestamp = currentTimestamp;
    }
    if (updated[mi] == false) {
      continue;
    }
    if (currentTimestamp - update.lastPublished < spec.minPublishInterval) {
      continue;
    }
    publish = true;
    if (spec.kind == Kind::Unknown) {
      LOGP(fatal, "Metric {} has unknown kind", spec.name);
    }
    if (spec.kind == Kind::Rate) {
      if (currentTimestamp - update.timestamp == 0) {
        callback(spec, update.timestamp, 0);
      } else {
        // Timestamp is in milliseconds, we want to convert to seconds.
        callback(spec, update.timestamp, (1000 * (metrics[mi] - lastPublishedMetrics[mi])) / (currentTimestamp - update.timestamp));
      }
      update.timestamp = currentTimestamp; // We reset the timestamp to the current time.
    } else {
      callback(spec, update.timestamp, metrics[mi]);
    }
    lastPublishedMetrics[mi] = metrics[mi];
    publishedMetricsLapse++;
    update.lastPublished = currentTimestamp;
    updated[mi] = false;
  }
  if (publish) {
    publishingDoneTotal++;
  }
  static int64_t startTime = uv_hrtime();
  int64_t now = uv_hrtime();

  auto timeDelta = std::max(int64_t(1), now - startTime); // min 1 unit of time to exclude division by 0
  double averageInvocations = (publishingInvokedTotal * 1000000000) / timeDelta;
  double averagePublishing = (publishedMetricsLapse * 1000000000) / timeDelta;

  LOGP(debug, "Publishing invoked {} times / s, {} metrics published / s", (int)averageInvocations, (int)averagePublishing);
}

void DataProcessingStats::registerMetric(MetricSpec const& spec)
{
  if (spec.name.size() == 0) {
    throw runtime_error("Metric name cannot be empty.");
  }
  if (spec.metricId >= metricSpecs.size()) {
    throw runtime_error_f("Metric id %d is out of range. Max is %d", spec.metricId, metricSpecs.size());
  }
  if (metricSpecs[spec.metricId].name.size() != 0 && spec.name != metricSpecs[spec.metricId].name) {
    auto currentName = metricSpecs[spec.metricId].name;
    throw runtime_error_f("Metric %d already registered with name %s", spec.metricId, currentName.data(), spec.name.data());
  }
  auto currentMetric = std::find_if(metricSpecs.begin(), metricSpecs.end(), [&spec](MetricSpec const& s) { return s.name == spec.name && s.metricId != spec.metricId; });
  if (currentMetric != metricSpecs.end()) {
    throw runtime_error_f("Metric %s already registered with id %d. Cannot reregister with %d.", spec.name.data(), currentMetric->metricId, spec.metricId);
  }
  metricSpecs[spec.metricId] = spec;
  metricsNames[spec.metricId] = spec.name;
  metrics[spec.metricId] = spec.defaultValue;
  if (metricSpecs[spec.metricId].scope == Scope::Online) {
    metricSpecs[spec.metricId].minPublishInterval = std::max(metricSpecs[spec.metricId].minPublishInterval, config.minOnlinePublishInterval);
  }
  int64_t currentTime = getTimestamp(realTimeBase, initialTimeOffset);
  updateInfos[spec.metricId] = UpdateInfo{currentTime, currentTime};
  updated[spec.metricId] = spec.sendInitialValue;
  availableMetrics.push_back(spec.metricId);
}

} // namespace o2::framework
