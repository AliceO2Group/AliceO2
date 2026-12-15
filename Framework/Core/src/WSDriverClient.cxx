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
#include "WSDriverClient.h"
#include "Framework/DeviceState.h"
#include "Framework/DeviceSpec.h"
#include "Framework/Logger.h"
#include "Framework/ServiceRegistry.h"
#include "Framework/DeviceSpec.h"
#include "DriverClientContext.h"
#include "DPLWebSocket.h"
#include "Framework/Signpost.h"
#include <uv.h>
#include <string_view>
#include <charconv>

O2_DECLARE_DYNAMIC_LOG(device);
O2_DECLARE_DYNAMIC_LOG(completion);
O2_DECLARE_DYNAMIC_LOG(monitoring_service);
O2_DECLARE_DYNAMIC_LOG(data_processor_context);
O2_DECLARE_DYNAMIC_LOG(stream_context);
O2_DECLARE_DYNAMIC_LOG(ws_client);

namespace o2::framework
{

struct ClientWebSocketHandler : public WebSocketHandler {
  ClientWebSocketHandler(WSDriverClient& client)
    : mClient{client}
  {
  }

  void headers(std::map<std::string, std::string> const& headers) override
  {
  }
  /// FIXME: not implemented by the backend.
  void beginFragmentation() override {}

  /// Invoked when a frame it's parsed. Notice you do not own the data and you must
  /// not free the memory.
  void frame(char const* frame, size_t s) override
  {
    mClient.dispatch(std::string_view(frame, s));
  }

  void endFragmentation() override {};
  void control(char const* frame, size_t s) override {};

  /// Invoked at the beginning of some incoming data. We simply
  /// reset actions which need to happen on a per chunk basis.
  void beginChunk() override
  {
  }

  /// Invoked after we have processed all the available incoming data.
  /// In this particular case we must handle the metric callbacks, if
  /// needed.
  void endChunk() override
  {
  }

  /// The driver context were we want to accumulate changes
  /// which we got from the websocket.
  WSDriverClient& mClient;
};

struct ConnectionContext {
  WSDriverClient* client;
  ServiceRegistryRef ref;
};

void on_connect(uv_connect_t* connection, int status)
{
  if (status < 0) {
    LOG(error) << "Unable to connect to driver.";
    return;
  }
  auto* context = (ConnectionContext*)connection->data;
  WSDriverClient* client = context->client;
  auto& state = context->ref.get<DeviceState>();
  state.loopReason |= DeviceState::WS_CONNECTED;
  auto onHandshake = [client, ref = context->ref]() {
    client->flushPending(ref);
  };
  std::lock_guard<std::mutex> lock(client->mutex());
  auto handler = std::make_unique<ClientWebSocketHandler>(*client);
  client->observe("/ping", [](std::string_view) {
    LOG(info) << "ping";
  });
  /// FIXME: for now we simply take any offer as 1GB of SHM available
  client->observe("/shm-offer", [ref = context->ref](std::string_view cmd) {
    auto& state = ref.get<DeviceState>();
    static constexpr int prefixSize = std::string_view{"/shm-offer "}.size();
    if (prefixSize > cmd.size()) {
      LOG(error) << "Malformed shared memory offer";
      return;
    }
    cmd.remove_prefix(prefixSize);
    size_t offerSize;
    auto offerSizeError = std::from_chars(cmd.data(), cmd.data() + cmd.size(), offerSize);
    if (offerSizeError.ec != std::errc()) {
      LOG(error) << "Malformed shared memory offer";
      return;
    }
    LOGP(detail, "Received {}MB shared memory offer", offerSize);
    ComputingQuotaOffer offer;
    offer.cpu = 0;
    offer.memory = 0;
    offer.sharedMemory = offerSize * 1000000;
    offer.runtime = 10000;
    offer.user = -1;
    offer.valid = true;

    state.pendingOffers.push_back(offer);
  });
  client->observe("/timeslice-offer", [ref = context->ref](std::string_view cmd) {
    O2_SIGNPOST_ID_GENERATE(wid, ws_client);
    O2_SIGNPOST_START(ws_client, wid, "timeslice-offer", "Received timeslice offer.");
    auto& state = ref.get<DeviceState>();
    static constexpr int prefixSize = std::string_view{"/timeslice-offer "}.size();
    if (prefixSize > cmd.size()) {
      O2_SIGNPOST_END_WITH_ERROR(ws_client, wid, "timeslice-offer", "Malformed timeslice offer");
      return;
    }
    cmd.remove_prefix(prefixSize);
    int64_t offerSize;
    auto offerSizeError = std::from_chars(cmd.data(), cmd.data() + cmd.size(), offerSize);
    if (offerSizeError.ec != std::errc()) {
      O2_SIGNPOST_END_WITH_ERROR(ws_client, wid, "timeslice-offer", "Unexpected timeslice offer size");
      return;
    }
    ComputingQuotaOffer offer{
      .cpu = 0,
      .memory = 0,
      .sharedMemory = 0,
      .timeslices = offerSize,
      .runtime = 10000,
      .user = -1,
      .valid = true};
    state.pendingOffers.push_back(offer);
    O2_SIGNPOST_END(ws_client, wid, "timeslice-offer", "Received %lli timeslices offer. Total pending offers %zu.",
                    offerSize, state.pendingOffers.size());
  });

  client->observe("/quit", [ref = context->ref](std::string_view) {
    auto& state = ref.get<DeviceState>();
    state.quitRequested = true;
  });

  client->observe("/restart", [ref = context->ref](std::string_view) {
    auto& state = ref.get<DeviceState>();
    state.nextFairMQState.emplace_back("RUN");
    state.nextFairMQState.emplace_back("STOP");
  });

  client->observe("/start", [ref = context->ref](std::string_view) {
    auto& state = ref.get<DeviceState>();
    state.nextFairMQState.emplace_back("RUN");
  });

  client->observe("/stop", [ref = context->ref](std::string_view) {
    auto& state = ref.get<DeviceState>();
    state.nextFairMQState.emplace_back("STOP");
  });

  client->observe("/trace", [ref = context->ref](std::string_view cmd) {
    auto& state = ref.get<DeviceState>();
    static constexpr int prefixSize = std::string_view{"/trace "}.size();
    if (prefixSize > cmd.size()) {
      LOG(error) << "Malformed tracing request";
      return;
    }
    cmd.remove_prefix(prefixSize);
    int tracingFlags = 0;
    auto error = std::from_chars(cmd.data(), cmd.data() + cmd.size(), tracingFlags);
    if (error.ec != std::errc()) {
      LOG(error) << "Malformed tracing mask";
      return;
    }
    LOGP(info, "Tracing flags set to {}", tracingFlags);
    state.tracingFlags = tracingFlags;
  });

  client->observe("/signpost:enable", [](std::string_view cmd) {
    static constexpr int prefixSize = std::string_view{"/signpost:enable "}.size();
    if (cmd.size() <= prefixSize) {
      LOG(error) << "Malformed /signpost:enable request";
      return;
    }
    std::string name(cmd.substr(prefixSize));
    o2_walk_logs([](char const* logName, void* l, void* context) -> bool {
      auto* log = static_cast<_o2_log_t*>(l);
      auto* target = static_cast<std::string*>(context);
      if (*target == logName) {
        _o2_log_set_stacktrace(log, log->defaultStacktrace);
        return false;
      }
      return true;
    },
                 &name);
  });

  client->observe("/signpost:disable", [](std::string_view cmd) {
    static constexpr int prefixSize = std::string_view{"/signpost:disable "}.size();
    if (cmd.size() <= prefixSize) {
      LOG(error) << "Malformed /signpost:disable request";
      return;
    }
    std::string name(cmd.substr(prefixSize));
    o2_walk_logs([](char const* logName, void* l, void* context) -> bool {
      auto* log = static_cast<_o2_log_t*>(l);
      auto* target = static_cast<std::string*>(context);
      if (*target == logName) {
        _o2_log_set_stacktrace(log, 0);
        return false;
      }
      return true;
    },
                 &name);
  });

  // Client will be filled in the line after. I can probably have a single
  // client per device.
  auto dplClient = std::make_unique<WSDPLClient>();
  dplClient->connect(context->ref, connection->handle, onHandshake, std::move(handler));
  client->setDPLClient(std::move(dplClient));
  client->sendHandshake();
}

void on_awake_main_thread(uv_async_t* handle)
{
  auto* state = (DeviceState*)handle->data;
  state->loopReason |= DeviceState::ASYNC_NOTIFICATION;
}

WSDriverClient::WSDriverClient(ServiceRegistryRef registry, char const* ip, unsigned short port)
  : mRegistry(registry)
{
  auto& state = registry.get<DeviceState>();

  // Must connect the device to the server and send a websocket request.
  // On successful connection we can then start to send commands to the driver.
  // We keep a backlog to make sure we do not lose messages.
  auto* socket = (uv_tcp_t*)malloc(sizeof(uv_tcp_t));
  uv_tcp_init(state.loop, socket);
  auto* connection = (uv_connect_t*)malloc(sizeof(uv_connect_t));
  auto* context = new ConnectionContext{.client = this, .ref = registry};
  connection->data = context;

  struct sockaddr_in dest;
  uv_ip4_addr(strdup(ip), port, &dest);
  uv_tcp_connect(connection, socket, (const struct sockaddr*)&dest, on_connect);

  this->mAwakeMainThread = (uv_async_t*)malloc(sizeof(uv_async_t));
  this->mAwakeMainThread->data = &state;
  uv_async_init(state.loop, this->mAwakeMainThread, on_awake_main_thread);
}

WSDriverClient::~WSDriverClient()
{
  for (auto& buf : mBacklog) {
    free(buf.base);
  }
  for (auto* chunk : mFreeChunks) {
    free(chunk);
  }
  free(this->mAwakeMainThread);
}

void sendMessageToDriver(std::unique_ptr<o2::framework::WSDPLClient>& client, char const* message, size_t s)
{
}

void WSDriverClient::setDPLClient(std::unique_ptr<WSDPLClient> client)
{
  mClient = std::move(client);
  mConnected = true;
}

void WSDriverClient::sendHandshake()
{
  mClient->sendHandshake();
  /// FIXME: nonce should be random
}

void WSDriverClient::tell(const char* msg, size_t s, bool flush)
{
  // Tell will always accumulate and we signal the main thread we
  // have metrics to push
  std::lock_guard<std::mutex> lock(mClientMutex);
  encode_websocket_frames(mBacklog, msg, s, WebSocketOpCode::Binary, 0);
  if (flush) {
    this->awake();
  }
}

void WSDriverClient::awake()
{
  uv_async_send(mAwakeMainThread);
}

void WSDriverClient::flushPending(ServiceRegistryRef mainThreadRef)
{
  if (mainThreadRef.isGlobalContext() == false) {
    LOG(error) << "flushPending not called from main thread";
  }
  std::lock_guard<std::mutex> lock(mClientMutex);
  static bool printed1 = false;
  static bool printed2 = false;
  if (!mClient) {
    if (mBacklog.size() > 2000) {
      if (!printed1) {
        LOG(warning) << "Unable to communicate with driver because client does not exist. Continuing connection attempts.";
        printed1 = true;
      }
    }
    return;
  }
  if (!(mClient->isHandshaken())) {
    if (mBacklog.size() > 2000) {
      if (!printed2) {
        LOG(warning) << "Unable to communicate with driver because client is not connected. Continuing connection attempts.";
        printed2 = true;
      }
    }
    return;
  }
  if (printed1 || printed2) {
    LOGP(warning, "DriverClient connected successfully. Flushing message backlog of {} messages. All is good.", mBacklog.size());
    printed1 = false;
    printed2 = false;
  }
  // Return any pre-seeded but unused (zero-length) buffers to the free list
  // so we don't send pointless zero-byte writes to the kernel.
  while (!mBacklog.empty() && mBacklog.back().len == 0) {
    mFreeChunks.push_back(mBacklog.back().base);
    mBacklog.pop_back();
  }
  mClient->write(mBacklog, mFreeChunks);
  // Pre-seed mBacklog with one recycled chunk from the previous write's callback
  // so that the next encode_websocket_frames reuses memory instead of malloc-ing.
  // Only one chunk (64 KB) since encode_websocket_frames appends to outputs.back().
  if (!mFreeChunks.empty()) {
    mBacklog.push_back(uv_buf_init(mFreeChunks.back(), 0));
    mFreeChunks.pop_back();
  }
  for (auto* chunk : mFreeChunks) {
    free(chunk);
  }
  mFreeChunks.clear();
}

} // namespace o2::framework
