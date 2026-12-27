// [OLLAMA LOCAL PATCH] Winsock2 bootstrap for the Windows NCCL port.
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <cuda_runtime.h>
#include <nccl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#include "mlx/backend/cuda/device.h"
#include "mlx/distributed/distributed.h"
#include "mlx/distributed/distributed_impl.h"
#include "mlx/dtype_utils.h"
#include "mlx/utils.h"

namespace mlx::core::distributed::nccl {

#ifdef _WIN32
struct WinSockLifetime {
  WinSockLifetime() {
    WSADATA data;
    WSAStartup(MAKEWORD(2, 2), &data);
  }
  ~WinSockLifetime() {
    WSACleanup();
  }
};
static WinSockLifetime g_winsock_lifetime;

using socket_t = SOCKET;
constexpr socket_t kInvalidSocket = INVALID_SOCKET;
inline int socketError() {
  return WSAGetLastError();
}
inline int connectionRefused() {
  return socketError() == WSAECONNREFUSED;
}
inline void closeSocket(socket_t sock) {
  closesocket(sock);
}
inline std::string socketErrorString(int error) {
  char* buffer = nullptr;
  FormatMessageA(
      FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
          FORMAT_MESSAGE_IGNORE_INSERTS,
      nullptr,
      error,
      0,
      reinterpret_cast<char*>(&buffer),
      0,
      nullptr);
  std::string message = buffer ? buffer : "unknown socket error";
  if (buffer) {
    LocalFree(buffer);
  }
  return message;
}
#else
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;
inline int socketError() {
  return errno;
}
inline int connectionRefused() {
  return socketError() == ECONNREFUSED;
}
inline void closeSocket(socket_t sock) {
  close(sock);
}
inline std::string socketErrorString(int error) {
  return strerror(error);
}
#endif

// Can be tuned with MLX_NCCL_TIMEOUT
constexpr int nccl_timeout = 300000; // miliseconds

#define CHECK_CUDA(cmd)              \
  do {                               \
    cudaError_t e = cmd;             \
    if (e != cudaSuccess) {          \
      fprintf(                       \
          stderr,                    \
          "CUDA error %s:%d '%s'\n", \
          __FILE__,                  \
          __LINE__,                  \
          cudaGetErrorString(e));    \
      exit(1);                       \
    }                                \
  } while (0)

#define CHECK_NCCL(cmd)              \
  do {                               \
    ncclResult_t r = cmd;            \
    if (r != ncclSuccess) {          \
      fprintf(                       \
          stderr,                    \
          "NCCL error %s:%d '%s'\n", \
          __FILE__,                  \
          __LINE__,                  \
          ncclGetErrorString(r));    \
      exit(1);                       \
    }                                \
  } while (0)

#define MLX_NCCL_TYPE_LIST(X) \
  X(int8_t, ncclChar)         \
  X(uint8_t, ncclUint8)       \
  X(int32_t, ncclInt)         \
  X(uint32_t, ncclUint32)     \
  X(int64_t, ncclInt64)       \
  X(uint64_t, ncclUint64)     \
  X(float16_t, ncclHalf)      \
  X(bfloat16_t, ncclBfloat16) \
  X(float, ncclFloat)         \
  X(double, ncclDouble)

template <class>
struct nccl_map {
  static constexpr bool ok = false; // default: unsupported
};

#define MLX_DEF_NCCL_MAP(T, E)                 \
  template <>                                  \
  struct nccl_map<T> {                         \
    static constexpr bool ok = true;           \
    static constexpr ncclDataType_t value = E; \
  };

MLX_NCCL_TYPE_LIST(MLX_DEF_NCCL_MAP)
#undef MLX_DEF_NCCL_MAP

namespace detail {

template <typename F>
void dispatch_dtype(const array& arr, F&& f) {
  dispatch_all_types(arr.dtype(), [&](auto type_tag) {
    using T = MLX_GET_TYPE(type_tag);
    if constexpr (nccl_map<T>::ok) {
      f(type_tag, nccl_map<T>::value);
    } else {
      throw std::invalid_argument("[nccl] Unknown or unsupported dtype");
    }
  });
}

inline void sendAll(socket_t sock, const void* buf, size_t len) {
  const char* ptr = reinterpret_cast<const char*>(buf);
  while (len > 0) {
    auto sent = send(sock, ptr, static_cast<int>(len), 0);
    if (sent <= 0) {
      perror("send");
      exit(1);
    }
    ptr += sent;
    len -= sent;
  }
}

inline void recvAll(socket_t sock, void* buf, size_t len) {
  char* ptr = reinterpret_cast<char*>(buf);
  while (len > 0) {
    auto rec = recv(sock, ptr, static_cast<int>(len), 0);
    if (rec <= 0) {
      perror("recv");
      exit(1);
    }
    ptr += rec;
    len -= rec;
  }
}

inline void bootstrap_unique_id(
    ncclUniqueId& id,
    int rank,
    int size,
    const std::string& initMethod) {
  // Parse the init method to extract the host and port
  if (initMethod.rfind("tcp://", 0) != 0)
    throw;
  auto hostport = initMethod.substr(6);
  auto colon = hostport.find(':');
  std::string host = hostport.substr(0, colon);
  int port = std::stoi(hostport.substr(colon + 1));

  if (rank == 0) {
    // create a unique id on the rank 0
    CHECK_NCCL(ncclGetUniqueId(&id));

    // create a socket to send the unique id to all other ranks
    socket_t sock = socket(AF_INET, SOCK_STREAM, 0);

    if (sock == kInvalidSocket) {
      std::ostringstream msg;
      msg << "[nccl] Couldn't create socket (error: " << socketError() << ")";
      throw std::runtime_error(msg.str());
    }

    sockaddr_in serv = {};
    serv.sin_family = AF_INET;
    // [OLLAMA LOCAL PATCH] Bind the rank-0 bootstrap listener to the
    // bootstrap host address (127.0.0.1 for same-host tensor parallel)
    // instead of INADDR_ANY. An ANY-bound listener opens the port on every
    // adapter, which triggers Windows Firewall approval prompts on the
    // Public-profile virtual adapters and is never needed for local SPMD.
    // Non-literal hostnames (multi-node setups) keep the old ANY behavior.
    if (inet_pton(AF_INET, host.c_str(), &serv.sin_addr) != 1) {
      serv.sin_addr.s_addr = htonl(INADDR_ANY);
    }
    serv.sin_port = htons(port);

    int reuse = 1;
    // Without this, if rank-0 crashes or restarts process quickly,
    // the OS might refuse to let binding to the same port, so reuse

    if (setsockopt(
            sock,
            SOL_SOCKET,
            SO_REUSEADDR,
            reinterpret_cast<const char*>(&reuse),
            static_cast<int>(sizeof(reuse))) < 0) {
      std::ostringstream msg;
      msg << "[nccl] setsockopt() failed: "
          << socketErrorString(socketError());
      throw std::runtime_error(msg.str());
    }

    if (bind(sock, reinterpret_cast<sockaddr*>(&serv), sizeof(serv)) < 0) {
      std::ostringstream msg;
      msg << "[nccl] bind() failed: " << socketErrorString(socketError());
      throw std::runtime_error(msg.str());
    }
    if (listen(sock, size - 1) < 0) {
      std::ostringstream msg;
      msg << "[nccl] listen() failed: " << socketErrorString(socketError());
      throw std::runtime_error(msg.str());
    }

    for (int peer = 1; peer < size; ++peer) {
      socket_t conn = accept(sock, nullptr, nullptr);
      if (conn == kInvalidSocket) {
        std::ostringstream msg;
        msg << "[nccl] accept() failed: " << socketErrorString(socketError());
        throw std::runtime_error(msg.str());
      }
      sendAll(conn, &id, sizeof(id));
      closeSocket(conn);
    }
    closeSocket(sock);

  } else {
    // Here we want to make sure that rank 0 has enough time to bind
    // so we will retry to connect until elapsed time exceeds nccl_timeout
    // this is particularity important for multinode setup

    socket_t sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock == kInvalidSocket) {
      std::ostringstream msg;
      msg << "[nccl] socket() failed: " << socketErrorString(socketError());
      throw std::runtime_error(msg.str());
    }

    hostent* he = gethostbyname(host.c_str());
    if (!he) {
      throw std::runtime_error("[nccl] lookup failed for host: " + host);
    }
    sockaddr_in serv = {};
    serv.sin_family = AF_INET;
    memcpy(&serv.sin_addr, he->h_addr_list[0], he->h_length);
    serv.sin_port = htons(port);

    const int timeout_ms = config::get("MLX_NCCL_TIMEOUT", nccl_timeout);
    bool connected = false;

    const char* dbg = std::getenv("NCCL_DEBUG");
    bool do_log = (dbg && std::string(dbg) == "INFO");

    auto start = std::chrono::steady_clock::now();
    int attempt = 0;

    while (true) {
      auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count();
      if (elapsed_ms > timeout_ms)
        break;
      if (connect(sock, reinterpret_cast<sockaddr*>(&serv), sizeof(serv)) ==
          0) {
        connected = true;
        if (do_log) {
          std::cout << "[Rank " << rank << "] Connected successfully after "
                    << elapsed_ms << " miliseconds" << std::endl;
          break;
        }
      }
      if (!connectionRefused()) {
        break;
      }
      ++attempt;
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    if (!connected) {
      std::ostringstream msg;
      msg << "[Rank " << rank << "] connect() failed after " << timeout_ms
          << " milliseconds and " << attempt << " retries: "
          << socketErrorString(socketError());
      closeSocket(sock);
      throw std::runtime_error(msg.str());
    }
    recvAll(sock, &id, sizeof(id));
    closeSocket(sock);
  }
}

} // namespace detail

// helper struct to manage communicator
struct NCCLComm {
  ncclComm_t comm;
  int rank_;
  int size_;
  int device_;

  NCCLComm(ncclComm_t c, int rank, int size, int device)
      : comm(c), rank_(rank), size_(size), device_(device) {}

  static std::shared_ptr<NCCLComm>
  create(int numRanks, int rank, ncclUniqueId commId, int device) {
    ncclComm_t raw;
    CHECK_NCCL(ncclCommInitRank(&raw, numRanks, commId, rank));
    return std::make_shared<NCCLComm>(raw, rank, numRanks, device);
  }

  static std::shared_ptr<NCCLComm> split(NCCLComm* source, int color, int key) {
    ncclComm_t raw;
    // default config, blocking comm creation
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    CHECK_NCCL(ncclCommSplit(source->comm, color, key, &raw, &config));
    int new_rank, new_size;
    CHECK_NCCL(ncclCommUserRank(raw, &new_rank));
    CHECK_NCCL(ncclCommCount(raw, &new_size));
    return std::make_shared<NCCLComm>(raw, new_rank, new_size, source->device_);
  }

  ~NCCLComm() {
    if (comm != nullptr) {
      ncclCommDestroy(comm);
    }
  }

  NCCLComm(const NCCLComm&) = delete;
  NCCLComm& operator=(const NCCLComm&) = delete;
};

using GroupImpl = mlx::core::distributed::detail::GroupImpl;
class NCCLGroup : public GroupImpl {
 public:
  NCCLGroup(int worldRank, int worldSize, const std::string initMethod)
      : rank_(worldRank), size_(worldSize), initMethod_(initMethod) {
    if (initialized_)
      return;
    int ndev;
    CHECK_CUDA(cudaGetDeviceCount(&ndev));
    device_ = rank_ % ndev;
    CHECK_CUDA(cudaSetDevice(device_));
    detail::bootstrap_unique_id(uniqueId_, rank_, size_, initMethod_);
    comm_ = NCCLComm::create(size_, rank_, uniqueId_, device_);
    initialized_ = true;
  }
  // Used by split() to wrap an already-created communicator
  NCCLGroup(std::shared_ptr<NCCLComm> comm, int rank, int size)
      : rank_(rank), size_(size), comm_(std::move(comm)), device_(comm_->device_) {}

  Stream communication_stream(StreamOrDevice s) override {
    // [OLLAMA LOCAL PATCH] Keep collectives on this rank's GPU. Device::gpu
    // without an index always selects GPU 0, leaving rank 1 without a matching
    // stream in multi-GPU jobs.
    return to_stream(s, Device(Device::gpu, device_));
  }

  int rank() override {
    return rank_;
  }

  int size() override {
    return size_;
  }

  void all_sum(const array& input, array& output, Stream stream) override {
    static const bool debug = []() {
      const char* value = std::getenv("OLLAMA_MLX_TP_DEBUG");
      return value && std::strcmp(value, "1") == 0;
    }();
    static std::atomic<uint64_t> sequence{0};
    if (debug) {
      fprintf(stderr,
              "[mlx-nccl] rank=%d seq=%llu op=all_sum count=%zu\\n",
              rank_,
              static_cast<unsigned long long>(sequence.fetch_add(1)),
              input.size());
    }
    detail::dispatch_dtype(input, [&](auto type_tag, ncclDataType_t dt) {
      using T = typename decltype(type_tag)::type;
      all_reduce_impl<T>(input, output, stream, dt, ncclSum);
    });
  }

  std::shared_ptr<GroupImpl> split(int color, int key = -1) override {
    key = (key < 0) ? rank() : key;
    auto new_comm = NCCLComm::split(comm_.get(), color, key);
    return std::make_shared<NCCLGroup>(
        new_comm, new_comm->rank_, new_comm->size_);
  }

  void all_gather(const array& input, array& output, Stream stream) override {
    static const bool debug = []() {
      const char* value = std::getenv("OLLAMA_MLX_TP_DEBUG");
      return value && std::strcmp(value, "1") == 0;
    }();
    static std::atomic<uint64_t> sequence{0};
    if (debug) {
      fprintf(stderr,
              "[mlx-nccl] rank=%d seq=%llu op=all_gather count=%zu\\n",
              rank_,
              static_cast<unsigned long long>(sequence.fetch_add(1)),
              input.size());
    }
    detail::dispatch_dtype(input, [&](auto type_tag, ncclDataType_t dt) {
      using T = typename decltype(type_tag)::type;
      auto& encoder = cu::get_command_encoder(stream);
      CHECK_NCCL(ncclAllGather(
          gpu_ptr<T>(input),
          gpu_ptr<T>(output),
          input.size(),
          dt,
          comm_->comm,
          encoder.stream()));
    });
  }

  void send(const array& input, int dst, Stream stream) override {
    throw std::runtime_error("[nccl] Send not supported in NCCL backend.");
  }

  void recv(array& output, int src, Stream stream) override {
    throw std::runtime_error("[nccl] Recv not supported in NCCL backend.");
  }

  void all_max(const array& input, array& output, Stream stream) override {
    detail::dispatch_dtype(input, [&](auto type_tag, ncclDataType_t dt) {
      using T = typename decltype(type_tag)::type;
      all_reduce_impl<T>(input, output, stream, dt, ncclMax);
    });
  }

  void all_min(const array& input, array& output, Stream stream) override {
    detail::dispatch_dtype(input, [&](auto type_tag, ncclDataType_t dt) {
      using T = typename decltype(type_tag)::type;
      all_reduce_impl<T>(input, output, stream, dt, ncclMin);
    });
  }

  void sum_scatter(const array& input, array& output, Stream stream) override {
    detail::dispatch_dtype(input, [&](auto type_tag, ncclDataType_t dt) {
      using T = typename decltype(type_tag)::type;
      reduce_scatter_impl<T>(input, output, stream, dt, ncclSum);
    });
  }

  template <typename T>
  void all_reduce_impl(
      const array& input,
      array& output,
      Stream stream,
      ncclDataType_t dt,
      ncclRedOp_t op) {
    auto& encoder = cu::get_command_encoder(stream);

    CHECK_NCCL(ncclAllReduce(
        gpu_ptr<T>(input),
        gpu_ptr<T>(output),
        input.size(),
        dt,
        op,
        comm_->comm,
        encoder.stream()));
  }

  template <typename T>
  void reduce_scatter_impl(
      const array& input,
      array& output,
      Stream stream,
      ncclDataType_t dt,
      ncclRedOp_t op) {
    auto& encoder = cu::get_command_encoder(stream);

    CHECK_NCCL(ncclReduceScatter(
        gpu_ptr<T>(input),
        gpu_ptr<T>(output),
        output.size(),
        dt,
        op,
        comm_->comm,
        encoder.stream()));
  }

  int rank_;
  int size_;
  int device_;
  std::string initMethod_;
  ncclUniqueId uniqueId_;
  std::shared_ptr<NCCLComm> comm_;
  bool initialized_ = false;
};

bool is_available() {
  return true;
}

namespace detail {
std::string get_env_var_or_throw(const char* env_var_name, bool strict) {
  const char* value = std::getenv(env_var_name);
  if (value == nullptr && strict) {
    std::ostringstream msg;
    msg << "[nccl] Required environment variable '" << env_var_name
        << "' is not set. "
        << "Please set it before initializing the distributed backend.";
    throw std::runtime_error(msg.str());
  }
  if (value == nullptr) {
    return "";
  }
  return std::string(value);
}
} // namespace detail

std::shared_ptr<GroupImpl> init(bool strict /* = false */) {
  std::string host = detail::get_env_var_or_throw("NCCL_HOST_IP", strict);
  std::string port = detail::get_env_var_or_throw("NCCL_PORT", strict);
  std::string rank_str = detail::get_env_var_or_throw("MLX_RANK", strict);
  std::string n_nodes_str =
      detail::get_env_var_or_throw("MLX_WORLD_SIZE", strict);
  if (!strict &&
      (host.empty() || port.empty() || rank_str.empty() ||
       n_nodes_str.empty())) {
    return nullptr;
  }

  int rank = std::stoi(rank_str);
  int n_nodes = std::stoi(n_nodes_str);
  std::string init_method = "tcp://" + host + ":" + port;

  return std::make_shared<NCCLGroup>(rank, n_nodes, init_method);
}
} // namespace mlx::core::distributed::nccl
