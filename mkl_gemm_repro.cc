// The Whisper large-v2 beam-4 page fault with CTranslate2 taken out of it: nothing here
// but oneMKL GEMMs at the shapes a decoding step actually issues, read out of the launch
// ring at the moment of a fault on 2026-08-12.
//
// The point is the dtype arm. CTranslate2's float and float16 GEMMs reach oneMKL through
// the same source line with the same arguments - only the template parameter differs - so
// running both here at identical shapes leaves oneMKL's kernel selection as the only
// variable in the program.
//
//   mkl_gemm_repro <seconds> <f16|f32> [single|batch|both] [sync_every] [reserve_mb] [churn]
//
// Needs a monitor on the card under test and a windowed, continuously animating window on
// it, or the fault does not fire - see ct2-xpu-fault-trigger-recipe. Exit 0 means it
// survived, and a survival only means anything if an arm that is expected to fault faulted
// in the same batch.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <oneapi/mkl/blas.hpp>

namespace {

  struct Shape {
    const char* what;
    int m, n, k, batch;
    bool transpose_b;
  };

  // Single GEMMs: m is the beam size, n and k are d_model 1280 / fused qkv 3840 / ffn 5120.
  const Shape kSingle[] = {
    {"attn projection", 4, 1280, 1280, 1, true},
    {"fused qkv",       4, 3840, 1280, 1, true},
    {"ffn up",          4, 5120, 1280, 1, true},
    {"ffn down",        4, 1280, 5120, 1, true},
  };

  // Batched GEMMs: attention scores and context, cross then self.
  const Shape kBatch[] = {
    {"cross scores",  4, 1500,   64, 20, true},
    {"cross context", 4,   64, 1500, 20, false},
    {"self scores",   1,   34,   64, 80, true},
    {"self context",  1,   64,   34, 80, false},
  };

  // Row-major leading dimensions for the layouts CTranslate2 asks for: A is never
  // transposed, B is n x k when transposed and k x n when not.
  int lda_of(const Shape& s) { return s.k; }
  int ldb_of(const Shape& s) { return s.transpose_b ? s.k : s.n; }
  int ldc_of(const Shape& s) { return s.n; }

  template <typename T>
  struct Buffers {
    T* a = nullptr;
    T* b = nullptr;
    T* c = nullptr;
  };

  // A stand-in for CTranslate2's SyclCachingAllocator, close enough to reproduce what it
  // does to the address space: the same m*2^k size classes, a free list that never returns
  // anything to the driver, and LIFO reuse - the block just released is the one handed
  // straight back out.
  //
  // This is the first rung of the ladder between the two endpoints this project now has.
  // The plain reproducer allocates everything once and ran 9 million GEMMs clean while the
  // CTranslate2 control faulted either side of it, and the plain reproducer's allocation
  // shape - few, large, allocated once - is llama.cpp's, which is also clean. Churn is
  // therefore the first difference worth adding back.
  class Pool {
  public:
    explicit Pool(sycl::queue& q) : _q(q) {}

    void* get(size_t bytes) {
      const size_t binned = bin_size(bytes);
      auto it = _free.find(binned);
      if (it != _free.end() && !it->second.empty()) {
        void* p = it->second.back();   // LIFO, as in the allocator being imitated
        it->second.pop_back();
        ++_reuses;
        return p;
      }
      void* p = sycl::malloc_device(binned, _q);
      if (!p) {
        std::fprintf(stderr, "pool allocation of %zu bytes failed\n", binned);
        std::exit(2);
      }
      _held += binned;
      ++_fresh;
      return p;
    }

    // Released straight after the work reading it was enqueued, never waited on and never
    // returned to the driver - that is the invariant the real allocator rests on.
    void put(void* p, size_t bytes) { _free[bin_size(bytes)].push_back(p); }

    void report() const {
      std::printf("pool: %zu MB held, %llu fresh, %llu reuses\n",
                  _held >> 20, (unsigned long long)_fresh, (unsigned long long)_reuses);
      std::fflush(stdout);
    }

    static size_t bin_size(size_t size) {
      if (size <= 256)
        return 256;
      size_t k = 0;
      while ((size >> k) > 7)
        ++k;
      const size_t m = (size + (size_t(1) << k) - 1) >> k;
      return m << k;
    }

  private:
    sycl::queue& _q;
    std::map<size_t, std::vector<void*>> _free;
    size_t _held = 0;
    unsigned long long _fresh = 0;
    unsigned long long _reuses = 0;
  };

  template <typename T>
  Buffers<T> allocate(const Shape& s, sycl::queue& q) {
    Buffers<T> buf;
    const size_t a_elems = static_cast<size_t>(s.m) * s.k * s.batch;
    const size_t b_elems = static_cast<size_t>(s.n) * s.k * s.batch;
    const size_t c_elems = static_cast<size_t>(s.m) * s.n * s.batch;
    buf.a = sycl::malloc_device<T>(a_elems, q);
    buf.b = sycl::malloc_device<T>(b_elems, q);
    buf.c = sycl::malloc_device<T>(c_elems, q);
    if (!buf.a || !buf.b || !buf.c) {
      std::fprintf(stderr, "allocation failed for %s\n", s.what);
      std::exit(2);
    }
    // Values do not matter, only that the pages are touched.
    q.fill(buf.a, T(1), a_elems);
    q.fill(buf.b, T(1), b_elems);
    q.fill(buf.c, T(0), c_elems);
    q.wait();
    return buf;
  }

  template <typename T>
  void issue(sycl::queue& q, const Shape& s, const Buffers<T>& buf) {
    const auto ta = oneapi::mkl::transpose::nontrans;
    const auto tb = s.transpose_b ? oneapi::mkl::transpose::trans
                                  : oneapi::mkl::transpose::nontrans;
    if (s.batch == 1) {
      oneapi::mkl::blas::row_major::gemm(q, ta, tb, s.m, s.n, s.k,
                                         T(1), buf.a, lda_of(s), buf.b, ldb_of(s),
                                         T(0), buf.c, ldc_of(s));
    } else {
      oneapi::mkl::blas::row_major::gemm_batch(
        q, ta, tb, s.m, s.n, s.k,
        T(1),
        buf.a, lda_of(s), static_cast<std::int64_t>(s.m) * s.k,
        buf.b, ldb_of(s), static_cast<std::int64_t>(s.n) * s.k,
        T(0),
        buf.c, ldc_of(s), static_cast<std::int64_t>(s.m) * s.n,
        s.batch);
    }
  }

  template <typename T>
  int run(sycl::queue& q, int seconds, bool do_single, bool do_batch,
          int sync_every, int reserve_mb, bool churn) {
    std::vector<Shape> shapes;
    if (do_single)
      for (const auto& s : kSingle)
        shapes.push_back(s);
    if (do_batch)
      for (const auto& s : kBatch)
        shapes.push_back(s);

    std::vector<Buffers<T>> buffers;
    buffers.reserve(shapes.size());
    for (const auto& s : shapes)
      buffers.push_back(allocate<T>(s, q));

    // A real decode keeps large-v2 resident - about 3 GB at float16 - while these buffers
    // come to a few tens of MB. If what matters is residency under compositor pressure
    // rather than the GEMM itself, the working set has to be comparable before a clean run
    // here says anything.
    char* ballast = nullptr;
    if (reserve_mb > 0) {
      const size_t bytes = static_cast<size_t>(reserve_mb) << 20;
      ballast = sycl::malloc_device<char>(bytes, q);
      if (!ballast) {
        std::fprintf(stderr, "ballast allocation of %d MB failed\n", reserve_mb);
        std::exit(2);
      }
      q.memset(ballast, 1, bytes).wait();
      std::printf("holding %d MB of ballast\n", reserve_mb);
      std::fflush(stdout);
    }

    // large-v2 has 32 decoder layers, so one "step" issues each shape 32 times - the same
    // number of kernels in flight per step that the real decode has, which is the thing
    // beam size and model size both change.
    constexpr int kLayers = 32;
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::seconds(seconds);
    long long steps = 0;

    Pool pool(q);
    // Grows a step at a time and then resets, the way the decoder's KV cache does, so the
    // pool keeps being asked for sizes it has never seen and keeps going back to the
    // driver instead of settling into a steady set of blocks.
    size_t kv_elems = 64;

    while (std::chrono::steady_clock::now() < deadline) {
      for (int layer = 0; layer < kLayers; ++layer)
        for (size_t i = 0; i < shapes.size(); ++i) {
          if (!churn) {
            issue<T>(q, shapes[i], buffers[i]);
            continue;
          }
          // Take the operands from the pool, enqueue against them, and release them
          // immediately - before the kernel that reads them has run, which is exactly what
          // CTranslate2 does from StorageView's destructor.
          const Shape& s = shapes[i];
          const size_t a_bytes = sizeof(T) * s.m * s.k * s.batch;
          const size_t b_bytes = sizeof(T) * s.n * s.k * s.batch;
          const size_t c_bytes = sizeof(T) * s.m * s.n * s.batch;
          Buffers<T> tmp;
          tmp.a = static_cast<T*>(pool.get(a_bytes));
          tmp.b = static_cast<T*>(pool.get(b_bytes));
          tmp.c = static_cast<T*>(pool.get(c_bytes));
          issue<T>(q, s, tmp);
          pool.put(tmp.a, a_bytes);
          pool.put(tmp.b, b_bytes);
          pool.put(tmp.c, c_bytes);
        }

      if (churn) {
        void* kv = pool.get(sizeof(T) * kv_elems);
        pool.put(kv, sizeof(T) * kv_elems);
        kv_elems += 64;
        if (kv_elems > (size_t(64) << 20) / sizeof(T))
          kv_elems = 64;
      }
      ++steps;
      // Draining is the workaround, not the control: a single wait anywhere already moves
      // this fault, and CTranslate2 only drains once per window - roughly every two
      // seconds of GPU work, not after every handful of kernels. Sync sparsely enough to
      // keep a comparable number of launches in flight.
      if (sync_every > 0 && steps % sync_every == 0)
        q.wait_and_throw();
      if (steps % 20 == 0) {
        const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("  %lld steps  %.1f s\n", steps, elapsed);
        std::fflush(stdout);
      }
    }

    q.wait_and_throw();
    const double total =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("OK  %lld steps  %.0f s\n", steps, total);
    if (ballast)
      sycl::free(ballast, q);
    for (auto& buf : buffers) {
      sycl::free(buf.a, q);
      sycl::free(buf.b, q);
      sycl::free(buf.c, q);
    }
    return 0;
  }

}

int main(int argc, char* argv[]) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 120;
  const std::string dtype = argc > 2 ? argv[2] : "f16";
  const std::string which = argc > 3 ? argv[3] : "both";
  // 32 steps is about 8000 launches in flight, which is the order CTranslate2 reaches
  // between the readbacks at the end of each window. 0 means never drain until the end.
  const int sync_every = argc > 4 ? std::atoi(argv[4]) : 32;
  const int reserve_mb = argc > 5 ? std::atoi(argv[5]) : 3072;
  // Rung 1 of the ladder: same GEMMs, but the operands now come from a caching pool that
  // is churned every launch instead of being allocated once.
  const bool churn = argc > 6 ? (std::atoi(argv[6]) != 0) : false;
  const bool do_single = (which == "both" || which == "single");
  const bool do_batch = (which == "both" || which == "batch");

  try {
    sycl::queue q(sycl::gpu_selector_v,
                  [](sycl::exception_list es) {
                    for (const auto& e : es) {
                      try {
                        std::rethrow_exception(e);
                      } catch (const sycl::exception& ex) {
                        std::printf("ASYNC: %s\n", ex.what());
                        std::fflush(stdout);
                      }
                    }
                  },
                  sycl::property::queue::in_order());
    std::printf("device: %s\ndtype: %s  shapes: %s  %d s  sync every %d steps"
                "  ballast %d MB\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                dtype.c_str(), which.c_str(), seconds, sync_every, reserve_mb,
                static_cast<int>(churn));
    std::fflush(stdout);

    if (dtype == "f32")
      return run<float>(q, seconds, do_single, do_batch, sync_every, reserve_mb, churn);
    return run<sycl::half>(q, seconds, do_single, do_batch, sync_every, reserve_mb, churn);
  } catch (const std::exception& e) {
    std::printf("EXCEPTION: %s\n", e.what());
    std::fflush(stdout);
    return 1;
  }
}
