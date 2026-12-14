#pragma once
// model-store.h: centralised ownership of GGML modules
//
// VRAM policy doctrine. READ THIS BEFORE CHANGING ANYTHING IN THIS FILE.
//
//   default (EVICT_NEVER)
//       Everything stays in VRAM. No reload, ever. The language model and
//       the audio models are resident together, which is what lets a song
//       render while its music codes are still being written. Do not add
//       smart eviction rules.
//
//   --low-vram (EVICT_STRICT)
//       Maximum VRAM optimisation. At most one coexistence group resident
//       at a time. The language model and the DiT never coexist by
//       construction, because they live in different groups: a song renders
//       after its last music code.
//
//   coexistence groups
//       The pipeline interleaves some modules at a granularity where
//       evicting between them would thrash, so eviction operates on
//       groups, not single modules:
//         AR         = { LM }           the plan, score and music code stages
//         SYNTH      = { DIT, DECODER } the flow matching and the audio decode
//         TRANSCRIBE = { SS2 }          the head that listens to a recording
//       Modules in the same group coexist freely. A require from another
//       group evicts every idle module of the resident group.
//
//   invariant held under BOTH policies
//       Exactly ONE instance per ModelKey for the whole process. Two
//       requires with the same key return the same pointer.
//
// A ModelStore holds the GGML module instances that the pipeline needs
// (language model, DiT, audio decoder, transcriber). The pipeline asks the
// store for a module by key and returns it when done. The store decides what
// stays in VRAM and what gets evicted, following the policy above set at
// creation time.
//
// Keys
//   A module is uniquely identified by (kind, path). Two requires with the
//   same key return the same instance. A module from another file is another
//   module, a quantization swap.
//
// Refcounting
//   Each module has a refcount. require increments it, release decrements.
//   In EVICT_STRICT, a module with refcount > 0 in another group cannot be
//   evicted: a conflicting require is a programming error (aborts). This
//   catches accidental overlap between groups that must not coexist.
//
// Threading
//   The store has no lock: a single worker thread owns it. The server
//   serializes GPU work on one worker; HTTP handlers never touch the
//   store. Adding a second worker requires adding a mutex here first.

#include "audio-decoder.h"
#include "bpe.h"
#include "dit.h"
#include "lm.h"
#include "sheetsage.h"

#include <cstddef>
#include <string>
#include <vector>

struct ModelStore;

enum ModelKind {
    MODEL_LM,       // LM            the language model GGUF
    MODEL_DIT,      // DiT           the DiT GGUF
    MODEL_DECODER,  // AudioDecoder  the audio decoder GGUF
    MODEL_SS2,      // SheetSage2    the transcriber GGUF
};

struct ModelKey {
    ModelKind   kind;
    std::string path;  // GGUF path the module is loaded from
};

enum EvictPolicy {
    EVICT_NEVER,   // default: never evict, accumulate
    EVICT_STRICT,  // --low-vram: at most one coexistence group resident
};

ModelStore * store_create(EvictPolicy policy);
void         store_free(ModelStore * s);
EvictPolicy  store_policy(const ModelStore * s);

// Typed GPU module accessors. Each returns a pointer owned by the store;
// never free it yourself. Returns NULL on load failure.
//
// After require, the module stays resident with a refcount > 0 until the
// matching release. In EVICT_STRICT, require evicts every module outside
// its coexistence group whose refcount is zero; if any conflicting module
// has refcount > 0 the store aborts (a programming error in the caller).
LM *           store_require_lm(ModelStore * s, const ModelKey & k);
DiT *          store_require_dit(ModelStore * s, const ModelKey & k);
AudioDecoder * store_require_decoder(ModelStore * s, const ModelKey & k);
SheetSage2 *   store_require_ss2(ModelStore * s, const ModelKey & k);

// Release decrements the refcount for the module behind this handle.
// Pass exactly the pointer returned by require. After release, the pointer
// must not be used: in EVICT_STRICT it may be unloaded immediately.
void store_release(ModelStore * s, void * handle);

// CPU-resident accessor. Loaded on first call, kept forever, never
// evicted: a tokenizer travels with the metadata of its GGUF (a few MB),
// the language model and the DiT each carry their own. Returns NULL on load
// failure.
BPETokenizer * store_bpe(ModelStore * s, const char * gguf_path);

// Observability: sum of currently resident GPU module weight buffers, and
// the count of loaded GPU modules.
size_t store_vram_bytes(const ModelStore * s);
int    store_gpu_module_count(const ModelStore * s);

// RAII helper. Builds on top of store_release, nothing else.
struct ModelHandle {
    ModelStore * store;
    void *       ptr;

    ModelHandle(ModelStore * s, void * p) : store(s), ptr(p) {}

    ~ModelHandle() {
        if (store && ptr) {
            store_release(store, ptr);
        }
    }

    // non-copyable, movable
    ModelHandle(const ModelHandle &)             = delete;
    ModelHandle & operator=(const ModelHandle &) = delete;

    ModelHandle(ModelHandle && o) noexcept : store(o.store), ptr(o.ptr) {
        o.store = nullptr;
        o.ptr   = nullptr;
    }
};
