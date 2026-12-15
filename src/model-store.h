#pragma once
// model-store.h: owner of the GGML modules of the pipeline (language model,
// DiT, audio decoder, VAE encoder, transcriber). The pipeline requires a module by key
// and releases it when done; the store decides what stays in VRAM.
//
// One instance per (kind, path) for the whole process: two requires with
// the same key return the same pointer.
//
// EVICT_NEVER (default): every module stays resident, so a song renders
// while its music codes are still being written.
//
// EVICT_STRICT (--low-vram): one module resident at a time. A require of
// another module evicts the resident one when idle; a busy one
// (refcount > 0) aborts. A song renders after its last music code, every
// latent before the first audio.
//
// The store has no lock: the single worker thread of the server owns it.

#include "audio-decoder.h"
#include "audio-encoder.h"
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
    MODEL_ENCODER,  // AudioEncoder  the VAE encoder GGUF
    MODEL_SS2,      // SheetSage2    the transcriber GGUF
};

struct ModelKey {
    ModelKind   kind;
    std::string path;  // GGUF path the module is loaded from
};

enum EvictPolicy {
    EVICT_NEVER,   // default: never evict, accumulate
    EVICT_STRICT,  // --low-vram: at most one module resident
};

ModelStore * store_create(EvictPolicy policy);
void         store_free(ModelStore * s);
EvictPolicy  store_policy(const ModelStore * s);

// The returned pointer is owned by the store, NULL on load failure. The
// module stays resident until the matching release.
LM *           store_require_lm(ModelStore * s, const ModelKey & k);
DiT *          store_require_dit(ModelStore * s, const ModelKey & k);
AudioDecoder * store_require_decoder(ModelStore * s, const ModelKey & k);
AudioEncoder * store_require_encoder(ModelStore * s, const ModelKey & k);
SheetSage2 *   store_require_ss2(ModelStore * s, const ModelKey & k);

// Takes the pointer require returned; under EVICT_STRICT the module may be
// unloaded right away.
void store_release(ModelStore * s, void * handle);

// Tokenizer of a GGUF, loaded on first call and kept in RAM. NULL on load
// failure.
BPETokenizer * store_bpe(ModelStore * s, const char * gguf_path);

// Weight bytes of the resident GPU modules, and their count.
size_t store_vram_bytes(const ModelStore * s);
int    store_gpu_module_count(const ModelStore * s);

// Releases its module on destruction.
struct ModelHandle {
    ModelStore * store;
    void *       ptr;

    ModelHandle(ModelStore * s, void * p) : store(s), ptr(p) {}

    ~ModelHandle() { reset(); }

    // Releases its module now and holds p
    void reset(void * p = nullptr) {
        if (store && ptr) {
            store_release(store, ptr);
        }
        ptr = p;
    }

    ModelHandle(const ModelHandle &)             = delete;
    ModelHandle & operator=(const ModelHandle &) = delete;

    ModelHandle(ModelHandle && o) noexcept : store(o.store), ptr(o.ptr) {
        o.store = nullptr;
        o.ptr   = nullptr;
    }
};
