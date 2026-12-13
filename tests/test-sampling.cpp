// test-sampling.cpp: stage sampling distribution parity harness
//
// Applies the stage mask, the window penalty, the temperature and the top-k
// plus nucleus truncation to a dumped logit vector, and writes the dense
// probability vector the draw runs on, for comparison against the torch
// reference.

#include "sampling.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static long file_bytes(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static bool read_all(const char * path, void * dst, size_t bytes) {
    FILE * f = fopen(path, "rb");
    if (!f || fread(dst, 1, bytes, f) != bytes) {
        fprintf(stderr, "[Test-Sampling] cannot read %s\n", path);
        return false;
    }
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s lm.gguf logits.bin history.bin plan|abc|music probs_out.bin\n", argv[0]);
        return 1;
    }

    const char * gguf_path    = argv[1];
    const char * logits_path  = argv[2];
    const char * history_path = argv[3];
    const char * stage_name   = argv[4];
    const char * out_path     = argv[5];

    static const char * names[] = { "plan", "abc", "music" };
    int                 stage   = 0;
    while (stage < 3 && strcmp(stage_name, names[stage]) != 0) {
        stage++;
    }
    if (stage == 3) {
        fprintf(stderr, "[Test-Sampling] stage must be plan, abc or music\n");
        return 1;
    }

    BPETokenizer tok;
    LMTokens     tokens;
    if (!load_bpe_from_gguf(&tok, gguf_path) || !lm_tokens_load(&tok, &tokens)) {
        return 1;
    }

    std::vector<float> logits((size_t) tokens.vocab);
    if (file_bytes(logits_path) != (long) (logits.size() * sizeof(float)) ||
        !read_all(logits_path, logits.data(), logits.size() * sizeof(float))) {
        fprintf(stderr, "[Test-Sampling] expected %d logits in %s\n", tokens.vocab, logits_path);
        return 1;
    }

    long             history_bytes = file_bytes(history_path);
    std::vector<int> history(history_bytes > 0 ? (size_t) (history_bytes / (long) sizeof(int32_t)) : 0);
    if (!history.empty() && !read_all(history_path, history.data(), history.size() * sizeof(int32_t))) {
        return 1;
    }

    // The harness reads whole vocabulary logits, the distribution its stage window
    std::vector<LMCandidate> candidates;
    int                      row0, rows;
    lm_stage_rows(tokens, (LMStage) stage, &row0, &rows);
    lm_distribution(logits.data() + row0, tokens, (LMStage) stage, LM_SAMPLING_DEFAULTS[stage], history, candidates);

    std::vector<float> probs;
    lm_probabilities(candidates, tokens.vocab, probs);

    FILE * out = fopen(out_path, "wb");
    if (!out || fwrite(probs.data(), sizeof(float), probs.size(), out) != probs.size()) {
        fprintf(stderr, "[Test-Sampling] cannot write %s\n", out_path);
        return 1;
    }
    fclose(out);

    fprintf(stderr, "[Test-Sampling] %s: %zu candidates of %d rows\n", stage_name, candidates.size(), rows);
    return 0;
}
