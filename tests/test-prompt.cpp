// test-prompt.cpp: text protocol harness
//
// Reads a JSON array of cases, each one operation of prompt.h and its
// arguments, and writes the JSON array of their results, null where the
// operation fails.

#include "prompt.h"
#include "yyjson.h"

#include <cstdio>
#include <string>
#include <vector>

static std::string field(yyjson_val * c, const char * key) {
    yyjson_val * v = yyjson_obj_get(c, key);
    return v && yyjson_is_str(v) ? std::string(yyjson_get_str(v), yyjson_get_len(v)) : std::string();
}

static yyjson_mut_val * text(yyjson_mut_doc * doc, const std::string & s) {
    return yyjson_mut_strncpy(doc, s.data(), s.size());
}

static yyjson_mut_val * ids(yyjson_mut_doc * doc, const std::vector<int> & values) {
    yyjson_mut_val * arr = yyjson_mut_arr(doc);
    for (int id : values) {
        yyjson_mut_arr_add_int(doc, arr, id);
    }
    return arr;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s lm.gguf dit.gguf cases.json results.json\n", argv[0]);
        return 1;
    }
    BPETokenizer lm_tok, dit_tok;
    LMTokens     tokens;
    if (!load_bpe_from_gguf(&lm_tok, argv[1]) || !load_bpe_from_gguf(&dit_tok, argv[2]) ||
        !lm_tokens_load(&lm_tok, &tokens)) {
        return 1;
    }
    GGUFModel gf;
    LangID    langid;
    if (!gf_load(&gf, argv[2]) || !langid_load(&langid, gf)) {
        return 1;
    }
    yyjson_doc * in = yyjson_read_file(argv[3], 0, NULL, NULL);
    if (!in) {
        fprintf(stderr, "[Test-Prompt] cannot read %s\n", argv[3]);
        return 1;
    }
    yyjson_mut_doc * doc     = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * results = yyjson_mut_arr(doc);
    yyjson_mut_doc_set_root(doc, results);

    size_t       i, n;
    yyjson_val * c;
    yyjson_arr_foreach(yyjson_doc_get_root(in), i, n, c) {
        std::string      op = field(c, "op");
        std::string      out;
        yyjson_mut_val * result = yyjson_mut_null(doc);
        if (op == "user") {
            if (lm_user_prompt(field(c, "caption"), field(c, "lyrics"), &out)) {
                result = text(doc, out);
            }
        } else if (op == "chat") {
            result = ids(doc, lm_chat_ids(&lm_tok, tokens, field(c, "user"), yyjson_get_bool(yyjson_obj_get(c, "abc")),
                                          field(c, "written")));
        } else if (op == "extract") {
            if (lm_plan_extract(field(c, "text"), &out)) {
                result = text(doc, out);
            }
        } else if (op == "parse") {
            LMPlan plan;
            if (lm_plan_parse(field(c, "plan"), &plan)) {
                result = yyjson_mut_obj(doc);
                for (const LMPlanField & f : LM_PLAN_FIELDS) {
                    if (!(plan.*f.value).empty()) {
                        yyjson_mut_obj_add_val(doc, result, f.key, text(doc, plan.*f.value));
                    }
                }
            }
        } else if (op == "duration") {
            LMPlan plan;
            double seconds;
            if (lm_plan_parse(field(c, "plan"), &plan) && lm_plan_duration(plan, &seconds)) {
                result = yyjson_mut_real(doc, seconds);
            }
        } else if (op == "force") {
            LMPlan given;
            for (const LMPlanField & f : LM_PLAN_FIELDS) {
                given.*f.value = field(yyjson_obj_get(c, "given"), f.key);
            }
            if (lm_plan_force(field(c, "plan"), given, &out)) {
                result = text(doc, out);
            }
        } else if (op == "follow") {
            LMPlan given;
            for (const LMPlanField & f : LM_PLAN_FIELDS) {
                given.*f.value = field(yyjson_obj_get(c, "given"), f.key);
            }
            if (lm_plan_follow_score(field(c, "plan"), field(c, "score"), given, &out)) {
                result = text(doc, out);
            }
        } else if (op == "set_duration") {
            if (lm_plan_set_duration(field(c, "plan"), yyjson_get_num(yyjson_obj_get(c, "seconds")), &out)) {
                result = text(doc, out);
            }
        } else if (op == "set_caption") {
            if (lm_plan_set_field(field(c, "plan"), "caption", lm_plan_text("caption", field(c, "caption")), &out)) {
                result = text(doc, out);
            }
        } else if (op == "language") {
            result = text(doc, lm_plan_text("language", field(c, "text")));
        } else if (op == "score") {
            result = text(doc, lm_score_complete_prefix(field(c, "text")));
        } else if (op == "dit") {
            DiTCondition d = { field(c, "caption"),
                               field(c, "lyrics"),
                               field(c, "bpm"),
                               field(c, "timesignature"),
                               field(c, "keyscale"),
                               field(c, "language"),
                               yyjson_get_num(yyjson_obj_get(c, "duration")) };
            result         = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_val(doc, result, "prompt",
                                   ids(doc, dit_condition_ids(&dit_tok, dit_prompt_text(d), DIT_PROMPT_LIMIT)));
            yyjson_mut_obj_add_val(doc, result, "lyric",
                                   ids(doc, dit_condition_ids(&dit_tok, dit_lyric_text(d, langid), DIT_LYRIC_LIMIT)));
        } else if (op == "metas") {
            std::string bpm, keyscale, timesignature;
            lm_score_metas(field(c, "text"), &bpm, &keyscale, &timesignature);
            result = yyjson_mut_obj(doc);
            if (!bpm.empty()) {
                yyjson_mut_obj_add_val(doc, result, "bpm", text(doc, bpm));
            }
            if (!keyscale.empty()) {
                yyjson_mut_obj_add_val(doc, result, "keyscale", text(doc, keyscale));
            }
            if (!timesignature.empty()) {
                yyjson_mut_obj_add_val(doc, result, "timesignature", text(doc, timesignature));
            }
        } else if (op == "langid") {
            result = text(doc, langid_classify(langid, field(c, "text")));
        } else {
            fprintf(stderr, "[Test-Prompt] unknown operation %s\n", op.c_str());
            return 1;
        }
        yyjson_mut_arr_append(results, result);
    }

    if (!yyjson_mut_write_file(argv[4], doc, 0, NULL, NULL)) {
        fprintf(stderr, "[Test-Prompt] cannot write %s\n", argv[4]);
        return 1;
    }
    yyjson_mut_doc_free(doc);
    yyjson_doc_free(in);
    gf_close(&gf);
    fprintf(stderr, "[Test-Prompt] %zu cases\n", n);
    return 0;
}
