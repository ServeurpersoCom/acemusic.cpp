#ifdef NDEBUG
#    undef NDEBUG
#endif

#include "duration.h"
#include "prompt.h"
#include "request.h"

#include <cassert>
#include <cstdio>

static void check(const char * json, const char * mode, double plan, double maximum, int budget) {
    AceRequest r;
    assert(request_parse_json(&r, json));
    assert(r.duration_mode == mode);
    const double seconds = r.duration_mode.empty() ? atof(text_float((float) r.duration).c_str()) : r.duration;
    const DurationPolicy policy = duration_policy(r.duration_mode, seconds, LM_DURATION_MAX, false);
    assert(policy.plan == plan && policy.maximum == maximum);
    assert(policy.target == (r.duration_mode == "target"));
    assert(lm_music_budget(duration_ceiling(policy.plan, policy.maximum, policy.target)) == budget);
    for (bool sparse : { true, false }) {
        const std::string encoded = request_to_json(&r, sparse);
        assert((encoded.find("\"duration_mode\"") == std::string::npos) == r.duration_mode.empty());
        if (r.duration_mode == "auto") {
            assert(r.duration == -1);
            assert((encoded.find("\"duration\"") == std::string::npos) == sparse);
        }
        AceRequest copy;
        assert(request_parse_json(&copy, encoded));
        assert(copy.duration_mode == mode && copy.duration == r.duration);
    }
}

int main() {
    check("{}", "", 0, 600, 15000);
    check(R"({"duration":-1})", "", 0, 600, 15000);
    check(R"({"duration_mode":"auto"})", "auto", 0, 600, 15000);
    check(R"({"duration_mode":"auto","duration":-1})", "auto", 0, 600, 15000);
    check(R"({"duration":120})", "", 120, 600, 3000);
    check(R"({"duration":119.999999})", "", 120, 600, 3000);
    check(R"({"duration":119.999999,"duration_mode":"limit"})", "limit", 0, 119.999999, 2999);
    check(R"({"duration":650})", "", 600, 600, 15000);
    check(R"({"duration":120,"duration_mode":"target"})", "target", 120, 600, 3300);
    check(R"({"duration":120,"duration_mode":"limit"})", "limit", 0, 120, 3000);
    check(R"({"duration":0.08,"duration_mode":"limit"})", "limit", 0, 0.08, 2);
    check(R"({"duration":0.08,"duration_mode":"target"})", "target", 0.08, 600, 102);
    check(R"({"duration":12.34,"duration_mode":"limit"})", "limit", 0, 12.34, 308);
    check(R"({"duration":300,"duration_mode":"target"})", "target", 300, 600, 8000);
    check(R"({"duration":599,"duration_mode":"target"})", "target", 599, 600, 15000);
    check(R"({"duration":600,"duration_mode":"target"})", "target", 600, 600, 15000);
    check(R"({"duration":600,"duration_mode":"limit"})", "limit", 0, 600, 15000);

    AceRequest r;
    for (std::string body : { R"({"duration_mode":"auto"})",
                              R"({"duration":120,"duration_mode":"target"})",
                              R"({"duration":120,"duration_mode":"limit"})" }) {
        assert(request_parse_json(&r, body));
        body.push_back('\0');
        body += "trailing data";
        assert(!request_parse_json(&r, body));
    }
    for (const char * invalid : {
             R"({"duration_mode":"target"})",
             R"({"duration_mode":"limit","duration":null})",
             R"({"duration_mode":"target","duration":"120"})",
             R"({"duration_mode":"target","duration":true})",
             R"({"duration_mode":"target","duration":-1})",
             R"({"duration_mode":"limit","duration":0.079999999})",
             R"({"duration_mode":"target","duration":600.000001})",
             R"({"duration_mode":"target","duration":1e999})",
             R"({"duration_mode":null,"duration":120})",
             R"({"duration_mode":1,"duration":120})",
             R"({"duration_mode":"","duration":120})",
             R"({"duration_mode":"auto","duration":120})",
             R"({"duration_mode":"auto","duration":0})",
             R"({"duration_mode":"auto","duration":-2})",
             R"({"duration_mode":"auto","duration":-1.000000001})",
             R"({"duration_mode":"auto","duration":null})",
             R"({"duration_mode":"auto","duration":false})",
             R"({"duration_mode":"auto","duration":"-1"})",
             R"({"duration_mode":"auto\u0000"})",
             R"({"duration_mode":"auto","duration":-1,"duration":30})",
             R"({"duration_mode":"unknown","duration":-1})",
             R"({"duration_mode":"target\u0000","duration":120})",
             R"({"duration_mode\u0000":"target","duration":120})",
             R"({"duration_mode":"limit","duration":120,"music_tokens":"1,2\u0000,3,4"})",
             R"({"duration_mode":"target","duration":120,"source_tokens":"1\u0000,2"})",
             R"({"duration_mode":"target","duration":120,"music_sampling":{"top_k":10,"top_k":20}})",
             R"({"duration_mode":"limit","duration":120,"plan_sampling":{"top_k\u0000":10}})",
             R"({"duration_mode":"limit","duration":120,"extra":[{"value":"a\u0000b"}]})",
             R"({"duration_mode":"target","duration":120,"duration":120})",
             R"({"duration_mode":"target","duration":120,"duration_mode":"limit"})" }) {
        assert(!request_parse_json(&r, invalid));
    }
    assert(request_parse_json(&r, R"({"music_sampling":{"top_k":10,"top_k":20}})"));
    assert(request_parse_json(&r, R"({"duration_mode":"limit","duration":0.08,"plan_sampling":{"top_k":10},"music_sampling":{"top_k":20}})"));
    assert(r.plan_sampling.top_k == 10 && r.music_sampling.top_k == 20);
    const AceRequest replay = request_replay(r, "duration: 120", "", "1,2,3,4", 0, 0);
    assert(request_parse_json(&r, request_to_json(&replay).c_str()));
    assert(r.music_tokens == "1,2,3,4" && r.plan == "duration: 120" && r.duration_mode == "limit");
    const DurationPolicy policy = duration_policy(r.duration_mode, 0.08, LM_DURATION_MAX, !r.music_tokens.empty());
    assert(policy.plan == 0 && policy.maximum == LM_DURATION_MAX && !policy.target);
    puts("duration: legacy, auto, target 120 -> 132, limit 120, bounds, JSON and replay passed");
}
