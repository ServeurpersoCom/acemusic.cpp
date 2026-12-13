#pragma once
// task-types.h: shared string constants of the request.

// Audio output format names (JSON field output_format)
inline constexpr const char * OUTPUT_FORMAT_MP3   = "mp3";
inline constexpr const char * OUTPUT_FORMAT_WAV16 = "wav16";
inline constexpr const char * OUTPUT_FORMAT_WAV24 = "wav24";
inline constexpr const char * OUTPUT_FORMAT_WAV32 = "wav32";

// Flow sampler names (JSON field sampler)
inline constexpr const char * SAMPLER_AB3   = "ab3";
inline constexpr const char * SAMPLER_EULER = "euler";
