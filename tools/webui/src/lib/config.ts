// UI constants
export const PROPS_POLL_MS = 10000;
export const FETCH_TIMEOUT_MS = 2000;
export const JOB_POLL_MS = 2000;

// a track that renders: the page shows its audio this long after bytes
// arrive, the time for the rest of their burst to follow
export const STREAM_UPDATE_MS = 250;
// seconds at the end of a file that still grows which decode differently
// once the rest arrives: neither played nor drawn
export const STREAM_TAIL_S = 0.2;
export const SSE_RECONNECT_MS = 2000;
export const LOG_MAX_LINES = 50;
export const WAVEFORM_HEIGHT = 64;
export const WAVEFORM_BINS = 4096;

// audio output formats (mirror request.h)
export const OUTPUT_FORMATS = ['mp3', 'wav16', 'wav24', 'wav32'] as const;

// flow samplers of the DiT (mirror task-types.h)
export const SAMPLER_AB3 = 'ab3';
export const SAMPLER_EULER = 'euler';
