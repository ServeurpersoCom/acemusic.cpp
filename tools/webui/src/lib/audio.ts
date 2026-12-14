// audio.ts: shared AudioContext and playback sync
//
// All Waveform components share a single AudioContext so they run on
// the same sample clock. When a track starts playing, it checks if
// another track with the same duration is already playing and syncs
// to its position (same duration = same song variation).

let ctx: AudioContext | null = null;

// shared AudioContext, created on first use
export function getContext(): AudioContext {
	if (!ctx) {
		ctx = new AudioContext();
	}
	return ctx;
}

// playing track registry for auto sync

interface PlayingTrack {
	duration: number;
	getTime: () => number;
}

const tracks = new Map<number, PlayingTrack>();
let nextId = 0;

// register a playing track. returns id for unregister.
export function registerPlaying(duration: number, getTime: () => number): number {
	const id = nextId++;
	tracks.set(id, { duration, getTime });
	return id;
}

// unregister a track when playback stops
export function unregisterPlaying(id: number) {
	tracks.delete(id);
}

// number of tracks currently playing (for volume division)
export function playingCount(): number {
	return tracks.size || 1;
}

// find the position of any playing track with the same duration.
// returns its current time, or -1 if no match.
export function findSyncPosition(duration: number, excludeId: number): number {
	for (const [id, track] of tracks) {
		if (id !== excludeId && Math.abs(track.duration - duration) < 0.1) {
			return track.getTime();
		}
	}
	return -1;
}

// offsets of the two length fields of a WAV header
const WAV_RIFF_SIZE_AT = 4;
const WAV_DATA_SIZE_AT = 40;
const WAV_HEADER_BYTES = 44;
const WAV_BLOCK_ALIGN_AT = 32;
const WAV_LENGTH_UNKNOWN = 0xffffffff;

// The file of a track that still renders, made decodable: a WAV announces an
// unknown length until the server closes it, so its header gets the length
// of the samples received, cut to whole frames. Any other file passes as is.
export function wholeFile(file: ArrayBuffer): ArrayBuffer {
	const view = new DataView(file);
	if (
		file.byteLength < WAV_HEADER_BYTES ||
		view.getUint32(0) !== 0x52494646 ||
		view.getUint32(WAV_DATA_SIZE_AT, true) !== WAV_LENGTH_UNKNOWN
	) {
		return file;
	}
	const align = view.getUint16(WAV_BLOCK_ALIGN_AT, true);
	const data = Math.floor((file.byteLength - WAV_HEADER_BYTES) / align) * align;
	const out = file.slice(0, WAV_HEADER_BYTES + data);
	const header = new DataView(out);
	header.setUint32(WAV_RIFF_SIZE_AT, WAV_HEADER_BYTES - 8 + data, true);
	header.setUint32(WAV_DATA_SIZE_AT, data, true);
	return out;
}
