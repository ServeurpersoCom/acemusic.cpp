// Standard MIDI File to a lead sheet in the ABC dialect of the transcriber:
// skyline per voice, key by Krumhansl-Schmuckler, chords by template
// matching smoothed with Viterbi. No DOM, so it also runs under Node.

export interface MidiNote {
	pitch: number;
	on: number;
	off: number;
}

// one channel of one track
export interface MidiPart {
	name: string;
	channel: number;
	program: number;
	notes: MidiNote[];
}

export interface MidiFile {
	tpq: number;
	parts: MidiPart[];
	tempo: number; // microseconds per quarter
	meter: [number, number];
	markers: { tick: number; text: string }[];
}

export interface MidiScore {
	abc: string;
	key: string;
	bars: number;
}

export const MIDI_EXTENSIONS = ['mid', 'midi', 'kar', 'rmi'];
export const MIDI_VOICES = ['Vocal', 'Ins', 'Ignore'] as const;
export type MidiVoice = (typeof MIDI_VOICES)[number];

const DRUM_CHANNEL = 9;
const CHANNELS = 16;
const NOTES_PER_CHANNEL = 128;
const SMPTE_DIVISION = 0x8000;
const STATUS_BIT = 0x80;
const KIND_MASK = 0xf0;
const CHANNEL_MASK = 0x0f;
const DATA_MASK = 0x7f;
const VLQ_MAX_BYTES = 4;
const META = 0xff;
const SYSEX = 0xf0;
const SYSEX_ESCAPE = 0xf7;
const NOTE_OFF = 0x80;
const NOTE_ON = 0x90;
const PROGRAM_CHANGE = 0xc0;
const CHANNEL_PRESSURE = 0xd0;
const META_TRACK_NAME = 0x03;
const META_MARKER = 0x06;
const META_TEMPO = 0x51;
const META_TIME_SIGNATURE = 0x58;
const DEFAULT_TEMPO = 500000;
const DEFAULT_METER: [number, number] = [4, 4];
const MICROSECONDS_PER_MINUTE = 60000000;
const TAG_SIZE = 4;
const CHUNK_HEADER = 8;
const CHUNK_LENGTH = 4;
const HEADER_DIVISION = 12;
const HEADER_SIZE = 14;

export function parseMidi(buf: Uint8Array): MidiFile {
	const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
	const tag = (at: number) => String.fromCharCode(...buf.subarray(at, at + TAG_SIZE));
	let p = tag(0) === 'RIFF' ? Math.max(0, indexOfTag(buf, 'MThd')) : 0;
	if (buf.length < p + HEADER_SIZE || tag(p) !== 'MThd') throw new Error('not a MIDI file');
	const division = dv.getUint16(p + HEADER_DIVISION);
	if (division & SMPTE_DIVISION) throw new Error('SMPTE timed MIDI is not supported');
	p += CHUNK_HEADER + dv.getUint32(p + CHUNK_LENGTH);

	const parts = new Map<string, MidiPart>();
	const programs = new Array<number>(CHANNELS).fill(0);
	const tempos: [number, number][] = [];
	const meters: [number, number, number][] = [];
	const markers: { tick: number; text: string }[] = [];
	const latin1 = (d: Uint8Array) => String.fromCharCode(...d).trim();

	for (let track = 0; p + CHUNK_HEADER <= buf.length; ) {
		const isTrack = tag(p) === 'MTrk';
		let q = p + CHUNK_HEADER;
		const end = Math.min(buf.length, q + dv.getUint32(p + CHUNK_LENGTH));
		p = end;
		if (!isTrack) continue;
		const vlq = () => {
			let v = 0;
			for (let i = 0; i < VLQ_MAX_BYTES && q < end; i++) {
				const b = buf[q++];
				v = (v << 7) | (b & DATA_MASK);
				if (!(b & STATUS_BIT)) break;
			}
			return v;
		};
		let tick = 0;
		let status = 0;
		let name = '';
		const sounding = new Map<number, number[]>();
		const close = (ch: number, pitch: number, at: number) => {
			const on = sounding.get(ch * NOTES_PER_CHANNEL + pitch)?.shift();
			if (on === undefined) return;
			const id = track + ':' + ch;
			if (!parts.has(id))
				parts.set(id, { name: '', channel: ch, program: programs[ch], notes: [] });
			if (at > on) parts.get(id)!.notes.push({ pitch, on, off: at });
		};
		while (q < end) {
			tick += vlq();
			const st = buf[q] & STATUS_BIT ? buf[q++] : status;
			if (st === META) {
				const type = buf[q++];
				const len = vlq();
				const d = buf.subarray(q, Math.min(end, q + len));
				q += len;
				if (type === META_TRACK_NAME && !name) name = latin1(d);
				else if (type === META_MARKER) markers.push({ tick, text: latin1(d) });
				else if (type === META_TEMPO && d.length >= 3)
					tempos.push([tick, (d[0] << 16) | (d[1] << 8) | d[2]]);
				else if (type === META_TIME_SIGNATURE && d.length >= 2)
					meters.push([tick, d[0], 1 << d[1]]);
			} else if (st === SYSEX || st === SYSEX_ESCAPE) {
				q += vlq();
			} else if (st & STATUS_BIT) {
				status = st;
				const kind = st & KIND_MASK;
				const ch = st & CHANNEL_MASK;
				const d1 = buf[q++];
				const d2 = kind === PROGRAM_CHANGE || kind === CHANNEL_PRESSURE ? 0 : buf[q++];
				if (kind === NOTE_ON && d2 > 0) {
					const k = ch * NOTES_PER_CHANNEL + d1;
					if (!sounding.has(k)) sounding.set(k, []);
					sounding.get(k)!.push(tick);
				} else if (kind === NOTE_OFF || kind === NOTE_ON) {
					close(ch, d1, tick);
				} else if (kind === PROGRAM_CHANGE) {
					programs[ch] = d1;
				}
			} else {
				// a data byte before any status
				q++;
			}
		}
		for (const [k, held] of sounding)
			for (let i = held.length; i > 0; i--)
				close(Math.floor(k / NOTES_PER_CHANNEL), k % NOTES_PER_CHANNEL, tick);
		for (const [id, part] of parts) if (id.startsWith(track + ':') && !part.name) part.name = name;
		track++;
	}

	const first = <T extends [number, ...unknown[]]>(list: T[]) =>
		list.length ? list.reduce((a, b) => (b[0] < a[0] ? b : a)) : null;
	const tempo = first(tempos);
	const meter = first(meters);
	return {
		tpq: division,
		parts: [...parts.values()].filter((part) => part.notes.length),
		tempo: tempo ? tempo[1] : DEFAULT_TEMPO,
		meter: meter ? [meter[1], meter[2]] : DEFAULT_METER,
		markers: markers.sort((a, b) => a.tick - b.tick)
	};
}

function indexOfTag(buf: Uint8Array, t: string): number {
	for (let i = 0; i + t.length <= buf.length; i++)
		if (String.fromCharCode(...buf.subarray(i, i + t.length)) === t) return i;
	return -1;
}

const PITCH_CLASSES = 12;
const MAJOR_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
const MAJOR_SF = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5];
const MINOR_NAMES = ['Cm', 'C#m', 'Dm', 'Ebm', 'Em', 'Fm', 'F#m', 'Gm', 'G#m', 'Am', 'Bbm', 'Bm'];
const MINOR_SF = [-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2];
const MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11];
const MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10, 11];

// Krumhansl-Kessler probe tone profiles, tonic first
const KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

const LETTERS = 'CDEFGAB';
const NATURAL = [0, 2, 4, 5, 7, 9, 11];
const SHARP_ORDER = 'FCGDAEB';

// suffix, intervals above the root, cost against the plain triads
const QUALITIES: [string, number[], number][] = [
	['', [0, 4, 7], 0],
	['m', [0, 3, 7], 0],
	['7', [0, 4, 7, 10], 0.02],
	['maj7', [0, 4, 7, 11], 0.02],
	['m7', [0, 3, 7, 10], 0.02],
	['dim', [0, 3, 6], 0.05],
	['m7b5', [0, 3, 6, 10], 0.05],
	['sus4', [0, 5, 7], 0.1]
];

// in L:1/16 units
const DURATIONS = [48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];
const UNITS_PER_WHOLE = 16;
const UNITS_PER_QUARTER = 4;
const COMPOUND_BEAT = 6;
const COMPOUND_DENOMINATOR = 8;
const COMPOUND_GROUP = 3;
const QUADRUPLE_BEATS = 4;
const METER_DENOMINATORS = [2, 4, 8];
const MIN_METER_BEATS = 2;

const OCTAVE = 12;
const TREBLE_MIDDLE = 67; // G4
const MIDDLE_C_OCTAVE = 4; // C, uppercase in ABC; lowercase from the next octave
const OPENING_NOTES = 8;
const BARS_PER_LINE = 4;
const INTERLUDE_BARS = 2;

const VOICE_WEIGHT = 0.5;
const BASS_MIN_SPAN = 0.25;
const NON_CHORD_TONE = 0.6;
const MISSING_TONE_SHARE = 0.03;
const MISSING_TONE_COST = 0.15;
const BASS_ROOT_BONUS = 0.1;
const DIATONIC_BONUS = 0.04;
const NO_CHORD_SILENT = 0.3;
const NO_CHORD_SOUNDING = -0.5;
const CHANGE_STRONG = 0.25;
const CHANGE_WEAK = 0.45;

interface Key {
	tonic: number;
	minor: boolean;
	name: string;
	sf: number;
}

function makeKey(tonic: number, minor: boolean): Key {
	return {
		tonic,
		minor,
		name: (minor ? MINOR_NAMES : MAJOR_NAMES)[tonic],
		sf: (minor ? MINOR_SF : MAJOR_SF)[tonic]
	};
}

// accidental of each letter: +1, 0 or -1
function signature(sf: number): number[] {
	const alt = new Array<number>(LETTERS.length).fill(0);
	for (let i = 0; i < Math.abs(sf); i++) {
		const letter = sf > 0 ? SHARP_ORDER[i] : SHARP_ORDER[SHARP_ORDER.length - 1 - i];
		alt[LETTERS.indexOf(letter)] = Math.sign(sf);
	}
	return alt;
}

// the letter of the key signature, else the natural, else the sharp or
// flat of the key
function spell(pc: number, sig: number[], sf: number): [number, number] {
	let best: [number, number] = [0, 0];
	let bestRank = Infinity;
	for (let l = 0; l < LETTERS.length; l++)
		for (const a of [-1, 0, 1]) {
			if ((NATURAL[l] + a + PITCH_CLASSES) % PITCH_CLASSES !== pc) continue;
			const rank = sig[l] === a ? 0 : a === 0 ? 1 : a === (sf < 0 ? -1 : 1) ? 2 : 3;
			if (rank < bestRank) [best, bestRank] = [[l, a], rank];
		}
	return best;
}

function pcName(pc: number, key: Key): string {
	const [l, a] = spell(pc, signature(key.sf), key.sf);
	return LETTERS[l] + (a > 0 ? '#' : a < 0 ? 'b' : '');
}

function estimateKey(hist: number[]): Key {
	const corr = (profile: number[], tonic: number) => {
		const y = hist.map((_, pc) => profile[(pc - tonic + PITCH_CLASSES) % PITCH_CLASSES]);
		const mx = hist.reduce((s, v) => s + v, 0) / PITCH_CLASSES;
		const my = y.reduce((s, v) => s + v, 0) / PITCH_CLASSES;
		let num = 0;
		let dx = 0;
		let dy = 0;
		for (let i = 0; i < PITCH_CLASSES; i++) {
			num += (hist[i] - mx) * (y[i] - my);
			dx += (hist[i] - mx) ** 2;
			dy += (y[i] - my) ** 2;
		}
		return num / Math.sqrt(dx * dy || 1);
	};
	let best = makeKey(0, false);
	let bestR = -Infinity;
	for (let tonic = 0; tonic < PITCH_CLASSES; tonic++)
		for (const minor of [false, true]) {
			const r = corr(minor ? KK_MINOR : KK_MAJOR, tonic);
			if (r > bestR) [best, bestR] = [makeKey(tonic, minor), r];
		}
	return best;
}

function keyOf(notes: MidiNote[]): Key {
	const hist = new Array<number>(PITCH_CLASSES).fill(0);
	for (const n of notes) hist[n.pitch % PITCH_CLASSES] += n.off - n.on;
	return estimateKey(hist);
}

// highest note at each onset, cut at the next onset
function skyline(notes: MidiNote[]): MidiNote[] {
	const sorted = [...notes].sort((a, b) => a.on - b.on || b.pitch - a.pitch);
	const out: MidiNote[] = [];
	for (const n of sorted) {
		const last = out[out.length - 1];
		if (last && last.on === n.on) continue;
		if (last && last.off > n.on) last.off = n.on;
		out.push({ ...n });
	}
	return out;
}

function median(values: number[]): number {
	return [...values].sort((a, b) => a - b)[values.length >> 1];
}

// General MIDI families, eight programs each
const FAMILIES = [
	'Piano',
	'Chromatic percussion',
	'Organ',
	'Guitar',
	'Bass',
	'Strings',
	'Ensemble',
	'Brass',
	'Reed',
	'Pipe',
	'Synth lead',
	'Synth pad',
	'Synth effects',
	'Ethnic',
	'Percussive',
	'Sound effects'
];
const PROGRAMS_PER_FAMILY = 8;

export interface MidiTrack {
	part: number; // index in midi.parts
	name: string;
	instrument: string;
	notes: number;
	opening: string;
}

export function midiTracks(midi: MidiFile): MidiTrack[] {
	const all = midi.parts
		.filter((part) => part.channel !== DRUM_CHANNEL)
		.flatMap((part) => part.notes);
	if (!all.length) return [];
	const key = keyOf(all);
	const tracks: MidiTrack[] = [];
	midi.parts.forEach((part, i) => {
		if (part.channel === DRUM_CHANNEL) return;
		tracks.push({
			part: i,
			name: part.name || 'Track ' + (i + 1),
			instrument: FAMILIES[Math.floor(part.program / PROGRAMS_PER_FAMILY)],
			notes: part.notes.length,
			opening: skyline(part.notes)
				.slice(0, OPENING_NOTES)
				.map((n) => pcName(n.pitch % PITCH_CLASSES, key))
				.join(' ')
		});
	});
	return tracks;
}

interface Event {
	start: number; // in units of the bar
	len: number;
	pitch: number; // -1 for a rest
	tie: boolean;
}

export interface MidiToAbcOptions {
	vocal: number[]; // indices in midi.parts
	ins: number[];
	chords: number[];
}

export function midiToAbc(midi: MidiFile, options: MidiToAbcOptions): MidiScore {
	const unit = midi.tpq / UNITS_PER_QUARTER;
	let [num, den] = midi.meter;
	if (num < MIN_METER_BEATS || !METER_DENOMINATORS.includes(den)) [num, den] = DEFAULT_METER;
	const barLen = (num * UNITS_PER_WHOLE) / den;
	const melodic = midi.parts.filter((part) => part.channel !== DRUM_CHANNEL);
	if (!melodic.length) throw new Error('no melodic notes in this MIDI file');
	const pick = (indices: number[]) =>
		indices.map((i) => midi.parts[i]).filter((part) => part && part.channel !== DRUM_CHANNEL);
	const vocalParts = pick(options.vocal);
	const insParts = pick(options.ins);
	const harmonyParts = pick(options.chords);
	if (!vocalParts.length && !insParts.length) throw new Error('no track for Vocal or Ins');
	const allNotes = melodic.flatMap((part) => part.notes);
	const q = (tick: number) => Math.round(tick / unit);
	const startBar = Math.floor(q(Math.min(...allNotes.map((n) => n.on))) / barLen);
	const origin = startBar * barLen;
	const bars = Math.max(
		1,
		Math.ceil(q(Math.max(...allNotes.map((n) => n.off))) / barLen) - startBar
	);

	const voiceLine = (parts: MidiPart[]): MidiNote[] => {
		let line: MidiNote[] = [];
		for (const n of skyline(parts.flatMap((part) => part.notes))) {
			const on = q(n.on) - origin;
			const off = Math.max(on + 1, q(n.off) - origin);
			const last = line[line.length - 1];
			if (last && last.on === on) {
				last.pitch = Math.max(last.pitch, n.pitch);
				continue;
			}
			if (last && last.off > on) last.off = on;
			line.push({ pitch: n.pitch, on, off });
		}
		if (!line.length) return line;
		// the left hand of a two handed part shows through where the right one rests
		const middle = median(line.map((n) => n.pitch));
		line = line.filter((n) => n.pitch >= middle - OCTAVE);
		const shift = OCTAVE * Math.round((TREBLE_MIDDLE - middle) / OCTAVE);
		for (const n of line) n.pitch += shift;
		return line;
	};
	const vocal = voiceLine(vocalParts);
	const ins = voiceLine(insParts);

	const voiced = new Set([...vocalParts, ...insParts]);
	const key = keyOf(
		(harmonyParts.length ? harmonyParts : [...voiced]).flatMap((part) => part.notes)
	);
	const chords = harmonyParts.length
		? detectChords(harmonyParts, voiced, key, unit, origin, barLen, bars, num, den)
		: new Array<string | null>(bars * barLen).fill(null);
	const sections = sectionsOf(midi, [...vocal, ...ins], unit, origin, barLen, bars);
	const abc = writeAbc(vocal, ins, chords, sections, key, barLen, bars, num, den, midi.tempo);
	return { abc, key: key.name, bars };
}

// one chord per beat, or per dotted beat in compound meters; the result has
// one entry per unit, a chord where one starts and at every bar line
function detectChords(
	parts: MidiPart[],
	voiced: Set<MidiPart>,
	key: Key,
	unit: number,
	origin: number,
	barLen: number,
	bars: number,
	num: number,
	den: number
): (string | null)[] {
	const compound = den === COMPOUND_DENOMINATOR && num % COMPOUND_GROUP === 0;
	const slotLen = compound ? COMPOUND_BEAT : UNITS_PER_WHOLE / den;
	const perBar = Math.max(1, Math.round(barLen / slotLen));
	const slots = bars * perBar;
	const weights = Array.from({ length: slots }, () => new Array<number>(PITCH_CLASSES).fill(0));
	const bass = new Array<number>(slots).fill(Infinity);
	for (const part of parts)
		for (const n of part.notes) {
			const on = n.on / unit - origin;
			const off = n.off / unit - origin;
			const w = voiced.has(part) ? VOICE_WEIGHT : 1;
			for (let s = Math.max(0, Math.floor(on / slotLen)); s < slots && s * slotLen < off; s++) {
				const span = Math.min(off, (s + 1) * slotLen) - Math.max(on, s * slotLen);
				if (span <= 0) continue;
				weights[s][n.pitch % PITCH_CLASSES] += span * w;
				if (!voiced.has(part) && span >= slotLen * BASS_MIN_SPAN)
					bass[s] = Math.min(bass[s], n.pitch);
			}
		}

	const scale = key.minor ? MINOR_SCALE : MAJOR_SCALE;
	const inKey = (pc: number) => scale.includes((pc - key.tonic + PITCH_CLASSES) % PITCH_CLASSES);
	const labels: { root: number; quality: number; tones: Set<number> }[] = [];
	for (let root = 0; root < PITCH_CLASSES; root++)
		QUALITIES.forEach(([, intervals], quality) =>
			labels.push({
				root,
				quality,
				tones: new Set(intervals.map((i) => (root + i) % PITCH_CLASSES))
			})
		);
	const NONE = labels.length;
	const emit = (s: number, label: number) => {
		const w = weights[s];
		const total = w.reduce((a, b) => a + b, 0);
		if (label === NONE) return total === 0 ? NO_CHORD_SILENT : NO_CHORD_SOUNDING;
		if (total === 0) return 0;
		const { root, quality, tones } = labels[label];
		let score = 0;
		for (let pc = 0; pc < PITCH_CLASSES; pc++)
			score += (w[pc] / total) * (tones.has(pc) ? 1 : -NON_CHORD_TONE);
		for (const pc of tones) if (w[pc] / total < MISSING_TONE_SHARE) score -= MISSING_TONE_COST;
		if (bass[s] % PITCH_CLASSES === root) score += BASS_ROOT_BONUS;
		if ([...tones].every(inKey)) score += DIATONIC_BONUS;
		return score - QUALITIES[quality][2];
	};

	let prev = Array.from({ length: NONE + 1 }, (_, label) => emit(0, label));
	const back: Int16Array[] = [];
	for (let s = 1; s < slots; s++) {
		const strong =
			s % perBar === 0 || (perBar === QUADRUPLE_BEATS && s % perBar === QUADRUPLE_BEATS / 2);
		const change = strong ? CHANGE_STRONG : CHANGE_WEAK;
		let bestPrev = 0;
		for (let label = 1; label <= NONE; label++) if (prev[label] > prev[bestPrev]) bestPrev = label;
		const cur = new Array<number>(NONE + 1);
		const from = new Int16Array(NONE + 1);
		for (let label = 0; label <= NONE; label++) {
			const jump = prev[bestPrev] - change;
			from[label] = prev[label] >= jump ? label : bestPrev;
			cur[label] = Math.max(prev[label], jump) + emit(s, label);
		}
		back.push(from);
		prev = cur;
	}
	let label = 0;
	for (let i = 1; i <= NONE; i++) if (prev[i] > prev[label]) label = i;
	const path = new Array<number>(slots);
	for (let s = slots - 1; s >= 0; s--) {
		path[s] = label;
		if (s > 0) label = back[s - 1][label];
	}

	const out = new Array<string | null>(bars * barLen).fill(null);
	for (let s = 0; s < slots; s++) {
		if (path[s] === NONE || (s % perBar !== 0 && path[s] === path[s - 1])) continue;
		const { root, quality } = labels[path[s]];
		const at = Math.floor(s / perBar) * barLen + Math.round((s % perBar) * slotLen);
		out[at] = pcName(root, key) + QUALITIES[quality][0];
	}
	return out;
}

type Section = 'intro' | 'verse' | 'pre-chorus' | 'chorus' | 'bridge' | 'interlude' | 'outro';

const SECTION_MARKERS: [RegExp, Section][] = [
	[/pre.?chorus|pre.?refrain/i, 'pre-chorus'],
	[/chorus|refrain/i, 'chorus'],
	[/verse|couplet|strophe/i, 'verse'],
	[/bridge|pont/i, 'bridge'],
	[/intro/i, 'intro'],
	[/outro|ending|coda|fin\b/i, 'outro'],
	[/solo|interlude|break/i, 'interlude']
];

// from the markers that name a section, else intro and outro around the
// voices and interludes on their long rests
function sectionsOf(
	midi: MidiFile,
	line: MidiNote[],
	unit: number,
	origin: number,
	barLen: number,
	bars: number
): Section[] {
	const out = new Array<Section>(bars).fill('verse');
	const named = midi.markers.flatMap((m) => {
		const found = SECTION_MARKERS.find(([re]) => re.test(m.text));
		return found ? [{ bar: Math.round((m.tick / unit - origin) / barLen), section: found[1] }] : [];
	});
	if (named.length) {
		let current: Section = 'intro';
		for (let b = 0; b < bars; b++) {
			for (const m of named) if (m.bar === b) current = m.section;
			out[b] = current;
		}
		return out;
	}
	const played = new Array<boolean>(bars).fill(false);
	for (const n of line)
		for (let b = Math.floor(n.on / barLen); b < bars && b * barLen < n.off; b++) played[b] = true;
	const first = played.indexOf(true);
	const last = played.lastIndexOf(true);
	for (let b = 0; b < bars; b++) out[b] = b < first ? 'intro' : b > last ? 'outro' : 'verse';
	for (let b = first; b <= last; b++) {
		if (played[b]) continue;
		let e = b;
		while (e <= last && !played[e]) e++;
		if (e - b >= INTERLUDE_BARS) out.fill('interlude', b, e);
		b = e;
	}
	return out;
}

// a single unit is written with no number
const lengthText = (d: number) => (d === 1 ? '' : String(d));

function pieces(len: number): number[] {
	const out: number[] = [];
	for (const d of DURATIONS)
		while (len >= d) {
			out.push(d);
			len -= d;
		}
	return out;
}

function writeAbc(
	vocal: MidiNote[],
	ins: MidiNote[],
	chords: (string | null)[],
	sections: Section[],
	key: Key,
	barLen: number,
	bars: number,
	num: number,
	den: number,
	tempo: number
): string {
	const sig = signature(key.sf);
	const bpm = Math.round(MICROSECONDS_PER_MINUTE / tempo);

	// notes cut at the bar lines, and at the chord changes for the voice
	// that carries the chords
	const barEvents = (line: MidiNote[], atChords: boolean): Event[][] => {
		const out: Event[][] = [];
		let k = 0;
		for (let b = 0; b < bars; b++) {
			const bs = b * barLen;
			const cuts: number[] = [];
			if (atChords) for (let u = 1; u < barLen; u++) if (chords[bs + u]) cuts.push(u);
			const events: Event[] = [];
			let t = 0;
			while (k < line.length && line[k].off <= bs) k++;
			for (let j = k; j < line.length && line[j].on < bs + barLen; j++) {
				const n = line[j];
				const on = Math.max(n.on - bs, 0);
				const off = Math.min(n.off - bs, barLen);
				if (on > t) events.push({ start: t, len: on - t, pitch: -1, tie: false });
				events.push({ start: on, len: off - on, pitch: n.pitch, tie: n.off > bs + barLen });
				t = off;
			}
			if (t < barLen) events.push({ start: t, len: barLen - t, pitch: -1, tie: false });
			const cut: Event[] = [];
			for (const e of events) {
				let s = e.start;
				const end = e.start + e.len;
				for (const c of cuts) {
					if (c <= s || c >= end) continue;
					cut.push({ start: s, len: c - s, pitch: e.pitch, tie: e.pitch >= 0 });
					s = c;
				}
				cut.push({ start: s, len: end - s, pitch: e.pitch, tie: e.tie });
			}
			out.push(cut);
		}
		return out;
	};

	// accidentals hold to the end of the bar, per letter and octave
	const note = (pitch: number, state: Map<string, number>) => {
		const [l, a] = spell(pitch % PITCH_CLASSES, sig, key.sf);
		const octave = Math.round((pitch - NATURAL[l] - a) / OCTAVE) - 1;
		const id = l + ':' + octave;
		let mark = '';
		if (a !== (state.get(id) ?? sig[l])) {
			mark = a > 0 ? '^' : a < 0 ? '_' : '=';
			state.set(id, a);
		}
		const letter = LETTERS[l];
		return octave > MIDDLE_C_OCTAVE
			? mark + letter.toLowerCase() + "'".repeat(octave - MIDDLE_C_OCTAVE - 1)
			: mark + letter + ','.repeat(MIDDLE_C_OCTAVE - octave);
	};

	const writeBar = (events: Event[], b: number, withChords: boolean) => {
		const state = new Map<string, number>();
		let text = '';
		for (const e of events) {
			const chord = withChords ? chords[b * barLen + e.start] : null;
			if (chord) text += '"' + chord + '"';
			if (e.pitch < 0) {
				text += pieces(e.len)
					.map((d) => 'z' + lengthText(d))
					.join('');
				continue;
			}
			const n = note(e.pitch, state);
			text += pieces(e.len)
				.map((d) => n + lengthText(d))
				.join('-');
			if (e.tie) text += '-';
		}
		return /^(z\d*)+$/.test(text) ? 'Z' : text;
	};

	const vocalBars = barEvents(vocal, true);
	const insBars = barEvents(ins, false);
	const rests = (n: number) => (n > 1 ? 'Z' + n : 'Z') + '|';
	const voiceText = (group: number[], events: Event[][], withChords: boolean) => {
		const text = group.map((b) => writeBar(events[b], b, withChords)).join('|') + '|';
		return /^(Z\|)+$/.test(text) ? rests(group.length) : text;
	};
	let abc =
		`X:1\nT:\nM:${num}/${den}\nL:1/${UNITS_PER_WHOLE}\nQ:1/4=${bpm}\n` +
		'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n' +
		'V: Ins clef=treble name="Ins Melody" snm="Inst."\n' +
		`K:${key.name}\n`;
	for (let b = 0; b < bars; ) {
		let end = b;
		while (end < bars && sections[end] === sections[b]) end++;
		abc += `% ${sections[b]}\n`;
		for (let g = b; g < end; g += BARS_PER_LINE) {
			const group = Array.from({ length: Math.min(BARS_PER_LINE, end - g) }, (_, i) => g + i);
			abc += `V: Vocal\n${voiceText(group, vocalBars, true)}\n`;
			abc += `V: Ins\n${voiceText(group, insBars, false)}\n`;
		}
		b = end;
	}
	return abc;
}
