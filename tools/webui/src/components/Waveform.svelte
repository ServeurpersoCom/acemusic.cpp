<script lang="ts">
	import { onMount, tick as svelteTick } from 'svelte';
	import { untrack } from 'svelte';
	import { WAVEFORM_HEIGHT, WAVEFORM_BINS, STREAM_TAIL_S } from '../lib/config.js';
	import { app } from '../lib/state.svelte.js';
	import { putSong } from '../lib/db.js';
	import type { Song } from '../lib/types.js';
	import {
		getContext,
		registerPlaying,
		unregisterPlaying,
		findSyncPosition,
		playingCount,
		wholeFile
	} from '../lib/audio.js';

	let {
		song,
		playing = $bindable(false),
		time = $bindable(0),
		dur = $bindable(0),
		selectable = false,
		rangeStart = $bindable(0),
		rangeEnd = $bindable(0)
	}: {
		song: Song;
		playing: boolean;
		time: number;
		dur: number;
		selectable?: boolean;
		rangeStart?: number;
		rangeEnd?: number;
	} = $props();

	let canvas: HTMLCanvasElement;
	let peaks: Float32Array = new Float32Array();
	let raf = 0;
	let cw = 0;
	let ch = 0;

	// Web Audio API
	let actx: AudioContext | null = null;
	let gain: GainNode | null = null;
	let decoded: AudioBuffer | null = null;
	let source: AudioBufferSourceNode | null = null;
	let playAt = 0;
	let playOffset = 0;
	let playingId = -1;

	// a track that still renders: the audio grows under the playback.
	// ready: seconds of the decoded audio that may play. next: the source
	// that takes over when the playing one ends. starved: the playback
	// reached the end of what is decoded and waits for more.
	let ready = 0;
	let sourceEnd = 0;
	let next: AudioBufferSourceNode | null = null;
	let nextEnd = 0;
	let starved = false;

	// pointer state
	let dragging = false;
	let dragEdge: 'lo' | 'hi' | 'new' = 'new';
	let anchor = -1;

	onMount(() => {
		cw = WAVEFORM_BINS;
		ch = WAVEFORM_HEIGHT;
		canvas.width = cw;
		canvas.height = ch;

		actx = getContext();
		gain = actx.createGain();
		gain.gain.value = untrack(() => app.volume);
		gain.connect(actx.destination);

		// peaks cache hit: draw from the cached array before the decode lands
		if (song.peaks) {
			peaks = song.peaks;
			dur = song.duration;
			draw();
		}

		canvas.addEventListener('touchstart', preventTouch, { passive: false });
		canvas.addEventListener('touchmove', preventTouch, { passive: false });

		return () => {
			stopPlayback();
			cancelLoop();
			canvas.removeEventListener('touchstart', preventTouch);
			canvas.removeEventListener('touchmove', preventTouch);
		};
	});

	function preventTouch(e: TouchEvent) {
		e.preventDefault();
	}

	// redraw when theme or selectable state changes
	$effect(() => {
		app.dark;
		selectable;
		svelteTick().then(() => {
			if (peaks.length > 0) draw();
		});
	});

	// redraw when range changes from external source (field input)
	$effect(() => {
		rangeStart;
		rangeEnd;
		if (peaks.length > 0) draw();
	});

	// decode the audio, again every time a track that renders grows
	$effect(() => {
		const audio = song.audio;
		const rendering = song.rendering;
		let stale = false;
		audio
			.arrayBuffer()
			.then((buf) => getContext().decodeAudioData(wholeFile(buf)))
			.then((buf) => {
				if (!stale) land(buf, rendering);
			})
			.catch(() => {});
		return () => {
			stale = true;
		};
	});

	// rendering: the length the plan of a growing track announces, undefined
	// for a whole song
	function land(buf: AudioBuffer, rendering: number | undefined) {
		const growing = rendering !== undefined;
		decoded = buf;
		ready = growing ? Math.max(0, buf.duration - STREAM_TAIL_S) : buf.duration;
		dur = growing ? Math.max(rendering, buf.duration) : buf.duration;
		if (growing) {
			peaks = computePeaks(buf, WAVEFORM_BINS, ready, dur);
		} else if (!song.peaks) {
			song.peaks = computePeaks(buf, WAVEFORM_BINS, ready, dur);
			song.duration = buf.duration;
			if (song.id != null) putSong($state.snapshot(song));
			peaks = song.peaks;
		} else {
			peaks = song.peaks;
		}
		draw();
		if (untrack(() => playing)) extendPlayback();
	}

	// play/pause
	$effect(() => {
		const wantPlay = playing;
		if (!decoded || !actx) return;
		if (wantPlay) {
			if (actx.state === 'suspended') actx.resume();
			const syncPos = findSyncPosition(dur, playingId);
			if (syncPos >= 0) {
				// schedule start 10ms in the future, compensate offset so both
				// tracks play the same sample at the same audio frame
				const now = actx.currentTime;
				const delta = 0.01;
				startPlayback(syncPos + delta, now + delta);
			} else {
				startPlayback(untrack(() => time));
			}
			startLoop();
		} else {
			stopPlayback();
			cancelLoop();
		}
	});

	// numBins peaks over `span` seconds, of which the first `seconds` are
	// read from the buffer
	function computePeaks(
		buf: AudioBuffer,
		numBins: number,
		seconds: number,
		span: number
	): Float32Array {
		const raw = buf.getChannelData(0);
		const binSize = (span * buf.sampleRate) / numBins;
		const samples = Math.min(raw.length, Math.floor(seconds * buf.sampleRate));
		const out = new Float32Array(numBins);
		for (let i = 0; i < numBins; i++) {
			let max = 0;
			const start = Math.floor(i * binSize);
			const end = Math.min(Math.floor((i + 1) * binSize), samples);
			for (let j = start; j < end; j++) {
				const v = raw[j] < 0 ? -raw[j] : raw[j];
				if (v > max) max = v;
			}
			out[i] = max;
		}
		return out;
	}

	function currentTime(): number {
		if (!actx || !source) return time;
		return playOffset + (actx.currentTime - playAt);
	}

	// A source that plays the decoded audio from `offset` to the end of what
	// may play, starting at `when`. Null when nothing may play from there.
	function schedule(offset: number, when: number): AudioBufferSourceNode | null {
		if (!actx || !decoded || !gain || ready <= offset) return null;
		const s = actx.createBufferSource();
		s.buffer = decoded;
		s.connect(gain);
		s.onended = () => ended(s);
		s.start(when, offset, ready - offset);
		return s;
	}

	// The playing source reached its end: the next one took over at the same
	// sample, or the playback waits for a track that still renders, or the
	// song is over
	function ended(s: AudioBufferSourceNode) {
		if (source !== s) return;
		const end = sourceEnd;
		source = next;
		sourceEnd = nextEnd;
		next = null;
		if (source) return;
		if (song.rendering !== undefined) {
			starved = true;
			time = end;
			cancelLoop();
			draw();
			return;
		}
		playing = false;
		time = 0;
		if (playingId >= 0) {
			unregisterPlaying(playingId);
			playingId = -1;
		}
		draw();
	}

	function startPlayback(offset: number, when?: number) {
		stopPlayback();
		if (!actx) return;
		playOffset = offset;
		playAt = when ?? actx.currentTime;
		source = schedule(offset, playAt);
		sourceEnd = ready;
		if (!source) {
			if (song.rendering !== undefined) {
				starved = true;
				time = offset;
			} else {
				playing = false;
				time = 0;
			}
			return;
		}
		playingId = registerPlaying(dur, currentTime);
	}

	// More audio decoded under the playback: resume a starved one, or line up
	// the source that continues the playing one from the sample where it ends
	function extendPlayback() {
		if (starved) {
			startPlayback(time);
			startLoop();
			return;
		}
		if (!source) return;
		dropNext();
		next = schedule(sourceEnd, playAt + (sourceEnd - playOffset));
		nextEnd = ready;
	}

	function dropNext() {
		if (!next) return;
		next.onended = null;
		try {
			next.stop();
		} catch {}
		next = null;
	}

	function stopPlayback() {
		starved = false;
		dropNext();
		if (playingId >= 0) {
			unregisterPlaying(playingId);
			playingId = -1;
		}
		if (source) {
			source.onended = null;
			try {
				source.stop();
			} catch {}
			source = null;
		}
	}

	// draw: red (range) > green (played) > gray, the range shown while the
	// waveform is selectable
	// cursors: red at range edges, green at playhead (on top)
	function draw() {
		if (!canvas || peaks.length === 0) return;
		const ctx = canvas.getContext('2d');
		if (!ctx) return;

		const style = getComputedStyle(canvas);
		const colorDim = style.getPropertyValue('--waveform-dim').trim() || '#555';
		const colorPlay = style.getPropertyValue('--waveform-play').trim() || '#2ed573';
		const colorRange = style.getPropertyValue('--waveform-range').trim() || '#ff6b6b';

		const progress = dur > 0 ? currentTime() / dur : 0;
		const mid = ch / 2;
		const barW = cw / peaks.length;
		const hasRange = selectable && rangeEnd > rangeStart && dur > 0;
		const rA = hasRange ? Math.max(0, rangeStart / dur) : 0;
		const rB = hasRange ? Math.min(1, rangeEnd / dur) : 0;

		ctx.clearRect(0, 0, cw, ch);

		for (let i = 0; i < peaks.length; i++) {
			const frac = i / peaks.length;
			const x = i * barW;
			const barH = peaks[i] * mid * 0.9;
			if (hasRange && frac >= rA && frac < rB) {
				ctx.fillStyle = colorRange;
			} else if (frac <= progress) {
				ctx.fillStyle = colorPlay;
			} else {
				ctx.fillStyle = colorDim;
			}
			ctx.fillRect(x, mid - barH, Math.max(1, barW - 0.5), barH * 2);
		}

		if (hasRange) {
			ctx.fillStyle = colorRange;
			ctx.fillRect(rA * cw - 2, 0, 4, ch);
			ctx.fillRect(rB * cw - 2, 0, 4, ch);
		}

		if (progress > 0 && progress < 1) {
			ctx.fillStyle = colorPlay;
			ctx.fillRect(progress * cw - 2, 0, 4, ch);
		}
	}

	// loop logic lives here: when playhead passes rangeEnd of a selectable
	// waveform, restart at rangeStart
	function tick() {
		if (!source) return;
		if (gain) gain.gain.value = app.volume / Math.sqrt(playingCount());
		const t = currentTime();
		if (t >= dur) {
			stopPlayback();
			playing = false;
			time = 0;
			draw();
			return;
		}
		if (selectable && rangeEnd > rangeStart && t >= rangeEnd) {
			startPlayback(Math.max(0, rangeStart));
		}
		time = currentTime();
		draw();
		raf = requestAnimationFrame(tick);
	}

	function startLoop() {
		cancelLoop();
		raf = requestAnimationFrame(tick);
	}

	function cancelLoop() {
		if (raf) {
			cancelAnimationFrame(raf);
			raf = 0;
		}
	}

	function xToNorm(clientX: number): number {
		if (!canvas) return 0;
		const rect = canvas.getBoundingClientRect();
		return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
	}

	function seekTo(norm: number) {
		if (dur <= 0) return;
		time = norm * dur;
		if (source) startPlayback(time);
		draw();
	}

	function onPointerDown(e: PointerEvent) {
		dragging = true;
		canvas.setPointerCapture(e.pointerId);
		if (selectable) {
			const pos = xToNorm(e.clientX);
			const cur = pos * dur;
			// snap closest edge to mouse, or start new range
			if (rangeEnd > rangeStart && dur > 0) {
				const dLo = Math.abs(pos - rangeStart / dur);
				const dHi = Math.abs(pos - rangeEnd / dur);
				if (dLo <= dHi) {
					dragEdge = 'lo';
					rangeStart = cur;
				} else {
					dragEdge = 'hi';
					rangeEnd = cur;
				}
			} else {
				dragEdge = 'new';
				anchor = pos;
				rangeStart = cur;
				rangeEnd = cur;
			}
			draw();
		} else {
			seekTo(xToNorm(e.clientX));
		}
	}

	function onPointerMove(e: PointerEvent) {
		if (!dragging) return;
		if (selectable) {
			const cur = xToNorm(e.clientX) * dur;
			if (dragEdge === 'lo') {
				rangeStart = cur;
			} else if (dragEdge === 'hi') {
				rangeEnd = cur;
			} else {
				rangeStart = Math.min(anchor * dur, cur);
				rangeEnd = Math.max(anchor * dur, cur);
			}
			// swap edges when crossing
			if (rangeStart > rangeEnd) {
				const tmp = rangeStart;
				rangeStart = rangeEnd;
				rangeEnd = tmp;
				dragEdge = dragEdge === 'lo' ? 'hi' : 'lo';
			}
			draw();
		} else {
			seekTo(xToNorm(e.clientX));
		}
	}

	function onPointerUp() {
		dragging = false;
	}
</script>

<!-- svelte-ignore a11y_no_static_element_interactions -->
<canvas
	bind:this={canvas}
	class="waveform"
	onpointerdown={onPointerDown}
	onpointermove={onPointerMove}
	onpointerup={onPointerUp}
></canvas>

<style>
	.waveform {
		width: 100%;
		height: var(--waveform-h, 64px);
		cursor: pointer;
		border-radius: 2px;
		touch-action: none;
		user-select: none;
		-webkit-user-select: none;
	}
</style>
