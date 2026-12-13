// the example prompts bundled at build time: the 200 captions and lyrics the
// release ships (acemusic/data/examples.json of ACE-Music/ACE-Music-V1-Flash,
// Apache-2.0), each with its language, its family and its style.

import type { AceRequest } from './types.js';
interface Example {
	language: string;
	family: string;
	style: string;
	caption: string;
	lyrics: string;
}

const modules = import.meta.glob('../../example/examples.json', { eager: true });

const examples: Example[] = Object.values(modules).flatMap(
	(m: unknown) => (m as { default: Example[] }).default
);

// pick a random example: its family and style name the song like an imported
// file does, the caption and the lyrics are the request
export function example(): { title: string; request: AceRequest } {
	const ex = examples[Math.floor(Math.random() * examples.length)];
	return {
		title: `${ex.family} · ${ex.style}`,
		request: {
			caption: ex.caption,
			lyrics: ex.lyrics,
			plan_sampling: {},
			abc_sampling: {},
			music_sampling: {}
		}
	};
}
