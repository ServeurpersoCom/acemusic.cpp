<script lang="ts">
	import { app } from '../lib/state.svelte.js';
	import SongCard from './SongCard.svelte';
	import LogCard from './LogCard.svelte';
</script>

<div class="song-list">
	{#each app.songs as song (song.created)}
		<SongCard {song} />
	{/each}
	<LogCard />
	<p class="model-credit">
		Model by <a href="https://acemusic.ai" target="_blank" rel="noopener">ACE Music</a>
	</p>
</div>

<style>
	.song-list {
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
		overflow-y: auto;
	}
	.model-credit {
		font-size: 0.75rem;
		color: var(--fg-dim);
		text-align: center;
	}
	.model-credit a {
		color: inherit;
	}
</style>
