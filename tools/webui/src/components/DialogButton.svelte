<script lang="ts">
	import type { Snippet } from 'svelte';

	let {
		onclick,
		disabled = false,
		children
	}: {
		onclick: (e: MouseEvent) => void;
		disabled?: boolean;
		children: Snippet;
	} = $props();
</script>

<button type="button" {onclick} {disabled}>{@render children()}</button>

<style>
	button {
		background: var(--bg-btn);
		border: none;
		cursor: pointer;
		padding: 0.2rem 0.6rem;
		color: var(--fg);
		font-size: 0.8rem;
		border-radius: 3px;
	}
	button:hover:enabled {
		background: var(--bg-btn-hover);
	}
	button:disabled {
		opacity: 0.5;
		cursor: default;
	}
</style>
