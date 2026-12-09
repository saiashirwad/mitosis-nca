import { svelte } from '@sveltejs/vite-plugin-svelte';
import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [typegpu(), svelte()],
});
