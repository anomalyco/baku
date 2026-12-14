// src/content.js: every string and every link of the page, in ONE object.
// Change something here, then run `bun src/ui/bake.js` (or `node src/ui/bake.js`): it writes the same strings into index.html, so that the page is
// complete without JavaScript too. (With JavaScript the page also takes them from here when it loads.) Nothing else on the page is text.
export const CONTENT = {
  name: 'Baku',
  tagline: 'Agents write Psychoscript. Blender does the rest.',
  description: 'No add-on, no arbitrary Python: agents get a confined language, exact rollback and snapshots in a headless Blender that stays warm.',
  install: 'curl -fsSL https://anoma.ly/release/baku/cli/stable/install | sh',
  copy: { idle: 'copy', done: 'copied', announce: 'Copied', label: 'Copy the install command' },
  installLabel: 'Install command',
  downloadsLink: 'Downloads',
  downloadsHeading: 'Install and downloads',
  downloads: {
    linux: { label: 'Linux x86_64', href: 'https://anoma.ly/release/baku/cli/stable/linux-x64' },
    mac: { label: 'macOS Apple Silicon', href: 'https://anoma.ly/release/baku/cli/stable/darwin-arm64' },
    windows: { label: 'Windows x86_64', href: 'https://anoma.ly/release/baku/cli/stable/windows-x64' },
    source: { label: 'Source on GitHub', href: 'https://github.com/anomalyco/baku' },
  },
  footer: {
    trademark: 'Blender is a registered trademark of the Blender Foundation. Baku is an independent project.',
    psychoscript: { label: 'Psychoscript', href: 'https://psychoscript.com' },
  },
};
