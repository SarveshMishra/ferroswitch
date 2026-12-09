import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  site: 'https://ferroswitch.bexiko.com',
  output: 'static',
  integrations: [
    starlight({
      title: 'ferroswitch',
      description:
        'High-performance, single-binary Rust AI gateway for multi-provider routing, failover, virtual keys, and zero-copy SSE streaming.',
      logo: {
        src: './src/assets/logo.svg',
        alt: 'ferroswitch logo',
      },
      social: {
        github: 'https://github.com/SarveshMishra/ferroswitch',
      },
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          items: [
            { label: 'Overview', slug: 'docs' },
            { label: 'Installation', slug: 'docs/getting-started/installation' },
            { label: 'Quickstart', slug: 'docs/getting-started/quickstart' },
          ],
        },
        {
          label: 'Core Concepts',
          items: [
            { label: 'Providers', slug: 'docs/concepts/providers' },
            { label: 'Failover & Key Selection', slug: 'docs/concepts/failover' },
            { label: 'MCP Gateway & Tool Routing', slug: 'docs/concepts/mcp' },
          ],
        },
        {
          label: 'Governance',
          items: [
            { label: 'Virtual Keys & Budgets', slug: 'docs/governance/virtual-keys' },
          ],
        },
        {
          label: 'Operations',
          items: [
            { label: 'Metrics & Tracing', slug: 'docs/operations/metrics' },
          ],
        },
      ],
    }),
  ],
  vite: {
    plugins: [tailwindcss()],
  },
});
