import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createMDX } from 'fumadocs-mdx/next';

const withMDX = createMDX();

// GitHub Pages serves the site under /<repo>. Set DOCS_BASE_PATH="" to serve it from the root.
const basePath = process.env.DOCS_BASE_PATH ?? '/keel';

/** @type {import('next').NextConfig} */
const config = {
  output: 'export',
  basePath,
  images: { unoptimized: true },
  env: { NEXT_PUBLIC_BASE_PATH: basePath },
  reactStrictMode: true,
  // Pages include code samples from ../docs/snippets, so the build root is the repository.
  turbopack: { root: path.join(path.dirname(fileURLToPath(import.meta.url)), '..') },
};

export default withMDX(config);
