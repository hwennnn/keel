#!/usr/bin/env node
/**
 * Print a Mintlify docs.json built from the Fumadocs meta.json files.
 *
 *   node scripts/to-mintlify.mjs > ../mintlify/docs.json
 *
 * The pages themselves move as they are: .mdx files with title and description
 * frontmatter, using Mintlify's component names (see components/mintlify.tsx).
 * Two things still need a hand pass after the move:
 *   - <include cwd ...> tags become Mintlify snippets (or the code pasted in).
 *   - Code-block titles: Fumadocs uses ```python title="x.py", Mintlify ```python x.py.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'content', 'docs');

function readMeta(dir) {
  const file = path.join(dir, 'meta.json');
  return existsSync(file) ? JSON.parse(readFileSync(file, 'utf-8')) : {};
}

function titleOf(dir, name) {
  return readMeta(dir).title ?? name.replace(/-/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
}

/** The entries of one folder in meta.json order; "..." expands to the rest, alphabetically. */
function entries(dir) {
  const all = readdirSync(dir, { withFileTypes: true })
    .filter((e) => e.isDirectory() || e.name.endsWith('.mdx'))
    .map((e) => e.name.replace(/\.mdx$/, ''));
  const listed = (readMeta(dir).pages ?? ['...']).filter(
    (p) => !p.startsWith('---') && !p.startsWith('['), // separators and external links
  );
  const named = new Set(listed.filter((p) => p !== '...'));
  return listed.flatMap((p) => (p === '...' ? all.filter((n) => !named.has(n)).sort() : [p]));
}

function pages(dir, prefix) {
  return entries(dir).map((name) => {
    const sub = path.join(dir, name);
    const slug = prefix ? `${prefix}/${name}` : name;
    if (existsSync(sub) && statSync(sub).isDirectory()) {
      return { group: titleOf(sub, name), pages: pages(sub, slug) };
    }
    return slug;
  });
}

// Mintlify wants every page inside a group: top-level pages share one group.
const groups = [];
let loose = [];
for (const item of pages(root, '')) {
  if (typeof item === 'string') {
    loose.push(item);
    continue;
  }
  if (loose.length) groups.push({ group: 'Introduction', pages: loose });
  loose = [];
  groups.push(item);
}
if (loose.length) groups.push({ group: 'Introduction', pages: loose });

const docs = {
  $schema: 'https://mintlify.com/docs.json',
  theme: 'mint',
  name: 'Keel',
  colors: { primary: '#0f766e', light: '#2dd4bf', dark: '#0f766e' },
  navigation: { groups },
  navbar: {
    links: [{ label: 'GitHub', href: 'https://github.com/hwennnn/keel' }],
  },
};

process.stdout.write(`${JSON.stringify(docs, null, 2)}\n`);
