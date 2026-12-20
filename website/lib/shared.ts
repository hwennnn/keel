import { createGetUrl } from 'fumadocs-core/source';

export const appName = 'Keel';
export const tagline =
  'A Python library that puts guardrails on an AI agent: spend caps, writes that happen once, permissions, approvals and a record of every run.';
export const docsRoute = '/docs';
export const docsImageRoute = '/og/docs';
export const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

export const gitConfig = {
  user: 'hwennnn',
  repo: 'keel',
  branch: 'main',
};

export const repoUrl = `https://github.com/${gitConfig.user}/${gitConfig.repo}`;

/** A file in the repository on GitHub, for links to source, tests and examples. */
export function repoFile(path: string): string {
  return `${repoUrl}/blob/${gitConfig.branch}/${path}`;
}

const getImageUrl = createGetUrl(docsImageRoute);

export function getPageImageUrl(page: { slugs: string[]; locale?: string }) {
  const segments = [...page.slugs, 'image.png'];

  return { segments, url: getImageUrl(segments, page.locale) };
}
