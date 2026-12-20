import { llms, loader } from 'fumadocs-core/source';
import { docsRoute } from './shared';
import { defineDocs } from 'fumadocs-mdx/macro';
import { applyMdxPreset } from 'fumadocs-mdx/config';
import { metaSchema, pageSchema } from 'fumadocs-core/source/schema';
import { rehypeCodeDefaultOptions } from 'fumadocs-core/mdx-plugins/rehype-code';
import { remarkMdxMermaid } from 'fumadocs-core/mdx-plugins/remark-mdx-mermaid';
import { transformerMetaHighlight } from '@shikijs/transformers';

const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: pageSchema,
    mdxOptions: applyMdxPreset({
      // ```mermaid fences render through the <Mermaid> client component.
      remarkPlugins: (plugins) => [...plugins, remarkMdxMermaid],
      // Images stay plain `/img/...` paths, as Mintlify expects; components/mintlify.tsx resolves them.
      remarkImageOptions: false,
      rehypeCodeOptions: {
        ...rehypeCodeDefaultOptions,
        // `{3-5}` after the language highlights those lines, so snippet files stay free of markers.
        transformers: [...(rehypeCodeDefaultOptions.transformers ?? []), transformerMetaHighlight()],
      },
    }),
  },
  meta: {
    schema: metaSchema,
  },
});

export const source = loader({
  baseUrl: docsRoute,
  source: docs.toFumadocsSource(),
  plugins: [],
});

export const docsLlms = llms(source, {
  renderPage: async (page) => `# ${page.data.title} (${page.url})

${await page.data.getText('processed')}`,
  // link to the files under `/llms.mdx`
  renderUrl: (item) => (/^\/.*\.(md|txt)$/.test(item.url) ? `/llms.mdx${item.url}` : item.url),
});
