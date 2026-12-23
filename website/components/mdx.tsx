import type { ComponentProps } from 'react';
import { CodeBlock, Pre } from 'fumadocs-ui/components/codeblock';
import defaultMdxComponents from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import { Mermaid } from '@/components/mermaid';
import { RunAnimation } from '@/components/run-animation';
import {
  Accordion,
  AccordionGroup,
  CardGroup,
  Img,
  Info,
  Note,
  ResponseField,
  Step,
  Steps,
  Tab,
  Tabs,
  Tip,
  Warning,
} from '@/components/mintlify';
import { repoFile } from '@/lib/shared';

/**
 * A code block. A title that starts with a file of the repository links to that file, so a
 * reader who sees one part of it can open the whole: "docs/snippets/pending.py (the requests)".
 */
function Code({ title, children, ...props }: ComponentProps<'pre'>) {
  const [, file, part] = /^((?:docs\/snippets|examples)\/[\w./-]+)( \(.+\))?$/.exec(title ?? '') ?? [];
  const shown = file ? (
    <>
      <a href={repoFile(file)}>{file}</a>
      {part}
    </>
  ) : (
    title
  );
  return (
    <CodeBlock {...(props as ComponentProps<typeof CodeBlock>)} title={shown}>
      <Pre>{children}</Pre>
    </CodeBlock>
  );
}

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    pre: Code,
    img: Img,
    Img,
    Accordion,
    AccordionGroup,
    CardGroup,
    Info,
    Note,
    ResponseField,
    Step,
    Steps,
    Tab,
    Tabs,
    Tip,
    Warning,
    Mermaid,
    RunAnimation,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
