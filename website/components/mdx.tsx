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

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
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
