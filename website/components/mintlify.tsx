/**
 * Components named and shaped like Mintlify's, rendered with Fumadocs.
 *
 * Content under content/docs uses only these names (plus Card, Cards and
 * ```mermaid fences), so a move to Mintlify needs no change to the JSX in pages.
 */
import { Children, cloneElement, isValidElement, type ComponentProps, type ReactNode } from 'react';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { Accordion as FAccordion, Accordions } from 'fumadocs-ui/components/accordion';
import { Callout } from 'fumadocs-ui/components/callout';
import { Cards } from 'fumadocs-ui/components/card';
import { Step as FStep, Steps as FSteps } from 'fumadocs-ui/components/steps';
import { Tab as FTab, Tabs as FTabs } from 'fumadocs-ui/components/tabs';
import { basePath } from '@/lib/shared';

type Children = { children?: ReactNode };

export function CardGroup({ children }: Children & { cols?: number }) {
  return <Cards>{children}</Cards>;
}

export function Note({ children }: Children) {
  return <Callout type="info">{children}</Callout>;
}

export function Info({ children }: Children) {
  return <Callout type="info">{children}</Callout>;
}

export function Tip({ children }: Children) {
  return <Callout type="idea">{children}</Callout>;
}

export function Warning({ children }: Children) {
  return <Callout type="warning">{children}</Callout>;
}

export function Steps({ children }: Children) {
  return <FSteps>{children}</FSteps>;
}

/** `id` makes the step a link target, as in Mintlify. */
export function Step({ title, id, children }: Children & { title?: string; id?: string }) {
  return (
    <FStep>
      {title ? (
        <h3 id={id} className="keel-step-title scroll-m-28">
          {title}
        </h3>
      ) : null}
      {children}
    </FStep>
  );
}

/** `<Tabs><Tab title="pip">…</Tab></Tabs>`, as in Mintlify. */
export function Tabs({ children }: Children) {
  const titles: string[] = [];
  Children.forEach(children, (child) => {
    if (isValidElement<{ title?: string }>(child) && child.props.title) titles.push(child.props.title);
  });
  return <FTabs items={titles}>{children}</FTabs>;
}

export function Tab({ title, children }: Children & { title: string }) {
  return <FTab value={title}>{children}</FTab>;
}

export function AccordionGroup({ children }: Children) {
  const items = Children.map(children, (child) =>
    isValidElement<{ grouped?: boolean }>(child) ? cloneElement(child, { grouped: true }) : child,
  );
  return <Accordions>{items}</Accordions>;
}

/** Mintlify allows a lone <Accordion>; Fumadocs needs a group around it. */
export function Accordion({
  title,
  grouped,
  children,
}: Children & { title: string; grouped?: boolean }) {
  const item = <FAccordion title={title}>{children}</FAccordion>;
  return grouped ? item : <Accordions>{item}</Accordions>;
}

/** One documented field: a parameter, an attribute, or a key. */
export function ResponseField({
  name,
  type,
  default: fallback,
  required,
  children,
}: Children & { name: string; type?: string; default?: string; required?: boolean }) {
  return (
    <div className="keel-field">
      <div className="keel-field-head">
        <code className="keel-field-name">{name}</code>
        {type ? <span className="keel-field-type">{type}</span> : null}
        {required ? <span className="keel-field-required">required</span> : null}
        {fallback !== undefined ? (
          <span className="keel-field-default">
            default <code>{fallback}</code>
          </span>
        ) : null}
      </div>
      <div className="keel-field-body">{children}</div>
    </div>
  );
}

/**
 * A Markdown image. An SVG under /img is inlined at build time so its CSS follows the
 * site's light and dark theme; anything else is a plain <img> under the base path.
 */
export function Img({ src, alt, ...props }: ComponentProps<'img'>) {
  if (typeof src === 'string' && src.startsWith('/img/') && src.endsWith('.svg')) {
    const markup = readFileSync(path.join(process.cwd(), 'public', src), 'utf-8');
    return (
      <span className="keel-figure not-prose" role="figure" aria-label={alt}>
        <span dangerouslySetInnerHTML={{ __html: markup }} />
      </span>
    );
  }
  const url = typeof src === 'string' && src.startsWith('/') ? `${basePath}${src}` : src;
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={url} alt={alt} {...props} />;
}
