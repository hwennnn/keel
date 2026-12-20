'use client';

import { useTheme } from 'next-themes';
import { useEffect, useId, useState } from 'react';

// Mermaid's dark theme paints notes and edge labels mid-grey, which reads as a smudge on the
// figure card. These keep them on the card's own surface, with the site's text colour.
const darkSurfaces = {
  edgeLabelBackground: '#1c1c1c',
  noteBkgColor: '#262626',
  noteBorderColor: '#404040',
  noteTextColor: '#e5e5e5',
  labelBoxBkgColor: '#262626',
};

/** Render a Mermaid chart in the browser, in the site's current light or dark theme. */
export function Mermaid({ chart }: { chart: string }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, '');
  const { resolvedTheme } = useTheme();
  const [svg, setSvg] = useState<string>('');

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const { default: mermaid } = await import('mermaid');
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        fontFamily: 'inherit',
        theme: resolvedTheme === 'dark' ? 'dark' : 'neutral',
        themeVariables: resolvedTheme === 'dark' ? darkSurfaces : undefined,
      });
      const { svg } = await mermaid.render(`mermaid-${id}-${resolvedTheme ?? 'light'}`, chart);
      if (!cancelled) setSvg(svg);
    })();
    return () => {
      cancelled = true;
    };
  }, [chart, id, resolvedTheme]);

  return (
    <figure className="keel-mermaid not-prose" aria-label="Diagram">
      {svg ? (
        <div dangerouslySetInnerHTML={{ __html: svg }} />
      ) : (
        <pre className="text-xs text-fd-muted-foreground">{chart}</pre>
      )}
    </figure>
  );
}
