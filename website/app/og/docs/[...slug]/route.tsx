import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { source } from '@/lib/source';
import { notFound } from 'next/navigation';
import { ImageResponse } from 'next/og';
import { wide } from '@/components/boat-paths';
import { KeelMark } from '@/components/keel-mark';
import { appName, getPageImageUrl } from '@/lib/shared';

export const revalidate = false;

// The title letter of the site. The image renderer cannot read the woff2 that next/font serves.
const font = readFile(path.join(process.cwd(), 'assets/besley-600.ttf'));
const size = { width: 1200, height: 630 };
const sea = 400; // where the waterline crosses the picture

const line = { stroke: '#12263e', strokeWidth: 2.4, strokeLinejoin: 'round' as const };

/** The boat of the home page in its day colours. */
function Boat() {
  const width = 1060;
  return (
    <svg
      width={width}
      height={(width * 730) / 1440}
      viewBox="0 0 1440 730"
      style={{ position: 'absolute', left: 168, top: sea - (width * 440) / 1440 }}
    >
      {[wide.jib, wide.main, wide.boom, wide.gaff, wide.sprit, wide.mast].map((d) => (
        <path key={d} d={d} fill="#fff" {...line} />
      ))}
      <path d={wide.pennant} fill="#12263e" />
      {wide.crates.map((crate) => (
        <path key={crate.face} d={crate.end + crate.face} fill="#fff" {...line} />
      ))}
      <path d={wide.stock} fill="#17304d" {...line} />
      <path d={wide.rudder} fill="#cf4030" {...line} />
      <path d={wide.topsides} fill="#17304d" {...line} />
      <path d={wide.bottom} fill="#cf4030" {...line} />
      <path d={wide.bottomShade} fill="#b23325" />
      <path d={wide.boot} fill="none" stroke="#f1f5f5" strokeWidth="4" />
      <path d={wide.keelEnd} fill="#7f1f16" {...line} />
      {wide.feet.map((d) => (
        <path key={d} d={d} fill="#7f1f16" {...line} />
      ))}
      {wide.faces.map((d) => (
        <path key={d} d={d} fill="#cf4030" {...line} />
      ))}
    </svg>
  );
}

export async function GET(_req: Request, { params }: RouteContext<'/og/docs/[...slug]'>) {
  const { slug } = await params;
  const page = source.getPage(slug.slice(0, -1));
  if (!page) notFound();

  // The docs' first page also stands for the site: the home page shows its image.
  const title = page.slugs.length ? page.data.title : 'Guardrails for AI agents';

  return new ImageResponse(
    (
      <div style={{ ...size, display: 'flex', background: '#f1f5f5', color: '#12263e' }}>
        <div
          style={{
            position: 'absolute',
            top: sea,
            width: size.width,
            height: size.height - sea,
            background: '#dae5ea',
            borderTop: '4px solid #12263e',
          }}
        />
        <Boat />
        <div style={{ position: 'absolute', left: 64, top: 52, width: 560, display: 'flex', fontSize: title.length > 30 ? 56 : 76, lineHeight: 1.05, letterSpacing: -2 }}>
          {title}
        </div>
        <div style={{ position: 'absolute', left: 64, top: sea + 28, width: 440, display: 'flex', fontSize: 21, lineHeight: 1.4 }}>
          {page.data.description}
        </div>
        <div style={{ position: 'absolute', left: 64, top: sea - 66, display: 'flex', alignItems: 'center', gap: 14, fontSize: 32 }}>
          <KeelMark size={46} />
          {appName}
        </div>
      </div>
    ),
    { ...size, fonts: [{ name: 'Besley', data: await font, weight: 600, style: 'normal' }] },
  );
}

export function generateStaticParams() {
  return source.getPages().map((page) => ({
    lang: page.locale,
    slug: getPageImageUrl(page).segments,
  }));
}
