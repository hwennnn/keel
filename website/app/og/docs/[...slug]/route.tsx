import { source } from '@/lib/source';
import { notFound } from 'next/navigation';
import { generateOGImage } from 'fumadocs-ui/og';
import { appName, getPageImageUrl } from '@/lib/shared';

export const revalidate = false;

const teal = 'rgb(45, 212, 191)';

/** The logo of the site's header. */
function Logo() {
  return (
    <svg width="56" height="56" viewBox="0 0 24 24">
      <rect x="1" y="1" width="22" height="22" rx="6" fill={teal} fillOpacity="0.14" />
      <path
        d="M6 15.5 Q12 20 18 15.5 M12 5v11.5 M8.5 8.5h7"
        fill="none"
        stroke={teal}
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export async function GET(_req: Request, { params }: RouteContext<'/og/docs/[...slug]'>) {
  const { slug } = await params;
  const page = source.getPage(slug.slice(0, -1));
  if (!page) notFound();

  return generateOGImage({
    // The docs' first page also stands for the site: the home page shows its image.
    title: page.slugs.length ? page.data.title : 'Guardrails for AI agents',
    description: page.data.description,
    site: appName,
    icon: <Logo />,
    primaryColor: 'rgba(45, 212, 191, 0.35)',
    primaryTextColor: teal,
  });
}

export function generateStaticParams() {
  return source.getPages().map((page) => ({
    lang: page.locale,
    slug: getPageImageUrl(page).segments,
  }));
}
