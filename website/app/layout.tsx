import type { Metadata } from 'next';
import { Besley, Libre_Franklin } from 'next/font/google';
import { Provider } from '@/components/provider';
import { appName, tagline } from '@/lib/shared';
import './global.css';

// Besley is a Clarendon, the letter of shipping bills and builders' plates; Libre Franklin is
// the plain one beside it. Both are under the SIL Open Font License and served from this site.
const display = Besley({ subsets: ['latin'], variable: '--font-display' });
const text = Libre_Franklin({ subsets: ['latin'], variable: '--font-text' });

export const metadata: Metadata = {
  metadataBase: new URL(process.env.DOCS_SITE_URL ?? 'https://hwennnn.github.io/keel/'),
  title: { default: `${appName}: guardrails for AI agents`, template: `%s · ${appName}` },
  description: tagline,
  // The home page's link preview. A docs page sets its own image.
  openGraph: {
    title: `${appName}: guardrails for AI agents`,
    description: tagline,
    url: '/',
    siteName: appName,
    type: 'website',
    images: '/og/docs/image.png',
  },
  twitter: { card: 'summary_large_image' },
};

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={`${text.variable} ${display.variable} ${text.className}`} suppressHydrationWarning>
      <body className="flex flex-col min-h-screen">
        <Provider>{children}</Provider>
      </body>
    </html>
  );
}
