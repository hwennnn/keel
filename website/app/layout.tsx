import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import { Provider } from '@/components/provider';
import { appName, tagline } from '@/lib/shared';
import './global.css';

const inter = Inter({
  subsets: ['latin'],
});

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
    <html lang="en" className={inter.className} suppressHydrationWarning>
      <body className="flex flex-col min-h-screen">
        <Provider>{children}</Provider>
      </body>
    </html>
  );
}
