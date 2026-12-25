import type { Metadata } from 'next';
import Link from 'next/link';
import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { baseOptions } from '@/lib/layout.shared';

export const metadata: Metadata = { title: 'Page not found' };

// The export writes this page to 404.html, which GitHub Pages serves for an unknown address.
export default function NotFound() {
  return (
    <HomeLayout {...baseOptions()}>
      <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col items-center justify-center px-6 py-24 text-center">
        <h1 className="text-4xl font-semibold tracking-tight [font-family:var(--font-display),serif]">Page not found</h1>
        <p className="mt-4 text-fd-muted-foreground">
          There is no page at this address. It may have moved: look for it with the search above, or
          start from the docs.
        </p>
        <Link href="/docs" className="mt-8 font-medium text-fd-primary hover:underline">
          Go to the docs
        </Link>
      </main>
    </HomeLayout>
  );
}
