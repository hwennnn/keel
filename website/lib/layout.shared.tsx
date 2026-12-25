import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';
import { KeelMark } from '@/components/keel-mark';
import { appName, repoUrl } from './shared';

export function baseOptions(): BaseLayoutProps {
  return {
    nav: {
      title: (
        <span className="keel-name">
          <KeelMark size={26} />
          {appName}
        </span>
      ),
    },
    links: [
      { text: 'Docs', url: '/docs', active: 'nested-url' },
      { text: 'Quickstart', url: '/docs/getting-started/quickstart' },
    ],
    githubUrl: repoUrl,
  };
}
