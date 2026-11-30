import type { Metadata } from 'next';
import '@fontsource-variable/dm-sans';
import '@fontsource-variable/newsreader';
import './styles.css';

export const metadata: Metadata = {
  title: 'Document Workspace',
  description: 'Read, compare, and verify evidence from your documents.',
};

export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
