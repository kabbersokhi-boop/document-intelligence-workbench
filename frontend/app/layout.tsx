import type { Metadata } from 'next';
import '@fontsource-variable/dm-sans';
import '@fontsource-variable/newsreader';
import './styles.css';

export const metadata: Metadata = {
  title: 'Document Intelligence Workbench',
  description: 'Document Intelligence Workbench helps you read, compare, and verify evidence from your documents.',
};

export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
