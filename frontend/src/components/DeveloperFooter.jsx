import React from 'react';
import { Mail, MessageCircle } from 'lucide-react';

const CONTACTS = [
  {
    label: 'chokseydev@gmail.com',
    href: 'mailto:chokseydev@gmail.com',
    kind: 'email',
  },
  {
    label: '+91 8989535387',
    href: 'https://wa.me/918989535387',
    kind: 'whatsapp',
  },
  {
    label: 'LinkedIn',
    href: 'https://www.linkedin.com/in/dev-choksey-337982322',
    kind: 'linkedin',
  },
  {
    label: '@im.____dev',
    href: 'https://www.instagram.com/im.____dev/',
    kind: 'instagram',
  },
  {
    label: 'GitHub',
    href: 'https://github.com/DevChoksey',
    kind: 'github',
  },
];

function BrandIcon({ kind }) {
  if (kind === 'email') return <Mail size={14} />;
  if (kind === 'whatsapp') return <MessageCircle size={14} />;
  if (kind === 'linkedin') {
    return (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77Z" />
      </svg>
    );
  }
  if (kind === 'instagram') {
    return (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <rect x="2" y="2" width="20" height="20" rx="5" ry="5" />
        <path d="M16 11.37A4 4 0 1 1 12.63 8 4 4 0 0 1 16 11.37z" />
        <line x1="17.5" y1="6.5" x2="17.51" y2="6.5" />
      </svg>
    );
  }
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.57.11.78-.25.78-.55v-1.95c-3.2.7-3.87-1.54-3.87-1.54-.52-1.33-1.28-1.68-1.28-1.68-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.02 1.76 2.69 1.25 3.35.96.1-.74.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.25.45-2.28 1.18-3.08-.12-.29-.51-1.46.11-3.04 0 0 .96-.31 3.16 1.18a10.96 10.96 0 0 1 5.75 0c2.2-1.49 3.16-1.18 3.16-1.18.62 1.58.23 2.75.11 3.04.73.8 1.18 1.83 1.18 3.08 0 4.41-2.69 5.39-5.26 5.67.41.36.79 1.06.79 2.14v3.18c0 .3.21.66.79.55A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
    </svg>
  );
}

export function DeveloperFooter() {
  return (
    <footer className="dev-footer">
      <div className="dev-footer-author">
        <span className="dev-footer-name">Built by Dev Choksey</span>
        <span className="dev-footer-tagline">AI/ML &amp; Full-Stack Developer</span>
      </div>
      <div className="dev-footer-links">
        {CONTACTS.map((c) => (
          <a
            key={c.kind}
            className="dev-link"
            href={c.href}
            target={c.kind === 'email' ? undefined : '_blank'}
            rel={c.kind === 'email' ? undefined : 'noopener noreferrer'}
          >
            <BrandIcon kind={c.kind} />
            <span>{c.label}</span>
          </a>
        ))}
      </div>
    </footer>
  );
}
