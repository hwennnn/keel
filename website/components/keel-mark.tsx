/**
 * The mark: a sail and a hull in ink, and under them the keel in red lead, twice as heavy as
 * in life. Every edge lies on a pixel at 16 px. app/icon.svg is the same drawing, and
 * app/apple-icon.png is made from it.
 */
export function KeelMark({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="12" fill="#e6eef1" />
      <path d="M40 4V28H10ZM4 32H61L52 44H12Z" fill="#12263e" />
      <path d="M18 44H46L41 60H18Z" fill="#cf4030" />
    </svg>
  );
}
