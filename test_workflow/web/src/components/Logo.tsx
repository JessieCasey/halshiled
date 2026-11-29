/** A shield with a proofreader's check: the product's one mark. */
export function Logo({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden>
      <path d="M12 2.4 20 5.3v6.1c0 4.8-3.4 8.4-8 10.2-4.6-1.8-8-5.4-8-10.2V5.3z" fill="var(--ink)" />
      <path d="m8.3 12.1 2.6 2.6 4.8-5" stroke="var(--paper)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
