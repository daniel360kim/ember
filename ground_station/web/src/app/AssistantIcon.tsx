import type { Icon } from "@studio/ui/icons";

/** A speech bubble on the 16 px grid of the other icons. */
export const AssistantIcon: Icon = ({ size = 16, ...props }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.3} strokeLinecap="round" strokeLinejoin="round" aria-hidden {...props}>
    <path d="M2.5 3h11v7.6H7.6l-3 2.6v-2.6H2.5zM5.3 5.7h5.4M5.3 7.9h3.4" />
  </svg>
);
