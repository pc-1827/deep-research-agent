/**
 * Agents occasionally write LaTeX ($\text{LiNi}_{0.8}...$). Only `$...$` spans that contain real
 * LaTeX syntax are treated as math, so currency such as "$5M and $10M" stays plain text.
 * remark-math runs with singleDollarTextMath=false, so those spans are promoted to `$$...$$`.
 */
const INLINE_DOLLAR = /(?<![\\$])\$(?!\$)([^$\n]{1,300}?)\$(?!\$)/g

export function prepareMath(markdown: string): string {
  return markdown.replace(INLINE_DOLLAR, (whole, body: string) =>
    /[\\^_{]/.test(body) ? `$$${body.trim()}$$` : whole,
  )
}
