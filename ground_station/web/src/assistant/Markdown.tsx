import { Fragment, memo, useMemo } from "react";
import { tip } from "@studio/ui";
import styles from "./markdown.module.css";
import { parseMarkdown, parseSpans, type Block, type Span } from "./markdown";

/** An answer of the model. Nothing in it can become HTML of the page. */
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  return (
    <div className={styles.markdown}>
      <Blocks blocks={blocks} />
    </div>
  );
});

/** Emphasis, code and links in a single line of text. */
export const Inline = ({ text }: { text: string }) => <Spans spans={parseSpans(text)} />;

// Blocks only ever grow at the end, so their place is a good key.
const Blocks = ({ blocks }: { blocks: readonly Block[] }) => blocks.map((block, i) => <OneBlock key={i} block={block} />);

function OneBlock({ block }: { block: Block }) {
  switch (block.kind) {
    case "paragraph":
      return (
        <p>
          <Inline text={block.text} />
        </p>
      );
    case "heading":
      return (
        <p role="heading" aria-level={Math.min(block.level + 2, 6)} className={styles.heading} data-large={block.level < 3 || undefined}>
          <Inline text={block.text} />
        </p>
      );
    case "code":
      return <pre tabIndex={0}>{block.text}</pre>;
    case "quote":
      return (
        <blockquote>
          <Blocks blocks={block.blocks} />
        </blockquote>
      );
    case "rule":
      return <hr />;
    case "list": {
      const items = block.items.map((item, i) => (
        <li key={i}>
          <Blocks blocks={item} />
        </li>
      ));
      return block.ordered ? <ol start={block.start}>{items}</ol> : <ul>{items}</ul>;
    }
    case "table":
      return (
        <div className={styles.table} tabIndex={0}>
          <table>
            <thead>
              <tr>
                {block.head.map((cell, i) => (
                  <th key={i} style={{ textAlign: block.align[i] }}>
                    <Inline text={cell} />
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {block.rows.map((row, i) => (
                <tr key={i}>
                  {block.head.map((_, k) => (
                    <td key={k} style={{ textAlign: block.align[k] }}>
                      <Inline text={row[k] ?? ""} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
  }
}

function Spans({ spans }: { spans: readonly Span[] }) {
  return spans.map((span, i) => {
    if (typeof span === "string") return <Fragment key={i}>{span}</Fragment>;
    switch (span.kind) {
      case "code":
        return <code key={i}>{span.text}</code>;
      case "strong":
        return (
          <strong key={i}>
            <Spans spans={span.spans} />
          </strong>
        );
      case "em":
        return (
          <em key={i}>
            <Spans spans={span.spans} />
          </em>
        );
      case "link":
        return (
          <a key={i} href={span.href} target="_blank" rel="noreferrer" {...tip(span.href)}>
            {span.text}
          </a>
        );
    }
  });
}
