"""Unit tests for the dependency-free Markdown renderer."""

from ember_gs.ui.markdown import md_to_html


def test_bold_italic_inline_code():
    out = md_to_html("**bold** and *ital* and `code`")
    assert "<b>bold</b>" in out
    assert "<i>ital</i>" in out
    assert ">code</code>" in out


def test_html_is_escaped():
    out = md_to_html("<script>alert(1)</script> & stuff")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "&amp; stuff" in out


def test_code_block():
    out = md_to_html("before\n```\nx = 1 < 2\n```\nafter")
    assert "<pre" in out and "x = 1 &lt; 2" in out
    assert "before" in out and "after" in out


def test_unclosed_code_block_mid_stream():
    # Streaming can render before the closing fence arrives — must not crash.
    out = md_to_html("```python\npartial")
    assert "<pre" in out and "partial" in out


def test_headers():
    out = md_to_html("# Top\n## Sub")
    assert "<h3>Top</h3>" in out
    assert "<h4>Sub</h4>" in out


def test_unordered_and_ordered_lists():
    out = md_to_html("- one\n- two\n\n1. first\n2. second")
    assert out.count("<li>") == 4
    assert "<ul" in out and "<ol" in out
    assert out.index("</ul>") < out.index("<ol")


def test_bold_inside_list_item():
    out = md_to_html("- **PASS** baro")
    assert "<li><b>PASS</b> baro</li>" in out


def test_plain_paragraphs():
    out = md_to_html("line one\n\nline two")
    assert out.count("<p") == 2
