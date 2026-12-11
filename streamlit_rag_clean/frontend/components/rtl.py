"""Right-to-left display for Arabic Markdown.

Put RTL_MARKER directly before a Markdown block, and inject RTL_CSS once on the page.
The CSS turns the Markdown block that follows the marker into right-to-left text.
"""

RTL_MARKER = '<span class="assistant-rtl-marker"></span>'
RTL_CSS = """
<style>
.element-container:has(.assistant-rtl-marker) + .element-container [data-testid="stMarkdownContainer"] {
    direction: rtl;
    text-align: right;
}
</style>
"""
