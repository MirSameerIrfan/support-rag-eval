"""Simplify Wix article HTML so the layout parser sees its real structure.

Left as is, the parser glues collapsible titles to their text, and tabbed
instructions lose which tab they belong to. The article text itself is unchanged.
"""

from itertools import groupby

from bs4 import BeautifulSoup, Tag

BLOCKS = {"div", "p", "h2", "h3", "h4", "ul", "ol", "li", "table", "thead", "tbody", "tr", "td", "th", "pre"}
NO_TEXT = ["img", "iframe", "svg", "hr"]
INLINE_WRAPPERS = ["span", "ins", "label", "figure", "figcaption"]
KEEP_ATTRIBUTES = {"href", "colspan", "rowspan"}


def is_block(node):
    return isinstance(node, Tag) and (node.name in BLOCKS or node.find(BLOCKS) is not None)


def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")

    # Tabs list every tab name first, then every tab's content. Put each name above its own content.
    # Five articles have an extra unnamed tab at the end, which stays under the last named one.
    for tabs in soup.select(".tabs-wrapper"):
        names = tabs.select(":scope > .headings-wrapper > .tab-heading")
        contents = tabs.select(":scope > .tab-contents-wrapper > .tab-content")
        for name, content in zip(names, contents, strict=False):
            for title in content.select("h4.collapsible-title"):
                title["class"] = "inside-tab"
            name.name = "h3"
            content.insert_before(name)

    # Collapsible titles become headings one level below the section, or below the tab they are in.
    for title in soup.select("h4.collapsible-title"):
        title.name = "h3"

    for tag in soup(NO_TEXT):
        tag.decompose()
    for heading in soup(["h2", "h3", "h4"]):
        if not heading.get_text(strip=True):
            heading.decompose()
    for tag in soup(INLINE_WRAPPERS):
        tag.unwrap()

    # Replace nested divs with flat paragraphs, innermost first.
    for div in reversed(soup("div")):
        for block, nodes in groupby(list(div.children), key=is_block):
            nodes = list(nodes)
            if not block and any(node.get_text(strip=True) for node in nodes):
                paragraph = soup.new_tag("p")
                nodes[0].insert_before(paragraph)
                paragraph.extend(nodes)
        div.unwrap()

    for tag in soup(True):
        tag.attrs = {name: value for name, value in tag.attrs.items() if name in KEEP_ATTRIBUTES}
    return str(soup)
