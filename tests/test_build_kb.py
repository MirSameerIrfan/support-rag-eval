import json

from build_kb import to_html, to_metadata
from google.cloud import discoveryengine_v1 as discoveryengine

ARTICLE = {
    "id": "8" * 64,
    "url": "https://support.wix.com/en/article/example",
    "title": "Using <head> & Meta Tags",
    "html_content": "<div><h2>Step 1</h2><ol><li>Open Settings</li></ol></div>",
    "article_type": "article",
}


def test_html_adds_escaped_title_and_keeps_body():
    page = to_html(ARTICLE)
    assert "<h1>Using &lt;head&gt; &amp; Meta Tags</h1>" in page
    assert "<h2>Step 1</h2><ol><li>Open Settings</li></ol>" in page


def test_metadata_is_a_valid_document_with_the_wixqa_id():
    line = json.dumps(to_metadata(ARTICLE, "my-bucket"))
    doc = discoveryengine.Document.from_json(line)
    assert doc.id == ARTICLE["id"]
    assert doc.content.uri == f"gs://my-bucket/html/{ARTICLE['id']}.html"
    assert doc.content.mime_type == "text/html"
    assert dict(doc.struct_data) == {k: ARTICLE[k] for k in ("title", "url", "article_type")}
