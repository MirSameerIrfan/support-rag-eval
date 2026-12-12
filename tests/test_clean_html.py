from clean_html import clean_html


def test_collapsible_title_becomes_a_heading_separate_from_its_answer():
    html = (
        '<div data-component-type="collapsible"><div><h4 class="collapsible-title">Can I link two sites?</h4>'
        '<div class="collapsible-content"><div>No. Only one.</div></div></div></div>'
    )
    assert clean_html(html) == "<h3>Can I link two sites?</h3><p>No. Only one.</p>"


def test_each_tab_name_sits_above_its_own_steps():
    html = (
        '<div class="tabs-wrapper"><div class="headings-wrapper">'
        '<div class="tab-heading heading-0">Wix Editor</div><div class="tab-heading heading-1">Studio Editor</div></div>'
        '<div class="tab-contents-wrapper"><div class="tab-content"><ol><li>Click Add</li></ol></div>'
        '<div class="tab-content"><ol><li>Click Plus</li></ol></div></div></div>'
    )
    assert clean_html(html) == (
        "<h3>Wix Editor</h3><ol><li>Click Add</li></ol><h3>Studio Editor</h3><ol><li>Click Plus</li></ol>"
    )


def test_note_label_is_its_own_paragraph_and_links_are_kept():
    html = (
        '<div class="info-title">Note:</div><div class="info-content"><div>See <a class="x" href="https://a.b">this</a>'
        '<img src="i.png"/>.</div></div>'
    )
    assert clean_html(html) == '<p>Note:</p><p>See <a href="https://a.b">this</a>.</p>'
