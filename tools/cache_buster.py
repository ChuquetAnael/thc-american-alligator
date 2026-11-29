"""Add a cache-busting parameter to the web bundle URL of the launcher's start page, whatever is already there.

The web bundle (static ... _compiled_web.min.js) is cached for a year, so every mod that changes it adds its own
parameter to the URL in www.thehunter.com/index.html (?wolverine=1&mandarin=1&skull=1 ...). Each mod used to match
the exact URL the previous one left, which broke when they ran in another order; this adds the parameter if it is
missing, keeping the others.
usage (from a mod): from cache_buster import add_param; add_param(index_html_path, 'skull=1')
"""
import re


def add_param(index_html, param):
    text = open(index_html, encoding='utf-8', newline='').read()      # keep the line ends as they are
    m = re.search(r'(_compiled_web\.min\.js)(\?[^"]*)?"', text)
    assert m, 'web bundle not found in ' + index_html
    query = (m.group(2) or '')[1:]
    params = [p for p in query.split('&') if p]
    if param in params:
        return False
    new = m.group(1) + '?' + '&'.join(params + [param]) + '"'
    with open(index_html, 'w', encoding='utf-8', newline='') as f:
        f.write(text[:m.start()] + new + text[m.end():])
    return True
