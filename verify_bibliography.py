#!/usr/bin/env python3
"""
verify_bibliography.py

Check every .bib entry in a paper directory against the open bibliographic web, to
catch hallucinated or mis-cited references.

For each entry it tries, in order of authority:
    1. the DOI, via Crossref              (definitive when present)
    2. the arXiv id, via the arXiv API    (from `eprint` or an arxiv.org url)
    3. a title search, via Crossref then OpenAlex

A search hit is only accepted if its title is a close match, so a plausible-looking
but different paper is reported as NOT FOUND rather than silently compared.

It then reports, per entry:
    NOT FOUND        nothing on the web matches this title -- the hallucination signal
    AUTHORS          surname list disagrees
    YEAR             year disagrees (an arXiv-vs-published year gap is called out
                     separately, since that is usually legitimate)
    VENUE            the claimed booktitle/journal does not resemble the record's
    UNPUBLISHED      the bib claims a conference/journal but no indexed record has one

Responses are cached under .bibcheck_cache/ so re-runs are free and offline.

Usage:
    conda run -n ai2thor3 python3 verify_bibliography.py [paper_dir]
"""

import os, re, sys, json, time, unicodedata, hashlib, difflib
import urllib.parse, urllib.request

DEFAULT_DIR = os.path.expanduser('~/Downloads/visual_reasoning')
CACHE_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.bibcheck_cache')

# Crossref and OpenAlex give higher rate limits to requests carrying a contact address.
# Left unset deliberately: it would send a personal email to a third party. Set it if
# you want the polite pool.
CONTACT_EMAIL = None
USER_AGENT    = 'bib-verification-script/1.0'

TITLE_MATCH   = 0.86     # difflib ratio required to accept a search hit
VENUE_MATCH   = 0.34     # token overlap below this is reported
PAUSE         = 1.2      # seconds between live requests


# ── bib parsing ──────────────────────────────────────────────────────────────────

def parse_bib(text):
    """Minimal BibTeX reader: [{'_key','_type', field: value, ...}, ...]"""
    entries = []
    for m in re.finditer(r'@(\w+)\s*\{', text):
        etype = m.group(1).lower()
        if etype in ('comment', 'preamble', 'string'):
            continue
        start = m.end() - 1                   # the entry's opening brace
        i, depth = start, 0
        while i < len(text):                  # walk to ITS matching close brace
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    break
            i += 1
        inner = text[start + 1:i]
        key, _, body = inner.partition(',')
        entry = {'_key': key.strip(), '_type': etype}
        for fm in re.finditer(r'(\w+)\s*=\s*', body):
            j = fm.end()
            if j >= len(body):
                break
            if body[j] == '{':                # brace-delimited, possibly nested
                d, k = 1, j + 1
                while k < len(body) and d:
                    if body[k] == '{':
                        d += 1
                    elif body[k] == '}':
                        d -= 1
                    k += 1
                val = body[j + 1:k - 1]
            elif body[j] == '"':
                k = body.find('"', j + 1)
                val = body[j + 1:k if k != -1 else len(body)]
            else:                             # bare token, e.g. month = nov
                k = j
                while k < len(body) and body[k] not in ',\n':
                    k += 1
                val = body[j:k]
            entry[fm.group(1).lower()] = clean(val)
        entries.append(entry)
    return entries


def clean(s):
    s = re.sub(r'\s+', ' ', s).strip().rstrip(',').strip()
    return s.replace('{', '').replace('}', '').strip()


def norm(s):
    s = unicodedata.normalize('NFKD', s or '')
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9 ]', ' ', s.lower())


def squash(s):
    return re.sub(r'\s+', '', norm(s))


def surnames(author_field):
    """Surnames from a BibTeX author field, in order."""
    out = []
    for a in re.split(r'\s+and\s+', author_field or ''):
        a = a.strip()
        if not a:
            continue
        if ',' in a:
            out.append(norm(a.split(',')[0]).strip())
        else:
            parts = norm(a).split()
            out.append(parts[-1] if parts else '')
    return [s for s in out if s]


def arxiv_id(entry):
    for f in ('eprint', 'url', 'archiveprefix', 'note'):
        m = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})', entry.get(f, ''), re.I)
        if m:
            return m.group(1)
        m = re.fullmatch(r'\s*([0-9]{4}\.[0-9]{4,5})(v\d+)?\s*', entry.get(f, ''))
        if m:
            return m.group(1)
    return None


# ── web ──────────────────────────────────────────────────────────────────────────

def fetch(url, kind):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest() + '.' + kind)
    if os.path.exists(cache):
        with open(cache, encoding='utf-8') as f:
            return f.read()
    time.sleep(PAUSE)
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT,
                                               'Accept': '*/*'})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode('utf-8', 'replace')
    except Exception as exc:
        print(f'      ! request failed: {exc}')
        return None
    with open(cache, 'w', encoding='utf-8') as f:
        f.write(body)
    return body


def mailto():
    return f'&mailto={CONTACT_EMAIL}' if CONTACT_EMAIL else ''


def rec(source, title, authors, year, venue, extra=''):
    return dict(source=source, title=title or '', authors=authors or [],
                year=year, venue=venue or '', extra=extra)


def crossref_by_doi(doi):
    url = f'https://api.crossref.org/works/{urllib.parse.quote(doi)}'
    if CONTACT_EMAIL:
        url += f'?mailto={CONTACT_EMAIL}'
    body = fetch(url, 'json')
    if not body:
        return None
    try:
        m = json.loads(body)['message']
    except Exception:
        return None
    return from_crossref(m)


def from_crossref(m):
    auths = [norm(a.get('family', '')).strip() for a in m.get('author', []) if a.get('family')]
    auths = [a for a in auths if a]
    date = (m.get('published-print') or m.get('published-online')
            or m.get('issued') or {}).get('date-parts', [[None]])
    year = date[0][0] if date and date[0] else None
    return rec('crossref', (m.get('title') or [''])[0], auths, year,
               (m.get('container-title') or [''])[0], m.get('DOI', ''))


def crossref_search(title):
    url = ('https://api.crossref.org/works?rows=5&select=title,author,issued,'
           'container-title,DOI,published-print,published-online&query.bibliographic='
           + urllib.parse.quote(title) + mailto())
    body = fetch(url, 'json')
    if not body:
        return None
    try:
        items = json.loads(body)['message']['items']
    except Exception:
        return None
    return best([from_crossref(m) for m in items], title)


def openalex_search(title):
    # ?search= rather than filter=title.search: -- the latter 400s on a title
    # containing a colon or question mark, which most of these have
    q = re.sub(r'[^A-Za-z0-9 ]', ' ', title)
    url = ('https://api.openalex.org/works?per-page=5&search='
           + urllib.parse.quote(q) + mailto())
    body = fetch(url, 'json')
    if not body:
        return None
    try:
        results = json.loads(body)['results']
    except Exception:
        return None
    out = []
    for r in results:
        loc = r.get('primary_location') or {}
        src = (loc.get('source') or {}).get('display_name') or ''
        auths = [norm((a.get('author') or {}).get('display_name', '').split()[-1]
                      if (a.get('author') or {}).get('display_name') else '').strip()
                 for a in r.get('authorships', [])]
        out.append(rec('openalex', r.get('display_name', ''), [a for a in auths if a],
                       r.get('publication_year'), src, r.get('doi') or ''))
    return best(out, title)


def arxiv_lookup(aid):
    body = fetch(f'https://export.arxiv.org/api/query?id_list={aid}&max_results=1', 'xml')
    if not body:
        return None
    def tag(t):
        m = re.search(rf'<{t}>(.*?)</{t}>', body, re.S)
        return re.sub(r'\s+', ' ', m.group(1)).strip() if m else ''
    entry = body.split('<entry>')[-1] if '<entry>' in body else ''
    if not entry:
        return None
    title = re.search(r'<title>(.*?)</title>', entry, re.S)
    names = re.findall(r'<name>(.*?)</name>', entry, re.S)
    pub   = re.search(r'<published>(\d{4})', entry)
    jref  = re.search(r'<arxiv:journal_ref[^>]*>(.*?)</arxiv:journal_ref>', entry, re.S)
    return rec('arxiv', re.sub(r'\s+', ' ', title.group(1)).strip() if title else '',
               [norm(n.split()[-1]) for n in names if n.split()],
               int(pub.group(1)) if pub else None,
               re.sub(r'\s+', ' ', jref.group(1)).strip() if jref else '',
               f'arXiv:{aid}')


def best(cands, title):
    """Closest title match among candidates, if it clears TITLE_MATCH."""
    scored = [(difflib.SequenceMatcher(None, squash(title), squash(c['title'])).ratio(), c)
              for c in cands if c and c['title']]
    if not scored:
        return None
    score, cand = max(scored, key=lambda t: t[0])
    cand['score'] = round(score, 3)
    return cand if score >= TITLE_MATCH else None


PREPRINT_VENUES = {'arxiv', 'arxiv cornell university', 'ssrn', 'research square',
                   'biorxiv', 'openreview'}


def is_preprint_venue(v):
    return not v or squash(v).startswith('arxiv') or norm(v).strip() in PREPRINT_VENUES


def title_ok(a, b, thresh=0.7):
    return difflib.SequenceMatcher(None, squash(a), squash(b)).ratio() >= thresh


def gather(entry):
    """Every record any source can offer for this entry, best-effort."""
    title, out = entry.get('title', ''), []
    if entry.get('doi'):
        r = crossref_by_doi(entry['doi'])
        if r and title_ok(title, r['title']):
            r['via'] = 'doi'
            out.append(r)
    aid = arxiv_id(entry)
    if aid:
        r = arxiv_lookup(aid)
        if r and title_ok(title, r['title']):
            r['via'] = 'arxiv-id'
            out.append(r)
    for fn in (crossref_search, openalex_search):
        r = fn(title)
        if r and not any(x['source'] == r['source'] for x in out):
            r['via'] = 'title-search'
            out.append(r)
    return out


def merge(cands):
    """One view of the paper, taking each field from whichever source knows it.

    arXiv records almost never carry a journal reference, so a venue is only taken
    from an indexing source; the absence of one there is what makes a claimed venue
    suspicious, not the absence on arXiv.
    """
    if not cands:
        return None
    primary = next((c for c in cands if c['via'] == 'doi'), None) or cands[0]
    # OpenAlex author lists are the least reliable (it silently drops authors, and its
    # preprint records sometimes carry junk), so only fall back to them
    ranked = [c for c in cands if c['source'] in ('crossref', 'arxiv')] or cands
    authors = max(ranked, key=lambda c: len(c['authors']))['authors']
    venues  = [c['venue'] for c in cands if c['venue'] and not is_preprint_venue(c['venue'])]
    years   = {c['source']: c['year'] for c in cands if c['year']}
    indexed = [c for c in cands if c['source'] in ('crossref', 'openalex')]
    return dict(title=primary['title'], authors=authors, venues=venues, years=years,
                via=primary['via'], sources=[c['source'] for c in cands],
                score=primary.get('score'), saw_index=bool(indexed))


# ── comparison ───────────────────────────────────────────────────────────────────

# a venue can be indexed under its series rather than its name
VENUE_ALIASES = [
    ({'eccv', 'european'}, {'lecture', 'notes', 'computer', 'science', 'springer'}),
    ({'iclr', 'learning', 'representations'}, {'openreview'}),
]

VENUE_STOP = {'proceedings', 'of', 'the', 'on', 'in', 'and', 'for', 'conference',
              'international', 'annual', 'meeting', 'association', 'advances',
              'transactions', 'journal', 'workshop', 'ieee', 'cvf', 'acm'}


def venue_tokens(s):
    return {t for t in norm(s).split() if t and t not in VENUE_STOP and len(t) > 2}


def surname_match(a, b):
    """Tolerant surname comparison: particles and split given names differ by source."""
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    return ta[-1] == tb[-1] or a in b or b in a


def compare(entry, found):
    """List of (tag, message) problems."""
    issues = []

    raw_bib = surnames(entry.get('author', ''))
    truncated = 'others' in raw_bib          # BibTeX "and others"
    want = [a for a in raw_bib if a != 'others']
    got  = [a for a in found['authors'] if a]
    if want and got:
        if not surname_match(want[0], got[0]):
            issues.append(('AUTHORS', f'first author: bib "{want[0]}" vs found "{got[0]}"'))
        else:
            missing = [a for a in want if not any(surname_match(a, g) for g in got)]
            if missing:
                issues.append(('AUTHORS', f'in bib but not in the record: {", ".join(missing)}'))
            elif not truncated and len(want) != len(got):
                issues.append(('AUTHORS', f'{len(want)} authors in bib vs {len(got)} found'))

    try:
        bib_year = int(entry.get('year', ''))
    except ValueError:
        bib_year = None
    years = found['years']
    if bib_year and years and bib_year not in years.values():
        detail = ', '.join(f'{s} {y}' for s, y in sorted(years.items()))
        # a paper posted to arXiv one year and published the next is normal
        tag = 'YEAR-PREPRINT' if set(years) == {'arxiv'} else 'YEAR'
        issues.append((tag, f'bib {bib_year} vs {detail}'))

    bib_venue = entry.get('booktitle') or entry.get('journal') or ''
    if bib_venue and not is_preprint_venue(bib_venue):
        if not found['venues']:
            if found['saw_index']:
                issues.append(('UNPUBLISHED', f'bib claims "{bib_venue}" but Crossref and '
                                              f'OpenAlex only show a preprint'))
        else:
            a = venue_tokens(bib_venue)
            hit = max((len(a & venue_tokens(v)) / max(1, len(a | venue_tokens(v))), v)
                      for v in found['venues'])
            aliased = any(a & lhs and venue_tokens(hit[1]) & rhs
                          for lhs, rhs in VENUE_ALIASES)
            if hit[0] < VENUE_MATCH and not aliased:
                issues.append(('VENUE', f'bib "{bib_venue}" vs found "{hit[1]}"'))
    return issues


# ── main ─────────────────────────────────────────────────────────────────────────

def main():
    paper_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    bibs = sorted(f for f in os.listdir(paper_dir) if f.endswith('.bib'))
    if not bibs:
        sys.exit(f'no .bib files in {paper_dir}')

    entries = []
    for b in bibs:
        with open(os.path.join(paper_dir, b), encoding='utf-8') as f:
            got = parse_bib(f.read())
        print(f'{b}: {len(got)} entries')
        for e in got:
            e['_file'] = b
        entries += got
    print(f'\nchecking {len(entries)} entries against Crossref / arXiv / OpenAlex\n')

    missing, flagged, clean_n, report = [], [], 0, []
    for i, e in enumerate(entries, 1):
        key = e['_key']
        print(f'[{i:2d}/{len(entries)}] {key}')
        found = merge(gather(e))
        if not found:
            print('   NOT FOUND on Crossref, arXiv or OpenAlex')
            missing.append(key)
            report.append({'key': key, 'status': 'NOT FOUND', 'title': e.get('title', '')})
            continue
        issues = compare(e, found)
        print(f'   matched via {found["via"]} ({"+".join(found["sources"])}): '
              f'{found["title"][:70]}')
        for tag, msg in issues:
            print(f'   {tag}: {msg}')
        if issues:
            flagged.append((key, issues))
        else:
            clean_n += 1
        report.append({'key': key, 'status': 'found', 'via': found['via'],
                       'sources': found['sources'], 'found_title': found['title'],
                       'found_years': found['years'], 'found_venues': found['venues'],
                       'found_authors': found['authors'],
                       'issues': [{'tag': t, 'detail': m} for t, m in issues]})

    print('\n' + '=' * 72)
    print(f'{len(entries)} entries: {clean_n} clean, {len(flagged)} flagged, '
          f'{len(missing)} not found')
    if missing:
        print('\nNOT FOUND (check these by hand -- possible fabrication):')
        for k in missing:
            print(f'  {k}')
    if flagged:
        print('\nDISCREPANCIES:')
        for k, issues in flagged:
            print(f'  {k}')
            for tag, msg in issues:
                print(f'      {tag}: {msg}')

    out = os.path.join(paper_dir, 'bib_verification_report.json')
    with open(out, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
