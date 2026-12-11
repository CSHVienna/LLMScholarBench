"""
Author demographics annotation app (gender / ethnicity / profile URL / image URL / notes).

Zero-dependency (stdlib only): reads the annotation xlsx directly, serves a
single-page UI, and autosaves every answer to results/annotations/.

Usage (from GTBuilder/APS):
    python3 code/annotation_app/server.py --annotator lisette
Then open http://localhost:8765 (VSCode Remote forwards the port automatically).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import threading
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
APS_ROOT = os.path.abspath(os.path.join(HERE, '..'))
DEFAULT_XLSX = os.path.join(APS_ROOT, 'data', 'annotations', 'authors_manual_evaluation_valid.xlsx')
DEFAULT_OUT_DIR = os.path.join(APS_ROOT, 'results', 'annotations')

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
NS_REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
PUB_KEYS = ['top_pub_1', 'top_pub_2', 'top_pub_3']
LOCK = threading.Lock()

try:  # optional: only the in-app Claude pane needs it (pip install anthropic)
    import anthropic
except ImportError:
    anthropic = None


# ---------------------------------------------------------------------------
# xlsx reading (no pandas / openpyxl needed)
# ---------------------------------------------------------------------------

def _col_index(ref):
    n = 0
    for ch in re.match(r'[A-Z]+', ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path):
    """Returns {sheet_name: [[cell, ...], ...]} with all values as str/None."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(f'{NS}si'):
                shared.append(''.join(t.text or '' for t in si.iter(f'{NS}t')))
        rels = {r.get('Id'): r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets = {}
        for sh in ET.fromstring(z.read('xl/workbook.xml')).iter(f'{NS}sheet'):
            target = rels[sh.get(f'{NS_REL}id')].lstrip('/')
            target = target if target.startswith('xl/') else f'xl/{target}'
            rows = []
            for row in ET.fromstring(z.read(target)).iter(f'{NS}row'):
                cells = {}
                for c in row.findall(f'{NS}c'):
                    v, t = c.find(f'{NS}v'), c.get('t')
                    if t == 's' and v is not None:
                        val = shared[int(v.text)]
                    elif t == 'inlineStr':
                        val = ''.join(x.text or '' for x in c.iter(f'{NS}t'))
                    else:
                        val = v.text if v is not None else None
                    cells[_col_index(c.get('r'))] = val
                rows.append([cells.get(i) for i in range(max(cells) + 1)] if cells else [])
            sheets[sh.get('name')] = rows
    return sheets


def parse_pub(text):
    """'Title: ..\\nDate: ..\\nInst: Name (CC)\\nDOI: ..' -> dict."""
    if not text:
        return None
    fields = {}
    for line in text.split('\n'):
        if ':' in line:
            k, v = line.split(':', 1)
            fields[k.strip().lower()] = v.strip()
    inst = fields.get('inst', '')
    country = None
    m = re.match(r'^(.*)\s+\(([A-Z]{2})\)$', inst)
    if m:
        inst, country = m.group(1).strip(), m.group(2)
    if inst.lower() in ('', 'unknown', 'none', 'nan'):
        inst = None
    return {'title': fields.get('title'), 'date': fields.get('date'), 'doi': fields.get('doi'),
            'institution': inst, 'country': country}


def parse_alt_names(text):
    if not text:
        return []
    names = re.findall(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", text)
    out = []
    for a, b in names:
        n = (a or b).strip()
        if n and n not in out:
            out.append(n)
    return out


def unique_options(rows):
    out = []
    for r in rows:
        v = (r[0] or '').strip() if r else ''
        if v and v not in out:
            out.append(v)
    return out


def load_dataset(xlsx):
    sheets = read_xlsx(xlsx)
    main = sheets['Sheet1']
    header = [h.strip() if h else h for h in main[0]]
    authors = []
    for r in main[1:]:
        if not any(r):
            continue
        # header lookup ignores case and space/underscore differences ('profile_URL' == 'profile url')
        rec = {re.sub(r'[\s_]+', '_', (h or '').strip().lower()): v
               for h, v in zip(header, r + [None] * (len(header) - len(r)))}
        pubs = [p for p in (parse_pub(rec.get(k)) for k in PUB_KEYS) if p]
        authors.append({
            'id': str(rec['id']),
            'name': rec.get('name'),
            'alternative_names': parse_alt_names(rec.get('alternative_names')),
            'orcid': rec.get('orcid'),
            'sampling_method': rec.get('sampling_method'),
            'publications': pubs,
            # pre-filled values in the sheet (if any) are used as initial answers
            'prefill': {'inferred_gender': rec.get('inferred_gender'), 'inferred_ethnicity': rec.get('inferred_ethnicity'),
                        'profile_url': rec.get('profile_url'), 'image_url': rec.get('image_url'), 'notes': rec.get('notes')},
        })
    return {'authors': authors,
            'gender_options': unique_options(sheets.get('gender', [])),
            'ethnicity_options': unique_options(sheets.get('ethnicity', []))}


# ---------------------------------------------------------------------------
# Annotation storage: JSON (source of truth) + CSV mirror
# ---------------------------------------------------------------------------

class Store:
    CSV_FIELDS = ['id', 'name', 'orcid', 'sampling_method', 'inferred_gender', 'gender_basis', 'inferred_ethnicity', 'ethnicity_basis',
                  'profile_url', 'image_url', 'notes', 'status', 'annotator', 'first_annotated_at', 'last_updated_at']

    def __init__(self, out_dir, basename, source_xlsx, annotator, authors):
        os.makedirs(out_dir, exist_ok=True)
        self.json_fn = os.path.join(out_dir, f'{basename}.json')
        self.csv_fn = os.path.join(out_dir, f'{basename}.csv')
        self.authors = {a['id']: a for a in authors}
        self.order = [a['id'] for a in authors]
        self.annotator = annotator
        if os.path.exists(self.json_fn):
            with open(self.json_fn) as f:
                self.doc = json.load(f)
        else:
            self.doc = {'metadata': {}, 'annotations': {}}
        self.doc['metadata'].update({'source_file': os.path.relpath(source_xlsx, APS_ROOT),
                                     'source_sheet': 'Sheet1',
                                     'n_authors': len(authors),
                                     'fields': ['inferred_gender', 'gender_basis', 'inferred_ethnicity', 'ethnicity_basis',
                                                'profile_url', 'image_url', 'notes'],
                                     'basis_values': ['found', 'perceived', 'cant_tell']})

    def annotations(self):
        return self.doc['annotations']

    def save(self, author_id, payload):
        now = datetime.now(timezone.utc).isoformat(timespec='seconds')
        a = self.authors[author_id]
        with LOCK:
            prev = self.doc['annotations'].get(author_id, {})
            rec = {
                'id': author_id, 'name': a['name'], 'orcid': a['orcid'], 'sampling_method': a['sampling_method'],
                'inferred_gender': payload.get('inferred_gender') or None,
                'inferred_ethnicity': payload.get('inferred_ethnicity') or None,
                'gender_basis': payload.get('gender_basis') or None,
                'ethnicity_basis': payload.get('ethnicity_basis') or None,
                'profile_url': (payload.get('profile_url') or '').strip() or None,
                'image_url': (payload.get('image_url') or '').strip() or None,
                'notes': (payload.get('notes') or '').strip() or None,
                'annotator': payload.get('annotator') or self.annotator,
                'first_annotated_at': prev.get('first_annotated_at', now),
                'last_updated_at': now,
            }
            done = all(rec[k] for k in ('inferred_gender', 'inferred_ethnicity', 'gender_basis', 'ethnicity_basis'))
            rec['status'] = 'complete' if done else 'partial'
            self.doc['annotations'][author_id] = rec
            self._flush()
        return rec

    def _flush(self):
        anns = self.doc['annotations']
        done = sum(1 for r in anns.values() if r['status'] == 'complete')
        self.doc['metadata'].update({'n_annotated': len(anns), 'n_complete': done,
                                     'last_saved_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
        # keep the xlsx row order in both files
        self.doc['annotations'] = {i: anns[i] for i in self.order if i in anns}
        tmp = self.json_fn + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.doc, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.json_fn)
        tmp = self.csv_fn + '.tmp'
        with open(tmp, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=self.CSV_FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(self.doc['annotations'].values())
        os.replace(tmp, self.csv_fn)


class PerceivedStore(Store):
    """A second, perceived label made without the documented evidence of the full annotation (blind pass, name-only
    pass). Kept in its own files so the full annotations are never touched."""
    CSV_FIELDS = ['id', 'name', 'sampling_method', 'perceived_gender', 'perceived_ethnicity', 'notes',
                  'status', 'annotator', 'first_annotated_at', 'last_updated_at']

    def __init__(self, *args, description, **kwargs):
        super().__init__(*args, **kwargs)
        self.doc['metadata'].update({'fields': ['perceived_gender', 'perceived_ethnicity', 'notes'], 'description': description})
        self.doc['metadata'].pop('basis_values', None)

    def save(self, author_id, payload):
        now = datetime.now(timezone.utc).isoformat(timespec='seconds')
        a = self.authors[author_id]
        with LOCK:
            prev = self.doc['annotations'].get(author_id, {})
            rec = {
                'id': author_id, 'name': a['name'], 'sampling_method': a['sampling_method'],
                'perceived_gender': payload.get('perceived_gender') or None,
                'perceived_ethnicity': payload.get('perceived_ethnicity') or None,
                'notes': (payload.get('notes') or '').strip() or None,
                'annotator': payload.get('annotator') or self.annotator,
                'first_annotated_at': prev.get('first_annotated_at', now),
                'last_updated_at': now,
            }
            rec['status'] = 'complete' if rec['perceived_gender'] and rec['perceived_ethnicity'] else 'partial'
            self.doc['annotations'][author_id] = rec
            self._flush()
        return rec


def found_ids(store):
    """Authors with a documented ('found') gender or ethnicity in the main annotations."""
    return {i for i, r in store.annotations().items() if 'found' in (r.get('gender_basis'), r.get('ethnicity_basis'))}


FULL_NAME_RE = re.compile(r'^\s*(?:full\s*name|fullname|name)\s*:\s*(.+?)\s*$', re.I | re.M)
TITLE_RE = re.compile(r'\b(?:prof|dr|mr|mrs|ms|miss|sir|dame)\b\.?\s*', re.I)


def found_name(rec):
    """The full name recorded in the notes of the full annotation ('Name: ...'), without titles such as Dr., Prof.
    or Mrs. (which would give gender away). Only this line of the notes is used: the rest may hold pronouns."""
    m = FULL_NAME_RE.search((rec or {}).get('notes') or '')
    if not m:
        return None
    name = TITLE_RE.sub('', m.group(1)).strip(' ()[],;')
    return name or None


def _fold(text):
    """Lower case without accents or punctuation, for comparing names."""
    t = unicodedata.normalize('NFKD', text or '')
    t = ''.join(c for c in t if not unicodedata.combining(c)).lower()
    return ' '.join(re.sub(r'[^\w\s]', ' ', t).split())


NOT_NAME = {'the', 'professor', 'prof', 'dr', 'doctor', 'physicist', 'author', 'researcher', 'scientist', 'and', 'by',
            'of', 'at', 'for', 'with', 'from', 'about', 'he', 'she', 'his', 'her', 'mr', 'mrs', 'ms', 'miss', 'mme', 'mlle',
            'name', 'names', 'co founder', 'founder', 'ceo', 'director', 'university', 'institute', 'national',
            'laboratory', 'laboratories', 'lab', 'department', 'center', 'centre', 'group', 'emeritus'}


def _name_key(name):
    """(first full given name, surname), accent- and case-free; hyphenated names split ('Jean-Michel' -> 'jean')."""
    toks = _fold(name).split()
    first = next((t for t in toks[:-1] if len(t) > 1), None)
    return (first, toks[-1]) if toks else (None, None)


def _same_person(a, b):
    """Same first given name, and the surname of one is among the names of the other (double surnames)."""
    (f1, s1), (f2, s2) = _name_key(a), _name_key(b)
    return bool(f1) and f1 == f2 and (s1 in _fold(b).split() or s2 in _fold(a).split())


def llm_check(entry, aps_name, known_name):
    """What the full-pass Claude research says about who the person is, reduced to facts that reveal neither gender
    nor ethnicity: whether it matched a profile (domain only), the full names ending in the author's surname that its
    answers use (one per person, most mentioned first), and whether the full name in the notes is the main one.
    Its evidence text is never sent."""
    if not entry:
        return None
    answers = entry.get('answers') or []
    last = next((a['answer'] for a in reversed(answers) if a.get('answer')), None) or {}
    url = last.get('profile_url') or ''
    domain = urlsplit(url).netloc.removeprefix('www.') if url.startswith('http') else None
    surname = re.split(r'[\s.]+', (aps_name or '').strip())[-1]
    people = []  # [[mentions, longest variant]], one entry per person
    if surname:
        word = r"[^\W\d_][\w'’‐-]*\.?"
        pat = re.compile(rf"((?:{word}\s+){{1,3}}){re.escape(surname)}\b")
        for a in answers:
            for m in pat.finditer(a.get('text') or ''):
                # the run of name-like words directly before the surname: capitalised, not a title or institution
                # word, and not the end of a previous sentence ('Laboratories.')
                run = []
                for t in reversed(m.group(1).split()):
                    if not t[0].isupper() or _fold(t) in NOT_NAME or (t.endswith('.') and len(t) > 2):
                        break
                    run.insert(0, t)
                # an initial before a full given name is usually an honorific ('M. Dominique' = Monsieur): drop it
                while len(run) > 1 and len(run[0].rstrip('.')) == 1 and len(run[1].rstrip('.')) > 1:
                    run.pop(0)
                if not run or all(len(t.rstrip('.')) == 1 for t in run):
                    continue
                n = ' '.join(run + [surname])
                p = next((p for p in people if _same_person(p[1], n)), None)
                if p:
                    p[0] += 1
                    p[1] = max(p[1], n, key=len)
                else:
                    people.append([1, n])
    people.sort(key=lambda p: -p[0])
    names = [p[1] for p in people]
    match = None
    if known_name and names:
        match = 'main' if _same_person(known_name, names[0]) else 'other' if any(_same_person(known_name, n) for n in names) else 'none'
    return {'matched_profile': bool(domain), 'profile_domain': domain, 'names': names[:4], 'found_name_match': match}


def shuffled(ids, salt):
    """A fixed shuffle per pass (not the xlsx order of the full annotation), the same on every run."""
    return sorted(ids, key=lambda i: hashlib.sha1(f'{salt}:{i}'.encode()).hexdigest())


TOOL_NAMES_FN = os.path.join(APS_ROOT, 'results', 'annotations', 'tool_input_names.csv')  # written by gt_evaluation.ipynb


def tool_input_names():
    """id -> the name the inference tools were given (the pipeline's longest name variant) and its first and last
    name. Without the file, the longest variant in the xlsx is used and split at the last space; it differs only in
    ties and in accent or hyphen characters."""
    if not os.path.exists(TOOL_NAMES_FN):
        return {}
    with open(TOOL_NAMES_FN, newline='') as f:
        return {r['id']: r for r in csv.DictReader(f) if r['longest_name']}


def tool_name(author, tool_names):
    r = tool_names.get(author['id'])
    if r:
        return {'name': r['longest_name'], 'first_name': r['first_name'], 'last_name': r['last_name']}
    name = max([author['name'], *author['alternative_names']], key=len)
    first, _, last = name.rpartition(' ')
    return {'name': name, 'first_name': first.split()[0] if first else '', 'last_name': last}


# ---------------------------------------------------------------------------
# Claude research pane: one conversation per author, transcripts kept for provenance
# ---------------------------------------------------------------------------

CLAUDE_SYSTEM = ('You help a researcher collect ground-truth gender and ethnicity labels for physicists. '
                 'Search the web, report only what sources support, cite URLs, and say plainly when nothing is found.')
CLAUDE_TOOLS = [{'type': 'web_search_20260209', 'name': 'web_search', 'max_uses': 8},
                {'type': 'web_fetch_20260209', 'name': 'web_fetch', 'max_uses': 8}]
# blind perceived pass: Claude may search to confirm who the person is and their full name, but the labels come from
# name associations, and its answers must not state gender or origin (the page also masks them)
CLAUDE_BLIND_SYSTEM = ('You help a researcher collect reference labels for how physicists\' names are perceived. You may '
                       'search the web to confirm who the person is and their full name, but base the labels on name '
                       'associations only, not on pronouns, biography, photos, or place of birth, and say plainly when a '
                       'name gives no clear indication. In every answer, including follow-ups, refer to the person by name '
                       'or as "they": never state or imply their gender, place of birth, or nationality.')


class ClaudeChats:
    def __init__(self, out_dir, model, effort, suffix='', system=CLAUDE_SYSTEM, tools=CLAUDE_TOOLS):
        self.dir = os.path.join(out_dir, f'claude_transcripts{suffix}')
        self.answers_fn = os.path.join(out_dir, f'claude_answers{suffix}.json')
        self.model, self.effort = model, effort
        self.system, self.tools = system, tools
        self.client, self.error = None, None
        self.stops = {}  # author id -> Event, set by the Stop button
        if anthropic is None:
            self.error = 'Python package "anthropic" is not installed (pip install anthropic)'
        else:
            try:
                # keys not scoped to a workspace must name one per request
                ws = os.environ.get('ANTHROPIC_WORKSPACE_ID')
                self.client = anthropic.Anthropic(default_headers={'anthropic-workspace-id': ws} if ws else None)
            except Exception as e:  # no API key / credentials
                self.error = f'Anthropic client unavailable: {e}'

    def _fn(self, author_id):
        return os.path.join(self.dir, f'{author_id}.json')

    def load(self, author_id):
        fn = self._fn(author_id)
        if os.path.exists(fn):
            with open(fn) as f:
                return json.load(f)
        return {'author_id': author_id, 'model': self.model, 'messages': []}

    def _write(self, doc):
        os.makedirs(self.dir, exist_ok=True)
        tmp = self._fn(doc['author_id']) + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self._fn(doc['author_id']))

    def reset(self, author_id):
        if os.path.exists(self._fn(author_id)):
            os.remove(self._fn(author_id))
        return self.load(author_id)

    def stop(self, author_id):
        if author_id in self.stops:
            self.stops[author_id].set()
        return self.load(author_id)

    def _log_answer(self, author_id, name, prompt, reply, at):
        """Every answer, with the prompt that produced it, in one file keyed by author id."""
        text = ''.join(b.get('text', '') for b in reply if b.get('type') == 'text')
        with LOCK:
            log = {}
            if os.path.exists(self.answers_fn):
                with open(self.answers_fn) as f:
                    log = json.load(f)
            entry = log.setdefault(author_id, {'id': author_id, 'name': name, 'answers': []})
            entry['answers'].append({'asked_at': at, 'model': self.model, 'effort': self.effort, 'prompt': prompt,
                                     'answer': parse_answer(text), 'text': text})
            tmp = self.answers_fn + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(log, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.answers_fn)

    def ask(self, author_id, text, name=None):
        if not self.client:
            raise RuntimeError(self.error)
        doc = self.load(author_id)
        msgs = doc['messages'] + [{'role': 'user', 'content': text}]
        reply = []
        stop = self.stops[author_id] = threading.Event()
        try:
            for _ in range(6):  # pause_turn: server-side search loop hit its limit; re-send to resume
                # streamed so Stop can drop the connection mid-answer; a stopped turn is discarded
                with self.client.beta.messages.stream(
                        model=self.model, max_tokens=16000, system=self.system,
                        **({'tools': self.tools} if self.tools else {}),
                        output_config={'effort': self.effort},
                        betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                        messages=msgs + ([{'role': 'assistant', 'content': reply}] if reply else [])) as stream:
                    for _event in stream:
                        if stop.is_set():
                            return doc
                    resp = stream.get_final_message()
                if stop.is_set():
                    return doc
                reply += [b.to_dict() for b in resp.content]
                if resp.stop_reason != 'pause_turn':
                    break
        finally:
            if self.stops.get(author_id) is stop:
                del self.stops[author_id]
        if resp.stop_reason == 'refusal':
            reply.append({'type': 'text', 'text': '_(Claude declined this request.)_'})
        now = datetime.now(timezone.utc).isoformat(timespec='seconds')
        doc['messages'] = msgs + [{'role': 'assistant', 'content': reply}]
        doc.setdefault('created_at', now)
        doc.update({'model': self.model, 'last_updated_at': now})
        self._write(doc)
        self._log_answer(author_id, name, text, reply, now)
        return doc


def parse_answer(text):
    """Claude's closing ```json block -> dict (None if missing or invalid)."""
    blocks = re.findall(r'```json\s*(.*?)```', text or '', re.S)
    try:
        return json.loads(blocks[-1]) if blocks else None
    except ValueError:
        return None


# blind pass: gendered pronouns and titles in Claude's text are masked before it reaches the page
GENDERED = {'he': 'they', 'she': 'they', 'him': 'them', 'his': 'their', 'her': 'their', 'hers': 'theirs',
            'himself': 'themself', 'herself': 'themself', 'mr': 'title', 'mrs': 'title', 'ms': 'title', 'miss': 'title',
            'mme': 'title', 'mlle': 'title', 'sir': 'title', 'madam': 'title'}
GENDERED_RE = re.compile(r'\b(' + '|'.join(GENDERED) + r')\b\.?', re.I)


_NOUNS = {'parent': 'mother father mom dad mum', 'child': 'daughter son girl boy', 'sibling': 'sister brother',
          'relative': 'aunt uncle niece nephew', 'spouse': 'wife husband widow widower bride groom',
          'person': 'woman man lady gentleman', 'grandparent': 'grandmother grandfather grandma grandpa',
          'grandchild': 'granddaughter grandson', 'actor': 'actress', 'chair': 'chairwoman chairman',
          'spokesperson': 'spokeswoman spokesman', 'businessperson': 'businesswoman businessman', 'heir': 'heiress',
          'host': 'hostess', 'waiter': 'waitress', 'monarch': 'queen king', 'noble': 'countess duchess baroness'}
GENDERED_NOUNS = {w: n for n, ws in _NOUNS.items() for w in ws.split()}
_PLURAL = {'child': 'children', 'person': 'people', 'grandchild': 'grandchildren', 'businessperson': 'businesspeople',
           'spokesperson': 'spokespeople'}
GENDERED_NOUNS.update({w + 's': _PLURAL.get(n, n + 's') for w, n in list(GENDERED_NOUNS.items())
                       if not w.endswith(('s', 'man'))})
GENDERED_NOUNS.update({'women': 'people', 'men': 'people', 'ladies': 'people', 'gentlemen': 'people',
                       'chairmen': 'chairs', 'chairwomen': 'chairs', 'actresses': 'actors', 'businessmen': 'businesspeople',
                       'businesswomen': 'businesspeople', 'spokesmen': 'spokespeople', 'spokeswomen': 'spokespeople',
                       'widows': 'spouses', 'grooms': 'spouses', 'heiresses': 'heirs', 'hostesses': 'hosts',
                       'waitresses': 'waiters', 'countesses': 'nobles', 'duchesses': 'nobles', 'baronesses': 'nobles'})
NOUN_RE = re.compile(r'\b(' + '|'.join(sorted(GENDERED_NOUNS, key=len, reverse=True)) + r')\b')  # lowercase only

# sentences about where the person comes from: every capitalised place-like phrase in them is masked
ORIGIN_RE = re.compile(r'\b(born|birth|birthplace|hometown|grew up|raised|native|nationality|citizen|citizenship|'
                       r'emigrated|immigrated|immigrant|descent|ancestry|heritage|childhood)\b', re.I)
PLACE_RE = re.compile(r"\b(in|at|near|of|from|to|:)(\s+(?:the\s+)?)([A-ZÀ-ÖØ-Þ][\w'’-]*(?:,?\s+(?:[A-ZÀ-ÖØ-Þ][\w'’-]*))*)")
ADJ_PLACE_RE = re.compile(r"\b[A-ZÀ-ÖØ-Þ][\w'’]*-(born|American|Canadian|British|Australian)\b")


def mask_origin(text):
    def sentence(s):
        if not ORIGIN_RE.search(s):
            return s
        s = PLACE_RE.sub(lambda m: f'{m.group(1)}{m.group(2)}[place]', s)
        # 'of Italian descent', 'French nationality': a capitalised word right before the origin word
        return re.sub(r"\b[A-ZÀ-ÖØ-Þ][\w'’-]*(?=\s+(?:descent|ancestry|heritage|nationality|citizenship|origin)\b)", '[place]', s)
    out = ''.join(sentence(p) for p in re.split(r'((?<=[.!?;])\s+|\n)', text))
    return ADJ_PLACE_RE.sub(lambda m: f'[place]-{m.group(1)}', out)


def mask_gender(text):
    def sub(m):
        w = GENDERED[m.group(1).lower()]
        return f'[{w.capitalize() if m.group(1)[0].isupper() else w}]'
    text = GENDERED_RE.sub(sub, text or '')
    text = NOUN_RE.sub(lambda m: f'[{GENDERED_NOUNS[m.group(1)]}]', text)
    return mask_origin(text)


def blind_chat_view(doc):
    view = chat_view(doc)
    for m in view['messages']:
        if m['role'] == 'assistant':
            m['text'] = mask_gender(m['text'])
            if m['answer'] and isinstance(m['answer'].get('name_reasoning'), str):
                m['answer']['name_reasoning'] = mask_gender(m['answer']['name_reasoning'])
            # source titles and search queries may name pronouns or birthplace: show only the sites consulted
            m['sources'] = [{'url': None, 'title': urlsplit(x['url']).netloc.removeprefix('www.')} for x in m['sources']]
            m['searches'] = []
    return view


def chat_view(doc):
    """Transcript -> what the UI shows: text, search queries, cited sources."""
    out = []
    for m in doc['messages']:
        if isinstance(m['content'], str):
            out.append({'role': m['role'], 'text': m['content'], 'answer': None, 'searches': [], 'sources': []})
            continue
        text, searches, sources = [], [], {}
        for b in m['content']:
            if b.get('type') == 'text':
                text.append(b.get('text', ''))
                for c in b.get('citations') or []:
                    if c.get('url'):
                        sources.setdefault(c['url'], c.get('title') or c['url'])
            elif b.get('type') == 'server_tool_use':
                inp = b.get('input') or {}
                searches.append(inp.get('query') or inp.get('url') or '')
        out.append({'role': m['role'], 'text': ''.join(text), 'answer': parse_answer(''.join(text)),
                    'searches': [q for q in searches if q],
                    'sources': [{'url': u, 'title': t} for u, t in sources.items()]})
    return {'messages': out, 'model': doc.get('model'), 'last_updated_at': doc.get('last_updated_at')}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

# the perceived passes: who is labelled, and what the page may show about each author
PASS_DESCRIPTIONS = {
    'blind': ('blind perceived labels for the authors with a found label; the annotator saw the name, alternative names, '
              'publication record, the full name and photo found in the full annotation, and the profile domain and names '
              'used by the full-pass Claude research, but no profile pages, notes, or labels from the full annotation; the '
              'optional Claude helper could search the web, with pronouns, gendered words, and places of origin masked'),
    'name': ('perceived labels from the name alone, for all authors; the annotator saw only the longest name variant (the '
             'input of the inference tools) and Google searches for its first name and last name'),
}


def make_handler(dataset, store, chats, passes):
    index_fn = os.path.join(HERE, 'index.html')
    perceived_fn = os.path.join(HERE, 'perceived.html')
    by_id = {a['id']: a for a in dataset['authors']}

    def blind_view(a, anns, log):
        # what the full annotation offered except documented evidence: name, publication record, the full name and
        # photo found online; no ORCID, profile URLs (pages may state pronouns or birthplace), the rest of the notes,
        # or main-pass labels
        fn = found_name(anns.get(a['id']))
        img = (anns.get(a['id']) or {}).get('image_url') or ''
        return {**{k: a[k] for k in ('id', 'name', 'alternative_names', 'publications')}, 'found_name': fn,
                'image_url': img if img.startswith('http') else None, 'llm': llm_check(log.get(a['id']), a['name'], fn)}

    tool_names = tool_input_names()

    def name_view(a, anns, log):
        return {'id': a['id'], **tool_name(a, tool_names)}

    views = {'blind': (found_ids, blind_view), 'name': (lambda st: set(st.authors), name_view)}

    def pass_data(key):
        pstore, pchats = passes[key]
        select, view = views[key]
        ids, anns = select(store), store.annotations()
        log = {}
        if key == 'blind' and os.path.exists(chats.answers_fn):
            with open(chats.answers_fn) as f:
                log = json.load(f)
        return {'pass': key, 'order': shuffled(ids, f'perceived-{key}'),
                'authors': {i: view(by_id[i], anns, log) for i in ids},
                'gender_options': dataset['gender_options'], 'ethnicity_options': dataset['ethnicity_options'],
                'annotations': {i: r for i, r in pstore.annotations().items() if i in ids},
                'annotator': pstore.annotator, 'output_file': os.path.relpath(pstore.json_fn, APS_ROOT),
                'claude_api': bool(pchats and pchats.client), 'claude_error': pchats.error if pchats else None,
                'claude_model': pchats.model if pchats else None}

    def n_done(key):
        return sum(1 for r in passes[key][0].annotations().values() if r['status'] == 'complete')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', f'{ctype}; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ('/', '/index.html'):
                with open(index_fn, 'rb') as f:
                    self._send(200, f.read(), 'text/html')
            elif path == '/perceived.html':
                with open(perceived_fn, 'rb') as f:
                    self._send(200, f.read(), 'text/html')
            elif path == '/api/sets':
                self._send(200, {'n_all': len(store.authors), 'n_found': len(found_ids(store)),
                                 'n_done': {k: n_done(k) for k in passes}})
            elif (m := re.match(r'^/api/pass/(\w+)/data$', path)) and m.group(1) in passes:
                self._send(200, pass_data(m.group(1)))
            elif ((m := re.match(r'^/api/pass/(\w+)/claude/([^/]+)$', path)) and m.group(1) in passes
                  and passes[m.group(1)][1] and m.group(2) in store.authors):
                self._send(200, blind_chat_view(passes[m.group(1)][1].load(m.group(2))))
            elif path == '/api/data':
                self._send(200, {**dataset, 'annotations': store.annotations(), 'annotator': store.annotator,
                                 'output_file': os.path.relpath(store.json_fn, APS_ROOT),
                                 'claude_api': chats.client is not None, 'claude_error': chats.error,
                                 'claude_model': chats.model})
            elif (m := re.match(r'^/api/claude/([^/]+)$', path)) and m.group(1) in store.authors:
                self._send(200, chat_view(chats.load(m.group(1))))
            else:
                self._send(404, {'error': 'not found'})

        def do_POST(self):
            m = re.match(r'^/api(?:/pass/(\w+))?/claude/([^/]+)$', self.path)
            if m:
                if m.group(1) and not (m.group(1) in passes and passes[m.group(1)][1]):
                    return self._send(404, {'error': 'no Claude helper in this pass'})
                cc, aid = (passes[m.group(1)][1] if m.group(1) else chats), m.group(2)
                if aid not in store.authors:
                    return self._send(404, {'error': 'unknown author'})
                try:
                    payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                    doc = (cc.reset(aid) if payload.get('reset') else cc.stop(aid) if payload.get('stop')
                           else cc.ask(aid, payload['text'], store.authors[aid]['name']))
                    self._send(200, blind_chat_view(doc) if m.group(1) else chat_view(doc))
                except Exception as e:
                    self._send(502, {'error': str(e)})
                return
            m = re.match(r'^/api/pass/(\w+)/annotations/([^/]+)$', self.path)
            if m:
                key, aid = m.groups()
                if key not in passes or aid not in views[key][0](store):
                    return self._send(404, {'error': 'not in this pass'})
                try:
                    payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                    self._send(200, passes[key][0].save(aid, payload))
                except Exception as e:
                    self._send(500, {'error': str(e)})
                return
            m = re.match(r'^/api/annotations/([^/]+)$', self.path)
            if not m or m.group(1) not in store.authors:
                return self._send(404, {'error': 'unknown author'})
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                self._send(200, store.save(m.group(1), payload))
            except Exception as e:
                self._send(500, {'error': str(e)})

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--xlsx', default=DEFAULT_XLSX)
    p.add_argument('--out_dir', default=DEFAULT_OUT_DIR)
    p.add_argument('--out_name', default='authors_manual_evaluation_annotations')
    p.add_argument('--annotator', default=os.environ.get('USER', 'annotator'))
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--claude_model', default='claude-opus-5-5')
    p.add_argument('--claude_effort', default='medium', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    p.add_argument('--claude_blind_effort', default='medium', choices=['low', 'medium', 'high', 'xhigh', 'max'],
                   help='effort for the blind perceived pass (with search)')
    args = p.parse_args()

    dataset = load_dataset(args.xlsx)
    store = Store(args.out_dir, args.out_name, args.xlsx, args.annotator, dataset['authors'])
    print(f"Loaded {len(dataset['authors'])} authors | gender: {dataset['gender_options']} | "
          f"ethnicity: {dataset['ethnicity_options']}")
    chats = ClaudeChats(args.out_dir, args.claude_model, args.claude_effort)
    # (store, Claude helper or None) per pass; the name pass uses Google searches instead of Claude
    passes = {}
    for key, tag in [('blind', 'perceived_blind'), ('name', 'perceived_name_only')]:
        pstore = PerceivedStore(args.out_dir, f'authors_{tag}_annotations', args.xlsx, args.annotator,
                                dataset['authors'], description=PASS_DESCRIPTIONS[key])
        pchats = (ClaudeChats(args.out_dir, args.claude_model, args.claude_blind_effort, suffix=f'_{tag}',
                              system=CLAUDE_BLIND_SYSTEM, tools=CLAUDE_TOOLS) if key == 'blind' else None)
        passes[key] = (pstore, pchats)
    print(f"Saving to {store.json_fn} (+ .csv)")
    for key, (pstore, _) in passes.items():
        print(f"Perceived pass '{key}' saves to {pstore.json_fn} (+ .csv)")
    print(f"Claude pane: {'API ' + args.claude_model if chats.client else 'claude.ai only (' + chats.error + ')'}")
    print(f"Open http://localhost:{args.port}")
    ThreadingHTTPServer((args.host, args.port), make_handler(dataset, store, chats, passes)).serve_forever()


if __name__ == '__main__':
    main()
