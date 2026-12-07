#!/usr/bin/env python3
"""
make_appendix_examples.py

Emits an ICLR-style appendix section showing 9 HumanGen and 9 AIGen examples,
one per page: the image centred at the top, two columns beneath it.

    [           image, centred           ]
    [ question + options    | perceptual ]
    [ generator reasoning   | probes,    ]
    [ reasoning path        | one box    ]
    [  (blocks, grouped     | each       ]
    [   main / auxiliary)   |            ]

Writes:
    appendix_examples/appendix_examples.tex
    appendix_examples/images/*.jpg      (downscaled copies for \includegraphics)

Run:
    conda run -n ai2thor3 python3 make_appendix_examples.py
"""

import os, json, random, shutil

from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
Q_PATH     = os.path.join(SCRIPT_DIR, 'questions_dump.json')
ANN_PATH   = os.path.join(SCRIPT_DIR, 'AnnotationWebUIFull', 'annotations.json')
OUT_DIR    = os.path.join(SCRIPT_DIR, 'appendix_examples')
IMG_DIR    = os.path.join(OUT_DIR, 'images')
TEX_PATH   = os.path.join(OUT_DIR, 'appendix_examples.tex')

SEED     = 7
MAX_PX   = 1400         # longest side of the copied image

# Hand-picked for visual variety (one question per image).
CHOSEN = {
    'HumanGen': ['000710172',   # cat occupying the dog's bed  (opens the section)
                 '000021762',   # bicycle, close-up object
                 '000248683',   # composite/surreal artwork
                 '000364261',   # train platform at dusk
                 '000478111',   # mountain overlook, wind/shadow reasoning
                 '000545477',   # ice hockey
                 '000574750',   # beach arena: flags + shadows fix the wind direction
                 '000286641',   # band in low light: who has sheet music
                 '000684184'],  # cat asleep on someone's legs  (closes the section)
    'AIGen':    ['000017550',   # black-and-white mountain landscape
                 '000222898',   # fox close-up
                 '000357060',   # plated breakfast
                 '000423392',   # map graphic
                 '000481437',   # child painting outdoors
                 '000677380',   # clock tower
                 '000338602',   # hands on a guitar fretboard
                 '000488828',   # pencil drawing of a Rubik's cube
                 '000599476'],  # dog-breed comparison graphic
}

STEP_KINDS = [('Visual:',    'vis'),
              ('Knowledge:', 'knw'),
              ('Synthesis:', 'syn')]

EXPLICIT_LABEL = {'EVERYTHING':  'EVERYTHING',
                  'SOME_THINGS': 'SOME THINGS',
                  'NOTHING':     'NOTHING'}


# ── LaTeX escaping ───────────────────────────────────────────────────────────────

ESCAPES = [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'),
           ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'),
           ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')]

UNICODE = {'\u2018': "`", '\u2019': "'", '\u201c': "``", '\u201d': "''",
           '\u2013': '--', '\u2014': '---', '\u2026': '...', '\u00a0': ' ',
           '\u00b0': r'$^\circ$', '\u00d7': r'$\times$', '\u2212': '--'}


def tex(s):
    s = (s or '').strip()
    for a, b in UNICODE.items():
        s = s.replace(a, b)
    for a, b in ESCAPES:
        s = s.replace(a, b)
    return s


# ── Data ─────────────────────────────────────────────────────────────────────────

def load():
    with open(Q_PATH) as f:
        questions = json.load(f)
    with open(ANN_PATH) as f:
        annotations = {k: v['steps'] for k, v in json.load(f)['items'].items() if v.get('steps')}
    return questions, annotations


def pick_questions(questions, annotations):
    """One annotated question per chosen image, chosen at random among its candidates.

    The RNG is seeded PER IMAGE rather than once for the whole run, so reordering CHOSEN
    (or adding an image to it) cannot change which question any other image shows.
    """
    picked = []
    for dataset, image_ids in CHOSEN.items():
        for image_id in image_ids:
            cands = sorted(q for q, e in questions.items()
                           if q in annotations
                           and e['dataset'] == dataset and e['image_id'] == image_id)
            if not cands:
                raise SystemExit(f'no annotated question for {dataset}/{image_id}')
            rng = random.Random(f'{SEED}-{dataset}-{image_id}')
            picked.append((dataset, image_id, rng.choice(cands)))
    return picked


def copy_image(src, dataset, image_id):
    name = f'{dataset}_{image_id}.jpg'
    dst  = os.path.join(IMG_DIR, name)
    im = Image.open(src).convert('RGB')
    im.thumbnail((MAX_PX, MAX_PX))
    im.save(dst, quality=88)
    return f'images/{name}'


# ── LaTeX pieces ─────────────────────────────────────────────────────────────────

def options_block(entry):
    """Correct option first, then the incorrect one -- not in A/B order."""
    correct = entry['correct_answer']
    order = [correct] + [l for l in ('A', 'B') if l != correct]
    lines = []
    for letter in order:
        text = entry['options'].get(letter, '')
        if not text:
            continue
        tag = (r'\correctlab' if letter == correct else r'\wronglab')
        lines.append(f'{tag}~{tex(text)}')
    return '\\\\\n'.join(lines)


def step_line(step):
    """\\stepblock{kind}{Prefix:}{body}{explicitness} -- the prefix stays visible."""
    desc = step['description']
    kind, prefix, body = 'syn', 'Synthesis:', desc
    for pfx, k in STEP_KINDS:
        if desc.startswith(pfx):
            kind, prefix, body = k, pfx, desc[len(pfx):]
            break
    label = EXPLICIT_LABEL.get(step.get('explicit_in_question', ''), '')
    return f'\\stepblock{{{kind}}}{{{prefix}}}{{{tex(body)}}}{{{label}}}'


def path_block(steps):
    groups = [('Main path',      [s for s in steps if (s.get('path_type') or 'MAIN_PATH') == 'MAIN_PATH']),
              ('Auxiliary path', [s for s in steps if (s.get('path_type') or 'MAIN_PATH') == 'AUX_PATH'])]
    out = []
    for title, group in groups:
        if not group:
            continue
        body = '\n'.join(step_line(s) for s in group)
        out.append(f'\\pathbox{{{title}}}{{%\n{body}%\n}}')
    return '\n\\vspace{4pt}\n'.join(out)


def probes_block(entry, questions):
    out = []
    for probe_id in entry.get('l12_ids', []):
        probe = questions.get(probe_id)
        if not probe:
            continue
        out.append(f'\\probe{{{tex(probe["question"])}}}{{%\n{options_block(probe)}%\n}}')
    return '\n'.join(out)


def example_block(dataset, index, image_rel, entry, steps, questions):
    return rf"""
% ---------------------------------------------------------------- {dataset} {index}
\vspace*{{\fill}}
\noindent\begin{{minipage}}[t]{{\textwidth}}
\exhead{{{dataset} example {index}}}

\begin{{center}}
\includegraphics[width=\exImgW,height=\exImgH,keepaspectratio]{{{image_rel}}}
\end{{center}}
\vspace{{2pt}}

\noindent\begin{{minipage}}[t]{{\exLeftW}}
\vspace{{0pt}}
{{\bfseries Question:}} {tex(entry['question'])}\\[3pt]
{options_block(entry)}\\[5pt]
{{\bfseries Generator reasoning:}} {tex(entry['reasoning'])}

\vspace{{8pt}}
{{\bfseries Reasoning path}}\\[4pt]
{path_block(steps)}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{\exRightW}}
\vspace{{0pt}}
{{\bfseries Perceptual probes}}\\[4pt]
{probes_block(entry, questions)}
\end{{minipage}}
\end{{minipage}}
\vspace*{{\fill}}
\clearpage
"""


PREAMBLE_NOTE = r"""% =============================================================================
%  Appendix: example questions, reasoning paths and perceptual probes.
%
%  Add to your preamble (in addition to graphicx, which the ICLR template
%  already loads via the style file):
%
%      \usepackage{graphicx}
%      \usepackage{xcolor}
%
%  The images live in appendix_examples/images/; either copy that directory
%  next to your .tex or add
%      \graphicspath{{appendix_examples/}}
% =============================================================================

% step palette: text / frame / fill, one triple per step type
\definecolor{vistext}{HTML}{1F4E79}  \definecolor{visline}{HTML}{8FB4D4}  \definecolor{visfill}{HTML}{EAF2FA}
\definecolor{knwtext}{HTML}{2F5D34}  \definecolor{knwline}{HTML}{9CC2A0}  \definecolor{knwfill}{HTML}{EDF6EE}
\definecolor{syntext}{HTML}{6E5510}  \definecolor{synline}{HTML}{D9C185}  \definecolor{synfill}{HTML}{FBF5E6}

\definecolor{okgreen}{HTML}{2E7D32}
\definecolor{nogrey}{HTML}{8A8A8A}
\definecolor{boxgrey}{HTML}{B0B0B0}
\definecolor{probeline}{HTML}{CFCFCF}
\definecolor{explline}{HTML}{BFBFBF}

\newlength{\exImgW}   \setlength{\exImgW}{4.10in}   % image is centred at the top
\newlength{\exImgH}   \setlength{\exImgH}{2.25in}
\newlength{\exLeftW}  \setlength{\exLeftW}{3.05in}  % question + reasoning path
\newlength{\exRightW} \setlength{\exRightW}{2.30in} % perceptual probes

\newcommand{\correctlab}{\textcolor{okgreen}{\scshape correct:}}
\newcommand{\wronglab}{\textcolor{nogrey}{\scshape incorrect:}}
% Own little box, and unbreakable: if it will not fit on the current line the
% whole label moves down rather than splitting across two lines.
\newcommand{\explicit}[1]{%
  \begingroup\setlength{\fboxsep}{1.6pt}%
  \fcolorbox{explline}{white}{\tiny\textcolor{nogrey}{Explicitness: #1}}%
  \endgroup}

\newcommand{\exhead}[1]{%
  \par\noindent{\bfseries\small #1}\par\vspace{2pt}%
  \noindent\textcolor{boxgrey}{\rule{\linewidth}{0.4pt}}\par\vspace{4pt}}

% A filled, framed box the width of the enclosing column.
\newcommand{\colbox}[4]{% frame, fill, sep, content
  \begingroup\setlength{\fboxsep}{#3}%
  \noindent\fcolorbox{#1}{#2}{%
    \begin{minipage}{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}
    \raggedright #4
    \end{minipage}}\par\endgroup}

% #1 = vis|knw|syn, #2 = "Visual:", #3 = step text, #4 = explicitness label
\newcommand{\stepblock}[4]{%
  \colbox{#1line}{#1fill}{3.5pt}{%
    \textcolor{#1text}{\textbf{#2}\ #3}%
    \ifx\relax#4\relax\else\ \explicit{#4}\fi}%
  \vspace{2.5pt}}

\newcommand{\pathbox}[2]{%
  {\tiny\textsc{#1}}\par\vspace{1.5pt}%
  \colbox{boxgrey}{white}{4pt}{#2\vspace{-2.5pt}}}

\newcommand{\probe}[2]{%
  \colbox{probeline}{white}{3.5pt}{#1\\[1.5pt]#2}\vspace{3pt}}

\section{Example questions, reasoning paths and perceptual probes}
\label{app:examples}

\begingroup
\scriptsize
\setlength{\parindent}{0pt}
"""

POSTAMBLE = r"""\endgroup
"""


def main():
    questions, annotations = load()
    os.makedirs(IMG_DIR, exist_ok=True)

    chunks = [PREAMBLE_NOTE]
    counters = {'HumanGen': 0, 'AIGen': 0}
    for dataset, image_id, qid in pick_questions(questions, annotations):
        counters[dataset] += 1
        entry = questions[qid]
        rel = copy_image(entry['image_path'], dataset, image_id)
        chunks.append(example_block(dataset, counters[dataset], rel, entry,
                                    annotations[qid], questions))
        print(f'{dataset} {counters[dataset]}: {qid}  '
              f'({len(annotations[qid])} steps, {len(entry["l12_ids"])} probes)')
    chunks.append(POSTAMBLE)

    with open(TEX_PATH, 'w') as f:
        f.write('\n'.join(chunks))
    print(f'\nwrote {TEX_PATH}')


if __name__ == '__main__':
    main()
