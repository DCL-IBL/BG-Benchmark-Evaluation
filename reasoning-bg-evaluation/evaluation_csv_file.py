import os
import io
import pandas as pd
from io import StringIO
import math
import traceback
import re
import ast
import glob
import unicodedata


def read_utf8_file(file_path):
    print('Reading file: ' + file_path)
    with io.open(file_path, 'r', encoding='utf8') as f:
        return f.read()

def write_utf8_file(file_path, content):
    print('Saving file: ' + file_path)
    # Get the directory path from the file path
    directory = os.path.dirname(file_path)
    
    # Create directory if it doesn't exist
    if directory:
        os.makedirs(directory, exist_ok=True)
        
    # Write the file with UTF-8 encoding
    with io.open(file_path, 'w', encoding='utf8') as f:
        f.write(content)

def string_to_pd(data):
    return pd.read_csv(StringIO(data))

def pd_to_string(df):
    sio = StringIO()
    df.to_csv(sio, index=False)
    return sio.getvalue()

def get_correct_results(df, only_one=False):
    correct = []
    for _, row in df.iterrows():
        correct.append(f"{row['Correct']}")
        if only_one:
            break
    return correct

def format_questions_and_answers(df, add_correct=False, only_one=False, language='en'):
    # Iterate through the DataFrame to format each question
    result = []
    one_based = 0
    question = 'QUESTION' if language == 'en' else 'ВЪПРОС'
    answer = 'ANSWER' if language == 'en' else 'ОТГОВОР'
    answers = 'ANSWERS' if language == 'en' else 'ОТГОВОРИ'
    for idx, row in df.iterrows():
        one_based += 1
        suffix = f"{one_based} " if not only_one else ''
        result.append(f"--- {question} {suffix}---\n")
        result.append(f"Q: {row['Question']}\n")
        result.append(f"A: {row['A']}\n")
        result.append(f"B: {row['B']}\n")
        result.append(f"C: {row['C']}\n")
        result.append(f"D: {row['D']}\n\n")
        if only_one:
            break
    if add_correct:
        if only_one or one_based == 1:
            result.append(f"--- {answer} ---\n")
        else:
            result.append(f"--- {answers} ---\n")
        result.append(', '.join(get_correct_results(df, only_one=only_one)))
    return ''.join(result) + '\n\n'

def split_dataframe(df, max_rows=1):#max_rows=10):
    """
    Split a pandas DataFrame into K DataFrames, each with at most max_rows rows.
    
    Parameters:
    df (pd.DataFrame): Input DataFrame with N rows
    max_rows (int): Maximum number of rows per split DataFrame (default: 10)
    
    Returns:
    list: List of K DataFrames
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    
    if max_rows < 1:
        raise ValueError("max_rows must be at least 1")
    
    n_rows = len(df)
    if n_rows == 0:
        return []
    
    # Calculate number of splits needed
    k = math.ceil(n_rows / max_rows)
    
    # Split DataFrame into K parts
    split_dfs = []
    for i in range(k):
        start_idx = i * max_rows
        end_idx = min((i + 1) * max_rows, n_rows)
        split_dfs.append(df.iloc[start_idx:end_idx].copy())
    
    return split_dfs

class evaluation_csv_file:

    def __init__(self, file_path):
        data = read_utf8_file(file_path)
        data = 'Question,A,B,C,D,Correct\n' + data
        df = string_to_pd(data)
        self.df = df

    def get_length(self):
        return len(self.df.index)

    def get_split_dfs(self):
        df = self.df.iloc[:,:-1]
        return split_dataframe(df)

    def get_correct_results_from_self(self):
        expected_results = get_correct_results(self.df)
        return expected_results

    def compare_results(self, response, model_id=''):
        expected_results = list(map(lambda x: x.strip(), self.get_correct_results_from_self()))
        return compare_answers(expected_results, response, model_id)[2]


# Reasoning-BG: one .txt file per text, holding the text, the numbered questions
# with options A)-D) and the answer key ("1. B)", "2. C)", ...) at the end.

LETTERS = ['A', 'B', 'C', 'D']
CYR2LAT = str.maketrans({'А': 'A', 'В': 'B', 'С': 'C', 'Д': 'D',
                         'а': 'A', 'в': 'B', 'с': 'C', 'д': 'D',
                         'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D'})
Q_RE = re.compile(r'^\s*(\d{1,2})\s*[.)]\s*(.+?)\s*$')
Q_SPACE_RE = re.compile(r'^\s*(\d{1,2})\s+(\S.*?)\s*$')
OPT_RE = re.compile(r'^\s*([ABCDАВСД])\s*[).:]\s*(.*?)\s*$')
KEY_RE = re.compile(r'^\s*(\d{1,2})\s*[.)]?\s*([ABCDАВСДabcd])\s*\)?\s*\.?\s*$')
KEY_HEAD_RE = re.compile(r'^\W*(отговори|отговор|верни отговори)\W*:?\W*$', re.I)
Q_HEAD_RE = re.compile(r'^\W*(въпроси|въпорси|въпрос)\W*:?\W*$', re.I)


def clean_cell(cell):
    cell = re.sub(r'\*+', ' ', cell)
    cell = re.sub(r'\s*(въпроси|въпорси|отговори|верни отговори)\s*:?\s*$', '', cell, flags=re.I)
    return re.sub(r'\s{2,}', ' ', cell).strip()


def parse_reasoning_bg(data):
    lines = unicodedata.normalize('NFC', data.lstrip('\ufeff')).replace('\r\n', '\n').replace('\r', '\n').split('\n')

    # answer key: the run of "N. X)" lines at the end of the file
    end = len(lines)
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    i, key_lines = end, []
    while i > 0:
        if not lines[i - 1].strip():
            i -= 1
            continue
        m = KEY_RE.match(lines[i - 1])
        if not m:
            break
        key_lines.insert(0, (int(m.group(1)), m.group(2).translate(CYR2LAT)))
        i -= 1
    while i > 0 and (not lines[i - 1].strip() or KEY_HEAD_RE.match(lines[i - 1])):
        i -= 1
    body = lines[:i]

    # questions start at the last "1. ..." line that is followed by an option
    q_start = None
    for j, line in enumerate(body):
        m = Q_RE.match(line)
        if m and m.group(1) == '1':
            nxt = [x for x in body[j + 1:j + 4] if x.strip()]
            if nxt and OPT_RE.match(nxt[0]):
                q_start = j
    if q_start is None:
        raise ValueError('no questions found')
    text_lines = body[:q_start]
    while text_lines and (not text_lines[-1].strip() or Q_HEAD_RE.match(text_lines[-1])):
        text_lines.pop()
    text = '\n'.join(text_lines).strip()

    questions, cur = [], None
    for line in body[q_start:]:
        if not line.strip():
            continue
        mo = OPT_RE.match(line)
        mq = Q_RE.match(line)
        if not mq and not mo and cur is not None and len(cur['opts']) == 4:
            m2 = Q_SPACE_RE.match(line)
            if m2 and int(m2.group(1)) == cur['n'] + 1:
                mq = m2
        if mo and cur is not None and len(cur['opts']) < 4:
            cur['opts'].append([mo.group(1).translate(CYR2LAT), mo.group(2)])
        elif mq:
            cur = {'n': int(mq.group(1)), 'question': mq.group(2), 'opts': []}
            questions.append(cur)
        elif cur is not None:
            if cur['opts']:
                cur['opts'][-1][1] += ' ' + line.strip()
            else:
                cur['question'] += ' ' + line.strip()

    # options listed out of order are sorted by label; broken labels are read by position
    for q in questions:
        labels = [o[0] for o in q['opts']]
        if sorted(labels) == LETTERS:
            q['options'] = dict(sorted(q['opts']))
        else:
            q['options'] = {LETTERS[k]: o[1] for k, o in enumerate(q['opts'][:4])}

    # keys by number, or by position if the key lines are misnumbered
    numbers = [n for n, _ in key_lines]
    if len(key_lines) == len(questions) and numbers != [q['n'] for q in questions]:
        for q, (_, k) in zip(questions, key_lines):
            q['answer'] = k
    else:
        keys = dict(key_lines)
        for q in questions:
            q['answer'] = keys.get(q['n'])

    rows = []
    for q in questions:
        if q['answer'] not in LETTERS or len(q['options']) != 4:
            print(f"Skipping question {q['n']}: no answer key or fewer than four options")
            continue
        rows.append([clean_cell(q['question'])] + [clean_cell(q['options'][k]) for k in LETTERS] + [q['answer']])
    return text, pd.DataFrame(rows, columns=['Question', 'A', 'B', 'C', 'D', 'Correct'])


class reasoning_bg_file(evaluation_csv_file):

    def __init__(self, file_path):
        self.text, self.df = parse_reasoning_bg(read_utf8_file(file_path))


# Extracting the answer letter from a model response

_STANDARD_FALLBACKS = (
    re.compile(r'(?:отговор[а-я]*|answer)\s*[:\s]\s*\**([ABCD])\**', re.I),
    re.compile(r'---\s*(?:ОТГОВОР|отговор)[^\n]*\n\s*([ABCD])\b'),
    re.compile(r'\n([ABCD])\b'),
    re.compile(r'\b([ABCD]):'),
    re.compile(r'\b([ABCD])\b'),
)


def extract_standard(s):
    s2 = s.strip()
    if s2 and s2[0] in 'ABCD' and (len(s2) == 1 or not s2[1].isalpha()):
        return s2[0]
    for p in _STANDARD_FALLBACKS:
        m = p.search(s2)
        if m:
            return m.group(1)
    return None


def extract_qwen(s):
    stripped = s.lstrip()
    if stripped.startswith('---'):
        return None
    if re.match(r'^[А-ЯЁ]', stripped) and not re.match(r'^(?:отговор|answer)', stripped, re.I):
        return None
    cleaned = re.sub(r'^[\s`/|~=#_\n\r]+', '', stripped)
    m = re.match(r'^([ABCD])(?:[^a-zA-Zа-яА-ЯёЁ]|:\s*\S|$)', cleaned)
    if m:
        return m.group(1)
    m = re.search(r'(?:отговор[а-я]*|answer)\s*:?\s*\**([ABCD])\**(?:[^:a-zA-Zа-яА-ЯёЁ]|$)', s, re.I)
    if m:
        return m.group(1)
    return None


def extract_answer(response, model_id=''):
    if 'qwen' in model_id.lower():
        return extract_qwen(response)
    return extract_standard(response)


def compare_answers(expected_results, response, model_id=''):
    expected_results = list(map(lambda x: x.strip(), expected_results))
    response = list(map(lambda x: x.strip(), response))

    total = 0
    correct = 0
    for index, (expected, answer) in enumerate(zip(expected_results, response)):
        total += 1
        letter = extract_answer(answer, model_id)
        if letter == expected:
            correct += 1
            print(f"Comparing Index {index}: True ({letter})")
        else:
            print(f"Comparing Index {index}: False because {expected} is not the answer in {answer!r}")
    ratio_equal = 0.0
    if total > 0:
        ratio_equal = float(correct) / float(total)
    percentage_equal = ratio_equal * 100.0
    return correct, total, percentage_equal


def compare_output_files(model_dir, model_id=''):
    """Scores the *_compared.txt files written for one model."""
    correct, total, files = 0, 0, 0
    for path in sorted(glob.glob(os.path.join(model_dir, '*_compared.txt'))):
        m = re.match(r"Correct: (\[.*?\]), Response: (\[.*\])\s*$", read_utf8_file(path), re.S)
        if not m:
            print(f"Unable to parse {path}")
            continue
        c, t, _ = compare_answers(ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2)), model_id)
        correct += c
        total += t
        files += 1
    return correct, total, files
