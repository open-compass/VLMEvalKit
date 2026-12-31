"""Kaleidoscope (2025), https://huggingface.co/datasets/CohereLabs/kaleidoscope.

Massively multilingual multimodal exam benchmark (20,911 multiple-choice questions across 18
languages and 6 broad domains: 11,457 multimodal + 9,454 text-only). Native-language prompts,
non-Latin choice normalization, and ``Total Acc`` / ``Format Err`` / ``Valid Acc`` scoring
follow the official release (https://github.com/israfelsr/kaleidoscope). No LLM judge needed.
"""

import ast
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

LANGUAGES = (
    'ar',
    'bn',
    'de',
    'en',
    'es',
    'fa',
    'fr',
    'hi',
    'hr',
    'hu',
    'lt',
    'ne',
    'nl',
    'pt',
    'ru',
    'sr',
    'te',
    'uk',
)

# Native-language instructions verbatim from israfelsr/kaleidoscope/model_zoo.py.
INSTRUCTIONS_COT = {
    'en': ('The following is a multiple-choice question. Think step by step and then provide your '
           'FINAL answer between the tags <ANSWER> X </ANSWER> where X is ONLY the correct letter '
           'of your choice. Do not write additional text between the tags.'),
    'es': ('Lo siguiente es una pregunta de opción múltiple. Piensa paso a paso y luego proporciona '
           'tu RESPUESTA FINAL entre las etiquetas <ANSWER> X </ANSWER>, donde X es ÚNICAMENTE la '
           'letra correcta de tu elección. No escribas texto adicional entre las etiquetas.'),
    'hi': ('निम्नलिखित एक बहुविकल्पीय प्रश्न है। चरणबद्ध सोचें और फिर <ANSWER> X </ANSWER> टैग के '
           'बीच अपना अंतिम उत्तर प्रदान करें, जहाँ X केवल आपके चयन का सही अक्षर है। टैग के बीच '
           'अतिरिक्त कोई पाठ न लिखें।'),
    'hu': ('A következő egy feleletválasztós kérdés. Gondolkodj lépésről lépésre, majd add meg a '
           'VÉGSŐ válaszodat a <ANSWER> X </ANSWER> címkék között, ahol X CSAK a választott '
           'helyes betű. Ne írj további szöveget a címkék közé.'),
    'hr': ('Sljedeće je pitanje s višestrukim izborom. Razmislite korak po korak, a zatim dajte '
           'svoj ZAVRŠNI odgovor između oznaka <ANSWER> X </ANSWER> gdje je X SAMO ispravno slovo '
           'vašeg izbora. Nemojte pisati dodatni tekst između oznaka.'),
    'uk': ('Наступне — це питання з множинним вибором. Думайте крок за кроком, а потім надайте '
           'вашу ОСТАННЮ відповідь між тегами <ANSWER> X </ANSWER>, де X — ЛИШЕ правильна літера '
           'за вашим вибором. Не пишіть додаткового тексту між тегами.'),
    'pt': ('A seguir, temos uma questão de múltipla escolha. Pense passo a paso e depois forneça '
           'sua RESPUESTA FINAL entre as tags <ANSWER> X </ANSWER>, onde X é SOMENTE a letra '
           'correta da sua escolha. Não escreva texto adicional entre as tags.'),
    'bn': ('নিম্নলিখিতটি একটি বহু-বিকল্প প্রশ্ন। ধাপে ধাপে চিন্তা করুন এবং তারপর <ANSWER> X </ANSWER> '
           'ট্যাগের মধ্যে আপনার চূড়ান্ত উত্তর প্রদান করুন, যেখানে X শুধুমাত্র আপনার পছন্দের সঠিক '
           'অক্ষর। ট্যাগগুলির মধ্যে অতিরিক্ত কোনো লেখা লিখবেন না।'),
    'te': ('కింద ఇచ్చినది ఒక బహుళ ఎంపిక ప్రశ్న. దశల వారీగా ఆలోచించి, <ANSWER> X </ANSWER> '
           'ట్యాగ్లలో మీ తుది సమాధానాన్ని ఇవ్వండి, ఇక్కడ X మీ ఎంపికలోని సరైన అక్షరం మాత్రమే. '
           'ట్యాగ్లలో అదనపు వచనం రాయవద్దు.'),
    'ne': ('तलको प्रश्न बहुविकल्पीय छ। चरणबद्ध सोच्नुहोस् र त्यसपछि <ANSWER> X </ANSWER> '
           'ट्यागहरूबीच आफ्नो अन्तिम उत्तर प्रदान गर्नुहोस्, जहाँ X केवल तपाईंको रोजाइको सही अक्षर '
           'हो। ट्यागहरूबीच अतिरिक्त पाठ नलेख्नुहोस्।'),
    'sr': ('Sledeće je pitanje sa višestrukim izborom. Razmislite korak po korak, a zatim dajte '
           'svoj KONAČNI odgovor između oznaka <ANSWER> X </ANSWER>, gde je X SAMO tačno slovo '
           'vašeg izbora. Nemojte pisati dodatni tekst između oznaka.'),
    'nl': ('Het volgende is een meerkeuzevraag. Denk stap voor stap na en geef dan je '
           'UITEINDLIJKE antwoord tussen de tags <ANSWER> X </ANSWER>, waarbij X ALLEEN de juiste '
           'letter van je keuze is. Schrijf geen extra tekst tussen de tags.'),
    'ar': ('التالي هو سؤال اختيار من متعدد. فكر خطوة بخطوة ثم قدم إجابتك النهائية بين الوسوم '
           '<ANSWER> X </ANSWER> حيث X هي الحرف الصحيح فقط من اختيارك. لا تكتب نصًا إضافيًا '
           'بين الوسوم.'),
    'ru': ('Следующее — это вопрос с выбором ответа. Думайте шаг за шагом, а затем предоставьте '
           'ваш ОКОНЧАТЕЛЬНЫЙ ответ между тегами <ANSWER> X </ANSWER>, где X — ТОЛЬКО правильная '
           'буква вашего выбора. Не пишите дополнительный текст между тегами.'),
    'fr': ('Ce qui suit est une question à choix multiple. Réfléchissez étape par étape, puis '
           'donnez votre RÉPONSE FINALE entre les balises <ANSWER> X </ANSWER>, où X est '
           'UNIQUEMENT la lettre correcte de votre choix. N\'écrivez pas de texte supplémentaire '
           'entre les balises.'),
    'fa': ('متن زیر یک سوال چندگزینه‌ای است. مرحله به مرحله فکر کنید و سپس پاسخ نهایی خود را '
           'بین تگ‌های <ANSWER> X </ANSWER> قرار دهید، جایی که X تنها حرف صحیح انتخاب شماست. '
           'متن اضافی بین تگ‌ها ننویسید.'),
    'de': ('Im Folgenden ist eine Multiple-Choice-Frage. Denken Sie Schritt für Schritt nach und '
           'geben Sie dann Ihre ENDGÜLTIGE Antwort zwischen den Tags <ANSWER> X </ANSWER> an, '
           'wobei X NUR der korrekte Buchstabe Ihrer Wahl ist. Schreiben Sie keinen zusätzlichen '
           'Text zwischen den Tags.'),
    'lt': ('Toliau pateikiamas klausimas su keliomis pasirinkimo galimybėmis. Mąstykite žingsnis '
           'po žingsnio ir pateikite savo GALUTINĮ atsakymą tarp žymų <ANSWER> X </ANSWER>, kur '
           'X yra TIK teisinga jūsų pasirinkta raidė. Nerašykite jokio papildomo teksto tarp žymų.'),
}

KEYWORDS = {
    'en': {
        'question': 'Question',
        'options': 'Options',
        'answer': 'Answer'
    },
    'es': {
        'question': 'Pregunta',
        'options': 'Opciones',
        'answer': 'Respuesta'
    },
    'hi': {
        'question': 'प्रश्न',
        'options': 'विकल्प',
        'answer': 'उत्तर'
    },
    'hu': {
        'question': 'Kérdés',
        'options': 'Lehetőségek',
        'answer': 'Válasz'
    },
    'hr': {
        'question': 'Pitanje',
        'options': 'Opcije',
        'answer': 'Odgovor'
    },
    'uk': {
        'question': 'Питання',
        'options': 'Варіанти',
        'answer': 'Відповідь'
    },
    'pt': {
        'question': 'Pergunta',
        'options': 'Opções',
        'answer': 'Resposta'
    },
    'bn': {
        'question': 'প্রশ্ন',
        'options': 'বিকল্প',
        'answer': 'উত্তর'
    },
    'te': {
        'question': 'ప్రశ్న',
        'options': 'ఎంపికలు',
        'answer': 'సమాధానం'
    },
    'ne': {
        'question': 'प्रश्न',
        'options': 'विकल्पहरू',
        'answer': 'उत्तर'
    },
    'sr': {
        'question': 'Pitanje',
        'options': 'Opcije',
        'answer': 'Odgovor'
    },
    'nl': {
        'question': 'Vraag',
        'options': 'Opties',
        'answer': 'Antwoord'
    },
    'ar': {
        'question': 'السؤال',
        'options': 'الخيارات',
        'answer': 'الإجابة'
    },
    'ru': {
        'question': 'Вопрос',
        'options': 'Варианты',
        'answer': 'Ответ'
    },
    'fr': {
        'question': 'Question',
        'options': 'Options',
        'answer': 'Réponse'
    },
    'fa': {
        'question': 'سؤال',
        'options': 'گزینه‌ها',
        'answer': 'پاسخ'
    },
    'de': {
        'question': 'Frage',
        'options': 'Optionen',
        'answer': 'Antwort'
    },
    'lt': {
        'question': 'Klausimas',
        'options': 'Pasirinkimai',
        'answer': 'Atsakymas'
    },
}

# Official non-Latin option letter mapping from dataset/answer_formating.py.
MAP_NON_LATIN = {
    'А': 'A',
    'Б': 'B',
    'Ц': 'C',
    'Д': 'D',
    'Г': 'D',
    'أ': 'A',
    'ب': 'B',
    'ج': 'C',
    'د': 'D',
}
VALID_CHOICES = ('A', 'B', 'C', 'D')
ANSWER_TAG_RE = re.compile(r'<\s*ANSWER\s*>\s*(.*?)\s*<\s*/\s*ANSWER\s*>', re.IGNORECASE | re.S)
JSON_CHOICE_RE = re.compile(r'\{\s*["\']choice["\']\s*:\s*.*?\s*\}', re.S)


def normalize_choice(raw):
    """Map a raw extracted choice token (Latin or non-Latin) to ``A``-``D``, else ``''``."""
    if raw is None:
        return ''
    token = str(raw).strip()
    if not token:
        return ''
    token = token.strip('()[]{}.,:;*"\' ')
    if len(token) == 1:
        mapped = MAP_NON_LATIN.get(token, token).upper()
        return mapped if mapped in VALID_CHOICES else ''
    parts = [p.strip() for p in re.split(r'[\.\)\s:]+', token) if p.strip()]
    if parts:
        first = MAP_NON_LATIN.get(parts[0], parts[0]).upper()
        if first in VALID_CHOICES:
            return first
    return ''


def parse_prediction(response):
    """Extract ``A``-``D`` from ``<ANSWER>`` tags, JSON ``choice``, or direct choice replies."""
    if response is None or (isinstance(response, float) and np.isnan(response)):
        return ''
    text = str(response).strip()
    if not text:
        return ''

    if '</think>' in text:
        tail = text.split('</think>')[-1].strip()
        if tail:
            text = tail

    # 1. Official <ANSWER> X </ANSWER> tags (use last tag if multiple appear).
    tag_matches = ANSWER_TAG_RE.findall(text)
    for content in reversed(tag_matches):
        choice = normalize_choice(content)
        if choice:
            return choice

    # 2. Official JSON {"choice": "X"} format from answer_formating.py.
    for match in reversed(JSON_CHOICE_RE.findall(text)):
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(match)
            except Exception:
                continue
            if isinstance(obj, dict) and 'choice' in obj:
                choice = normalize_choice(obj['choice'])
                if choice:
                    return choice

    # 3. Direct single character or leading "A." / "(A)" format.
    if len(text) == 1:
        return normalize_choice(text)
    leading = re.match(r'^\s*\(?([A-DАБЦДГأبجد])\)?(?:\s*[\.\):]|\s*$)', text, re.IGNORECASE)
    if leading:
        choice = normalize_choice(leading.group(1))
        if choice:
            return choice

    # 4. Explicit boxed or answer-phrase fallback.
    boxed = re.findall(r'\\boxed\{\s*([A-D])\s*\}', text, re.IGNORECASE)
    if boxed:
        return boxed[-1].upper()
    explicit = re.findall(
        r'(?:final\s+answer|answer|choice|respuesta|réponse|antwort|ответ)\s*(?:is|:|=)\s*'
        r'\(?([A-D])\)?(?![a-zA-Z])',
        text,
        re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()

    return ''


def _coerce_options(options_value):
    if isinstance(options_value, np.ndarray):
        return [str(x) for x in options_value.tolist()]
    if isinstance(options_value, (list, tuple)):
        return [str(x) for x in options_value]
    return [str(options_value)]


class Kaleidoscope(ImageBaseDataset):
    """Kaleidoscope multilingual multimodal exam benchmark across 18 languages."""

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'tsv'
    REPO_ID = 'CohereLabs/kaleidoscope'
    REVISION = '6b9de3ab925e3e8540a1929337e62c44c4febe1b'
    PARQUET_FILE = 'data/train-00000-of-00001.parquet'
    ARCHIVE_FILE = 'data.zip'

    @classmethod
    def supported_datasets(cls):
        return ['Kaleidoscope', 'Kaleidoscope_All'] + [f'Kaleidoscope_{lang}' for lang in LANGUAGES]

    @classmethod
    def _parse_variant(cls, dataset):
        if dataset == 'Kaleidoscope':
            return None, True
        if dataset == 'Kaleidoscope_All':
            return None, False
        if dataset.startswith('Kaleidoscope_'):
            lang = dataset.split('_', 1)[1]
            if lang in LANGUAGES:
                return lang, True
        raise ValueError(f'Unknown Kaleidoscope dataset: {dataset}')

    def _download(self, filename):
        return hf_hub_download(
            repo_id=self.REPO_ID,
            filename=filename,
            repo_type='dataset',
            revision=self.REVISION,
        )

    def _prepare_images(self, rel_paths):
        """Extract only missing images from ``data.zip`` into ``self.img_root``."""
        needed = sorted({p for p in rel_paths if p and not os.path.isfile(os.path.join(self.img_root, p))})
        if not needed:
            return
        archive_path = self._download(self.ARCHIVE_FILE)
        with zipfile.ZipFile(archive_path) as zf:
            members = set(zf.namelist())
            for rel_path in needed:
                candidates = [rel_path]
                if rel_path.startswith('data/'):
                    candidates.append(rel_path[len('data/'):])
                else:
                    candidates.append(f'data/{rel_path}')
                member = next((c for c in candidates if c in members), None)
                if member is None:
                    raise FileNotFoundError(f'Image {rel_path!r} not found in {self.ARCHIVE_FILE}')
                target = Path(self.img_root) / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))

    def load_data(self, dataset):
        lang_filter, multimodal_only = self._parse_variant(dataset)
        self.img_root = str(Path(LMUDataRoot()) / 'images' / 'Kaleidoscope')
        raw_df = pd.read_parquet(self._download(self.PARQUET_FILE))

        if lang_filter is not None:
            raw_df = raw_df[raw_df['language'] == lang_filter]
        if multimodal_only:
            raw_df = raw_df[raw_df['image'].notna()]
        raw_df = raw_df.reset_index(drop=True)

        rows = []
        rel_images = []
        for idx, row in raw_df.iterrows():
            raw_img = row.get('image')
            has_img = raw_img is not None and not pd.isna(raw_img) and str(raw_img).strip() != ''
            img_rel = str(raw_img).strip() if has_img else ''
            if img_rel:
                rel_images.append(img_rel)
            ans_idx = int(row['answer'])
            ans_letter = VALID_CHOICES[ans_idx]
            rows.append({
                'index': idx,
                'language': str(row['language']).strip(),
                'country': '' if pd.isna(row.get('country')) else str(row['country']).strip(),
                'question': str(row['question']).strip(),
                'options': json.dumps(_coerce_options(row['options']), ensure_ascii=False),
                'answer': ans_letter,
                'category': str(row['general_category_en']).strip(),
                'subject': str(row.get('category_en', '')).strip(),
                'is_multimodal': has_img,
                'image_path': img_rel,
            })

        self._prepare_images(rel_images)
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        lang = str(line['language'])
        instruction = INSTRUCTIONS_COT.get(lang, INSTRUCTIONS_COT['en'])
        kw = KEYWORDS.get(lang, KEYWORDS['en'])
        options = json.loads(line['options'])
        choices = '\n'.join(f'{VALID_CHOICES[i]}. {opt}' for i, opt in enumerate(options))
        text = f"{kw['question']}: {line['question']}\n{kw['options']}:\n{choices}"

        msgs = [dict(role='system', type='text', value=instruction)]
        if bool(line['is_multimodal']) and str(line.get('image_path', '')).strip():
            msgs.append(dict(role='user', type='image', value=self.dump_image(line)[0]))
        msgs.append(dict(role='user', type='text', value=text))
        return msgs

    @staticmethod
    def _summarize(name, frame):
        n = len(frame)
        if n == 0:
            return {
                'Category': name,
                'N': 0,
                'Total Acc': float('nan'),
                'Format Err': float('nan'),
                'Valid Acc': float('nan')
            }
        valid = frame['parsed'] != ''
        n_valid = int(valid.sum())
        n_correct = int(frame['hit'].sum())
        total_acc = 100.0 * n_correct / n
        format_err = 100.0 * (n - n_valid) / n
        valid_acc = 100.0 * n_correct / n_valid if n_valid else float('nan')
        return {
            'Category': name,
            'N': n,
            'Total Acc': round(total_acc, 4),
            'Format Err': round(format_err, 4),
            'Valid Acc': round(valid_acc, 4) if n_valid else float('nan'),
        }

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data:
            raise ValueError('Kaleidoscope predictions must include a prediction column')
        meta = self.data.set_index(self.data['index'].astype(str))

        parsed_list = []
        answers = []
        languages = []
        domains = []
        is_mm = []
        for _, row in data.iterrows():
            item = meta.loc[str(row['index'])]
            parsed_list.append(parse_prediction(row['prediction']))
            answers.append(str(item['answer']).strip().upper())
            languages.append(str(item['language']))
            domains.append(str(item['category']))
            is_mm.append(bool(item['is_multimodal']))

        details = data.copy().reset_index(drop=True)
        details['parsed'] = parsed_list
        details['answer'] = answers
        details['language'] = languages
        details['domain'] = domains
        details['is_multimodal'] = is_mm
        details['hit'] = details['parsed'] == details['answer']

        dump(details, get_intermediate_file_path(eval_file, '_results', self.PASS_K_DETAIL_FORMAT))

        rows = [self._summarize('Overall', details)]
        mm_sub = details[details['is_multimodal']]
        txt_sub = details[~details['is_multimodal']]
        if len(mm_sub) and len(txt_sub):
            rows.append(self._summarize('Multimodal', mm_sub))
            rows.append(self._summarize('Text-only', txt_sub))
        for lang in sorted(details['language'].unique()):
            rows.append(self._summarize(f'lang:{lang}', details[details['language'] == lang]))
        for domain in sorted(details['domain'].unique()):
            rows.append(self._summarize(f'domain:{domain}', details[details['domain'] == domain]))

        summary = pd.DataFrame(rows)
        dump(summary, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return summary

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Category=Overall|Total Acc'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
