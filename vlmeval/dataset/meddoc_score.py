"""Exact, case-sensitive fragment scoring. Compatibility is diagnostic only."""


def _compat(text):
    # Broad compatibility normalization would also fold superscripts and other content.
    return text.strip().replace('µ', 'μ')


def score(references, predictions):
    """Score against trusted TSV rows. Both arguments are iterables of row mappings."""
    expected, pairs = {}, {}
    for row in references:
        key = str(row['index'])
        answer, ocr = row['answer'], row['ocr']
        if key in expected or not all(isinstance(s, str) and s for s in (answer, ocr)):
            raise ValueError(f'Invalid reference {key}')
        expected[key] = row
        pair = pairs.setdefault(row['pair'], {})
        positive = answer != ocr
        if positive in pair:
            raise ValueError('Repeated pair member')
        pair[positive] = answer
    if not pairs or any(len(p) != 2 or p[True] != p[False] for p in pairs.values()):
        raise ValueError('Expected one noisy and one clean copy of each target')

    results = {}
    for row in predictions:
        key = str(row['index'])
        if key not in expected or key in results:
            raise ValueError(f'Unknown or repeated prediction {key}')
        results[key] = row['prediction']
    if results.keys() != expected.keys():
        raise ValueError('Incomplete predictions')

    details = []
    for key, ref in expected.items():
        value = results[key]
        valid = isinstance(value, str) and bool(value.strip())
        details.append(
            dict(index=ref['index'],
                 pair=ref['pair'],
                 positive=ref['ocr'] != ref['answer'],
                 hit=valid and value == ref['answer'],
                 compat_hit=valid and _compat(value) == _compat(ref['answer']),
                 changed=not valid or value != ref['ocr'],
                 empty=not valid))

    n = len(pairs)
    fixed = sum(r['hit'] and r['positive'] for r in details)
    preserved = sum(r['hit'] and not r['positive'] for r in details)
    attempts = sum(r['changed'] and r['positive'] for r in details)
    changed = attempts + n - preserved
    recall, conservation = fixed / n, preserved / n
    metrics = dict(Overall=2 * fixed * preserved / (n * (fixed + preserved)) if fixed + preserved else 0.0,
                   TrueErrorRecall=recall,
                   RepairPrecision=fixed / changed if changed else 0.0,
                   PositiveRepairPrecision=fixed / attempts if attempts else 0.0,
                   ConservationRate=conservation,
                   OverCorrectionRate=(n - preserved) / n,
                   Pairs=n,
                   Fixed=fixed,
                   Preserved=preserved,
                   Changed=changed,
                   Empty=sum(r['empty'] for r in details))
    metrics['UnicodeCompatRecall'] = sum(r['compat_hit'] and r['positive'] for r in details) / n
    metrics['UnicodeCompatConservation'] = sum(r['compat_hit'] and not r['positive'] for r in details) / n
    metrics['FormatOnly'] = sum(r['compat_hit'] and not r['hit'] for r in details)
    metrics['F1'] = metrics['Overall']
    metrics['BothCorrect'] = (n - len({r['pair'] for r in details if not r['hit']})) / n
    return metrics, details
