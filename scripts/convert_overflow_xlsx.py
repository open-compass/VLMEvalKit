"""Convert an xlsx prediction file to a format without Excel cell limits.

Examples:
    python scripts/convert_overflow_xlsx.py input.xlsx output.tsv
    python scripts/convert_overflow_xlsx.py input.xlsx output.csv
"""

import argparse

from vlmeval.smp import dump, load


def main():
    parser = argparse.ArgumentParser(
        description='Convert an xlsx file to TSV, CSV, or JSON while preserving long cell text.'
    )
    parser.add_argument('input', help='Input xlsx file')
    parser.add_argument('output', help='Output path ending in .tsv, .csv, or .json')
    args = parser.parse_args()

    if not args.input.lower().endswith('.xlsx'):
        parser.error('input must be an .xlsx file')
    suffix = args.output.lower().rsplit('.', 1)[-1]
    if suffix not in {'tsv', 'csv', 'json'}:
        parser.error('output must end in .tsv, .csv, or .json')

    output = args.output.rsplit('.', 1)[0] + f'.{suffix}'
    dump(load(args.input), output)
    print(f'Converted {args.input} -> {output}')


if __name__ == '__main__':
    main()
